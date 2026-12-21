//! Segment lifecycle: creating a HOT segment, sealing it, and the foreground
//! insert path.
//!
//! The foreground contract (design §9, §10) is that `aminsert()` performs
//! bounded local work:
//!
//! ```text
//! resolve the appendable HOT pool
//!     │
//!     ├── pick the least-loaded member (cached; O(1) on the steady path)
//!     │
//!     ├── over the row threshold?  →  seal it + open the next one (metadata only)
//!     │
//!     └── append the entry to its active chain
//! ```
//!
//! No migration, no centroid retraining, no re-encoding and no posting-list
//! rewrite happens here; the sealed segment is handed to asynchronous
//! maintenance, which is what phase 4/5 add.

use pgrx::*;

use crate::access_method::agentvec::directory::{
    AgentVecDirectory, AgentVecSegmentHeader, AgentVecSegmentMeta, SegmentAlgorithm, SegmentLevel,
    SegmentOwnership, SegmentState,
};
use crate::access_method::agentvec::flat;
use crate::access_method::agentvec::meta_page::AgentVecMetaPage;
use crate::access_method::agentvec::options::{
    TSVAgentVecOptions, HOT_SEGMENT_COUNT_AUTO, MAX_HOT_SEGMENT_COUNT,
};
use crate::access_method::distance::{preprocess_cosine, DistanceType};
use crate::access_method::hnswsq::quantize::{HnswPrecision, Sq8Calibration};
use crate::access_method::pg_vector::PgVectorInternal;
use crate::util::ItemPointer;

/// Insert a tuple into the index.
///
/// This is the entire foreground path: resolve the HOT pool, pick a member,
/// seal it if it has reached its row threshold, append the entry.  Nothing
/// here migrates, retrains, re-encodes, splits, merges or rewrites a posting
/// list.
#[pg_guard]
pub unsafe extern "C-unwind" fn aminsert(
    index: pg_sys::Relation,
    values: *mut pg_sys::Datum,
    isnull: *mut bool,
    heap_tid: pg_sys::ItemPointer,
    _heap: pg_sys::Relation,
    _check_unique: pg_sys::IndexUniqueCheck::Type,
    _index_unchanged: bool,
    _index_info: *mut pg_sys::IndexInfo,
) -> bool {
    // Null vectors are not indexed (the index is optional for them).
    if *isnull {
        return false;
    }

    let index_rel = PgRelation::from_pg(index);
    let options = TSVAgentVecOptions::from_relation(&index_rel);
    // One meta page read serves both the dimension and the pool resolution:
    // `insert_entry` takes the already-parsed meta instead of re-fetching it.
    let meta = AgentVecMetaPage::fetch(&index_rel);
    let vector = extract_vector(*values, meta.get_num_dimensions() as usize);

    insert_entry(
        &index_rel,
        ItemPointer::with_item_pointer_data(*heap_tid),
        &vector,
        meta.get_distance_type(),
        &options,
        &meta,
        false,
    );

    false
}

/// Payload format version of a phase-1 `FLAT` segment.
pub const SEGMENT_FORMAT_FLAT_V1: u32 = 1;
/// Payload format version of an embedded hnswsq region (HOT).
pub const SEGMENT_FORMAT_HNSW_V1: u32 = 2;

/// The segment foreground inserts currently target.
#[derive(Clone, Copy, Debug)]
pub struct HotSegment {
    /// Stable segment id.
    pub segment_id: u64,
    /// Its header page (the lifecycle/counter record for every algorithm).
    pub header: ItemPointer,
    /// Entries appended so far, as of the header read.
    pub num_entries: u64,
    /// Which algorithm the segment stores.
    pub algorithm: SegmentAlgorithm,
    /// Payload root: the embedded hnswsq region base block (HNSW segments),
    /// invalid for `FLAT`.
    pub code_root: ItemPointer,
}

/// Resolve the segment foreground inserts should target.
pub unsafe fn current_hot_segment(index: &PgRelation) -> Option<HotSegment> {
    let meta = AgentVecMetaPage::fetch(index);
    let hot_id = meta.get_hot_segment_id();
    if hot_id == 0 {
        return None;
    }
    let directory = meta.load_directory(index);
    let segment = directory.get(hot_id)?;
    if !segment.is_searchable() {
        return None;
    }
    let header = AgentVecSegmentHeader::load(index, segment.header);
    Some(HotSegment {
        segment_id: segment.segment_id,
        header: segment.header,
        num_entries: header.num_entries,
        algorithm: segment.algorithm(),
        code_root: segment.code_root,
    })
}

// ---------------------------------------------------------------------------
// The HOT pool
// ---------------------------------------------------------------------------

fn is_appendable_hot(segment: &AgentVecSegmentMeta) -> bool {
    segment.level() == SegmentLevel::Hot && segment.state() == SegmentState::Published
}

fn pool_from_directory(directory: &AgentVecDirectory) -> Vec<HotSegment> {
    directory
        .segments
        .iter()
        .filter(|s| is_appendable_hot(s))
        .map(|s| HotSegment {
            segment_id: s.segment_id,
            header: s.header,
            num_entries: s.vector_count,
            algorithm: s.algorithm(),
            code_root: s.code_root,
        })
        .collect()
}

struct CachedPool {
    relid: pg_sys::Oid,
    rel_number: pg_sys::RelFileNumber,
    directory_pointer: ItemPointer,
    segments: Vec<HotSegment>,
    local_pending: Vec<u64>,
}

thread_local! {
    static HOT_POOL: std::cell::RefCell<Option<CachedPool>> =
        const { std::cell::RefCell::new(None) };
}

fn effective_hot_segment_count(configured: usize, backlog: usize) -> usize {
    if configured != HOT_SEGMENT_COUNT_AUTO {
        return configured.clamp(1, MAX_HOT_SEGMENT_COUNT);
    }
    const AUTO_CEILING: usize = 4;
    (1 + backlog).clamp(1, AUTO_CEILING.min(MAX_HOT_SEGMENT_COUNT))
}

unsafe fn resolve_hot_pool(
    index: &PgRelation,
    meta: &AgentVecMetaPage,
    options: &TSVAgentVecOptions,
) -> Vec<HotSegment> {
    let relid = index.oid();
    let rel_number = (*index.as_ptr()).rd_locator.relNumber;
    let pointer = meta
        .get_directory_pointer()
        .unwrap_or_else(ItemPointer::new_invalid);

    HOT_POOL.with(|cell| {
        let mut slot = cell.borrow_mut();
        let fresh = match slot.as_ref() {
            Some(c) => {
                c.relid != relid
                    || c.rel_number != rel_number
                    || c.directory_pointer != pointer
            }
            None => true,
        };
        let backlog = if fresh {
            let directory = meta.load_directory(index);
            let mut segments = pool_from_directory(&directory);
            for seg in segments.iter_mut() {
                seg.num_entries = AgentVecSegmentHeader::load(index, seg.header).num_entries;
            }
            let backlog = directory
                .segments
                .iter()
                .filter(|s| {
                    s.level() == SegmentLevel::Hot
                        && matches!(
                            s.state(),
                            SegmentState::QueuedForMigration | SegmentState::Retiring
                        )
                })
                .count();
            let local_pending = vec![0u64; segments.len()];
            *slot = Some(CachedPool {
                relid,
                rel_number,
                directory_pointer: pointer,
                segments,
                local_pending,
            });
            backlog
        } else {
            0
        };
        let cached = slot.as_mut().expect("pool just populated");
        let k = effective_hot_segment_count(options.get_hot_segment_count(), backlog);

        let mut best = usize::MAX;
        let mut best_load = u64::MAX;
        for (i, seg) in cached.segments.iter().enumerate().take(k) {
            let load = seg.num_entries.saturating_add(cached.local_pending[i]);
            if load < best_load {
                best_load = load;
                best = i;
            }
        }
        if best == usize::MAX {
            return Vec::new();
        }
        cached.local_pending[best] += 1;
        vec![cached.segments[best]]
    })
}

fn invalidate_hot_pool_cache() {
    HOT_POOL.with(|cell| *cell.borrow_mut() = None);
}

/// A guard holding a segment's hnswsq region update page lock exclusively.
pub struct RegionUpdateBarrierGuard {
    index: pg_sys::Relation,
    base: pg_sys::BlockNumber,
}

impl RegionUpdateBarrierGuard {
    pub unsafe fn acquire_region(index: &PgRelation, base: pg_sys::BlockNumber) -> Option<Self> {
        if base == 0 || base == pg_sys::InvalidBlockNumber {
            return None;
        }
        pg_sys::LockPage(
            index.as_ptr(),
            crate::access_method::hnswsq::types::update_lock_page(base),
            pg_sys::ExclusiveLock as pg_sys::LOCKMODE,
        );
        Some(RegionUpdateBarrierGuard {
            index: index.as_ptr(),
            base,
        })
    }
}

impl Drop for RegionUpdateBarrierGuard {
    fn drop(&mut self) {
        unsafe {
            pg_sys::UnlockPage(
                self.index,
                crate::access_method::hnswsq::types::update_lock_page(self.base),
                pg_sys::ExclusiveLock as pg_sys::LOCKMODE,
            );
        }
    }
}

/// Create a fresh HOT segment and publish it in the directory.
unsafe fn open_new_hot_segment(
    index: &PgRelation,
    directory: &mut AgentVecDirectory,
    meta: &mut AgentVecMetaPage,
    level: SegmentLevel,
    options: &TSVAgentVecOptions,
) -> u64 {
    let segment_id = meta.take_next_segment_id();
    let algorithm = SegmentAlgorithm::Hnsw;
    let header = AgentVecSegmentHeader::new(level, algorithm);
    let header_pointer = header.store_new(index);

    let base = create_hot_region(
        index,
        meta,
        meta.get_num_dimensions(),
        options.get_hot_precision(),
        options.get_hot_m(),
        options.get_hot_ef_construction(),
    );
    let code_root = ItemPointer::new(base, 1);

    directory.segments.push(AgentVecSegmentMeta::new(
        segment_id,
        0,
        level,
        SegmentState::Published,
        algorithm,
        SegmentOwnership::Owned,
        meta.get_epoch(),
        header_pointer,
        meta.get_distance_type() as u16,
        meta.get_num_dimensions(),
        SEGMENT_FORMAT_HNSW_V1,
    ));
    directory
        .get_mut(segment_id)
        .expect("segment just created")
        .code_root = code_root;

    let (directory_pointer, directory_blocks) = directory.store(index);
    meta.set_directory(directory_pointer, directory_blocks);
    meta.set_hot_segment_id(segment_id);
    segment_id
}

/// Create the embedded hnswsq region of a fresh HOT segment and return its
/// base block, reusing a reclaimed 2-block extent when available (`AV-19`).
unsafe fn create_hot_region(
    index: &PgRelation,
    meta: &mut AgentVecMetaPage,
    dim: u32,
    precision: HnswPrecision,
    m: usize,
    ef_construction: usize,
) -> pg_sys::BlockNumber {
    if !precision.needs_calibration() {
        if let Some(reclaimed_base) = meta.allocate_range_locked(index, 2) {
            crate::access_method::hnswsq::utils::init_region(
                index.as_ptr(),
                reclaimed_base,
                dim as usize,
                m,
                ef_construction,
                precision,
                ItemPointer::new_invalid(),
            );
            return reclaimed_base;
        }
    }

    let _ext_lock = crate::util::buffer::LockRelationForExtension::new(index);
    let calibration = if precision.needs_calibration() {
        let calib = Sq8Calibration::provisional(dim as usize);
        calib.store(index)
    } else {
        ItemPointer::new_invalid()
    };
    let base = if let Some(reclaimed_base) = meta.allocate_range_locked(index, 2) {
        reclaimed_base
    } else {
        pg_sys::RelationGetNumberOfBlocksInFork(index.as_ptr(), pg_sys::ForkNumber::MAIN_FORKNUM)
    };
    crate::access_method::hnswsq::utils::init_region(
        index.as_ptr(),
        base,
        dim as usize,
        m,
        ef_construction,
        precision,
        calibration,
    );
    base
}

/// Create the first HOT segment of an index that has none.
pub unsafe fn open_initial_hot_segment(index: &PgRelation) -> u64 {
    let options = TSVAgentVecOptions::from_relation(index);
    let id = AgentVecMetaPage::update(index, |meta| {
        let mut directory = meta.load_directory(index);
        let already = directory.segments.iter().any(is_appendable_hot);
        if already {
            return meta.get_hot_segment_id();
        }
        open_new_hot_segment(index, &mut directory, meta, SegmentLevel::Hot, &options)
    });
    invalidate_hot_pool_cache();
    id
}

/// Top the appendable HOT pool up to `hot_segment_count` members.
pub unsafe fn ensure_hot_pool(index: &PgRelation) -> usize {
    let options = TSVAgentVecOptions::from_relation(index);
    let configured = options.get_hot_segment_count();
    if configured == HOT_SEGMENT_COUNT_AUTO {
        ensure_initial_hot_segment(index);
        return 1;
    }
    let target = configured.clamp(1, MAX_HOT_SEGMENT_COUNT);
    let mut created = 0usize;
    let members = AgentVecMetaPage::update(index, |meta| {
        let mut directory = meta.load_directory(index);
        let mut have = directory
            .segments
            .iter()
            .filter(|s| is_appendable_hot(s))
            .count();
        if have == 0 {
            open_new_hot_segment(index, &mut directory, meta, SegmentLevel::Hot, &options);
            have = 1;
            created += 1;
        }
        while have < target {
            open_new_hot_segment(index, &mut directory, meta, SegmentLevel::Hot, &options);
            have += 1;
            created += 1;
        }
        have
    });
    if created > 0 {
        invalidate_hot_pool_cache();
    }
    members
}

unsafe fn ensure_initial_hot_segment(index: &PgRelation) {
    let options = TSVAgentVecOptions::from_relation(index);
    let created = AgentVecMetaPage::update(index, |meta| {
        let mut directory = meta.load_directory(index);
        if directory.segments.iter().any(is_appendable_hot) {
            return false;
        }
        open_new_hot_segment(index, &mut directory, meta, SegmentLevel::Hot, &options);
        true
    });
    if created {
        invalidate_hot_pool_cache();
    }
}

/// Seal `expected_hot_id` and open its successor.
pub unsafe fn seal_hot_and_open_new(index: &PgRelation, expected_hot_id: u64) -> bool {
    let options = TSVAgentVecOptions::from_relation(index);

    let region_base = {
        let meta = AgentVecMetaPage::fetch(index);
        meta.load_directory(index)
            .get(expected_hot_id)
            .map(|s| s.code_root.block_number)
    };
    let _barrier =
        region_base.and_then(|base| RegionUpdateBarrierGuard::acquire_region(index, base));

    let sealed = AgentVecMetaPage::update(index, |meta| {
        let mut directory = meta.load_directory(index);
        let Some(segment) = directory.get(expected_hot_id) else {
            return false;
        };
        if !is_appendable_hot(segment) {
            if !directory.segments.iter().any(is_appendable_hot) {
                open_new_hot_segment(index, &mut directory, meta, SegmentLevel::Hot, &options);
            }
            return false;
        }
        let header_pointer = segment.header;
        let (vector_count, live_count, dead_count) =
            AgentVecSegmentHeader::update(index, header_pointer.block_number, |header| {
                header.seal_active();
                header.state = SegmentState::QueuedForMigration as u8;
                (
                    header.num_entries,
                    header.live_entries(),
                    header.dead_entries,
                )
            });

        let epoch = meta.bump_epoch();
        let segment = directory
            .get_mut(expected_hot_id)
            .expect("hot segment disappeared");
        segment.state = SegmentState::QueuedForMigration as u8;
        segment.generation += 1;
        segment.vector_count = vector_count;
        segment.live_count = live_count;
        segment.dead_count = dead_count;
        segment.epoch = epoch;

        open_new_hot_segment(index, &mut directory, meta, SegmentLevel::Hot, &options);
        true
    });

    drop(_barrier);
    invalidate_hot_pool_cache();
    if sealed {
        // AV-26: Ensure the per-database maintenance worker is alive whenever a
        // live DML seal produces a queued HOT segment (covers post-restart or
        // worker-exit recovery without requiring another CREATE INDEX).
        crate::access_method::agentvec::maintenance::maybe_launch_worker_nonblocking();
    }
    sealed
}

/// Copy a vector datum into `out`, reusing its allocation, and validate both
/// its dimension and coordinate finiteness (`AV-17`).
pub unsafe fn extract_vector_into(datum: pg_sys::Datum, expected_dim: usize, out: &mut Vec<f32>) {
    let raw = datum.cast_mut_ptr::<pg_sys::varlena>();
    let detoasted = pg_sys::pg_detoast_datum(raw);
    let pg_vec = detoasted.cast::<PgVectorInternal>();
    let slice = (*pg_vec).to_slice();
    let dim = slice.len();
    let all_finite = dim == expected_dim && slice.iter().all(|v| v.is_finite());
    if dim != expected_dim || !all_finite {
        if detoasted != raw {
            pg_sys::pfree(detoasted.cast());
        }
        if dim != expected_dim {
            pgrx::ereport!(
                ERROR,
                pgrx::pg_sys::errcodes::PgSqlErrorCode::ERRCODE_DATA_EXCEPTION,
                format!("agentvec: vector has {dim} dimensions, index expects {expected_dim}")
            );
        } else {
            pgrx::ereport!(
                ERROR,
                pgrx::pg_sys::errcodes::PgSqlErrorCode::ERRCODE_DATA_EXCEPTION,
                "agentvec: vector coordinates must be finite (NaN/Infinity not allowed)"
            );
        }
    }
    out.clear();
    out.extend_from_slice(slice);
    if detoasted != raw {
        pg_sys::pfree(detoasted.cast());
    }
}

/// Extract and validate a vector datum into a fresh buffer.
pub unsafe fn extract_vector(datum: pg_sys::Datum, expected_dim: usize) -> Vec<f32> {
    let mut vector = Vec::with_capacity(expected_dim);
    extract_vector_into(datum, expected_dim, &mut vector);
    vector
}

/// Append one vector to the index — the shared path for `aminsert` and the
/// heap scan of `ambuild`.
pub unsafe fn insert_entry(
    index: &PgRelation,
    heap_tid: ItemPointer,
    vector: &[f32],
    distance_type: DistanceType,
    options: &TSVAgentVecOptions,
    meta: &AgentVecMetaPage,
    building: bool,
) -> u64 {
    let mut stored = vector.to_vec();
    if distance_type == DistanceType::Cosine {
        preprocess_cosine(&mut stored);
    }
    let max_rows = options.get_hot_segment_max_rows();
    let mut flat_entry: Option<Vec<u8>> = None;

    let mut refreshed: Option<AgentVecMetaPage> = None;
    for _attempt in 0..8 {
        let meta = refreshed.as_ref().unwrap_or(meta);
        let pool = resolve_hot_pool(index, meta, options);
        let Some(hot) = pool.first().copied() else {
            if options.get_hot_segment_count() != HOT_SEGMENT_COUNT_AUTO {
                ensure_hot_pool(index);
            } else {
                open_initial_hot_segment(index);
            }
            refreshed = Some(AgentVecMetaPage::fetch(index));
            continue;
        };

        if hot.algorithm == SegmentAlgorithm::IvfRaBitQ {
            error!(
                "agentvec: HOT segment {} uses {} storage, which this phase cannot append to",
                hot.segment_id,
                hot.algorithm.as_str()
            );
        }

        let header = AgentVecSegmentHeader::load(index, hot.header);
        if header.state() != SegmentState::Published {
            invalidate_hot_pool_cache();
            refreshed = Some(AgentVecMetaPage::fetch(index));
            continue;
        }
        if header.num_entries >= max_rows {
            seal_hot_and_open_new(index, hot.segment_id);
            refreshed = Some(AgentVecMetaPage::fetch(index));
            continue;
        }

        if hot.algorithm == SegmentAlgorithm::Flat {
            let entry_bytes = flat_entry
                .get_or_insert_with(|| flat::encode_entry(heap_tid, &stored, flat::STATE_LIVE));
            let appended = AgentVecSegmentHeader::update(index, hot.header.block_number, |header| {
                if header.state() != SegmentState::Published {
                    return false;
                }
                let active = header.active.take();
                header.active = Some(flat::append_entry(index, active, entry_bytes));
                header.num_entries += 1;
                true
            });
            if !appended {
                invalidate_hot_pool_cache();
                refreshed = Some(AgentVecMetaPage::fetch(index));
                continue;
            }
            return hot.segment_id;
        }

        let mut insert_ctx = pgrx::PgMemoryContexts::new("agentvec hnsw insert temporary context");
        let inserted = insert_ctx.switch_to(|_| {
            let base = hot.code_root.block_number;
            let support = crate::access_method::hnswsq::utils::init_support(index.as_ptr(), base);
            let mut encoded = vec![0u8; support.codec.vector_bytes()];
            let clamped = support.codec.encode_into(&stored, &mut encoded);
            let mut tid_data = pg_sys::ItemPointerData::default();
            heap_tid.to_item_pointer_data(&mut tid_data);
            let ok = crate::access_method::hnswsq::insert::insert_tuple_on_disk_checked(
                index.as_ptr(),
                base,
                &support,
                &encoded,
                &tid_data,
                building,
                clamped,
                || AgentVecSegmentHeader::load(index, hot.header).state() != SegmentState::Published,
            );
            if ok {
                AgentVecSegmentHeader::update(index, hot.header.block_number, |header| {
                    header.num_entries += 1;
                });
            }
            ok
        });
        drop(insert_ctx);
        if !inserted {
            invalidate_hot_pool_cache();
            refreshed = Some(AgentVecMetaPage::fetch(index));
            continue;
        }
        return hot.segment_id;
    }
    error!("agentvec: could not resolve a HOT segment to insert into");
}

/// Heap vector fetcher supporting two distinct MVCC contracts (`AV-07`):
///
/// 1. **Query-scan exact rerank** ([`Self::from_scan`] + [`Self::fetch_with`]):
///    Uses PostgreSQL's Table AM `index_fetch_begin` / `index_fetch_tuple`
///    against `(*scan).xs_snapshot` so HOT-updated chains (`LP_REDIRECT` ->
///    live `HEAP_ONLY_TUPLE`) are traversed transparently and non-`ActiveSnapshot`
///    cursor/SPI scans evaluate visibility against the scan's own snapshot.
/// 2. **Background consolidation & compaction** ([`Self::new_for_consolidation`]
///    + [`Self::fetch_for_consolidation`]):
///    Uses `GetOldestNonRemovableTransactionId` + `heap_hot_search_buffer`
///    with `SnapshotAnyData` and `HeapTupleSatisfiesVacuum`, preserving any
///    HOT-chain tuple that is not `HEAPTUPLE_DEAD` (including `RECENTLY_DEAD`
///    and `INSERT_IN_PROGRESS` tuples still needed by concurrent snapshots),
///    copying the surviving tuple and releasing the heap buffer content lock
///    before detoasting out-of-line TOAST values.
pub struct HeapVectorReader {
    heap_rel: *mut pg_sys::RelationData,
    owns_heap_rel: bool,
    slot: *mut pg_sys::TupleTableSlot,
    fetch_scan: *mut pg_sys::IndexFetchTableData,
    snapshot: pg_sys::Snapshot,
    consolidation_slot: *mut pg_sys::TupleTableSlot,
    oldest_xmin: pg_sys::TransactionId,
    attnum: i32,
    dim: usize,
    distance_type: DistanceType,
}

impl HeapVectorReader {
    /// Construct a scan-mode reader opening the heap relation directly and
    /// evaluating visibility against `snapshot` (defaults to `GetActiveSnapshot()`
    /// if `snapshot` is null).
    pub unsafe fn new_with_snapshot(
        index: &PgRelation,
        dim: usize,
        distance_type: DistanceType,
        snapshot: pg_sys::Snapshot,
    ) -> Self {
        let heap_rel = pg_sys::table_open(
            (*(*index.as_ptr()).rd_index).indrelid,
            pg_sys::AccessShareLock as pg_sys::LOCKMODE,
        );
        Self::build_scan_reader(heap_rel, true, index, dim, distance_type, snapshot)
    }

    /// Construct a scan-mode reader from an `IndexScanDesc`, borrowing
    /// `(*scan).heapRelation` when non-null and binding `(*scan).xs_snapshot`.
    pub unsafe fn from_scan(
        scan: pg_sys::IndexScanDesc,
        index: &PgRelation,
        dim: usize,
        distance_type: DistanceType,
    ) -> Self {
        let snapshot = (*scan).xs_snapshot;
        if !(*scan).heapRelation.is_null() {
            Self::build_scan_reader(
                (*scan).heapRelation,
                false,
                index,
                dim,
                distance_type,
                snapshot,
            )
        } else {
            Self::new_with_snapshot(index, dim, distance_type, snapshot)
        }
    }

    unsafe fn build_scan_reader(
        heap_rel: pg_sys::Relation,
        owns_heap_rel: bool,
        index: &PgRelation,
        dim: usize,
        distance_type: DistanceType,
        snapshot: pg_sys::Snapshot,
    ) -> Self {
        let rd_index = (*index.as_ptr()).rd_index;
        let attnum = *(*rd_index).indkey.values.as_ptr() as i32;
        let slot =
            pg_sys::MakeSingleTupleTableSlot((*heap_rel).rd_att, &pg_sys::TTSOpsBufferHeapTuple);
        let begin_fn = (*(*heap_rel).rd_tableam)
            .index_fetch_begin
            .expect("tableam index_fetch_begin");
        let fetch_scan = begin_fn(heap_rel);
        Self {
            heap_rel,
            owns_heap_rel,
            slot,
            fetch_scan,
            snapshot,
            consolidation_slot: std::ptr::null_mut(),
            oldest_xmin: pg_sys::InvalidTransactionId,
            attnum,
            dim,
            distance_type,
        }
    }

    /// Construct a horizon-safe reader for HOT->WARM consolidation and
    /// WARM->WARM/COLD compaction (`AV-07` Part B).
    pub unsafe fn new_for_consolidation(
        index: &PgRelation,
        dim: usize,
        distance_type: DistanceType,
    ) -> Self {
        let heap_rel = pg_sys::table_open(
            (*(*index.as_ptr()).rd_index).indrelid,
            pg_sys::AccessShareLock as pg_sys::LOCKMODE,
        );
        let rd_index = (*index.as_ptr()).rd_index;
        let attnum = *(*rd_index).indkey.values.as_ptr() as i32;
        let consolidation_slot =
            pg_sys::MakeSingleTupleTableSlot((*heap_rel).rd_att, &pg_sys::TTSOpsHeapTuple);
        let oldest_xmin = pg_sys::GetOldestNonRemovableTransactionId(heap_rel);
        Self {
            heap_rel,
            owns_heap_rel: true,
            slot: std::ptr::null_mut(),
            fetch_scan: std::ptr::null_mut(),
            snapshot: std::ptr::null_mut(),
            consolidation_slot,
            oldest_xmin,
            attnum,
            dim,
            distance_type,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Traverse the HOT chain at `tid` via the Table AM (`index_fetch_tuple`)
    /// using the scan's snapshot (`(*scan).xs_snapshot`), invoking `f` on the
    /// visible tuple's vector slice while the buffer remains pinned (`AV-07` Part A).
    pub unsafe fn fetch_with<R>(
        &self,
        tid: pg_sys::ItemPointerData,
        f: impl FnOnce(&[f32]) -> R,
    ) -> Option<R> {
        debug_assert!(!self.fetch_scan.is_null() && !self.slot.is_null());
        let snapshot = if !self.snapshot.is_null() {
            self.snapshot
        } else {
            pg_sys::GetActiveSnapshot()
        };
        if snapshot.is_null() {
            return None;
        }
        let table_am = &*(*self.heap_rel).rd_tableam;
        let fetch_tuple = table_am
            .index_fetch_tuple
            .expect("tableam index_fetch_tuple");
        let reset_fetch = table_am
            .index_fetch_reset
            .expect("tableam index_fetch_reset");

        let mut tid_copy = tid;
        let mut call_again = false;
        let mut all_dead = false;
        loop {
            let found = fetch_tuple(
                self.fetch_scan,
                &mut tid_copy,
                snapshot,
                self.slot,
                &mut call_again,
                &mut all_dead,
            );
            if found {
                break;
            }
            if !call_again {
                pg_sys::ExecClearTuple(self.slot);
                reset_fetch(self.fetch_scan);
                return None;
            }
        }

        let mut isnull = false;
        let datum = pg_sys::slot_getattr(self.slot, self.attnum, &mut isnull);
        let out = if isnull {
            None
        } else {
            let raw = datum.cast_mut_ptr::<pg_sys::varlena>();
            let detoasted = pg_sys::pg_detoast_datum(raw);
            let pg_vec = detoasted.cast::<PgVectorInternal>();
            let slice = (*pg_vec).to_slice();
            let dim = slice.len();
            if dim != self.dim {
                if detoasted != raw {
                    pg_sys::pfree(detoasted.cast());
                }
                pg_sys::ExecClearTuple(self.slot);
                reset_fetch(self.fetch_scan);
                error!(
                    "agentvec: vector has {} dimensions, index expects {}",
                    dim, self.dim
                );
            }
            let r = f(slice);
            if detoasted != raw {
                pg_sys::pfree(detoasted.cast());
            }
            Some(r)
        };
        pg_sys::ExecClearTuple(self.slot);
        reset_fetch(self.fetch_scan);
        out
    }

    /// Copy the visible row's vector into `out` (normalizing for Cosine).
    pub unsafe fn fetch_into(&self, tid: pg_sys::ItemPointerData, out: &mut Vec<f32>) -> bool {
        self.fetch_with(tid, |values| {
            out.clear();
            out.extend_from_slice(values);
            if self.distance_type == DistanceType::Cosine {
                preprocess_cosine(out);
            }
        })
        .is_some()
    }

    /// Horizon-safe HOT-chain vector fetch for consolidation and compaction
    /// (`AV-07` Part B).
    ///
    /// Preserves any row whose HOT chain contains at least one non-`HEAPTUPLE_DEAD`
    /// tuple relative to `self.oldest_xmin` (preferring `HEAPTUPLE_LIVE` when
    /// present, otherwise the newest surviving version), copies the heap tuple,
    /// releases the heap buffer lock **before** detoasting, and writes the
    /// vector (normalized for Cosine) into `out`.
    pub unsafe fn fetch_for_consolidation(
        &self,
        root_tid: pg_sys::ItemPointerData,
        out: &mut Vec<f32>,
    ) -> bool {
        debug_assert!(!self.consolidation_slot.is_null());
        if !pgrx::itemptr::item_pointer_is_valid(&root_tid) {
            return false;
        }
        let blkno = pgrx::itemptr::item_pointer_get_block_number(&root_tid);
        let nblocks = pg_sys::RelationGetNumberOfBlocksInFork(
            self.heap_rel,
            pg_sys::ForkNumber::MAIN_FORKNUM,
        );
        if blkno >= nblocks {
            return false;
        }

        let buf = pg_sys::ReadBufferExtended(
            self.heap_rel,
            pg_sys::ForkNumber::MAIN_FORKNUM,
            blkno,
            pg_sys::ReadBufferMode::RBM_NORMAL,
            crate::util::buffer::current_buffer_access_strategy(),
        );
        pg_sys::LockBuffer(buf, pg_sys::BUFFER_LOCK_SHARE as i32);

        let mut search_tid = root_tid;
        let mut htup: pg_sys::HeapTupleData = std::mem::zeroed();
        let mut all_dead = false;
        let mut first_call = true;
        let mut chosen_copy: pg_sys::HeapTuple = std::ptr::null_mut();
        let mut chosen_is_live = false;

        while pg_sys::heap_hot_search_buffer(
            &mut search_tid,
            self.heap_rel,
            buf,
            std::ptr::addr_of_mut!(pg_sys::SnapshotAnyData),
            &mut htup,
            &mut all_dead,
            first_call,
        ) {
            first_call = false;
            let htsv = pg_sys::HeapTupleSatisfiesVacuum(&mut htup, self.oldest_xmin, buf);
            if htsv == pg_sys::HTSV_Result::HEAPTUPLE_DEAD {
                continue;
            }
            let is_live = htsv == pg_sys::HTSV_Result::HEAPTUPLE_LIVE;
            // Prefer HEAPTUPLE_LIVE over transient states; among equal priority
            // pick the latest version in the HOT chain.
            if chosen_copy.is_null() || is_live || !chosen_is_live {
                if !chosen_copy.is_null() {
                    pg_sys::heap_freetuple(chosen_copy);
                }
                chosen_copy = pg_sys::heap_copytuple(&mut htup);
                chosen_is_live = is_live;
            }
        }

        // Release the heap buffer lock + pin BEFORE detoasting so external TOAST
        // fetches never hold a heap buffer content lock.
        pg_sys::UnlockReleaseBuffer(buf);

        if chosen_copy.is_null() {
            return false;
        }

        // Hand ownership of `chosen_copy` to `consolidation_slot` (`shouldFree = true`).
        pg_sys::ExecStoreHeapTuple(chosen_copy, self.consolidation_slot, true);
        let mut isnull = false;
        let datum = pg_sys::slot_getattr(self.consolidation_slot, self.attnum, &mut isnull);
        if isnull {
            pg_sys::ExecClearTuple(self.consolidation_slot);
            return false;
        }

        let raw = datum.cast_mut_ptr::<pg_sys::varlena>();
        let detoasted = pg_sys::pg_detoast_datum(raw);
        let pg_vec = detoasted.cast::<PgVectorInternal>();
        let slice = (*pg_vec).to_slice();
        let valid = slice.len() == self.dim && slice.iter().all(|v| v.is_finite());
        if !valid {
            let got_dim = slice.len();
            if detoasted != raw {
                pg_sys::pfree(detoasted.cast());
            }
            pg_sys::ExecClearTuple(self.consolidation_slot);
            error!(
                "agentvec: invalid heap vector during consolidation (dim {}, expected {})",
                got_dim, self.dim
            );
        }
        out.clear();
        out.extend_from_slice(slice);
        if detoasted != raw {
            pg_sys::pfree(detoasted.cast());
        }
        pg_sys::ExecClearTuple(self.consolidation_slot);
        if self.distance_type == DistanceType::Cosine {
            preprocess_cosine(out);
        }
        true
    }

    /// Prefetch the heap pages a batch of candidates is about to read.
    pub unsafe fn prefetch(&self, tids: impl Iterator<Item = ItemPointer>) {
        #[cfg(feature = "neon")]
        {
            let _ = (self, tids);
        }
        #[cfg(not(feature = "neon"))]
        {
            let nblocks = pg_sys::RelationGetNumberOfBlocksInFork(
                self.heap_rel,
                pg_sys::ForkNumber::MAIN_FORKNUM,
            );
            for tid in tids {
                if tid.is_valid() && tid.block_number < nblocks {
                    pg_sys::PrefetchBuffer(
                        self.heap_rel,
                        pg_sys::ForkNumber::MAIN_FORKNUM,
                        tid.block_number,
                    );
                }
            }
        }
    }
}

impl Drop for HeapVectorReader {
    fn drop(&mut self) {
        unsafe {
            if !self.slot.is_null() {
                pg_sys::ExecClearTuple(self.slot);
                pg_sys::ExecDropSingleTupleTableSlot(self.slot);
            }
            if !self.fetch_scan.is_null() {
                let end_fn = (*(*self.heap_rel).rd_tableam)
                    .index_fetch_end
                    .expect("tableam index_fetch_end");
                end_fn(self.fetch_scan);
            }
            if !self.consolidation_slot.is_null() {
                pg_sys::ExecClearTuple(self.consolidation_slot);
                pg_sys::ExecDropSingleTupleTableSlot(self.consolidation_slot);
            }
            if self.owns_heap_rel {
                pg_sys::table_close(self.heap_rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
            }
        }
    }
}
