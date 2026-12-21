//! AgentVec index scan.
//!
//! Scan state is built once, on the first `amgettuple()` call, and is
//! immutable afterwards — the design's lock-avoidance rule (§19): the
//! activated segment list and the candidates derived from it never consult
//! live mutable state again during execution.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashSet};
use std::sync::Arc;

use pgrx::*;

use crate::access_method::agentvec::directory::{
    AgentVecSegmentHeader, SegmentAlgorithm, SegmentOwnership,
};
use crate::access_method::agentvec::flat;
use crate::access_method::agentvec::meta_page::{advisory_keys, AgentVecMetaPage};
use crate::access_method::agentvec::options::{
    TSVAgentVecOptions, BOUND_SIGMA, CENTROID_CACHE_MB, MAX_SCAN_CANDIDATES,
};
use crate::access_method::agentvec::router;
use crate::access_method::distance::{preprocess_cosine, DistanceType};
use crate::access_method::hnswsq::options::{HNSW_EF_SEARCH, HNSW_SQ8_DISTANCE};
use crate::access_method::hnswsq::quantize::HnswPrecision;
use crate::access_method::hnswsq::types::Element;
use crate::access_method::hnswsq::utils;
use crate::access_method::ivf::centroid_page::IvfCentroidPage;
use crate::access_method::pg_vector::{validate_vector_slice, PgVectorInternal};
use crate::util::buffer::AdvisoryLockGuard;
use crate::util::ports::{is_mvcc_snapshot, pgstat_count_index_scan};
use crate::util::ItemPointer;

/// Hard upper bound on distinct `IvfCentroidPage` entries in the backend cache.
const MAX_CENTROID_CACHE_ENTRIES: usize = 256;

/// Cache key: `(index_oid, rel_file_number, segment_id, centroid_pointer)` so
/// `REINDEX`/`TRUNCATE` (`rel_file_number` change) and block reclamation
/// (`segment_id` monotonic) can never collide (`AV-28c`).
type CentroidCacheKey = (pg_sys::Oid, pg_sys::RelFileNumber, u64, ItemPointer);

struct CentroidCacheState {
    entries: Vec<(CentroidCacheKey, Arc<IvfCentroidPage>, usize)>,
    total_bytes: usize,
}

impl CentroidCacheState {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            total_bytes: 0,
        }
    }
}

thread_local! {
    /// Backend-local byte-bounded LRU cache of immutable `IvfCentroidPage`s
    /// (`AV-28c`).
    static CENTROID_CACHE: std::cell::RefCell<CentroidCacheState> =
        const { std::cell::RefCell::new(CentroidCacheState::new()) };
}

unsafe fn load_centroids_cached(
    index: &PgRelation,
    segment_id: u64,
    centroid_pointer: ItemPointer,
) -> Arc<IvfCentroidPage> {
    let rel_number = (*index.as_ptr()).rd_locator.relNumber;
    let key: CentroidCacheKey = (index.oid(), rel_number, segment_id, centroid_pointer);
    let max_bytes = (CENTROID_CACHE_MB.get().max(1) as usize).saturating_mul(1024 * 1024);

    if let Some(hit) = CENTROID_CACHE.with(|cell| {
        let mut state = cell.borrow_mut();
        // Trim immediately if the user lowered `agentvec.centroid_cache_mb`.
        while state.total_bytes > max_bytes && !state.entries.is_empty() {
            let removed = state.entries.remove(0);
            state.total_bytes = state.total_bytes.saturating_sub(removed.2);
        }
        if let Some(pos) = state.entries.iter().position(|(k, _, _)| *k == key) {
            let entry = state.entries.remove(pos);
            let arc = Arc::clone(&entry.1);
            state.entries.push(entry);
            Some(arc)
        } else {
            None
        }
    }) {
        return hit;
    }

    let loaded = Arc::new(IvfCentroidPage::load(index, centroid_pointer));
    let entry_bytes = loaded.heap_bytes();
    if entry_bytes <= max_bytes {
        CENTROID_CACHE.with(|cell| {
            let mut state = cell.borrow_mut();
            while (!state.entries.is_empty() && state.total_bytes + entry_bytes > max_bytes)
                || state.entries.len() >= MAX_CENTROID_CACHE_ENTRIES
            {
                let removed = state.entries.remove(0);
                state.total_bytes = state.total_bytes.saturating_sub(removed.2);
            }
            state.total_bytes = state.total_bytes.saturating_add(entry_bytes);
            state.entries.push((key, Arc::clone(&loaded), entry_bytes));
        });
    }
    loaded
}

/// Derive the global scan candidate cap from `agentvec.max_scan_candidates` or
/// `work_mem` (`AV-28b`) so multi-million-row IVF probes stay strictly bounded.
#[inline]
fn max_scan_candidates_budget() -> usize {
    let guc = MAX_SCAN_CANDIDATES.get();
    if guc > 0 {
        return guc as usize;
    }
    let work_mem_kib = unsafe { pg_sys::work_mem.max(64) as usize };
    let work_mem_bytes = work_mem_kib.saturating_mul(1024);
    // Use at most 50% of `work_mem` for `DistTid` candidate heaps (~32 B/entry
    // including allocator slack), clamped to [4_096, 2_000_000].
    ((work_mem_bytes / 2) / 32).clamp(4_096, 2_000_000)
}

#[inline]
fn push_bounded_candidate(heap: &mut BinaryHeap<DistTid>, cand: DistTid, cap: usize) {
    if cap == 0 {
        return;
    }
    if heap.len() < cap {
        heap.push(cand);
    } else if let Some(worst) = heap.peek() {
        if cand < *worst {
            heap.pop();
            heap.push(cand);
        }
    }
}

/// A (distance, heap tid) candidate ordered by distance.
#[derive(Clone, Copy, PartialEq)]
struct DistTid {
    dist: f64,
    tid: ItemPointer,
    exact: bool,
}

impl Eq for DistTid {}

impl PartialOrd for DistTid {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DistTid {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.tid.cmp(&other.tid))
    }
}

const RERANK_BATCH: usize = 32;

struct ScanCursor {
    /// Min-heap of un-reranked candidates in ascending lower-bound order.
    candidates: BinaryHeap<Reverse<DistTid>>,
}

/// Counters for the most recent scan on this backend, exposed through
/// `agentvec_last_scan_stats()`.
#[derive(Clone, Copy, Default)]
pub struct ScanStats {
    pub estimates: usize,
    pub reranked: usize,
    pub emitted: usize,
    pub batches: usize,
}

static mut LAST_SCAN_STATS: ScanStats = ScanStats {
    estimates: 0,
    reranked: 0,
    emitted: 0,
    batches: 0,
};

pub(crate) unsafe fn last_scan_stats() -> ScanStats {
    LAST_SCAN_STATS
}

/// Scan state for AgentVec index scans.
pub struct AgentVecScanState {
    query: Vec<f32>,
    has_query: bool,
    has_keys: bool,
    cursor: Option<ScanCursor>,
    pending: BinaryHeap<Reverse<DistTid>>,
    /// Deduplicates identical `ItemPointer`s across overlapping/concurrently
    /// migrating segments (`AV-21`).
    emitted_tids: HashSet<ItemPointer>,
    stats: ScanStats,
    dim: usize,
    distance_type: DistanceType,
    vector: Vec<f32>,
    reader: Option<super::insert::HeapVectorReader>,
    scan_ctx: pg_sys::MemoryContext,
}

impl AgentVecScanState {
    fn new(scan_ctx: pg_sys::MemoryContext) -> Self {
        Self {
            query: Vec::new(),
            has_query: false,
            has_keys: false,
            cursor: None,
            pending: BinaryHeap::new(),
            emitted_tids: HashSet::new(),
            stats: ScanStats::default(),
            dim: 0,
            distance_type: DistanceType::L2,
            vector: Vec::new(),
            reader: None,
            scan_ctx,
        }
    }

    fn reset(&mut self) {
        self.has_query = false;
        self.cursor = None;
        self.pending.clear();
        self.emitted_tids.clear();
        self.stats = ScanStats::default();
        self.reader = None;
    }
}

/// Extract and validate a query vector from a `vector` datum (`AV-17`).
unsafe fn extract_query_vector(
    datum: pg_sys::Datum,
    expected_dim: usize,
    distance_type: DistanceType,
) -> Vec<f32> {
    let raw = datum.cast_mut_ptr::<pg_sys::varlena>();
    let detoasted = pg_sys::pg_detoast_datum(raw);
    let pg_vec = detoasted.cast::<PgVectorInternal>();
    let slice = (*pg_vec).to_slice();
    let valid_dim = slice.len() == expected_dim;
    let all_finite = valid_dim && slice.iter().all(|v| v.is_finite());
    if !valid_dim || !all_finite {
        let got_dim = slice.len();
        if detoasted != raw {
            pg_sys::pfree(detoasted.cast());
        }
        if !valid_dim {
            pgrx::ereport!(
                ERROR,
                pgrx::pg_sys::errcodes::PgSqlErrorCode::ERRCODE_DATA_EXCEPTION,
                format!("different vector dimensions: expected {expected_dim}, got {got_dim}")
            );
        } else {
            pgrx::ereport!(
                ERROR,
                pgrx::pg_sys::errcodes::PgSqlErrorCode::ERRCODE_DATA_EXCEPTION,
                "agentvec: query vector coordinates must be finite (NaN/Infinity not allowed)"
            );
        }
    }
    let mut vector = slice.to_vec();
    if detoasted != raw {
        pg_sys::pfree(detoasted.cast());
    }
    validate_vector_slice(&vector, expected_dim, "agentvec");
    if distance_type == DistanceType::Cosine {
        preprocess_cosine(&mut vector);
    }
    vector
}

/// Begin a scan.
#[pg_guard]
pub unsafe extern "C-unwind" fn ambeginscan(
    index: pg_sys::Relation,
    nkeys: std::os::raw::c_int,
    norderbys: std::os::raw::c_int,
) -> pg_sys::IndexScanDesc {
    let scan = pg_sys::RelationGetIndexScan(index, nkeys, norderbys);

    let state = AgentVecScanState::new(pg_sys::CurrentMemoryContext);
    let state_ptr =
        pg_sys::palloc0(std::mem::size_of::<AgentVecScanState>()) as *mut AgentVecScanState;
    std::ptr::write(state_ptr, state);
    (*scan).opaque = state_ptr as *mut std::os::raw::c_void;

    scan
}

/// Reset a scan with new keys.
#[pg_guard]
pub unsafe extern "C-unwind" fn amrescan(
    scan: pg_sys::IndexScanDesc,
    _keys: pg_sys::ScanKey,
    nkeys: std::os::raw::c_int,
    orderbys: pg_sys::ScanKey,
    norderbys: std::os::raw::c_int,
) {
    let state = &mut *((*scan).opaque as *mut AgentVecScanState);
    state.reset();
    state.has_keys = nkeys > 0;

    if norderbys > 1 {
        error!("agentvec: only one ORDER BY distance key is supported");
    }

    let index_rel = PgRelation::from_pg((*scan).indexRelation);
    let meta = AgentVecMetaPage::fetch(&index_rel);
    let expected_dim = meta.get_num_dimensions() as usize;

    if norderbys > 0 && !orderbys.is_null() {
        let orderby = &*orderbys;
        // AV-17 / AV-20: Honour `SK_ISNULL` (`ORDER BY v <-> NULL`) by returning
        // an empty result set cleanly rather than dereferencing datum 0.
        if (orderby.sk_flags & (pg_sys::SK_ISNULL as i32)) != 0 || orderby.sk_argument.is_null() {
            state.query.clear();
            state.has_query = false;
            return;
        }
        state.query =
            extract_query_vector(orderby.sk_argument, expected_dim, meta.get_distance_type());
        state.has_query = true;
    }
}

fn operator_units(distance_type: DistanceType, distance: f32) -> f64 {
    match distance_type {
        DistanceType::L2 => (distance.max(0.0) as f64).sqrt(),
        _ => distance as f64,
    }
}

/// Gather candidates across all routed/HOT segments under a shared per-index
/// advisory lock (`AV-19`), bounding candidate retention by `work_mem` /
/// `agentvec.max_scan_candidates` (`AV-28b`) and isolating HNSW temporary
/// allocations in a resettable child `MemoryContext` (`AV-28a`).
unsafe fn begin_scan(scan: pg_sys::IndexScanDesc, state: &mut AgentVecScanState) {
    // AV-20: Reject non-MVCC snapshots explicitly on an approximate ANN index.
    if !(*scan).xs_snapshot.is_null() && !is_mvcc_snapshot((*scan).xs_snapshot) {
        error!("non-MVCC snapshots are not supported in agentvec index scans");
    }

    let index_rel = PgRelation::from_pg((*scan).indexRelation);
    pgstat_count_index_scan((*scan).indexRelation, index_rel.clone());

    // Hold the shared advisory lock across all index block reads in `begin_scan`
    // (`rerank_batch` only touches heap blocks).  `amvacuumcleanup` acquires the
    // exclusive advisory lock before reclaiming any retired segment blocks.
    let (k1, k2) = advisory_keys(&index_rel);
    let _read_guard = AdvisoryLockGuard::acquire_shared(k1, k2);

    let meta = AgentVecMetaPage::fetch(&index_rel);
    let options = TSVAgentVecOptions::from_relation(&index_rel);
    let per_seg_bound = options.get_search_candidates();
    let global_cap = max_scan_candidates_budget();
    let per_seg_cap = per_seg_bound.unwrap_or(global_cap).min(global_cap).max(1);

    let dim = meta.get_num_dimensions() as usize;
    let distance_type = meta.get_distance_type();
    let distance_fn = distance_type.get_distance_function();
    let norm_q = state.query.iter().map(|x| x * x).sum::<f32>().sqrt();
    let bound_sigma = BOUND_SIGMA.get() as f32;

    state.dim = dim;
    state.distance_type = distance_type;
    state.vector = Vec::with_capacity(dim);

    let directory = meta.load_directory(&index_rel);
    let routed = router::route(
        &index_rel,
        &state.query,
        &directory,
        &options,
        meta.get_router_base(),
    );

    let mut global_heap: BinaryHeap<DistTid> = BinaryHeap::new();
    let mut segment_heap: BinaryHeap<DistTid> = BinaryHeap::new();
    let mut vector_scratch: Vec<f32> = Vec::with_capacity(dim);
    let mut hnsw_tmp_ctx = pgrx::PgMemoryContexts::new("agentvec scan hnsw tmp context");

    for segment in directory.searchable() {
        segment_heap.clear();
        match segment.algorithm() {
            SegmentAlgorithm::Flat => {
                let header = AgentVecSegmentHeader::load(&index_rel, segment.header);
                for chain_start in header.chain_starts() {
                    flat::for_each_entry(&index_rel, chain_start, |_block, _offset, bytes| {
                        if flat::decode_state(bytes) != flat::STATE_LIVE {
                            return;
                        }
                        let decoded = flat::decode_vector_into(bytes, &mut vector_scratch);
                        if decoded != dim {
                            panic!(
                                "agentvec: segment {} has a {}-dimensional entry, expected {}",
                                segment.segment_id, decoded, dim
                            );
                        }
                        let dist = distance_fn(&state.query, &vector_scratch);
                        push_bounded_candidate(
                            &mut segment_heap,
                            DistTid {
                                dist: operator_units(distance_type, dist),
                                tid: flat::decode_tid(bytes),
                                exact: true,
                            },
                            per_seg_cap,
                        );
                    });
                }
            }
            SegmentAlgorithm::Hnsw => {
                let base = segment.code_root.block_number;
                let support = utils::init_support(index_rel.as_ptr(), base);
                let q = Some(state.query.as_slice());
                let ef = match per_seg_bound {
                    Some(k) => k.min(global_cap),
                    None => (HNSW_EF_SEARCH.get() as usize).max(1).min(global_cap),
                };
                let qstate = q
                    .and_then(|q| utils::sq8_query_state(&support, q, HNSW_SQ8_DISTANCE.get()));

                let mut m = 0usize;
                utils::get_meta_page_info(index_rel.as_ptr(), base, Some(&mut m), None);
                let exact = support.precision == HnswPrecision::Plain;
                let _scan_lock = router::RegionScanLockGuard::acquire(index_rel.as_ptr(), base);
                // AV-28a: Run HNSW region search inside a resettable temporary
                // context so `ExecutorState` never leaks per-rescan `palloc`s
                // across Nested Loop `LATERAL` queries.
                hnsw_tmp_ctx.switch_to(|_| {
                    router::with_region_search_scratch(m, |visited, scratch| {
                        let mut tuples: i64 = 0;
                        let (candidates, _m) =
                            crate::access_method::hnswsq::scan::region_candidates(
                                index_rel.as_ptr(),
                                base,
                                &support,
                                q,
                                ef,
                                visited,
                                scratch,
                                qstate.as_ref(),
                                &mut tuples,
                            );
                        for sc in candidates.into_iter().rev() {
                            let element = crate::access_method::hnswsq::ptr::access::<Element>(
                                std::ptr::null_mut(),
                                sc.element,
                            );
                            if (*element).deleted != 0
                                || (*element).heaptid_set == 0
                                || !pgrx::itemptr::item_pointer_is_valid(&(*element).heaptid)
                            {
                                continue;
                            }
                            let dist = crate::access_method::hnswsq::scan::emit_candidate(
                                &support,
                                &state.query,
                                norm_q,
                                &sc,
                            );
                            push_bounded_candidate(
                                &mut segment_heap,
                                DistTid {
                                    dist,
                                    tid: ItemPointer::with_item_pointer_data((*element).heaptid),
                                    exact,
                                },
                                per_seg_cap,
                            );
                        }
                    });
                });
                pg_sys::MemoryContextReset(hnsw_tmp_ctx.value());
            }
            SegmentAlgorithm::IvfRaBitQ => {
                if segment.ownership() == SegmentOwnership::Owned {
                    if let Some(active) = &routed {
                        if !active.contains(&segment.segment_id) {
                            continue;
                        }
                    }
                }
                let base = segment.code_root.block_number;
                let ivf_meta =
                    crate::access_method::ivf::meta_page::IvfMetaPage::fetch(&index_rel, base);
                let Some(centroid_pointer) = ivf_meta.get_centroids_pointer() else {
                    continue;
                };
                let centroid_page =
                    load_centroids_cached(&index_rel, segment.segment_id, centroid_pointer);
                if centroid_page.centroids.is_empty() {
                    continue;
                }
                let Some(list_directory_pointer) = ivf_meta.get_list_directory_pointer() else {
                    continue;
                };
                let list_directory =
                    crate::access_method::ivf::list_directory::IvfListDirectory::load_at(
                        &index_rel,
                        list_directory_pointer,
                    );

                let probes =
                    super::options::effective_ivf_probes(options.get_ivf_probes()) as usize;
                let live = list_directory.live_lists(&index_rel, probes);
                let nearest = crate::access_method::ivf::simd::find_probe_lists(
                    &state.query,
                    &centroid_page.centroids,
                    meta.get_distance_type(),
                    probes,
                    &live,
                );
                crate::access_method::ivf::scan::for_each_candidate(
                    &index_rel,
                    &ivf_meta,
                    &centroid_page,
                    &list_directory,
                    &state.query,
                    &nearest,
                    bound_sigma,
                    |dist, tid| {
                        push_bounded_candidate(
                            &mut segment_heap,
                            DistTid {
                                dist: operator_units(distance_type, dist),
                                tid,
                                exact: false,
                            },
                            per_seg_cap,
                        );
                        true
                    },
                );
            }
        }
        for cand in segment_heap.drain() {
            push_bounded_candidate(&mut global_heap, cand, global_cap);
        }
    }
    drop(hnsw_tmp_ctx);

    let estimates: Vec<Reverse<DistTid>> =
        global_heap.into_vec().into_iter().map(Reverse).collect();
    let num_estimates = estimates.len();
    let heap = BinaryHeap::from(estimates);

    state.stats = ScanStats {
        estimates: num_estimates,
        ..ScanStats::default()
    };
    state.cursor = Some(ScanCursor { candidates: heap });
}

/// Rerank the next [`RERANK_BATCH`] candidates into the emission buffer.
unsafe fn rerank_batch(scan: pg_sys::IndexScanDesc, state: &mut AgentVecScanState) -> bool {
    let Some(cursor) = state.cursor.as_mut() else {
        return false;
    };
    if cursor.candidates.is_empty() {
        return false;
    }
    let mut batch: Vec<DistTid> = Vec::with_capacity(RERANK_BATCH);
    while batch.len() < RERANK_BATCH {
        if let Some(Reverse(cand)) = cursor.candidates.pop() {
            // AV-21: Skip candidates whose heap TID has already been emitted
            // earlier in this scan.
            if state.emitted_tids.contains(&cand.tid) {
                continue;
            }
            batch.push(cand);
        } else {
            break;
        }
    }
    if batch.is_empty() {
        return !cursor.candidates.is_empty();
    }
    state.stats.batches += 1;

    let mut fetched: Vec<DistTid> = batch.iter().copied().filter(|c| !c.exact).collect();
    batch.retain(|c| c.exact);

    if !fetched.is_empty() {
        if state.reader.is_none() {
            let index_rel = PgRelation::from_pg((*scan).indexRelation);
            let old_ctx = pg_sys::MemoryContextSwitchTo(state.scan_ctx);
            let r = super::insert::HeapVectorReader::from_scan(
                scan,
                &index_rel,
                state.dim,
                state.distance_type,
            );
            pg_sys::MemoryContextSwitchTo(old_ctx);
            state.reader = Some(r);
        }
        let reader = state.reader.as_ref().expect("reader just initialized");
        fetched.sort_unstable_by_key(|c| (c.tid.block_number, c.tid.offset));
        reader.prefetch(fetched.iter().map(|c| c.tid));
        let dist_type = state.distance_type;
        let distance_fn = dist_type.get_distance_function();
        let query = state.query.as_slice();
        for cand in fetched {
            let mut tid_data = pg_sys::ItemPointerData::default();
            cand.tid.to_item_pointer_data(&mut tid_data);
            let measured = if dist_type == DistanceType::Cosine {
                let scratch = &mut state.vector;
                reader
                    .fetch_into(tid_data, scratch)
                    .then(|| operator_units(dist_type, distance_fn(query, scratch)))
            } else {
                reader.fetch_with(tid_data, |values| {
                    operator_units(dist_type, distance_fn(query, values))
                })
            };
            if let Some(dist) = measured {
                state.stats.reranked += 1;
                batch.push(DistTid {
                    dist,
                    tid: cand.tid,
                    exact: true,
                });
            }
        }
    }

    state.pending.extend(batch.into_iter().map(Reverse));
    true
}

fn frontier(cursor: &ScanCursor) -> f64 {
    match cursor.candidates.peek() {
        Some(Reverse(next)) => next.dist,
        None => f64::INFINITY,
    }
}

/// Return the next tuple of the scan.
#[pg_guard]
pub unsafe extern "C-unwind" fn amgettuple(
    scan: pg_sys::IndexScanDesc,
    _direction: pg_sys::ScanDirection::Type,
) -> bool {
    let state = &mut *((*scan).opaque as *mut AgentVecScanState);

    if !state.has_query || state.query.is_empty() {
        return false;
    }
    if state.cursor.is_none() {
        begin_scan(scan, state);
    }

    loop {
        let frontier = match state.cursor.as_ref() {
            Some(cursor) => frontier(cursor),
            None => f64::INFINITY,
        };
        if let Some(&Reverse(head)) = state.pending.peek() {
            if head.dist <= frontier {
                state.pending.pop();
                // AV-21: Guard against duplicate TID emission across segments.
                if !state.emitted_tids.insert(head.tid) {
                    continue;
                }
                state.stats.emitted += 1;
                LAST_SCAN_STATS = state.stats;
                return emit(scan, state, head);
            }
        } else if state
            .cursor
            .as_ref()
            .map(|c| c.candidates.is_empty())
            .unwrap_or(true)
            && state.pending.is_empty()
        {
            LAST_SCAN_STATS = state.stats;
            return false;
        }
        if !rerank_batch(scan, state) && state.pending.is_empty() {
            LAST_SCAN_STATS = state.stats;
            return false;
        }
    }
}

unsafe fn emit(scan: pg_sys::IndexScanDesc, state: &AgentVecScanState, cand: DistTid) -> bool {
    let mut tid_data = pg_sys::ItemPointerData::default();
    cand.tid.to_item_pointer_data(&mut tid_data);
    (*scan).xs_heaptid = tid_data;
    (*scan).xs_recheck = state.has_keys;
    (*scan).xs_recheckorderby = false;
    (*scan).xs_orderbyvals = std::ptr::null_mut();
    (*scan).xs_orderbynulls = std::ptr::null_mut();
    true
}

/// End a scan.
#[pg_guard]
pub unsafe extern "C-unwind" fn amendscan(scan: pg_sys::IndexScanDesc) {
    let state = (*scan).opaque as *mut AgentVecScanState;
    if !state.is_null() {
        std::ptr::drop_in_place(state);
        pg_sys::pfree(state as *mut std::os::raw::c_void);
        (*scan).opaque = std::ptr::null_mut();
    }
}
