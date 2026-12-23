//! CONVERT & COMPACT:
//! 1. Sealed HOT (embedded hnswsq region) → immutable IVF-RaBitQ WARM segment.
//! 2. High-dead-ratio or fragmented WARM segments → compacted WARM / COLD
//!    IVF-RaBitQ segment (`AV-24`).
//!
//! Uses horizon-safe HOT-chain heap fetches (`AV-07`), byte-budgeted Pass-2
//! buffering without a `lists * 32` floor (`AV-27a`), `BAS_BULKWRITE` ring
//! buffers + targeted block-range flushes (`AV-29c`), and reclaimed extent
//! allocation (`AV-19`).

use std::collections::HashSet;

use pgrx::*;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

use crate::access_method::agentvec::directory::{
    AgentVecSegmentHeader, AgentVecSegmentMeta, SegmentAlgorithm, SegmentLevel, SegmentOwnership,
    SegmentState,
};
use crate::access_method::agentvec::meta_page::AgentVecMetaPage;
use crate::access_method::agentvec::options::TSVAgentVecOptions;
use crate::access_method::agentvec::router;
use crate::access_method::build::training_budget_bytes;
use crate::access_method::distance::DistanceType;
use crate::access_method::ivf::centroid::{
    kmeans_plus_plus_init_from, lloyds_algorithm_from, reservoir_ram_budget, training_sample_size,
};
use crate::access_method::ivf::centroid_page::IvfCentroidPage;
use crate::access_method::ivf::entry::{
    in_memory_entry_bytes, max_entries_for_segment_cap, seal_blocks_needed, seal_entries,
    seal_entries_at, IvfEntry, IvfEntryReader,
};
use crate::access_method::ivf::list_directory::IvfListDirectory;
use crate::access_method::ivf::meta_page::IvfMetaPage;
use crate::access_method::ivf::sample::Reservoir;
use crate::access_method::ivf::segment::{IvfListHeader, IvfSegment, IvfSegmentList};
use crate::access_method::ivf::simd::find_nearest_centroids;
use crate::access_method::quantization::rabitq::RabitqQuantizer;
use crate::access_method::storage::StorageType;
use crate::util::buffer::{with_buffer_access_strategy, LockRelationForExtension};
use crate::util::page;
use crate::util::ItemPointer;

#[cfg(test)]
use crate::access_method::ivf::sample::VectorSource;

/// Payload format version of an immutable IVF-RaBitQ segment.
pub const SEGMENT_FORMAT_IVF_V1: u32 = 3;

/// Synthetic relation page number used to serialize concurrent consolidations
/// and WARM compactions on the same index via `ConditionalLockPage`.
const CONSOLIDATE_LOCK_PAGE: pg_sys::BlockNumber = pg_sys::InvalidBlockNumber - 2;

/// Hard upper bound on entries per sealed SoA run before dimension/segment-byte
/// capping (`max_entries_for_segment_cap` reduces this for wide vectors).
const MAX_BUFFER_ENTRIES_PER_LIST: usize = 4096;

/// RAII guard for the per-index consolidation lock (non-blocking).
struct ConsolidateLockGuard {
    index: pg_sys::Relation,
}

impl ConsolidateLockGuard {
    unsafe fn try_acquire(index: &PgRelation) -> Option<Self> {
        let acquired = pg_sys::ConditionalLockPage(
            index.as_ptr(),
            CONSOLIDATE_LOCK_PAGE,
            pg_sys::ExclusiveLock as pg_sys::LOCKMODE,
        );
        if acquired {
            Some(Self {
                index: index.as_ptr(),
            })
        } else {
            None
        }
    }
}

impl Drop for ConsolidateLockGuard {
    fn drop(&mut self) {
        unsafe {
            pg_sys::UnlockPage(
                self.index,
                CONSOLIDATE_LOCK_PAGE,
                pg_sys::ExclusiveLock as pg_sys::LOCKMODE,
            );
        }
    }
}

/// Byte-budgeted Pass-2 accumulator shared by HOT consolidation and WARM
/// compaction (`AV-27a`, `AV-19`, `AV-29c`).
struct Pass2Accumulator {
    per_list: Vec<Vec<IvfEntry>>,
    per_list_segments: Vec<Vec<IvfSegment>>,
    per_list_counts: Vec<u64>,
    written_ranges: Vec<(pg_sys::BlockNumber, u32)>,
    entry_bytes: usize,
    per_list_cap: usize,
    max_buffered_bytes: usize,
    buffered_bytes: usize,
}

impl Pass2Accumulator {
    fn new(lists: usize, num_bits: u8, dim: usize, budget_bytes: usize) -> Self {
        let entry_bytes = in_memory_entry_bytes(num_bits, dim).max(1);
        let per_list_cap =
            max_entries_for_segment_cap(num_bits, dim, MAX_BUFFER_ENTRIES_PER_LIST).max(32);
        // Reserve 75% of `maintenance_work_mem` for live entry buffers (leaving
        // headroom for centroids, quantizer, and the 4 MiB streaming seal buffer)
        // with NO `lists * 32` floor so large `ivf_lists` under small
        // `maintenance_work_mem` stays strictly inside budget (`AV-27a`).
        let max_buffered_bytes = ((budget_bytes / 4) * 3).max(256 * 1024);
        Self {
            per_list: (0..lists).map(|_| Vec::new()).collect(),
            per_list_segments: (0..lists).map(|_| Vec::new()).collect(),
            per_list_counts: vec![0; lists],
            written_ranges: Vec::new(),
            entry_bytes,
            per_list_cap,
            max_buffered_bytes,
            buffered_bytes: 0,
        }
    }

    unsafe fn seal_list(&mut self, index: &PgRelation, list_id: usize) {
        if self.per_list[list_id].is_empty() {
            return;
        }
        // `std::mem::take` drops the list's heap capacity back to 0 so sparse
        // lists never retain dead capacity across flushes (`AV-27a`).
        let entries = std::mem::take(&mut self.per_list[list_id]);
        let count = entries.len();
        self.buffered_bytes = self
            .buffered_bytes
            .saturating_sub(count.saturating_mul(self.entry_bytes));
        let seg = seal_entries_reclaiming(index, entries);
        if seg.num_blocks > 0 {
            self.written_ranges.push((seg.start_page, seg.num_blocks));
        }
        self.per_list_segments[list_id].push(seg);
        self.per_list_counts[list_id] += count as u64;
    }

    unsafe fn push(&mut self, index: &PgRelation, list_id: usize, entry: IvfEntry) {
        self.per_list[list_id].push(entry);
        self.buffered_bytes = self.buffered_bytes.saturating_add(self.entry_bytes);

        if self.per_list[list_id].len() >= self.per_list_cap {
            self.seal_list(index, list_id);
        }
        while self.buffered_bytes > self.max_buffered_bytes {
            let Some((largest_id, len)) = self
                .per_list
                .iter()
                .enumerate()
                .map(|(i, v)| (i, v.len()))
                .max_by_key(|&(_, len)| len)
            else {
                break;
            };
            if len == 0 {
                break;
            }
            self.seal_list(index, largest_id);
        }
    }

    unsafe fn finish(
        mut self,
        index: &PgRelation,
    ) -> (
        Vec<Vec<IvfSegment>>,
        Vec<u64>,
        Vec<(pg_sys::BlockNumber, u32)>,
    ) {
        for list_id in 0..self.per_list.len() {
            if !self.per_list[list_id].is_empty() {
                self.seal_list(index, list_id);
            }
        }
        (
            self.per_list_segments,
            self.per_list_counts,
            self.written_ranges,
        )
    }
}

/// Seal a batch of `IvfEntry` records, reusing a reclaimed contiguous extent
/// from `AgentVecMetaPage` when available (`AV-19`).
unsafe fn seal_entries_reclaiming(index: &PgRelation, entries: Vec<IvfEntry>) -> IvfSegment {
    if entries.is_empty() {
        return seal_entries(index, entries);
    }
    let count = entries.len() as u64;
    let num_bits = entries[0].code.num_bits;
    let dim_padded =
        crate::access_method::quantization::rabitq::padded_dim(entries[0].code.dim as usize) as u32;
    let needed = seal_blocks_needed(entries.len(), num_bits, dim_padded);
    if needed >= 2 {
        if let Some(start_block) = AgentVecMetaPage::allocate_range(index, needed) {
            let used = seal_entries_at(index, entries, start_block);
            if used < needed {
                AgentVecMetaPage::update(index, |m| {
                    m.record_pending_free_range(start_block + used, needed - used);
                });
            }
            return IvfSegment::new(start_block, used, count);
        }
    }
    seal_entries(index, entries)
}

/// Convert the oldest sealed HOT segment into an immutable IVF-RaBitQ
/// segment.  Returns the number of live rows converted (0 when nothing was
/// sealed or the source was empty).
#[pg_extern]
fn agentvec_consolidate(index: PgRelation) -> i64 {
    unsafe { consolidate_inner(&index) }
}

/// Compact high-dead-ratio (`>= 30%` dead) or fragmented small WARM segments
/// into a clean WARM or COLD IVF-RaBitQ segment (`AV-24`).  Returns the number
/// of surviving rows rewritten (0 when no WARM segment required compaction).
#[pg_extern]
fn agentvec_compact_warm(index: PgRelation) -> i64 {
    unsafe { compact_warm_segments(&index) }
}

pub(super) unsafe fn consolidate_inner(index: &PgRelation) -> i64 {
    let Some(_consolidate_guard) = ConsolidateLockGuard::try_acquire(index) else {
        return 0;
    };

    let meta = AgentVecMetaPage::fetch(index);
    let options = TSVAgentVecOptions::from_relation(index);

    let claimed = AgentVecMetaPage::update(index, |m| {
        let mut directory = m.load_directory(index);
        let Some(seg) = directory.segments.iter_mut().find(|s| {
            matches!(
                s.state(),
                SegmentState::QueuedForMigration | SegmentState::Retiring
            ) && s.algorithm() == SegmentAlgorithm::Hnsw
        }) else {
            return None;
        };
        let id = seg.segment_id;
        let code_root = seg.code_root;
        if seg.state() == SegmentState::QueuedForMigration {
            seg.state = SegmentState::Retiring as u8;
        }
        let (ptr, blocks) = directory.store(index);
        m.set_directory(ptr, blocks);
        Some((id, code_root))
    });
    let Some((source_id, code_root)) = claimed else {
        return 0;
    };

    with_buffer_access_strategy(pg_sys::BufferAccessStrategyType::BAS_BULKWRITE, || {
        let base = code_root.block_number;
        let support = crate::access_method::hnswsq::utils::init_support(index.as_ptr(), base);
        let distance_type = meta.get_distance_type();
        let dim = meta.get_num_dimensions() as usize;
        let needs_calibration = support.precision.needs_calibration();
        let mut rng = SmallRng::from_entropy();

        let requested_lists = options.get_ivf_lists() as usize;
        let budget_bytes = training_budget_bytes();
        let sample_cap = training_sample_size(requested_lists, usize::MAX);
        let sample_ram_budget =
            reservoir_ram_budget(budget_bytes, requested_lists, dim, sample_cap);

        let mut reservoir = Reservoir::new(
            dim,
            training_sample_size(requested_lists, usize::MAX),
            sample_ram_budget,
            rng.gen(),
        );
        let mut num_rows = 0u64;
        // AV-07 Part B: Calibrated layouts fetch exact surviving vectors using
        // `GetOldestNonRemovableTransactionId` + HOT-chain walk (`SnapshotAnyData`
        // + `HeapTupleSatisfiesVacuum`) rather than `GetActiveSnapshot()`.
        let reader = needs_calibration
            .then(|| super::insert::HeapVectorReader::new_for_consolidation(index, dim, distance_type));
        let mut exact_vector: Vec<f32> = Vec::with_capacity(dim);

        crate::access_method::hnswsq::utils::for_each_element(
            index.as_ptr(),
            base,
            &support,
            |tid, vector| {
                let values: &[f32] = if let Some(reader) = reader.as_ref() {
                    if !reader.fetch_for_consolidation(tid, &mut exact_vector) {
                        return true;
                    }
                    &exact_vector
                } else {
                    vector
                };
                reservoir.push(values);
                num_rows += 1;
                true
            },
        );

        if num_rows == 0 {
            retire_segments_only(index, &[source_id]);
            return 0;
        }

        let num_bits = options.get_rabitq_bits();
        let rotation_seed: u64 = rng.gen();

        let centroids = train_centroids(reservoir, requested_lists, distance_type);
        let lists = centroids.len();
        if lists == 0 {
            retire_segments_only(index, &[source_id]);
            return 0;
        }

        let quantizer = RabitqQuantizer::new(num_bits, rotation_seed, dim);
        let mut acc = Pass2Accumulator::new(lists, num_bits, dim, budget_bytes);

        crate::access_method::hnswsq::utils::for_each_element(
            index.as_ptr(),
            base,
            &support,
            |tid, vector| {
                let values: &[f32] = if let Some(reader) = reader.as_ref() {
                    if !reader.fetch_for_consolidation(tid, &mut exact_vector) {
                        return true;
                    }
                    &exact_vector
                } else {
                    vector
                };
                let nearest = find_nearest_centroids(values, &centroids, distance_type, 1);
                let list_id = nearest[0];
                let code = quantizer.quantize_residual(&centroids[list_id], values);
                acc.push(
                    index,
                    list_id,
                    IvfEntry::new(ItemPointer::with_item_pointer_data(tid), code),
                );
                true
            },
        );

        finish_and_publish(
            index,
            &[source_id],
            acc,
            dim,
            distance_type,
            lists,
            num_bits,
            rotation_seed,
            &centroids,
            options.get_cold_segment_target_rows(),
        )
    })
}

/// Compact WARM segments that have either accumulated `>= 30%` dead entries
/// (after `VACUUM`) or fragmented into `>= 4` sub-target WARM segments (`AV-24`).
pub(super) unsafe fn compact_warm_segments(index: &PgRelation) -> i64 {
    let Some(_consolidate_guard) = ConsolidateLockGuard::try_acquire(index) else {
        return 0;
    };

    let meta = AgentVecMetaPage::fetch(index);
    let options = TSVAgentVecOptions::from_relation(index);
    let warm_target = options.get_warm_segment_target_rows();
    let directory = meta.load_directory(index);

    #[derive(Clone, Copy)]
    struct WarmCandidate {
        segment_id: u64,
        base: pg_sys::BlockNumber,
        num_entries: u64,
        dead_entries: u64,
        live_entries: u64,
    }

    let mut warm_candidates: Vec<WarmCandidate> = Vec::new();
    for seg in &directory.segments {
        if seg.level() == SegmentLevel::Warm
            && seg.state() == SegmentState::Published
            && seg.algorithm() == SegmentAlgorithm::IvfRaBitQ
            && seg.ownership() == SegmentOwnership::Owned
        {
            let header = AgentVecSegmentHeader::load(index, seg.header);
            warm_candidates.push(WarmCandidate {
                segment_id: seg.segment_id,
                base: seg.code_root.block_number,
                num_entries: header.num_entries,
                dead_entries: header.dead_entries,
                live_entries: header.live_entries(),
            });
        }
    }

    if warm_candidates.is_empty() {
        return 0;
    }

    // Trigger 1: High dead-tuple ratio (>= 30% dead).
    let mut selected: Vec<WarmCandidate> = Vec::new();
    if let Some(&bloated) = warm_candidates
        .iter()
        .filter(|c| c.num_entries > 0 && c.dead_entries.saturating_mul(10) >= c.num_entries.saturating_mul(3))
        .max_by_key(|c| c.dead_entries)
    {
        selected.push(bloated);
    } else {
        // Trigger 2: >= 4 small WARM segments (each < warm_target / 2).
        let mut small: Vec<WarmCandidate> = warm_candidates
            .into_iter()
            .filter(|c| c.live_entries < (warm_target / 2).max(1))
            .collect();
        if small.len() >= 4 {
            small.sort_unstable_by_key(|c| c.live_entries);
            let mut combined_live = 0u64;
            for cand in small.into_iter().take(4) {
                if !selected.is_empty() && combined_live.saturating_add(cand.live_entries) > warm_target {
                    break;
                }
                combined_live = combined_live.saturating_add(cand.live_entries);
                selected.push(cand);
            }
            if selected.len() < 2 {
                selected.clear();
            }
        }
    }

    if selected.is_empty() {
        return 0;
    }

    let source_ids: Vec<u64> = selected.iter().map(|c| c.segment_id).collect();
    let source_bases: Vec<pg_sys::BlockNumber> = selected.iter().map(|c| c.base).collect();

    with_buffer_access_strategy(pg_sys::BufferAccessStrategyType::BAS_BULKWRITE, || {
        let dim = meta.get_num_dimensions() as usize;
        let distance_type = meta.get_distance_type();
        let requested_lists = options.get_ivf_lists() as usize;
        let num_bits = options.get_rabitq_bits();
        let budget_bytes = training_budget_bytes();
        let sample_cap = training_sample_size(requested_lists, usize::MAX);
        let sample_ram_budget =
            reservoir_ram_budget(budget_bytes, requested_lists, dim, sample_cap);
        let mut rng = SmallRng::from_entropy();

        let reader =
            super::insert::HeapVectorReader::new_for_consolidation(index, dim, distance_type);
        let mut exact_vector: Vec<f32> = Vec::with_capacity(dim);

        let mut reservoir = Reservoir::new(
            dim,
            training_sample_size(requested_lists, usize::MAX),
            sample_ram_budget,
            rng.gen(),
        );
        let mut surviving_rows = 0u64;
        let need_dedup = source_bases.len() > 1;
        let mut seen_tids: HashSet<ItemPointer> = HashSet::new();

        // Pass 1: stream TIDs from source WARM segment(s), fetch horizon-live
        // vectors from the heap, and sample into the bounded reservoir.
        for &ivf_base in &source_bases {
            for_each_ivf_segment_tid(index, ivf_base, |tid| {
                if need_dedup && !seen_tids.insert(tid) {
                    return;
                }
                let mut tid_data = pg_sys::ItemPointerData::default();
                tid.to_item_pointer_data(&mut tid_data);
                if reader.fetch_for_consolidation(tid_data, &mut exact_vector) {
                    reservoir.push(&exact_vector);
                    surviving_rows += 1;
                }
            });
        }

        if surviving_rows == 0 {
            retire_segments_only(index, &source_ids);
            return 0;
        }

        let centroids = train_centroids(reservoir, requested_lists, distance_type);
        let lists = centroids.len();
        if lists == 0 {
            retire_segments_only(index, &source_ids);
            return 0;
        }

        let rotation_seed: u64 = rng.gen();
        let quantizer = RabitqQuantizer::new(num_bits, rotation_seed, dim);
        let mut acc = Pass2Accumulator::new(lists, num_bits, dim, budget_bytes);
        if need_dedup {
            seen_tids.clear();
        }

        // Pass 2: assign surviving live rows to trained centroids and stream
        // sealed SoA segments within the `maintenance_work_mem` byte budget.
        for &ivf_base in &source_bases {
            for_each_ivf_segment_tid(index, ivf_base, |tid| {
                if need_dedup && !seen_tids.insert(tid) {
                    return;
                }
                let mut tid_data = pg_sys::ItemPointerData::default();
                tid.to_item_pointer_data(&mut tid_data);
                if !reader.fetch_for_consolidation(tid_data, &mut exact_vector) {
                    return;
                }
                let nearest = find_nearest_centroids(&exact_vector, &centroids, distance_type, 1);
                let list_id = nearest[0];
                let code = quantizer.quantize_residual(&centroids[list_id], &exact_vector);
                acc.push(index, list_id, IvfEntry::new(tid, code));
            });
        }

        finish_and_publish(
            index,
            &source_ids,
            acc,
            dim,
            distance_type,
            lists,
            num_bits,
            rotation_seed,
            &centroids,
            options.get_cold_segment_target_rows(),
        )
    })
}

/// Stream every stored `ItemPointer` across all lists and SoA runs of an
/// embedded IVF segment at `ivf_base`.
unsafe fn for_each_ivf_segment_tid(
    index: &PgRelation,
    ivf_base: pg_sys::BlockNumber,
    mut f: impl FnMut(ItemPointer),
) {
    let ivf_meta = IvfMetaPage::fetch(index, ivf_base);
    let Some(list_dir_ptr) = ivf_meta.get_list_directory_pointer() else {
        return;
    };
    let list_directory = IvfListDirectory::load_at(index, list_dir_ptr);
    let mut entry_reader = IvfEntryReader::new(index);
    let mut batch_tids: Vec<ItemPointer> = Vec::new();

    for list_id in 0..list_directory.num_lists() {
        let Some(list_meta) = list_directory.get_list(list_id as u16) else {
            continue;
        };
        if !list_meta.header.is_valid() {
            continue;
        }
        let list_header = IvfListHeader::load(index, list_meta.header);
        if !list_header.segment_list.is_valid() {
            continue;
        }
        let seg_list = IvfSegmentList::load(index, list_header.segment_list);
        for ivf_seg in &seg_list.segments {
            if ivf_seg.num_blocks == 0 {
                continue;
            }
            batch_tids.clear();
            entry_reader.for_each_slice(ivf_seg.start_page, ivf_seg.num_blocks, |view| {
                batch_tids.reserve(view.len());
                for i in 0..view.len() {
                    batch_tids.push(view.tid(i));
                }
            });
            for &tid in &batch_tids {
                f(tid);
            }
        }
    }
}

unsafe fn retire_segments_only(index: &PgRelation, source_ids: &[u64]) {
    AgentVecMetaPage::update(index, |m| {
        let mut directory = m.load_directory(index);
        let epoch = m.bump_epoch();
        for &source_id in source_ids {
            if let Some(seg) = directory.get_mut(source_id) {
                seg.state = SegmentState::Retired as u8;
                seg.epoch = epoch;
            }
        }
        let (ptr, blocks) = directory.store(index);
        m.set_directory(ptr, blocks);
    });
}

/// Train IVF centroids from a finished reservoir sample: K-Means++ init plus a
/// fixed Lloyd refinement. Shared by HOT->WARM consolidation and WARM->WARM/COLD
/// compaction so the training schedule lives in one place.
fn train_centroids(
    reservoir: Reservoir,
    requested_lists: usize,
    distance_type: DistanceType,
) -> Vec<Vec<f32>> {
    let mut sample = reservoir.finish();
    let mut centroids = kmeans_plus_plus_init_from(&mut sample, requested_lists, distance_type);
    centroids = lloyds_algorithm_from(&mut sample, &mut centroids, 25, distance_type);
    drop(sample);
    centroids
}

/// Seal the Pass-2 accumulator, pick the target level from the surviving row
/// count, and publish the new IVF segment while retiring the sources. Returns
/// the rows written (0 when nothing survived, after retiring the sources).
#[allow(clippy::too_many_arguments)]
unsafe fn finish_and_publish(
    index: &PgRelation,
    source_ids: &[u64],
    acc: Pass2Accumulator,
    dim: usize,
    distance_type: DistanceType,
    lists: usize,
    num_bits: u8,
    rotation_seed: u64,
    centroids: &[Vec<f32>],
    cold_target_rows: u64,
) -> i64 {
    let (per_list_segments, per_list_counts, written_ranges) = acc.finish(index);
    let written_rows: u64 = per_list_counts.iter().sum();
    if written_rows == 0 {
        retire_segments_only(index, source_ids);
        return 0;
    }
    let target_level = if written_rows >= cold_target_rows {
        SegmentLevel::Cold
    } else {
        SegmentLevel::Warm
    };
    publish_new_ivf_and_retire_sources(
        index,
        source_ids,
        target_level,
        dim,
        distance_type,
        lists as u16,
        num_bits,
        rotation_seed,
        centroids,
        per_list_segments,
        per_list_counts,
        &written_ranges,
        written_rows,
    );
    written_rows as i64
}

#[allow(clippy::too_many_arguments)]
unsafe fn publish_new_ivf_and_retire_sources(
    index: &PgRelation,
    source_ids: &[u64],
    target_level: SegmentLevel,
    dim: usize,
    distance_type: DistanceType,
    lists: u16,
    num_bits: u8,
    rotation_seed: u64,
    centroids: &[Vec<f32>],
    per_list_segments: Vec<Vec<IvfSegment>>,
    per_list_counts: Vec<u64>,
    written_ranges: &[(pg_sys::BlockNumber, u32)],
    written_rows: u64,
) {
    let (ivf_base, list_directory_pointer) = build_ivf_segment(
        index,
        dim,
        distance_type,
        lists,
        num_bits,
        rotation_seed,
        centroids,
        per_list_segments,
        per_list_counts,
        written_ranges,
    );

    let segment_id = AgentVecMetaPage::update(index, |m| m.take_next_segment_id());
    let router_base = router::ensure_router_region(index, dim as u32);
    router::add_segment_centroids(index, router_base, segment_id, centroids);

    AgentVecMetaPage::update(index, |m| {
        let mut directory = m.load_directory(index);
        let epoch = m.bump_epoch();
        for &source_id in source_ids {
            if let Some(seg) = directory.get_mut(source_id) {
                seg.state = SegmentState::Retired as u8;
                seg.epoch = epoch;
            }
        }

        let mut header = AgentVecSegmentHeader::new(target_level, SegmentAlgorithm::IvfRaBitQ);
        header.num_entries = written_rows;
        let header_pointer = header.store_new(index);

        let mut seg = AgentVecSegmentMeta::new(
            segment_id,
            0,
            target_level,
            SegmentState::Published,
            SegmentAlgorithm::IvfRaBitQ,
            SegmentOwnership::Owned,
            epoch,
            header_pointer,
            distance_type as u16,
            dim as u32,
            SEGMENT_FORMAT_IVF_V1,
        );
        seg.code_root = ItemPointer::new(ivf_base, 1);
        seg.posting_root = list_directory_pointer;
        seg.vector_count = written_rows;
        seg.live_count = written_rows;
        directory.segments.push(seg);

        let (ptr, blocks) = directory.store(index);
        m.set_directory(ptr, blocks);
    });
}

/// Write the immutable IVF payload and flush ONLY the newly written SoA
/// block ranges (`AV-29c`) rather than scanning the entire `shared_buffers`
/// pool via `FlushRelationBuffers`.
#[allow(clippy::too_many_arguments)]
unsafe fn build_ivf_segment(
    index: &PgRelation,
    dim: usize,
    distance_type: DistanceType,
    lists: u16,
    num_bits: u8,
    rotation_seed: u64,
    centroids: &[Vec<f32>],
    per_list_segments: Vec<Vec<IvfSegment>>,
    per_list_counts: Vec<u64>,
    written_ranges: &[(pg_sys::BlockNumber, u32)],
) -> (pg_sys::BlockNumber, ItemPointer) {
    let base = {
        let _ext = LockRelationForExtension::new(index);
        let b = pg_sys::RelationGetNumberOfBlocksInFork(
            index.as_ptr(),
            pg_sys::ForkNumber::MAIN_FORKNUM,
        );
        IvfMetaPage::create(
            index,
            b,
            dim as u32,
            distance_type,
            lists,
            StorageType::RabitqCompression,
            num_bits,
            rotation_seed,
        );
        b
    };

    let centroid_page = IvfCentroidPage::new(centroids.to_vec());
    let centroid_pointer = centroid_page.store(index, None);

    let mut list_directory = IvfListDirectory::new(lists);
    for (list_id, (segments, count)) in per_list_segments
        .into_iter()
        .zip(per_list_counts.into_iter())
        .enumerate()
    {
        if segments.is_empty() {
            continue;
        }
        let segment_list = IvfSegmentList::new(segments);
        let (segment_list_pointer, segment_list_blocks) = segment_list.store(index);
        let header = IvfListHeader::new(segment_list_pointer, segment_list_blocks);
        let header_pointer = header.store_new(index);
        let list_meta = list_directory
            .get_list_mut(list_id as u16)
            .expect("list exists");
        list_meta.header = header_pointer;
        list_meta.num_tuples = count;
    }
    let (list_directory_pointer, _blocks) = list_directory.store_new(index);

    let mut meta = IvfMetaPage::fetch(index, base);
    meta.set_centroids_pointer(centroid_pointer);
    meta.set_list_directory_pointer(list_directory_pointer);
    meta.store(index, base, false);

    // Only SoA entry blocks are read via raw `smgrreadv` (bypassing shared
    // buffers); flush those specific extents rather than sweeping all of
    // `shared_buffers`.
    for &(start, count) in written_ranges {
        if count > 0 {
            page::flush_block_range(index, start, count);
        }
    }

    (base, list_directory_pointer)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_values(reservoir: Reservoir) -> Vec<Vec<f32>> {
        let dim = 2usize;
        let mut sample = reservoir.finish();
        let mut out = Vec::new();
        let mut buf = Vec::new();
        let mut start = 0usize;
        while sample.read_chunk(start, 7, &mut buf) > 0 {
            out.extend(buf.chunks(dim).map(|r| r.to_vec()));
            start += buf.len() / dim;
        }
        out
    }

    fn row(i: usize) -> Vec<f32> {
        vec![i as f32, -(i as f32)]
    }

    #[test]
    fn test_consolidation_sample_is_bounded_and_faithful() {
        let mut reservoir = Reservoir::new(2, 8, usize::MAX, 1234);
        for i in 0..1_000 {
            reservoir.push(&row(i));
        }
        let sample = sample_values(reservoir);
        assert_eq!(sample.len(), 8);
        for vector in &sample {
            let i = vector[0] as usize;
            assert!(i < 1_000, "sample row {i} is not from the input");
            assert_eq!(row(i), *vector, "sampled vector was altered");
        }

        let mut small = Reservoir::new(2, 8, usize::MAX, 1234);
        for i in 0..3 {
            small.push(&row(i));
        }
        assert_eq!(sample_values(small).len(), 3);
    }

    #[test]
    fn test_consolidation_sample_replaces() {
        let mut saw_late_row = false;
        for seed in 0..64u64 {
            let mut reservoir = Reservoir::new(2, 4, usize::MAX, seed);
            for i in 0..1_000 {
                reservoir.push(&row(i));
            }
            if sample_values(reservoir).iter().any(|v| v[0] >= 64.0) {
                saw_late_row = true;
                break;
            }
        }
        assert!(saw_late_row, "reservoir never replaced an early row");
    }
}
