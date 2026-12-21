//! CONVERT: sealed HOT (embedded hnswsq region) → immutable IVF-RaBitQ
//! segment.
//!
//! The design's whole-segment conversion, implemented as: collect the live
//! rows of the oldest sealed HOT segment (decoded inline — no heap fetch),
//! train the segment's centroids, RaBitQ-encode against them, write a NEW
//! invisible IVF payload, then publish with ONE directory republication that
//! adds the new segment and retires the source.  A crash before the swap
//! leaves orphaned pages and the source still claimable; there is no
//! per-tuple migration machinery to keep idempotent because there is no
//! per-tuple migration.

use pgrx::*;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

use crate::access_method::agentvec::directory::{
    AgentVecDirectory, AgentVecSegmentHeader, AgentVecSegmentMeta, SegmentAlgorithm, SegmentLevel,
    SegmentOwnership, SegmentState,
};
use crate::access_method::agentvec::meta_page::AgentVecMetaPage;
use crate::access_method::agentvec::options::TSVAgentVecOptions;
use crate::access_method::agentvec::router;
use crate::access_method::build::training_budget_bytes;
use crate::access_method::distance::{preprocess_cosine, DistanceType};
use crate::access_method::ivf::centroid::{
    kmeans_plus_plus_init_from, lloyds_algorithm_from, training_sample_size,
};
use crate::access_method::ivf::centroid_page::IvfCentroidPage;
use crate::access_method::ivf::entry::{seal_entries, IvfEntry};
use crate::access_method::ivf::list_directory::IvfListDirectory;
use crate::access_method::ivf::meta_page::{IvfMetaPage, IVF_STANDALONE_BASE};
use crate::access_method::ivf::sample::{Reservoir, VectorSource};
use crate::access_method::ivf::segment::{IvfListHeader, IvfSegment, IvfSegmentList};
use crate::access_method::ivf::simd::find_nearest_centroids;
use crate::access_method::quantization::rabitq::RabitqQuantizer;
use crate::access_method::storage::StorageType;
use crate::util::buffer::LockRelationForExtension;
use crate::util::ItemPointer;

/// Payload format version of an immutable IVF-RaBitQ segment.
pub const SEGMENT_FORMAT_IVF_V1: u32 = 3;

/// Synthetic relation page number used to serialize concurrent consolidations
/// on the same index via `ConditionalLockPage`.  Chosen near the top of the
/// `BlockNumber` range so it never collides with real blocks or per-region
/// `hnswsq` lock pages (`base` / `base + 1`).
const CONSOLIDATE_LOCK_PAGE: pg_sys::BlockNumber = pg_sys::InvalidBlockNumber - 2;

/// Maximum buffered `IvfEntry` records per list during Pass 2 before flushing
/// an intermediate sealed `IvfSegment` to disk.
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

/// Convert the oldest sealed HOT segment into an immutable IVF-RaBitQ
/// segment.  Returns the number of live rows converted (0 when nothing was
/// sealed or the source was empty).  Manual trigger for phase 3; the phase-4
/// maintenance worker calls the same internal function.
#[pg_extern]
fn agentvec_consolidate(index: PgRelation) -> i64 {
    unsafe { consolidate_inner(&index) }
}

pub(super) unsafe fn consolidate_inner(index: &PgRelation) -> i64 {
    // Serialize consolidation per index: if another backend or the maintenance
    // worker is already consolidating this index, return 0 immediately rather
    // than re-claiming a `Retiring` segment and duplicating its rows.
    let Some(_consolidate_guard) = ConsolidateLockGuard::try_acquire(index) else {
        return 0;
    };

    let meta = AgentVecMetaPage::fetch(index);
    let options = TSVAgentVecOptions::from_relation(index);

    // Claim the oldest sealed HOT segment.  `Retiring` is also accepted so a
    // crashed claim self-heals on the next call (the segment stays searchable
    // either way).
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

    // Collect the live rows of the embedded region (decoded inline).  For
    // calibrated layouts the inline bytes clamp: the provisional incremental
    // calibration collapses every out-of-range component, so the decoded
    // vectors are unusable for re-encoding — fetch exact vectors from the
    // heap for those instead (rows that vanished concurrently are dropped).
    let base = code_root.block_number;
    let support = crate::access_method::hnswsq::utils::init_support(index.as_ptr(), base);
    let distance_type = meta.get_distance_type();
    let dim = meta.get_num_dimensions() as usize;
    let needs_calibration = support.precision.needs_calibration();
    let mut rng = SmallRng::from_entropy();

    // Pass 1: sample the live rows into the reservoir.  The region is walked
    // rather than collected, so the segment's rows never have to be resident;
    // the reservoir sizes itself from the list count and `maintenance_work_mem`
    // (see `ivf::sample`).
    let mut reservoir = Reservoir::new(
        dim,
        training_sample_size(options.get_ivf_lists() as usize, usize::MAX),
        training_budget_bytes(),
        rng.gen(),
    );
    let mut num_rows = 0u64;
    // One reader for both walks: calibrated layouts have to fetch every row's
    // exact vector from the heap, and a segment is up to `hot_segment_max_rows`
    // rows, so opening the heap and building a tuple slot per row is pure
    // overhead (see `HeapVectorReader`).
    let reader =
        needs_calibration.then(|| super::insert::HeapVectorReader::new(index, dim, distance_type));
    let mut exact_vector: Vec<f32> = Vec::with_capacity(dim);
    unsafe {
        crate::access_method::hnswsq::utils::for_each_element(
            index.as_ptr(),
            base,
            &support,
            |tid, vector| {
                let values: &[f32] = if let Some(reader) = reader.as_ref() {
                    if !reader.fetch_into(tid, &mut exact_vector) {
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
    }

    if num_rows == 0 {
        // Nothing live: just retire the source.
        AgentVecMetaPage::update(index, |m| {
            let mut directory = m.load_directory(index);
            if let Some(seg) = directory.get_mut(source_id) {
                seg.state = SegmentState::Retired as u8;
            }
            let (ptr, blocks) = directory.store(index);
            m.set_directory(ptr, blocks);
        });
        return 0;
    }

    // Train centroids on the bounded sample, assign, and RaBitQ-encode.
    let lists = options.get_ivf_lists() as usize;
    let num_bits = options.get_rabitq_bits();
    let rotation_seed: u64 = rng.gen();

    // Training decides how many lists the segment really has: on a segment of
    // duplicate vectors k-means++ finds a single distinct direction, and writing
    // `lists` centroids anyway would leave the rest permanently empty (a scan
    // probing only those returns zero rows).
    let mut sample = reservoir.finish();
    let mut centroids = kmeans_plus_plus_init_from(&mut sample, lists, distance_type);
    centroids = lloyds_algorithm_from(&mut sample, &mut centroids, 25, distance_type);
    drop(sample);
    let lists = centroids.len();
    if lists == 0 {
        // Nothing to train on; retire the source without publishing a segment.
        AgentVecMetaPage::update(index, |m| {
            let mut directory = m.load_directory(index);
            if let Some(seg) = directory.get_mut(source_id) {
                seg.state = SegmentState::Retired as u8;
            }
            let (ptr, blocks) = directory.store(index);
            m.set_directory(ptr, blocks);
        });
        return 0;
    }

    let quantizer = RabitqQuantizer::new(num_bits, rotation_seed, dim);
    let mut per_list: Vec<Vec<IvfEntry>> = (0..lists).map(|_| Vec::new()).collect();
    let mut per_list_segments: Vec<Vec<IvfSegment>> = (0..lists).map(|_| Vec::new()).collect();
    let mut per_list_counts: Vec<u64> = vec![0; lists];
    let entry_bytes =
        std::mem::size_of::<IvfEntry>() + (dim * num_bits as usize).div_ceil(8) + 64;
    let max_total_buffered =
        (training_budget_bytes() / entry_bytes.max(1)).max(lists.saturating_mul(32));
    let mut buffered_entries: usize = 0;

    // Pass 2: assign each live row to its nearest centroid, quantize the
    // residual, and flush per-list buffers to sealed `IvfSegment` runs whenever
    // a list or the global budget fills up so memory stays bounded by
    // `maintenance_work_mem`.
    unsafe {
        crate::access_method::hnswsq::utils::for_each_element(
            index.as_ptr(),
            base,
            &support,
            |tid, vector| {
                // Calibrated layouts clamp the inline bytes, so the decoded
                // vector cannot be re-encoded: use the exact one.  Otherwise
                // the decoded slice is used in place — no copy per row.
                let values: &[f32] = if let Some(reader) = reader.as_ref() {
                    if !reader.fetch_into(tid, &mut exact_vector) {
                        return true;
                    }
                    &exact_vector
                } else {
                    vector
                };
                let nearest = find_nearest_centroids(values, &centroids, distance_type, 1);
                let list_id = nearest[0];
                let code = quantizer.quantize_residual(&centroids[list_id], values);
                per_list[list_id].push(IvfEntry::new(
                    ItemPointer::with_item_pointer_data(tid),
                    code,
                ));
                buffered_entries += 1;

                if per_list[list_id].len() >= MAX_BUFFER_ENTRIES_PER_LIST {
                    let entries = std::mem::take(&mut per_list[list_id]);
                    let count = entries.len();
                    per_list_segments[list_id].push(seal_entries(index, entries));
                    per_list_counts[list_id] += count as u64;
                    buffered_entries -= count;
                } else if buffered_entries >= max_total_buffered {
                    if let Some((largest_id, _)) = per_list
                        .iter()
                        .enumerate()
                        .max_by_key(|(_, v)| v.len())
                    {
                        if !per_list[largest_id].is_empty() {
                            let entries = std::mem::take(&mut per_list[largest_id]);
                            let count = entries.len();
                            per_list_segments[largest_id].push(seal_entries(index, entries));
                            per_list_counts[largest_id] += count as u64;
                            buffered_entries -= count;
                        }
                    }
                }
                true
            },
        );
    }

    // Flush any remaining buffered entries per list.
    for (list_id, entries) in per_list.into_iter().enumerate() {
        if !entries.is_empty() {
            let count = entries.len() as u64;
            per_list_segments[list_id].push(seal_entries(index, entries));
            per_list_counts[list_id] += count;
        }
    }

    let written_rows: u64 = per_list_counts.iter().sum();
    if written_rows == 0 {
        AgentVecMetaPage::update(index, |m| {
            let mut directory = m.load_directory(index);
            if let Some(seg) = directory.get_mut(source_id) {
                seg.state = SegmentState::Retired as u8;
            }
            let (ptr, blocks) = directory.store(index);
            m.set_directory(ptr, blocks);
        });
        return 0;
    }

    let (ivf_base, list_directory_pointer) = build_ivf_segment(
        index,
        dim,
        distance_type,
        lists as u16,
        num_bits,
        rotation_seed,
        &centroids,
        per_list_segments,
        per_list_counts,
    );

    // Publish the segment's centroids to the router Vamana graph *before*
    // the directory swap: after the swap the segment is always routable,
    // while a crash before it leaves orphaned centroid nodes that the
    // router drops by id.  The id is pre-allocated under the meta lock so
    // the router nodes and the published segment agree even when two
    // consolidations interleave.
    let segment_id = AgentVecMetaPage::update(index, |m| m.take_next_segment_id());
    let router_base = router::ensure_router_region(index, dim as u32);
    router::add_segment_centroids(index, router_base, segment_id, &centroids);

    // Publish: retire the source and add the new WARM segment in ONE
    // directory republication.
    AgentVecMetaPage::update(index, |m| {
        let mut directory = m.load_directory(index);
        let epoch = m.bump_epoch();
        if let Some(seg) = directory.get_mut(source_id) {
            seg.state = SegmentState::Retired as u8;
            seg.epoch = epoch;
        }

        let mut header =
            AgentVecSegmentHeader::new(SegmentLevel::Warm, SegmentAlgorithm::IvfRaBitQ);
        header.num_entries = written_rows;
        let header_pointer = header.store_new(index);

        let mut seg = AgentVecSegmentMeta::new(
            segment_id,
            0,
            SegmentLevel::Warm,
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

    written_rows as i64
}

/// Write the immutable IVF payload: an `IvfMetaPage` at the relation end
/// (the segment base), the centroid page, per-list sealed SoA runs with their
/// headers, and the list directory — all with the exact structures and page
/// formats the `ivf` AM uses.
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

    // Bulk smgr scans (SoA entry reads) bypass shared buffers and read raw
    // disk blocks, so the freshly written pages must be on disk first.
    unsafe {
        pg_sys::FlushRelationBuffers(index.as_ptr());
    }

    (base, list_directory_pointer)
}

/// Reservoir sample (bounded memory; keeps every row when `rows` is smaller).
/// Only indices are held while scanning: an evicted row never has its vector
/// copied, so the deep copies are bounded by `want` (the surviving sample)
/// instead of by the number of replacements (≈ `want · ln(n/want)`).

#[cfg(test)]
mod tests {
    use super::*;

    /// Collect the whole content of a training sample.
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

    /// The consolidation path's sampler (the shared `Reservoir`) keeps exactly
    /// its capacity, draws rows from the input verbatim, and keeps everything
    /// when the input is smaller than the capacity.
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

        // A short input is kept entirely.
        let mut small = Reservoir::new(2, 8, usize::MAX, 1234);
        for i in 0..3 {
            small.push(&row(i));
        }
        assert_eq!(sample_values(small).len(), 3);
    }

    /// Algorithm R must reach rows beyond the initial fill: with 1000 rows and a
    /// capacity of 4, a sample drawn from only the first 64 rows is a ≈1e-5
    /// event, so 64 draws without a later row would mean replacement is dead.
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
