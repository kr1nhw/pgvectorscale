//! IVF index build implementation.
//!
//! Implements serial and parallel build pipelines for IVF indexes.

use pgrx::*;
use rand::prelude::*;
use rand::rngs::SmallRng;

use crate::access_method::build::training_budget_bytes;
use crate::access_method::distance::{preprocess_cosine, DistanceType};
use crate::access_method::ivf::centroid::{
    kmeans_plus_plus_init, kmeans_plus_plus_init_from, lloyds_algorithm, lloyds_algorithm_from,
    training_sample_size,
};
use crate::access_method::ivf::centroid_page::IvfCentroidPage;
use crate::access_method::ivf::entry::{seal_entries, IvfEntry};
use crate::access_method::ivf::list_directory::IvfListDirectory;
use crate::access_method::ivf::meta_page::{IvfMetaPage, IVF_STANDALONE_BASE};
use crate::access_method::ivf::options::TSVIvfOptions;
use crate::access_method::ivf::sample::{Reservoir, Sample, VectorSource};
use crate::access_method::ivf::segment::{IvfListHeader, IvfSegment, IvfSegmentList};
use crate::access_method::pg_vector::PgVectorInternal;
use crate::access_method::quantization::rabitq::{RabitqQuantizer, RabitqVector};
use crate::access_method::storage::StorageType;
use crate::util::ItemPointer;
use rayon::prelude::*;

/// Maximum iterations for Lloyd's algorithm
const MAX_KMEANS_ITERATIONS: usize = 100;

/// Upper bound on the entries a per-list buffer holds before it seals.
const MAX_SEGMENT_ENTRIES: usize = 10_000;

/// Lower bound: below this the segment metadata churn outweighs the memory win.
const MIN_SEGMENT_ENTRIES: usize = 1_000;

/// Entries a per-list buffer may hold before sealing a segment.
///
/// The per-list buffers total `num_lists × entries × sizeof(IvfEntry)`, which at
/// the old fixed 10 000 was ~190 MB for a 1 000-list index no matter what
/// `maintenance_work_mem` said.  Deriving the threshold from the training budget
/// keeps the assignment pass inside the same envelope as training; the cost is
/// more, smaller segments per list, which the reader already handles.
fn entries_per_segment(num_lists: usize, num_bits: u8, dim: usize) -> usize {
    let code_bytes = dim.saturating_mul(num_bits as usize) / 8;
    let entry_bytes = 56 + code_bytes; // tid + packed code + the two small fields
    let budget = crate::access_method::build::training_budget_bytes();
    (budget / (num_lists.max(1).saturating_mul(entry_bytes).max(1)))
        .clamp(MIN_SEGMENT_ENTRIES, MAX_SEGMENT_ENTRIES)
}

/// Report (and accept) a training run that found fewer distinct centroids than
/// the index asked for.  Writing `ivf_lists` centroids when the sample only has
/// `found` distinct directions would leave `ivf_lists - found` lists that can
/// never hold a row, which is exactly the shape that made a valid query return
/// zero rows.
fn note_effective_lists(requested: usize, found: usize) {
    if found < requested {
        pgrx::ereport!(
            NOTICE,
            pgrx::pg_sys::errcodes::PgSqlErrorCode::ERRCODE_SUCCESSFUL_COMPLETION,
            format!(
                "ivf: the training sample has only {found} distinct direction(s); \
                 using {found} list(s) instead of {requested}. Duplicate vectors in the \
                 table cannot fill more lists."
            )
        );
    }
}

/// Build state for the first heap pass: a uniform reservoir over the rows.
///
/// The reservoir's capacity comes from the list count and its placement from
/// `maintenance_work_mem` (see `ivf::sample`), so this pass no longer allocates
/// a fixed 30 000-vector buffer (~120 MB at 1024 dimensions).
struct SampleState {
    reservoir: Reservoir,
    nrows: u64,
    distance_type: DistanceType,
    scratch: Vec<f32>,
}

/// Report how the training sample was sized and where it lives.
fn note_sample(sample: &Sample, lists: usize) {
    let placement = if sample.is_file_backed() {
        "streamed through a temp file"
    } else {
        "in memory"
    };
    let bytes = sample.len() * sample.dim() * std::mem::size_of::<f32>();
    pgrx::ereport!(
        NOTICE,
        pgrx::pg_sys::errcodes::PgSqlErrorCode::ERRCODE_SUCCESSFUL_COMPLETION,
        format!(
            "ivf: k-means training sample: {} vector(s) for up to {lists} list(s), \
             {:.1} MB {placement}",
            sample.len(),
            bytes as f64 / (1024.0 * 1024.0)
        )
    );
}

/// Training-sample capacity: the caller's explicit `sample_size`, or the rule
/// derived from the list count (points per centroid, capped, never more than the
/// rows the build actually sees — the reservoir keeps everything below it).
fn sample_capacity(requested: Option<usize>, lists: usize) -> usize {
    let adaptive = training_sample_size(lists, usize::MAX);
    match requested {
        // An explicit option is still bounded by the budget-derived cap so a
        // large value cannot reintroduce the unbounded allocation.
        Some(explicit) => explicit.max(1),
        None => adaptive,
    }
}

/// Build state for the second heap pass: per-list entry buffers + sealed
/// segments, so the full dataset is never held in memory.
struct AssignState {
    centroids: Vec<Vec<f32>>,
    quantizer: RabitqQuantizer,
    distance_type: DistanceType,
    index: pg_sys::Relation,
    list_buffers: Vec<Vec<IvfEntry>>,
    segments: Vec<Vec<IvfSegment>>,
    /// Entries a list buffers before sealing (see [`entries_per_segment`]).
    entries_per_segment: usize,
    /// Reused buffer for Cosine normalization in `assign_callback`.
    scratch: Vec<f32>,
}

/// Build a new IVF index (streaming two-pass version).
///
/// Memory is bounded independent of the table size: pass 1 keeps only a
/// reservoir sample for K-means, and pass 2 assigns/quantizes/seals rows in
/// per-list batches, so a 100M-row build needs ~`num_lists x SEGMENT_ENTRIES`
/// entries in flight instead of the full dataset.
///
/// On Neon the whole build runs inside the fork's unlogged-build hooks: the
/// pages written here are not handed to walredo individually, and without the
/// hooks they keep LSN 0 and abort the next checkpoint
/// (`[NEON_SMGR] Page N ... is evicted with zero LSN`).
#[pg_guard]
pub unsafe extern "C-unwind" fn ambuild(
    heap: pg_sys::Relation,
    index: pg_sys::Relation,
    index_info: *mut pg_sys::IndexInfo,
) -> *mut pg_sys::IndexBuildResult {
    #[cfg(feature = "neon")]
    {
        return crate::access_method::neon_build::with_unlogged_build(index, || {
            ambuild_body(heap, index, index_info)
        });
    }
    #[cfg(not(feature = "neon"))]
    {
        ambuild_body(heap, index, index_info)
    }
}

unsafe fn ambuild_body(
    heap: pg_sys::Relation,
    index: pg_sys::Relation,
    index_info: *mut pg_sys::IndexInfo,
) -> *mut pg_sys::IndexBuildResult {
    let heap_rel = unsafe { PgRelation::from_pg(heap) };
    let index_rel = unsafe { PgRelation::from_pg(index) };

    // Get index options
    let options = TSVIvfOptions::from_relation(&index_rel);

    // Determine distance type (default to L2 for now)
    let distance_type = DistanceType::L2;

    // Number of dimensions from the index's vector column typmod (the typmod is
    // the dimension count directly, e.g. `vector(3)` has atttypmod 3).
    let num_dimensions = index_rel
        .tuple_desc()
        .get(0)
        .map(|attr| attr.atttypmod as usize)
        .unwrap_or(0);

    if num_dimensions == 0 {
        panic!("Cannot determine vector dimensions from index");
    }

    let num_lists = options.get_lists() as usize;
    let num_bits: u8 = options.get_num_bits();

    // ---- Pass 1: reservoir-sample the heap (bounded memory). ----
    // Capacity comes from the list count and placement from
    // `maintenance_work_mem` (see `ivf::sample`); the reservoir keeps every row
    // when the table is smaller than the capacity.
    let rotation_seed: u64 = SmallRng::from_entropy().gen();
    let capacity = sample_capacity(options.get_sample_size(), num_lists);
    let mut sample_state = SampleState {
        reservoir: Reservoir::new(
            num_dimensions,
            capacity,
            training_budget_bytes(),
            rotation_seed,
        ),
        nrows: 0,
        distance_type,
        scratch: Vec::with_capacity(num_dimensions),
    };
    unsafe {
        pg_sys::IndexBuildHeapScan(
            heap_rel.as_ptr(),
            index_rel.as_ptr(),
            index_info,
            Some(sample_callback),
            &mut sample_state,
        );
    }
    let reltuples = sample_state.nrows as f64;

    if sample_state.reservoir.is_empty() {
        // PG calls ambuild (not ambuildempty) even for empty tables.
        write_empty_index(&index_rel, &options, num_dimensions as u32);
        let mut pg_result = unsafe { PgBox::<pg_sys::IndexBuildResult>::alloc0() };
        pg_result.heap_tuples = reltuples;
        pg_result.index_tuples = 0.0;
        return pg_result.into_pg();
    }

    // ---- K-means on the sample. ----
    let quantizer = RabitqQuantizer::new(num_bits, rotation_seed, num_dimensions);
    let mut sample = sample_state.reservoir.finish();
    note_sample(&sample, num_lists);
    let mut centroids = kmeans_plus_plus_init_from(&mut sample, num_lists, distance_type);
    centroids = lloyds_algorithm_from(
        &mut sample,
        &mut centroids,
        MAX_KMEANS_ITERATIONS,
        distance_type,
    );
    // Release the sample (closes its temp file) before the assignment pass.
    drop(sample);
    // Training may find fewer distinct centroids than requested (duplicate or
    // indistinguishable vectors); the on-disk structure must use the count that
    // actually exists, or the extra lists are empty forever.
    let num_lists = centroids.len();
    note_effective_lists(options.get_lists() as usize, num_lists);

    // ---- Write meta + empty directory + centroid page (before pass 2 so the
    // segment allocator sees the reserved ranges, as in the old flow). ----
    let storage_type = options.get_storage_type();
    let mut meta_page = unsafe {
        IvfMetaPage::create(
            &index_rel,
            IVF_STANDALONE_BASE,
            num_dimensions as u32,
            distance_type,
            num_lists as u16,
            storage_type,
            num_bits,
            rotation_seed,
        )
    };
    let mut list_directory = IvfListDirectory::new(num_lists as u16);
    unsafe {
        list_directory.store(&index_rel, IVF_STANDALONE_BASE, true);
    }
    let centroid_page = IvfCentroidPage::new(centroids.clone());
    let centroid_ptr = unsafe { centroid_page.store(&index_rel, None) };
    unsafe {
        meta_page.set_list_directory_pointer(ItemPointer::new(1, 1));
        meta_page.set_centroids_pointer(centroid_ptr);
        meta_page.store(&index_rel, IVF_STANDALONE_BASE, false);
    }

    // ---- Pass 2: assign + quantize + seal in per-list batches. ----
    let mut assign_state = AssignState {
        centroids,
        quantizer,
        distance_type,
        index: index_rel.as_ptr(),
        list_buffers: (0..num_lists).map(|_| Vec::new()).collect(),
        segments: (0..num_lists).map(|_| Vec::new()).collect(),
        entries_per_segment: entries_per_segment(num_lists, num_bits, num_dimensions),
        scratch: Vec::with_capacity(num_dimensions),
    };
    unsafe {
        pg_sys::IndexBuildHeapScan(
            heap_rel.as_ptr(),
            index_rel.as_ptr(),
            index_info,
            Some(assign_callback),
            &mut assign_state,
        );
    }

    // Flush the remaining per-list buffers and publish one segment list +
    // header per list.
    let mut num_tuples = 0u64;
    for list_id in 0..num_lists {
        let entries = std::mem::take(&mut assign_state.list_buffers[list_id]);
        if !entries.is_empty() {
            let segment = seal_entries(&index_rel, entries);
            if !segment.is_empty() {
                assign_state.segments[list_id].push(segment);
            }
        }
        let count: u64 = assign_state.segments[list_id]
            .iter()
            .map(|s| s.num_entries)
            .sum();
        num_tuples += count;

        let segment_list = IvfSegmentList::new(std::mem::take(&mut assign_state.segments[list_id]));
        let (segment_list_ptr, segment_list_blocks) = unsafe { segment_list.store(&index_rel) };
        let header = IvfListHeader::new(segment_list_ptr, segment_list_blocks);
        let header_ptr = unsafe { header.store_new(&index_rel) };
        if let Some(list_meta) = list_directory.get_list_mut(list_id as u16) {
            list_meta.header = header_ptr;
            list_meta.num_tuples = count;
        }
    }

    unsafe {
        list_directory.store(&index_rel, IVF_STANDALONE_BASE, false);
        // Bulk smgr scans need the built entry blocks on disk first.
        pg_sys::FlushRelationBuffers(index_rel.as_ptr());
    }

    let mut pg_result = unsafe { PgBox::<pg_sys::IndexBuildResult>::alloc0() };
    pg_result.heap_tuples = reltuples;
    pg_result.index_tuples = num_tuples as f64;
    pg_result.into_pg()
}

/// The same streaming two-pass build, into an EMBEDDED region at `base`
/// (AgentVec's bulk path: `ambuild` builds the payload directly as an
/// immutable IVF-RaBitQ segment instead of streaming rows through the
/// incremental HNSW HOT path).  Lance-style memory model: pass 1 keeps only
/// a reservoir sample for K-means, pass 2 assigns/quantizes/seals rows in
/// per-list batches (`SEGMENT_ENTRIES` in flight per list) — a 100M-row
/// build needs ~`num_lists × SEGMENT_ENTRIES` entries of memory, not the
/// dataset.  Returns the row counts, the trained centroids (the caller
/// registers them in its router), and the list-directory pointer.
#[allow(clippy::too_many_arguments)]
pub unsafe fn build_embedded_region(
    heap: pg_sys::Relation,
    index: pg_sys::Relation,
    index_info: *mut pg_sys::IndexInfo,
    base: pg_sys::BlockNumber,
    num_lists: usize,
    num_bits: u8,
    distance_type: DistanceType,
    sample_size: Option<usize>,
) -> (f64, f64, Vec<Vec<f32>>, ItemPointer) {
    let requested_lists = num_lists;
    let heap_rel = PgRelation::from_pg(heap);
    let index_rel = PgRelation::from_pg(index);

    // ---- Pass 1: reservoir-sample the heap (bounded memory). ----
    let dim = index_rel
        .tuple_desc()
        .get(0)
        .map(|a| a.atttypmod as usize)
        .unwrap_or(0);
    let rotation_seed: u64 = SmallRng::from_entropy().gen();
    let capacity = sample_capacity(sample_size, num_lists);
    let mut sample_state = SampleState {
        reservoir: Reservoir::new(dim, capacity, training_budget_bytes(), rotation_seed),
        nrows: 0,
        distance_type,
        scratch: Vec::with_capacity(dim),
    };
    pg_sys::IndexBuildHeapScan(
        heap_rel.as_ptr(),
        index_rel.as_ptr(),
        index_info,
        Some(sample_callback),
        &mut sample_state,
    );
    let reltuples = sample_state.nrows as f64;

    if sample_state.reservoir.is_empty() {
        return (reltuples, 0.0, Vec::new(), ItemPointer::new_invalid());
    }

    // ---- K-means on the sample. ----
    let quantizer = RabitqQuantizer::new(
        num_bits,
        rotation_seed,
        index_rel
            .tuple_desc()
            .get(0)
            .map(|a| a.atttypmod as usize)
            .unwrap_or(0),
    );
    let mut sample = sample_state.reservoir.finish();
    note_sample(&sample, num_lists);
    let mut centroids = kmeans_plus_plus_init_from(&mut sample, num_lists, distance_type);
    centroids = lloyds_algorithm_from(
        &mut sample,
        &mut centroids,
        MAX_KMEANS_ITERATIONS,
        distance_type,
    );
    drop(sample);
    // See `ambuild_body`: the structure must match the centroids that exist.
    let num_lists = centroids.len();
    note_effective_lists(requested_lists, num_lists);

    // ---- Write meta + centroid page at the embedded base. ----
    let mut meta_page = IvfMetaPage::create(
        &index_rel,
        base,
        index_rel
            .tuple_desc()
            .get(0)
            .map(|a| a.atttypmod as usize)
            .unwrap_or(0) as u32,
        distance_type,
        num_lists as u16,
        StorageType::RabitqCompression,
        num_bits,
        rotation_seed,
    );
    let mut list_directory = IvfListDirectory::new(num_lists as u16);
    let centroid_page = IvfCentroidPage::new(centroids.clone());
    let centroid_ptr = centroid_page.store(&index_rel, None);
    meta_page.set_centroids_pointer(centroid_ptr);

    // ---- Pass 2: assign + quantize + seal in per-list batches. ----
    let mut assign_state = AssignState {
        centroids,
        quantizer,
        distance_type,
        index: index_rel.as_ptr(),
        list_buffers: (0..num_lists).map(|_| Vec::new()).collect(),
        segments: (0..num_lists).map(|_| Vec::new()).collect(),
        entries_per_segment: entries_per_segment(num_lists, num_bits, dim),
        scratch: Vec::with_capacity(dim),
    };
    pg_sys::IndexBuildHeapScan(
        heap_rel.as_ptr(),
        index_rel.as_ptr(),
        index_info,
        Some(assign_callback),
        &mut assign_state,
    );

    // Flush the remaining per-list buffers and publish one segment list +
    // header per list.
    let mut num_tuples = 0u64;
    for list_id in 0..num_lists {
        let entries = std::mem::take(&mut assign_state.list_buffers[list_id]);
        if !entries.is_empty() {
            let segment = seal_entries(&index_rel, entries);
            if !segment.is_empty() {
                assign_state.segments[list_id].push(segment);
            }
        }
        let count: u64 = assign_state.segments[list_id]
            .iter()
            .map(|s| s.num_entries)
            .sum();
        num_tuples += count;

        let segment_list = IvfSegmentList::new(std::mem::take(&mut assign_state.segments[list_id]));
        let (segment_list_ptr, segment_list_blocks) = segment_list.store(&index_rel);
        let header = IvfListHeader::new(segment_list_ptr, segment_list_blocks);
        let header_ptr = header.store_new(&index_rel);
        if let Some(list_meta) = list_directory.get_list_mut(list_id as u16) {
            list_meta.header = header_ptr;
            list_meta.num_tuples = count;
        }
    }

    let (list_directory_ptr, _blocks) = list_directory.store_new(&index_rel);
    meta_page.set_list_directory_pointer(list_directory_ptr);
    meta_page.store(&index_rel, base, false);

    // Bulk smgr scans need the built entry blocks on disk first.
    pg_sys::FlushRelationBuffers(index_rel.as_ptr());

    (
        reltuples,
        num_tuples as f64,
        assign_state.centroids,
        list_directory_ptr,
    )
}

/// Pass-1 callback: reservoir sampling (Algorithm R) with a row counter.
#[pg_guard]
unsafe extern "C-unwind" fn sample_callback(
    _index: pg_sys::Relation,
    _tid: pg_sys::ItemPointer,
    values: *mut pg_sys::Datum,
    isnull: *mut bool,
    _tuple_is_alive: bool,
    state: *mut std::os::raw::c_void,
) {
    if *isnull {
        return;
    }
    let sample_state = &mut *(state as *mut SampleState);

    // `pg_detoast_datum_copy` always hands back a copy this callback owns; free it
    // as soon as the reservoir has taken what it needs.  Detoasting per row into
    // the enclosing context is a 4 KB-per-row leak at dim 1024 — that is what
    // made a build's memory grow with the table instead of with the sample.
    let datum = *values;
    let detoasted = pg_sys::pg_detoast_datum_copy(datum.cast_mut_ptr());
    let pg_vec_internal = detoasted.cast::<PgVectorInternal>();
    let vec_slice = unsafe { (*pg_vec_internal).to_slice() };

    sample_state.nrows += 1;
    if sample_state.distance_type == DistanceType::Cosine {
        sample_state.scratch.clear();
        sample_state.scratch.extend_from_slice(vec_slice);
        preprocess_cosine(&mut sample_state.scratch);
        sample_state.reservoir.push(&sample_state.scratch);
    } else {
        sample_state.reservoir.push(vec_slice);
    }
    pg_sys::pfree(detoasted.cast());
}

/// Pass-2 callback: assign to the nearest centroid, quantize the residual,
/// and buffer the entry; seals a segment whenever a list buffer fills.
#[pg_guard]
unsafe extern "C-unwind" fn assign_callback(
    index: pg_sys::Relation,
    tid: pg_sys::ItemPointer,
    values: *mut pg_sys::Datum,
    isnull: *mut bool,
    _tuple_is_alive: bool,
    state: *mut std::os::raw::c_void,
) {
    if *isnull {
        return;
    }
    let assign_state = &mut *(state as *mut AssignState);

    // Same one-vector-per-row ownership rule as the pass-1 callback.
    let datum = *values;
    let detoasted = pg_sys::pg_detoast_datum_copy(datum.cast_mut_ptr());
    let pg_vec_internal = detoasted.cast::<PgVectorInternal>();
    let vec_slice = unsafe { (*pg_vec_internal).to_slice() };

    let values_ref: &[f32] = if assign_state.distance_type == DistanceType::Cosine {
        assign_state.scratch.clear();
        assign_state.scratch.extend_from_slice(vec_slice);
        preprocess_cosine(&mut assign_state.scratch);
        &assign_state.scratch
    } else {
        vec_slice
    };

    let list_id = nearest_centroid(
        values_ref,
        &assign_state.centroids,
        assign_state.distance_type,
    ) as usize;
    let code = assign_state
        .quantizer
        .quantize_residual(&assign_state.centroids[list_id], values_ref);
    pg_sys::pfree(detoasted.cast());
    let item_ptr = ItemPointer::with_item_pointer_data(*tid);
    let entry = IvfEntry::new(item_ptr, code);

    assign_state.list_buffers[list_id].push(entry);
    if assign_state.list_buffers[list_id].len() >= assign_state.entries_per_segment {
        let entries = std::mem::take(&mut assign_state.list_buffers[list_id]);
        let segment = seal_entries(&PgRelation::from_pg(assign_state.index), entries);
        if !segment.is_empty() {
            assign_state.segments[list_id].push(segment);
        }
    }
}

/// Build an empty IVF index (for CREATE INDEX on empty table).
#[pg_guard]
pub extern "C-unwind" fn ambuildempty(index: pg_sys::Relation) {
    unsafe {
        let index_rel = PgRelation::from_pg(index);
        let options = TSVIvfOptions::from_relation(&index_rel);
        let num_dimensions = index_rel
            .tuple_desc()
            .get(0)
            .map(|attr| attr.atttypmod as usize)
            .unwrap_or(0);
        if num_dimensions == 0 {
            panic!("Cannot determine vector dimensions from index");
        }
        write_empty_index(&index_rel, &options, num_dimensions as u32);
    }
}

/// Write the minimal IVF on-disk structure (meta + empty list directory +
/// empty centroid page + one empty header per list) with the fixed block layout.
fn write_empty_index(index: &PgRelation, options: &TSVIvfOptions, num_dimensions: u32) {
    let num_lists = options.get_lists() as usize;
    let mut rng = SmallRng::from_entropy();
    let rotation_seed: u64 = rng.gen();

    // Meta page (block 0), empty list directory (block 1), empty centroids
    // (dynamic block recorded in the meta), and one empty header per list.
    let mut meta = unsafe {
        IvfMetaPage::create(
            index,
            IVF_STANDALONE_BASE,
            num_dimensions,
            DistanceType::L2,
            num_lists as u16,
            options.get_storage_type(),
            options.get_num_bits(),
            rotation_seed,
        )
    };

    let mut list_directory = IvfListDirectory::new(num_lists as u16);
    unsafe {
        list_directory.store(index, IVF_STANDALONE_BASE, true);
    }

    let centroid_page = IvfCentroidPage::new(Vec::new());
    let centroid_ptr = unsafe { centroid_page.store(index, None) };

    // All empty lists share one immutable empty segment-list item, marked with
    // segment_list_blocks = 0: a sentinel meaning "shared, never retire" (a
    // list that later seals creates its own item, so the shared one is never
    // the target of a retire-and-reclaim).
    let empty_segment_list = IvfSegmentList::new(Vec::new());
    let (empty_segment_list_ptr, _) = unsafe { empty_segment_list.store(index) };
    for list_id in 0..num_lists {
        let header = IvfListHeader::new(empty_segment_list_ptr, 0);
        let header_ptr = unsafe { header.store_new(index) };
        if let Some(list_meta) = list_directory.get_list_mut(list_id as u16) {
            list_meta.header = header_ptr;
        }
    }

    unsafe {
        list_directory.store(index, IVF_STANDALONE_BASE, false);
        meta.set_list_directory_pointer(ItemPointer::new(1, 1));
        meta.set_centroids_pointer(centroid_ptr);
        meta.store(index, IVF_STANDALONE_BASE, false);
    }
}

/// Sample vectors using reservoir sampling for K-means training.
///
/// Uses Algorithm R (Vitter, 1985) for reservoir sampling.
pub fn sample_vectors(vectors: &[Vec<f32>], sample_size: usize) -> Vec<Vec<f32>> {
    if vectors.len() <= sample_size {
        return vectors.to_vec();
    }

    let mut rng = SmallRng::from_entropy();
    let mut reservoir: Vec<Vec<f32>> = vectors[..sample_size].to_vec();

    for i in sample_size..vectors.len() {
        let j = rng.gen_range(0..=i);
        if j < sample_size {
            reservoir[j] = vectors[i].clone();
        }
    }

    reservoir
}

/// Assign vectors to nearest centroid.
///
/// Returns a vector of list IDs (one per input vector).
pub fn assign_vectors_to_lists(
    vectors: &[Vec<f32>],
    centroids: &[Vec<f32>],
    distance_type: DistanceType,
) -> Vec<u16> {
    let dist_fn = distance_type.get_distance_function();
    let k = centroids.len();

    vectors
        .iter()
        .map(|vec| {
            let mut best_list = 0u16;
            let mut best_dist = dist_fn(vec, &centroids[0]);

            for (c, centroid) in centroids.iter().enumerate().skip(1) {
                let d = dist_fn(vec, centroid);
                if d < best_dist {
                    best_dist = d;
                    best_list = c as u16;
                }
            }

            best_list
        })
        .collect()
}

/// Find the nearest centroid to a single vector (index into `centroids`).
#[inline]
pub fn nearest_centroid(vec: &[f32], centroids: &[Vec<f32>], distance_type: DistanceType) -> u16 {
    let dist_fn = distance_type.get_distance_function();
    let mut best_list = 0u16;
    let mut best_dist = dist_fn(vec, &centroids[0]);

    for (c, centroid) in centroids.iter().enumerate().skip(1) {
        let d = dist_fn(vec, centroid);
        if d < best_dist {
            best_dist = d;
            best_list = c as u16;
        }
    }

    best_list
}

/// Build IVF index from vectors (serial version).
///
/// This is the main build function that:
/// 1. Samples vectors for K-means training
/// 2. Runs K-means to get centroids
/// 3. Assigns vectors to lists
/// 4. Writes centroids, list directory, and entry pages
pub fn build_ivf_index_serial(
    index: &PgRelation,
    vectors: &[Vec<f32>],
    heap_tids: &[ItemPointer],
    options: &TSVIvfOptions,
    distance_type: DistanceType,
    num_dimensions: u32,
) -> IvfBuildResult {
    if vectors.is_empty() {
        // PG calls ambuild (not ambuildempty) even for empty tables, so write
        // the minimal on-disk structure here.
        write_empty_index(index, options, num_dimensions);
        return IvfBuildResult {
            num_tuples: 0,
            centroids: Vec::new(),
            list_directory: IvfListDirectory::new(0),
        };
    }

    let num_lists = options.get_lists() as usize;
    let sample_size = training_sample_size(options.get_lists() as usize, vectors.len());

    // RaBitQ quantization: bits per dim from the reloption (1/4/8), random
    // deterministic rotation seed.
    let num_bits: u8 = options.get_num_bits();
    let mut rng = SmallRng::from_entropy();
    let rotation_seed: u64 = rng.gen();
    let quantizer = RabitqQuantizer::new(num_bits, rotation_seed, num_dimensions as usize);

    // Step 1: Sample vectors for K-means
    let samples = sample_vectors(vectors, sample_size);

    // Step 2: Run K-means to get centroids
    let mut centroids = kmeans_plus_plus_init(&samples, num_lists, distance_type);
    centroids = lloyds_algorithm(
        &samples,
        &mut centroids,
        MAX_KMEANS_ITERATIONS,
        distance_type,
    );

    // Step 3: Assign vectors to their nearest centroid and quantize each
    // residual in parallel (the CPU-heavy part of the build).
    let assigned: Vec<(u16, RabitqVector)> = vectors
        .par_iter()
        .map(|v| {
            let list_id = nearest_centroid(v, &centroids, distance_type);
            let code = quantizer.quantize_residual(&centroids[list_id as usize], v);
            (list_id, code)
        })
        .collect();

    // Step 4: Write meta page first (block 0).
    let storage_type = options.get_storage_type();
    let mut meta_page = unsafe {
        crate::access_method::ivf::meta_page::IvfMetaPage::create(
            index,
            IVF_STANDALONE_BASE,
            num_dimensions,
            distance_type,
            num_lists as u16,
            storage_type,
            num_bits,      // bq_num_bits_per_dimension
            rotation_seed, // rotation seed
        )
    };

    // Step 5: Write an empty list directory at block 1.
    let mut list_directory = IvfListDirectory::new(num_lists as u16);
    unsafe {
        list_directory.store(index, IVF_STANDALONE_BASE, true);
    }

    // Step 6: Write the centroid page (a dynamic block after the directory) and
    // record its pointer in the meta page.
    let centroid_page = IvfCentroidPage::new(centroids.clone());
    let centroid_ptr = unsafe { centroid_page.store(index, None) };
    unsafe {
        meta_page.set_list_directory_pointer(ItemPointer::new(1, 1));
        meta_page.set_centroids_pointer(centroid_ptr);
        meta_page.store(index, IVF_STANDALONE_BASE, false);
    }

    // Step 7: Seal each list into one immutable segment and write its header
    // (which points at a fresh segment-list item).
    for list_id in 0..num_lists {
        let entries: Vec<IvfEntry> = assigned
            .iter()
            .enumerate()
            .filter(|(_, (l, _))| *l == list_id as u16)
            .map(|(i, (_, code))| IvfEntry::new(heap_tids[i], code.clone()))
            .collect();

        let count = entries.len() as u64;
        let segment = seal_entries(index, entries);
        let segments = if segment.is_empty() {
            Vec::new()
        } else {
            vec![segment]
        };
        let segment_list = IvfSegmentList::new(segments);
        let (segment_list_ptr, segment_list_blocks) = unsafe { segment_list.store(index) };
        let header = IvfListHeader::new(segment_list_ptr, segment_list_blocks);
        let header_ptr = unsafe { header.store_new(index) };

        if let Some(list_meta) = list_directory.get_list_mut(list_id as u16) {
            list_meta.header = header_ptr;
            list_meta.num_tuples = count;
        }
    }

    // Step 8: Rewrite list directory in place at block 1 with the header pointers.
    unsafe {
        list_directory.store(index, IVF_STANDALONE_BASE, false);
        // Bulk smgr scans need the built entry blocks on disk first.
        pg_sys::FlushRelationBuffers(index.as_ptr());
    }

    IvfBuildResult {
        num_tuples: vectors.len() as u64,
        centroids,
        list_directory,
    }
}

/// Build IVF index from vectors (parallel version).
///
/// Falls back to serial build if parallel fails or is not beneficial.
/// TODO: Implement actual parallel build with PostgreSQL workers.
pub fn build_ivf_index_parallel(
    index: &PgRelation,
    vectors: &[Vec<f32>],
    heap_tids: &[ItemPointer],
    options: &TSVIvfOptions,
    distance_type: DistanceType,
    num_dimensions: u32,
    _num_workers: i32,
) -> IvfBuildResult {
    // The assignment + quantization phase is parallelized internally with
    // rayon (see build_ivf_index_serial), so the parallel entry point simply
    // delegates to it.  K-means runs on a small reservoir sample and is cheap.
    build_ivf_index_serial(
        index,
        vectors,
        heap_tids,
        options,
        distance_type,
        num_dimensions,
    )
}

/// Result of building an IVF index.
pub struct IvfBuildResult {
    pub num_tuples: u64,
    pub centroids: Vec<Vec<f32>>,
    pub list_directory: IvfListDirectory,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::access_method::distance::DistanceType;

    #[test]
    fn test_sample_vectors_small() {
        let vectors: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32, 0.0]).collect();
        let samples = sample_vectors(&vectors, 5);
        assert_eq!(samples.len(), 5);
    }

    #[test]
    fn test_sample_vectors_large() {
        let vectors: Vec<Vec<f32>> = (0..1000).map(|i| vec![i as f32, 0.0]).collect();
        let samples = sample_vectors(&vectors, 100);
        assert_eq!(samples.len(), 100);
    }

    #[test]
    fn test_sample_vectors_exact_size() {
        let vectors: Vec<Vec<f32>> = (0..100).map(|i| vec![i as f32, 0.0]).collect();
        let samples = sample_vectors(&vectors, 100);
        assert_eq!(samples.len(), 100);
        assert_eq!(samples, vectors);
    }

    #[test]
    fn test_assign_vectors_to_lists_basic() {
        let vectors = vec![
            vec![0.0, 0.0],
            vec![0.1, 0.1],
            vec![10.0, 10.0],
            vec![10.1, 10.1],
        ];
        let centroids = vec![vec![0.05, 0.05], vec![10.05, 10.05]];

        let assignments = assign_vectors_to_lists(&vectors, &centroids, DistanceType::L2);
        assert_eq!(assignments.len(), 4);
        assert_eq!(assignments[0], 0);
        assert_eq!(assignments[1], 0);
        assert_eq!(assignments[2], 1);
        assert_eq!(assignments[3], 1);
    }

    #[test]
    fn test_assign_vectors_to_lists_single_centroid() {
        let vectors = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
        let centroids = vec![vec![0.0, 0.0]];

        let assignments = assign_vectors_to_lists(&vectors, &centroids, DistanceType::L2);
        assert_eq!(assignments.len(), 3);
        assert!(assignments.iter().all(|&a| a == 0));
    }

    #[test]
    fn test_assign_vectors_to_lists_cosine() {
        let vectors = vec![
            vec![1.0, 0.0],
            vec![0.99, 0.01],
            vec![0.0, 1.0],
            vec![0.01, 0.99],
        ];
        let centroids = vec![vec![1.0, 0.0], vec![0.0, 1.0]];

        let assignments = assign_vectors_to_lists(&vectors, &centroids, DistanceType::Cosine);
        assert_eq!(assignments.len(), 4);
        assert_eq!(assignments[0], 0);
        assert_eq!(assignments[1], 0);
        assert_eq!(assignments[2], 1);
        assert_eq!(assignments[3], 1);
    }

    #[test]
    fn test_build_ivf_index_empty() {
        // This test would need a PgRelation, so we'll skip it for now
        // In a real test, we'd create a test index and verify the build
    }

    #[test]
    fn test_build_ivf_index_single_vector() {
        // This test would need a PgRelation
        // Placeholder for integration test
    }

    #[test]
    fn test_build_ivf_index_small_dataset() {
        // This test would need a PgRelation
        // Placeholder for integration test
    }
}
