//! IVF index build implementation.
//!
//! Implements serial and parallel build pipelines for IVF indexes.

use pgrx::*;
use pg_sys::{FunctionCall0Coll, InvalidOid};
use pgrx::pg_sys::index_getprocinfo;
use rand::prelude::*;
use rand::rngs::SmallRng;

use crate::access_method::build::{training_budget_bytes, MAX_DIMENSION};
use crate::access_method::distance::{preprocess_cosine, DistanceType};
use crate::access_method::ivf::centroid::{
    kmeans_plus_plus_init, kmeans_plus_plus_init_from, lloyds_algorithm, lloyds_algorithm_from,
    reservoir_ram_budget, training_sample_size,
};
use crate::access_method::ivf::centroid_page::IvfCentroidPage;
use crate::access_method::ivf::entry::{
    in_memory_entry_bytes, max_entries_for_segment_cap, seal_entries, IvfEntry,
};
use crate::access_method::ivf::list_directory::IvfListDirectory;
use crate::access_method::ivf::meta_page::{IvfMetaPage, IVF_STANDALONE_BASE};
use crate::access_method::ivf::options::TSVIvfOptions;
use crate::access_method::ivf::sample::{Reservoir, Sample, VectorSource};
use crate::access_method::ivf::segment::{IvfListHeader, IvfSegment, IvfSegmentList};
use crate::access_method::pg_vector::{
    validate_typmod_dimension, validate_vector_slice, PgVectorInternal,
};
use crate::access_method::quantization::rabitq::{RabitqQuantizer, RabitqVector};
use crate::access_method::storage::StorageType;
use crate::util::buffer::with_buffer_access_strategy;
use crate::util::page::flush_block_range;
use crate::util::ItemPointer;
use rayon::prelude::*;

/// Maximum iterations for Lloyd's algorithm
const MAX_KMEANS_ITERATIONS: usize = 100;

/// Hard upper bound on the entries a single sealed segment holds.
const MAX_SEGMENT_ENTRIES: usize = 10_000;

/// Minimum global Pass-2 byte budget (256 KiB floor even under tiny test
/// `maintenance_work_mem` settings so individual segments still batch rows).
const MIN_PASS2_BUDGET_BYTES: usize = 256 * 1024;

/// Report (and accept) a training run that found fewer distinct centroids than
/// the index asked for.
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
struct SampleState {
    reservoir: Reservoir,
    nrows: u64,
    dim: usize,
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

/// Training-sample capacity.
fn sample_capacity(requested: Option<usize>, lists: usize) -> usize {
    let adaptive = training_sample_size(lists, usize::MAX);
    match requested {
        Some(explicit) => explicit.clamp(1, crate::access_method::ivf::centroid::MAX_SAMPLE_SIZE),
        None => adaptive,
    }
}

/// Build state for the second heap pass: per-list entry buffers bounded by BOTH
/// a per-segment serialized-byte ceiling (`<= 4 MiB` / `<= 10_000` rows) AND a
/// strict global byte budget (`<= 0.5 * maintenance_work_mem`, `AV-27a`).
struct AssignState {
    centroids: Vec<Vec<f32>>,
    quantizer: RabitqQuantizer,
    dim: usize,
    distance_type: DistanceType,
    index: pg_sys::Relation,
    list_buffers: Vec<Vec<IvfEntry>>,
    segments: Vec<Vec<IvfSegment>>,
    /// Per-list ceiling so no single sealed segment exceeds `MAX_SOA_SEGMENT_BYTES`.
    per_list_cap: usize,
    /// Per-entry heap byte cost (includes Vec capacity + padded RaBitQ code).
    entry_bytes: usize,
    /// Total bytes currently buffered across all `list_buffers`.
    buffered_bytes: usize,
    /// Global Pass-2 memory cap (`0.5 * maintenance_work_mem`).
    max_buffered_bytes: usize,
    /// Reused buffer for Cosine normalization in `assign_callback`.
    scratch: Vec<f32>,
}

impl AssignState {
    fn new(
        centroids: Vec<Vec<f32>>,
        quantizer: RabitqQuantizer,
        dim: usize,
        num_bits: u8,
        distance_type: DistanceType,
        index: pg_sys::Relation,
    ) -> Self {
        let num_lists = centroids.len();
        let entry_bytes = in_memory_entry_bytes(num_bits, dim);
        let per_list_cap = max_entries_for_segment_cap(num_bits, dim, MAX_SEGMENT_ENTRIES);
        let max_buffered_bytes = training_budget_bytes().max(MIN_PASS2_BUDGET_BYTES);
        Self {
            centroids,
            quantizer,
            dim,
            distance_type,
            index,
            list_buffers: (0..num_lists).map(|_| Vec::new()).collect(),
            segments: (0..num_lists).map(|_| Vec::new()).collect(),
            per_list_cap,
            entry_bytes,
            buffered_bytes: 0,
            max_buffered_bytes,
            scratch: Vec::with_capacity(dim),
        }
    }

    unsafe fn flush_list(&mut self, list_id: usize) {
        let entries = std::mem::take(&mut self.list_buffers[list_id]);
        if entries.is_empty() {
            return;
        }
        let freed = entries.len().saturating_mul(self.entry_bytes);
        self.buffered_bytes = self.buffered_bytes.saturating_sub(freed);
        let segment = seal_entries(&PgRelation::from_pg(self.index), entries);
        if !segment.is_empty() {
            self.segments[list_id].push(segment);
        }
    }

    unsafe fn push_entry(&mut self, list_id: usize, entry: IvfEntry) {
        self.list_buffers[list_id].push(entry);
        self.buffered_bytes = self.buffered_bytes.saturating_add(self.entry_bytes);

        if self.list_buffers[list_id].len() >= self.per_list_cap {
            self.flush_list(list_id);
        }

        // Global Pass-2 memory cap (`AV-27a`): evict the largest list buffer
        // whenever total buffered bytes cross `max_buffered_bytes`.  `std::mem::take`
        // leaves a 0-capacity Vec behind, so sparse lists consume zero heap.
        while self.buffered_bytes > self.max_buffered_bytes {
            let Some((largest_id, largest_len)) = self
                .list_buffers
                .iter()
                .enumerate()
                .map(|(i, b)| (i, b.len()))
                .max_by_key(|&(_, len)| len)
            else {
                break;
            };
            if largest_len == 0 {
                self.buffered_bytes = 0;
                break;
            }
            self.flush_list(largest_id);
        }
    }
}

/// IVF opclass support function 1 returns the distance type (see `ivf_validate`).
const IVF_DISTANCE_TYPE_PROC: u16 = 1;

/// The distance metric this index was created for, taken from the operator
/// class's support function 1 (same mechanism as agentvec/diskann). The build
/// must honor the opclass (L2 / cosine / inner product) rather than assume L2,
/// otherwise the cosine normalization in the sampling/assign callbacks is
/// skipped and the meta page records the wrong metric.
fn index_distance_type(indexrel: pg_sys::Relation) -> DistanceType {
    unsafe {
        let fmgr_info = index_getprocinfo(indexrel, 1, IVF_DISTANCE_TYPE_PROC);
        if fmgr_info.is_null() {
            error!("ivf: no distance type function found for index");
        }
        let result = FunctionCall0Coll(fmgr_info, InvalidOid).value() as u16;
        DistanceType::from_u16(result)
    }
}

/// Build a new IVF index (streaming two-pass version).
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
    let options = TSVIvfOptions::from_relation(&index_rel);
    let distance_type = index_distance_type(index);

    let atttypmod = index_rel
        .tuple_desc()
        .get(0)
        .map(|attr| attr.atttypmod)
        .unwrap_or(-1);
    let num_dimensions = validate_typmod_dimension(atttypmod, MAX_DIMENSION as usize, "ivf");

    let num_lists = options.get_lists() as usize;
    let num_bits: u8 = options.get_num_bits();

    // ---- Pass 1: reservoir-sample the heap (bounded memory, deducting k-means working arrays). ----
    let rotation_seed: u64 = SmallRng::from_entropy().gen();
    let capacity = sample_capacity(options.get_sample_size(), num_lists);
    let ram_budget =
        reservoir_ram_budget(training_budget_bytes(), num_lists, num_dimensions, capacity);
    let mut sample_state = SampleState {
        reservoir: Reservoir::new(num_dimensions, capacity, ram_budget, rotation_seed),
        nrows: 0,
        dim: num_dimensions,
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
        write_empty_index(&index_rel, &options, num_dimensions as u32, distance_type);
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
    drop(sample);
    let num_lists = centroids.len();
    note_effective_lists(options.get_lists() as usize, num_lists);

    // ---- Write meta + empty directory + centroid page + Pass 2 under BAS_BULKWRITE. ----
    let num_tuples = with_buffer_access_strategy(
        pg_sys::BufferAccessStrategyType::BAS_BULKWRITE,
        || unsafe {
            let storage_type = options.get_storage_type();
            let mut meta_page = IvfMetaPage::create(
                &index_rel,
                IVF_STANDALONE_BASE,
                num_dimensions as u32,
                distance_type,
                num_lists as u16,
                storage_type,
                num_bits,
                rotation_seed,
            );
            let mut list_directory = IvfListDirectory::new(num_lists as u16);
            list_directory.store(&index_rel, IVF_STANDALONE_BASE, true);
            let centroid_page = IvfCentroidPage::new(centroids.clone());
            let centroid_ptr = centroid_page.store(&index_rel, None);
            meta_page.set_list_directory_pointer(ItemPointer::new(1, 1));
            meta_page.set_centroids_pointer(centroid_ptr);
            meta_page.store(&index_rel, IVF_STANDALONE_BASE, false);

            let mut assign_state = AssignState::new(
                centroids,
                quantizer,
                num_dimensions,
                num_bits,
                distance_type,
                index_rel.as_ptr(),
            );
            pg_sys::IndexBuildHeapScan(
                heap_rel.as_ptr(),
                index_rel.as_ptr(),
                index_info,
                Some(assign_callback),
                &mut assign_state,
            );

            let mut num_tuples = 0u64;
            for list_id in 0..num_lists {
                assign_state.flush_list(list_id);
                let count: u64 = assign_state.segments[list_id]
                    .iter()
                    .map(|s| s.num_entries)
                    .sum();
                num_tuples += count;

                let segment_list =
                    IvfSegmentList::new(std::mem::take(&mut assign_state.segments[list_id]));
                let (segment_list_ptr, segment_list_blocks) = segment_list.store(&index_rel);
                let header = IvfListHeader::new(segment_list_ptr, segment_list_blocks);
                let header_ptr = header.store_new(&index_rel);
                if let Some(list_meta) = list_directory.get_list_mut(list_id as u16) {
                    list_meta.header = header_ptr;
                    list_meta.num_tuples = count;
                }
            }

            list_directory.store(&index_rel, IVF_STANDALONE_BASE, false);
            pg_sys::FlushRelationBuffers(index_rel.as_ptr());
            num_tuples
        },
    );

    let mut pg_result = unsafe { PgBox::<pg_sys::IndexBuildResult>::alloc0() };
    pg_result.heap_tuples = reltuples;
    pg_result.index_tuples = num_tuples as f64;
    pg_result.into_pg()
}

/// Streaming two-pass build into an EMBEDDED region at `base` (AgentVec's bulk
/// `ambuild` path).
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

    let atttypmod = index_rel
        .tuple_desc()
        .get(0)
        .map(|a| a.atttypmod)
        .unwrap_or(-1);
    let dim = validate_typmod_dimension(
        atttypmod,
        crate::access_method::hnswsq::types::MAX_DIM,
        "agentvec",
    );
    let rotation_seed: u64 = SmallRng::from_entropy().gen();
    let capacity = sample_capacity(sample_size, num_lists);
    let ram_budget = reservoir_ram_budget(training_budget_bytes(), num_lists, dim, capacity);
    let mut sample_state = SampleState {
        reservoir: Reservoir::new(dim, capacity, ram_budget, rotation_seed),
        nrows: 0,
        dim,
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
    let quantizer = RabitqQuantizer::new(num_bits, rotation_seed, dim);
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
    let num_lists = centroids.len();
    note_effective_lists(requested_lists, num_lists);

    // ---- Write embedded region under BAS_BULKWRITE + targeted range flush (`AV-29c`). ----
    let (num_tuples, out_centroids, list_directory_ptr) = with_buffer_access_strategy(
        pg_sys::BufferAccessStrategyType::BAS_BULKWRITE,
        || unsafe {
            let mut meta_page = IvfMetaPage::create(
                &index_rel,
                base,
                dim as u32,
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

            let mut assign_state = AssignState::new(
                centroids,
                quantizer,
                dim,
                num_bits,
                distance_type,
                index_rel.as_ptr(),
            );
            pg_sys::IndexBuildHeapScan(
                heap_rel.as_ptr(),
                index_rel.as_ptr(),
                index_info,
                Some(assign_callback),
                &mut assign_state,
            );

            let mut num_tuples = 0u64;
            for list_id in 0..num_lists {
                assign_state.flush_list(list_id);
                let count: u64 = assign_state.segments[list_id]
                    .iter()
                    .map(|s| s.num_entries)
                    .sum();
                num_tuples += count;

                let segment_list =
                    IvfSegmentList::new(std::mem::take(&mut assign_state.segments[list_id]));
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

            let end_block = pg_sys::RelationGetNumberOfBlocksInFork(
                index_rel.as_ptr(),
                pg_sys::ForkNumber::MAIN_FORKNUM,
            );
            flush_block_range(&index_rel, base, end_block.saturating_sub(base));

            (num_tuples, assign_state.centroids, list_directory_ptr)
        },
    );

    (
        reltuples,
        num_tuples as f64,
        out_centroids,
        list_directory_ptr,
    )
}

/// Pass-1 callback: reservoir sampling (Algorithm R) with input validation.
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

    let datum = *values;
    let detoasted = pg_sys::pg_detoast_datum_copy(datum.cast_mut_ptr());
    let pg_vec_internal = detoasted.cast::<PgVectorInternal>();
    let vec_slice = unsafe { (*pg_vec_internal).to_slice() };
    if vec_slice.len() != sample_state.dim || vec_slice.iter().any(|v| !v.is_finite()) {
        let len = vec_slice.len();
        pg_sys::pfree(detoasted.cast());
        if len != sample_state.dim {
            pgrx::ereport!(
                ERROR,
                pgrx::pg_sys::errcodes::PgSqlErrorCode::ERRCODE_DATA_EXCEPTION,
                format!("ivf: expected {} dimensions, got {len}", sample_state.dim)
            );
        }
        pgrx::ereport!(
            ERROR,
            pgrx::pg_sys::errcodes::PgSqlErrorCode::ERRCODE_DATA_EXCEPTION,
            "ivf: vector coordinates must be finite (NaN/Infinity not allowed)"
        );
    }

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

/// Pass-2 callback: assign to nearest centroid, quantize residual, and buffer
/// with global byte-budgeted eviction (`AV-27a`).
#[pg_guard]
unsafe extern "C-unwind" fn assign_callback(
    _index: pg_sys::Relation,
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

    let datum = *values;
    let detoasted = pg_sys::pg_detoast_datum_copy(datum.cast_mut_ptr());
    let pg_vec_internal = detoasted.cast::<PgVectorInternal>();
    let vec_slice = unsafe { (*pg_vec_internal).to_slice() };
    if vec_slice.len() != assign_state.dim || vec_slice.iter().any(|v| !v.is_finite()) {
        pg_sys::pfree(detoasted.cast());
        validate_vector_slice(&[f32::NAN], assign_state.dim, "ivf");
    }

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
    assign_state.push_entry(list_id, entry);
}

/// Build an empty IVF index (for CREATE INDEX on empty table).
#[pg_guard]
pub extern "C-unwind" fn ambuildempty(index: pg_sys::Relation) {
    unsafe {
        let index_rel = PgRelation::from_pg(index);
        let options = TSVIvfOptions::from_relation(&index_rel);
        let distance_type = index_distance_type(index);
        let atttypmod = index_rel
            .tuple_desc()
            .get(0)
            .map(|attr| attr.atttypmod)
            .unwrap_or(-1);
        let num_dimensions = validate_typmod_dimension(atttypmod, MAX_DIMENSION as usize, "ivf");
        write_empty_index(&index_rel, &options, num_dimensions as u32, distance_type);
    }
}

/// Write the minimal IVF on-disk structure.
fn write_empty_index(
    index: &PgRelation,
    options: &TSVIvfOptions,
    num_dimensions: u32,
    distance_type: DistanceType,
) {
    let num_lists = options.get_lists() as usize;
    let mut rng = SmallRng::from_entropy();
    let rotation_seed: u64 = rng.gen();

    let mut meta = unsafe {
        IvfMetaPage::create(
            index,
            IVF_STANDALONE_BASE,
            num_dimensions,
            distance_type,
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
pub fn assign_vectors_to_lists(
    vectors: &[Vec<f32>],
    centroids: &[Vec<f32>],
    distance_type: DistanceType,
) -> Vec<u16> {
    let dist_fn = distance_type.get_distance_function();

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
pub fn build_ivf_index_serial(
    index: &PgRelation,
    vectors: &[Vec<f32>],
    heap_tids: &[ItemPointer],
    options: &TSVIvfOptions,
    distance_type: DistanceType,
    num_dimensions: u32,
) -> IvfBuildResult {
    if vectors.is_empty() {
        write_empty_index(index, options, num_dimensions, distance_type);
        return IvfBuildResult {
            num_tuples: 0,
            centroids: Vec::new(),
            list_directory: IvfListDirectory::new(0),
        };
    }

    let num_lists = options.get_lists() as usize;
    let sample_size = training_sample_size(options.get_lists() as usize, vectors.len());

    let num_bits: u8 = options.get_num_bits();
    let mut rng = SmallRng::from_entropy();
    let rotation_seed: u64 = rng.gen();
    let quantizer = RabitqQuantizer::new(num_bits, rotation_seed, num_dimensions as usize);

    let samples = sample_vectors(vectors, sample_size);
    let mut centroids = kmeans_plus_plus_init(&samples, num_lists, distance_type);
    centroids = lloyds_algorithm(
        &samples,
        &mut centroids,
        MAX_KMEANS_ITERATIONS,
        distance_type,
    );
    let num_lists = centroids.len();

    let assigned: Vec<(u16, RabitqVector)> = vectors
        .par_iter()
        .map(|v| {
            let list_id = nearest_centroid(v, &centroids, distance_type);
            let code = quantizer.quantize_residual(&centroids[list_id as usize], v);
            (list_id, code)
        })
        .collect();

    let storage_type = options.get_storage_type();
    let mut meta_page = unsafe {
        crate::access_method::ivf::meta_page::IvfMetaPage::create(
            index,
            IVF_STANDALONE_BASE,
            num_dimensions,
            distance_type,
            num_lists as u16,
            storage_type,
            num_bits,
            rotation_seed,
        )
    };

    let mut list_directory = IvfListDirectory::new(num_lists as u16);
    unsafe {
        list_directory.store(index, IVF_STANDALONE_BASE, true);
    }

    let centroid_page = IvfCentroidPage::new(centroids.clone());
    let centroid_ptr = unsafe { centroid_page.store(index, None) };
    unsafe {
        meta_page.set_list_directory_pointer(ItemPointer::new(1, 1));
        meta_page.set_centroids_pointer(centroid_ptr);
        meta_page.store(index, IVF_STANDALONE_BASE, false);
    }

    // Bucket the assigned vectors into per-list entry buffers in one O(V) pass,
    // moving each code (no clone). The previous shape re-scanned all of
    // `assigned` for every list — O(V x L) with a fresh filter/collect per list —
    // which dominates build time at millions of vectors x thousands of lists.
    let mut list_entries: Vec<Vec<IvfEntry>> = vec![Vec::new(); num_lists];
    for (i, (list_id, code)) in assigned.into_iter().enumerate() {
        list_entries[list_id as usize].push(IvfEntry::new(heap_tids[i], code));
    }

    for list_id in 0..num_lists {
        let entries = std::mem::take(&mut list_entries[list_id]);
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

    unsafe {
        list_directory.store(index, IVF_STANDALONE_BASE, false);
        pg_sys::FlushRelationBuffers(index.as_ptr());
    }

    IvfBuildResult {
        num_tuples: vectors.len() as u64,
        centroids,
        list_directory,
    }
}

/// Build IVF index from vectors (parallel version).
pub fn build_ivf_index_parallel(
    index: &PgRelation,
    vectors: &[Vec<f32>],
    heap_tids: &[ItemPointer],
    options: &TSVIvfOptions,
    distance_type: DistanceType,
    num_dimensions: u32,
    _num_workers: i32,
) -> IvfBuildResult {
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
}
