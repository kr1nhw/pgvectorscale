//! IVF index scan implementation.
//!
//! Implements the scan callbacks for the IVF access method:
//! - ambeginscan: Initialize scan state
//! - amrescan: Reset scan state with new parameters
//! - amgettuple: Return next matching tuple
//! - amendscan: Clean up scan state

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use pgrx::*;

use crate::access_method::distance::DistanceType;
use crate::access_method::ivf::centroid_page::IvfCentroidPage;
use crate::access_method::ivf::entry::IvfEntryReader;
use crate::access_method::ivf::list_directory::IvfListDirectory;
use crate::access_method::ivf::meta_page::{IvfMetaPage, IVF_STANDALONE_BASE};
use crate::access_method::ivf::options::{IVF_PROBES, IVF_TOP_K};
use crate::access_method::ivf::segment::{IvfListHeader, IvfSegmentList};
use crate::access_method::ivf::simd::find_probe_lists;
use crate::access_method::pg_vector::{validate_vector_slice, PgVectorInternal};
use crate::access_method::quantization::rabitq::{RabitqFastScan, RabitqQuantizer};
use crate::util::buffer::AdvisoryLockGuard;
use crate::util::ItemPointer;

/// A (distance, heap tid) candidate pair ordered by distance, used as the
/// element type of the bounded top-k max-heap.
#[derive(PartialEq)]
struct DistTid {
    dist: f32,
    tid: ItemPointer,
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

/// Scan state for IVF index scans
pub struct IvfScanState {
    /// Query vector (pre-processed, e.g. normalized for cosine)
    pub query: Vec<f32>,
    /// True when a valid non-NULL query vector was provided
    pub has_query: bool,
    /// Number of probes (lists to scan)
    pub probes: usize,
    /// Search results as (distance, heap_tid) pairs, sorted by distance
    pub results: Vec<(f32, ItemPointer)>,
    /// Current position in results
    pub result_index: usize,
    /// Whether results have been computed
    pub results_computed: bool,
    /// Preallocated 1-slot ORDER BY buffers reused across tuples
    pub orderbyvals: *mut pg_sys::Datum,
    pub orderbynulls: *mut bool,
}

impl IvfScanState {
    pub unsafe fn new() -> Self {
        let orderbyvals =
            pg_sys::palloc0(std::mem::size_of::<pg_sys::Datum>()) as *mut pg_sys::Datum;
        let orderbynulls = pg_sys::palloc0(std::mem::size_of::<bool>()) as *mut bool;
        Self {
            query: Vec::new(),
            has_query: false,
            probes: 10,
            results: Vec::new(),
            result_index: 0,
            results_computed: false,
            orderbyvals,
            orderbynulls,
        }
    }
}

/// Extract and validate a query vector from a `vector` datum, normalizing for cosine.
fn extract_query_vector(
    datum: pg_sys::Datum,
    expected_dim: usize,
    distance_type: DistanceType,
) -> Vec<f32> {
    unsafe {
        let detoasted = pg_sys::pg_detoast_datum_copy(datum.cast_mut_ptr());
        let pg_vec = detoasted.cast::<PgVectorInternal>();
        let vec = (*pg_vec).to_slice().to_vec();
        pg_sys::pfree(detoasted.cast());
        validate_vector_slice(&vec, expected_dim, "ivf");

        let mut vec = vec;
        if distance_type == DistanceType::Cosine {
            crate::access_method::distance::preprocess_cosine(&mut vec);
        }
        vec
    }
}

/// Visit every estimated candidate of one IVF payload — the standalone AM's
/// whole index, or an embedded AgentVec WARM/COLD segment at `meta`'s base.
#[allow(clippy::too_many_arguments)]
pub unsafe fn for_each_candidate(
    index: &PgRelation,
    meta: &IvfMetaPage,
    centroid_page: &IvfCentroidPage,
    list_directory: &IvfListDirectory,
    query: &[f32],
    nearest: &[usize],
    bound_sigma: f32,
    mut push: impl FnMut(f32, ItemPointer) -> bool,
) {
    let num_bits = meta.get_bq_num_bits_per_dimension();
    let rotation_seed = meta.get_rotation_seed();
    let distance_type = meta.get_distance_type();
    let quantizer =
        RabitqQuantizer::new(num_bits, rotation_seed, meta.get_num_dimensions() as usize);
    let mut reader = IvfEntryReader::new(index);
    let ip_rq = (distance_type == DistanceType::InnerProduct)
        .then(|| quantizer.rotate_query_residual(&[], query));
    let ip_fastscan = ip_rq
        .as_ref()
        .map(|rq| RabitqFastScan::new_with_sigma(rq, num_bits, quantizer.dim(), bound_sigma));
    let metric_scale: f32 = if distance_type == DistanceType::Cosine {
        0.5
    } else {
        1.0
    };
    let mut worst = f32::INFINITY;
    for &list_id in nearest {
        if let Some(list_meta) = list_directory.get_list(list_id as u16) {
            if !list_meta.header.is_valid() {
                continue;
            }
            let header = IvfListHeader::load(index, list_meta.header);
            let segment_list = IvfSegmentList::load(index, header.segment_list);
            if segment_list.segments.is_empty() && header.active.is_none() {
                continue;
            }
            let centroid = &centroid_page.centroids[list_id as usize];
            let neg_cq: f32 = if distance_type == DistanceType::InnerProduct {
                -centroid
                    .iter()
                    .zip(query.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
            } else {
                0.0
            };
            let list_rq = (distance_type != DistanceType::InnerProduct)
                .then(|| quantizer.rotate_query_residual(centroid, query));
            let list_fastscan = list_rq.as_ref().map(|rq| {
                RabitqFastScan::new_with_sigma(rq, num_bits, quantizer.dim(), bound_sigma)
            });
            let rq = ip_rq.as_ref().or(list_rq.as_ref()).unwrap();
            let fastscan = ip_fastscan.as_ref().or(list_fastscan.as_ref()).unwrap();
            for segment in &segment_list.segments {
                if segment.start_page == pg_sys::InvalidBlockNumber || segment.num_blocks == 0 {
                    continue;
                }
                reader.for_each_slice(segment.start_page, segment.num_blocks, |view| {
                    if num_bits == 1 {
                        let mut sums = [0u32; 32];
                        let mut dists = [0f32; 32];
                        for batch in 0..view.num_batches() {
                            fastscan.sum_batch(view.code_batch(batch), &mut sums);
                            let base = batch * 32;
                            let count = (view.len() - base).min(32);
                            let (min, already_scaled) = if distance_type
                                == DistanceType::InnerProduct
                            {
                                (
                                    unsafe {
                                        fastscan.estimate_batch_ip_raw(
                                            &sums[..count],
                                            view.scales_ptr(base),
                                            view.margin_factors_ptr(base),
                                            neg_cq,
                                            &mut dists[..count],
                                            count,
                                        )
                                    },
                                    true,
                                )
                            } else {
                                (
                                    metric_scale
                                        * unsafe {
                                            fastscan.estimate_batch_raw(
                                                &sums[..count],
                                                view.scales_ptr(base),
                                                view.sums_ptr(base),
                                                view.margin_factors_ptr(base),
                                                &mut dists[..count],
                                                count,
                                            )
                                        },
                                    false,
                                )
                            };
                            if min >= worst {
                                continue;
                            }
                            for r in 0..count {
                                let d = if already_scaled {
                                    dists[r]
                                } else {
                                    dists[r] * metric_scale
                                };
                                if !push(d, view.tid(base + r)) {
                                    worst = worst.min(d);
                                }
                            }
                        }
                    } else if num_bits == 2 {
                        let mut sums0 = [0u32; 32];
                        let mut sums1 = [0u32; 32];
                        let mut dists = [0f32; 32];
                        for batch in 0..view.num_batches() {
                            fastscan.sum_batch(view.code_batch_plane0(batch), &mut sums0);
                            fastscan.sum_batch(view.code_batch_plane1(batch), &mut sums1);
                            let base = batch * 32;
                            let count = (view.len() - base).min(32);
                            let mut scales = [0f32; 32];
                            let mut mfs = [0f32; 32];
                            view.copy_scales(base, &mut scales[..count]);
                            view.copy_margin_factors(base, &mut mfs[..count]);
                            let (min, already_scaled) = if distance_type
                                == DistanceType::InnerProduct
                            {
                                (
                                    fastscan.estimate_batch_ip_2bit(
                                        &sums0[..count],
                                        &sums1[..count],
                                        &scales[..count],
                                        &mfs[..count],
                                        neg_cq,
                                        &mut dists[..count],
                                        count,
                                    ),
                                    true,
                                )
                            } else {
                                let mut sx2s = [0f32; 32];
                                view.copy_sums(base, &mut sx2s[..count]);
                                fastscan.estimate_batch_2bit(
                                    &sums0[..count],
                                    &sums1[..count],
                                    &scales[..count],
                                    &sx2s[..count],
                                    &mfs[..count],
                                    &mut dists[..count],
                                    count,
                                );
                                (
                                    metric_scale
                                        * dists[..count]
                                            .iter()
                                            .copied()
                                            .fold(f32::INFINITY, f32::min),
                                    false,
                                )
                            };
                            if min >= worst {
                                continue;
                            }
                            for r in 0..count {
                                let d = if already_scaled {
                                    dists[r]
                                } else {
                                    dists[r] * metric_scale
                                };
                                if !push(d, view.tid(base + r)) {
                                    worst = worst.min(d);
                                }
                            }
                        }
                    } else {
                        for i in 0..view.len() {
                            let full_dot = fastscan.full_dot_multi(view.code(i));
                            let d = if distance_type == DistanceType::InnerProduct {
                                fastscan.estimate_ip_from_full_dot(
                                    full_dot,
                                    view.scale(i),
                                    view.margin_factor(i),
                                    neg_cq,
                                )
                            } else {
                                metric_scale
                                    * fastscan.estimate_from_full_dot(
                                        full_dot,
                                        view.sum_of_x2(i),
                                        view.scale(i),
                                        view.margin_factor(i),
                                    )
                            };
                            if !push(d, view.tid(i)) {
                                worst = worst.min(d);
                            }
                        }
                    }
                });
            }
            if let Some(active) = header.active.as_ref() {
                let entries = crate::access_method::ivf::entry::read_active_entries(index, active);
                for e in &entries {
                    let d = if distance_type == DistanceType::InnerProduct {
                        quantizer.estimate_ip_fields_with_sigma(
                            e.code.num_bits,
                            e.code.dim,
                            &e.code.packed_code,
                            e.code.sum_of_x2,
                            e.code.l1_of_rotated,
                            rq,
                            neg_cq,
                            bound_sigma,
                        )
                    } else {
                        metric_scale
                            * quantizer.estimate_l2_fields_with_sigma(
                                e.code.num_bits,
                                e.code.dim,
                                &e.code.packed_code,
                                e.code.sum_of_x2,
                                e.code.l1_of_rotated,
                                rq,
                                bound_sigma,
                            )
                    };
                    if !push(d, e.heap_tid) {
                        worst = worst.min(d);
                    }
                }
            }
        }
    }
}

/// Begin a scan of the IVF index.
#[pg_guard]
pub unsafe extern "C-unwind" fn ambeginscan(
    index: pg_sys::Relation,
    nkeys: std::os::raw::c_int,
    norderbys: std::os::raw::c_int,
) -> pg_sys::IndexScanDesc {
    let scan = unsafe { pg_sys::RelationGetIndexScan(index, nkeys, norderbys) };

    let scan_state = IvfScanState::new();
    let scan_state_ptr = pg_sys::palloc0(std::mem::size_of::<IvfScanState>()) as *mut IvfScanState;
    // AV-20: use std::ptr::write — `*scan_state_ptr = scan_state` drops the
    // zeroed `Vec` bytes at `*scan_state_ptr`, which is UB.
    std::ptr::write(scan_state_ptr, scan_state);
    (*scan).opaque = scan_state_ptr as *mut std::os::raw::c_void;

    scan
}

/// Rescan the IVF index with new parameters.
#[pg_guard]
pub unsafe extern "C-unwind" fn amrescan(
    scan: pg_sys::IndexScanDesc,
    _keys: pg_sys::ScanKey,
    _nkeys: std::os::raw::c_int,
    orderbys: pg_sys::ScanKey,
    norderbys: std::os::raw::c_int,
) {
    let scan_state = unsafe { &mut *((*scan).opaque as *mut IvfScanState) };

    scan_state.results.clear();
    scan_state.result_index = 0;
    scan_state.results_computed = false;
    scan_state.query.clear();
    scan_state.has_query = false;

    let index_rel = unsafe { PgRelation::from_pg((*scan).indexRelation) };
    let meta = IvfMetaPage::fetch(&index_rel, IVF_STANDALONE_BASE);
    let distance_type = meta.get_distance_type();
    let expected_dim = meta.get_num_dimensions() as usize;

    // AV-20: check SK_ISNULL before touching sk_argument.
    if norderbys > 0 && !orderbys.is_null() {
        let orderby = unsafe { &*orderbys };
        let is_null = (orderby.sk_flags & (pg_sys::SK_ISNULL as i32)) != 0;
        if !is_null && !orderby.sk_argument.is_null() {
            scan_state.query =
                extract_query_vector(orderby.sk_argument, expected_dim, distance_type);
            scan_state.has_query = true;
        }
    }

    scan_state.probes = IVF_PROBES.get() as usize;
}

/// Get the next tuple from the IVF index scan.
#[pg_guard]
pub unsafe extern "C-unwind" fn amgettuple(
    scan: pg_sys::IndexScanDesc,
    _direction: pg_sys::ScanDirection::Type,
) -> bool {
    let scan_state = unsafe { &mut *((*scan).opaque as *mut IvfScanState) };

    if !scan_state.has_query {
        return false;
    }

    if !scan_state.results_computed {
        let index_rel = unsafe { PgRelation::from_pg((*scan).indexRelation) };
        let (k1, k2) = crate::access_method::ivf::meta_page::advisory_keys(&index_rel);
        let _read_guard = AdvisoryLockGuard::acquire_shared(k1, k2);
        let meta = IvfMetaPage::fetch(&index_rel, IVF_STANDALONE_BASE);
        let distance_type = meta.get_distance_type();
        let centroid_page = match meta.get_centroids_pointer() {
            Some(p) => IvfCentroidPage::load(&index_rel, p),
            None => IvfCentroidPage::new(Vec::new()),
        };
        let list_directory = IvfListDirectory::load(&index_rel, IVF_STANDALONE_BASE);

        let live = list_directory.live_lists(&index_rel, scan_state.probes);
        let nearest = find_probe_lists(
            &scan_state.query,
            &centroid_page.centroids,
            distance_type,
            scan_state.probes,
            &live,
        );

        let top_k = (IVF_TOP_K.get() as usize).max(1);
        let mut heap: BinaryHeap<DistTid> = BinaryHeap::with_capacity(top_k.min(1024));
        for_each_candidate(
            &index_rel,
            &meta,
            &centroid_page,
            &list_directory,
            &scan_state.query,
            &nearest,
            1.5,
            |dist, tid| {
                let candidate = DistTid { dist, tid };
                if heap.len() < top_k {
                    heap.push(candidate);
                    true
                } else if let Some(mut worst) = heap.peek_mut() {
                    if candidate.dist < worst.dist {
                        *worst = candidate;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            },
        );

        let results = heap.into_sorted_vec();
        scan_state.results = results.into_iter().map(|c| (c.dist, c.tid)).collect();
        scan_state.results_computed = true;
    }

    if scan_state.result_index < scan_state.results.len() {
        let (_distance, heap_tid) = scan_state.results[scan_state.result_index];
        scan_state.result_index += 1;

        let mut tid_data = pg_sys::ItemPointerData::default();
        heap_tid.to_item_pointer_data(&mut tid_data);
        (*scan).xs_heaptid = tid_data;
        (*scan).xs_recheck = false;
        (*scan).xs_recheckorderby = true;

        // Emit `-inf` as the reorder lower bound: `distance` from RaBitQ is a
        // squared L2 / probabilistic 1.5-sigma estimate rather than a strict
        // mathematical lower bound on the operator's exact value, so passing it
        // directly with `xs_recheckorderby = true` causes PostgreSQL's
        // `IndexNextWithReorder` to error ("index returned tuples in wrong
        // order"). `-inf` lets PG buffer up to `ivf.top_k` candidates and emit
        // them in guaranteed exact operator order.
        let bound = f64::NEG_INFINITY;
        *scan_state.orderbyvals = pg_sys::Datum::from(bound.to_bits() as usize);
        *scan_state.orderbynulls = false;
        (*scan).xs_orderbyvals = scan_state.orderbyvals;
        (*scan).xs_orderbynulls = scan_state.orderbynulls;
        true
    } else {
        false
    }
}

/// End the IVF index scan.
#[pg_guard]
pub unsafe extern "C-unwind" fn amendscan(scan: pg_sys::IndexScanDesc) {
    let scan_state = unsafe { (*scan).opaque as *mut IvfScanState };
    if !scan_state.is_null() {
        if !(*scan_state).orderbyvals.is_null() {
            pg_sys::pfree((*scan_state).orderbyvals.cast());
        }
        if !(*scan_state).orderbynulls.is_null() {
            pg_sys::pfree((*scan_state).orderbynulls.cast());
        }
        std::ptr::drop_in_place(scan_state);
        pg_sys::pfree(scan_state as *mut std::os::raw::c_void);
        (*scan).opaque = std::ptr::null_mut();
    }
}
