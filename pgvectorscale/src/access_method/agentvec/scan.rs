//! AgentVec index scan.
//!
//! Scan state is built once, on the first `amgettuple()` call, and is
//! immutable afterwards — the design's lock-avoidance rule (§19): the
//! activated segment list and the candidates derived from it never consult
//! live mutable state again during execution.
//!
//! Phase 1 search is the exact `FLAT` executor:
//!
//! ```text
//! directory (immutable item) → searchable segments
//!      → per segment: frozen runs + active chain
//!           → exact distance per live entry
//!                → bounded top-N (or exhaustive) → distance order
//! ```
//!
//! Because the distances are exact and identical to what the ORDER BY
//! operator computes, `xs_recheckorderby` stays false: the executor can trust
//! the order we return and stop as soon as the query's LIMIT is satisfied.

use std::cmp::Ordering;

use pgrx::*;

use crate::access_method::agentvec::directory::{
    AgentVecSegmentHeader, SegmentAlgorithm, SegmentOwnership,
};
use crate::access_method::agentvec::flat;
use crate::access_method::agentvec::meta_page::AgentVecMetaPage;
use crate::access_method::agentvec::options::TSVAgentVecOptions;
use crate::access_method::agentvec::router;
use crate::access_method::distance::{preprocess_cosine, DistanceType};
use crate::access_method::hnswsq::options::{HNSW_EF_SEARCH, HNSW_SQ8_DISTANCE};
use crate::access_method::hnswsq::quantize::HnswPrecision;
use crate::access_method::hnswsq::types::{Element, Visited};
use crate::access_method::hnswsq::utils;
use crate::access_method::hnswsq::utils::SearchScratch;
use crate::access_method::pg_vector::PgVectorInternal;
use crate::util::ItemPointer;

/// A (distance, heap tid) candidate ordered by distance.
///
/// `exact` is false while the distance is still the segment's estimate (an IVF
/// RaBitQ estimate, or a quantized HNSW value); the rerank replaces it with the
/// heap vector's exact distance and sets the flag.  Everything a scan emits has
/// been made exact, which is what lets it publish no orderby hint at all.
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
        // total_cmp gives a total order on f64 (including NaN and -infinity,
        // which clamped HNSW elements emit); tie-break by tid so Ord stays
        // consistent with the derived PartialEq/Eq.
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.tid.cmp(&other.tid))
    }
}

/// What the estimate pass gathered, in estimate order, plus the tranche cursor.
///
/// The scan reranks this list in tranches rather than all at once, because the
/// executor pulls tuples: a query whose LIMIT is satisfied never pays for the
/// candidates beyond the tranche that satisfied it.
struct ScanCursor {
    /// Candidates in ascending estimate order (ties by tid).
    estimates: Vec<DistTid>,
    /// Index of the next candidate to rerank.
    next: usize,
    /// Candidates reranked per tranche; 0 = the rest of the list in one
    /// exhaustive tranche (see `rerank_k`).
    rerank_k: usize,
    /// Width of the next tranche, doubled after each refill.
    width: usize,
}

/// Counters for the most recent scan on this backend, exposed through
/// `agentvec_last_scan_stats()`.
#[derive(Clone, Copy, Default)]
pub struct ScanStats {
    /// Candidates the estimate pass gathered.
    pub estimates: usize,
    /// Exact distances the rerank computed (one heap fetch each).
    pub reranked: usize,
    /// Tuples handed to the executor.
    pub emitted: usize,
    /// Candidates dropped because a later tranche placed them before something
    /// already emitted (see `refill_tranche`).
    pub skipped_out_of_order: usize,
    /// Tranches reranked.
    pub refills: usize,
}

static mut LAST_SCAN_STATS: ScanStats = ScanStats {
    estimates: 0,
    reranked: 0,
    emitted: 0,
    skipped_out_of_order: 0,
    refills: 0,
};

/// Statistics of the last completed scan on this backend.
pub(crate) unsafe fn last_scan_stats() -> ScanStats {
    LAST_SCAN_STATS
}

/// Scan state for AgentVec index scans.
pub struct AgentVecScanState {
    /// Exactly one order-by key is supported; empty means "no query".
    query: Vec<f32>,
    /// Whether the scan was given non-order-by keys, which this AM does not
    /// evaluate itself and therefore requires the executor to recheck.
    has_keys: bool,
    /// The gathered candidates; built on the first `amgettuple`.
    cursor: Option<ScanCursor>,
    /// Exact candidates of the current tranche, ascending.
    tranche: Vec<DistTid>,
    /// Position in `tranche`.
    tranche_pos: usize,
    /// Highest distance already emitted — the floor a later tranche must
    /// respect to keep the emitted stream non-decreasing.
    last_emitted: f64,
    stats: ScanStats,
    dim: usize,
    distance_type: DistanceType,
    /// Reused by the rerank, so a scan allocates once, not once per candidate.
    vector: Vec<f32>,
}

impl AgentVecScanState {
    fn new() -> Self {
        Self {
            query: Vec::new(),
            has_keys: false,
            cursor: None,
            tranche: Vec::new(),
            tranche_pos: 0,
            last_emitted: f64::NEG_INFINITY,
            stats: ScanStats::default(),
            dim: 0,
            distance_type: DistanceType::L2,
            vector: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.cursor = None;
        self.tranche.clear();
        self.tranche_pos = 0;
        self.last_emitted = f64::NEG_INFINITY;
        self.stats = ScanStats::default();
        // Only malloc-backed buffers live here; everything palloc'd for the
        // rerank is created per tranche (see `refill_tranche`).
    }
}

/// Extract a query vector from a `vector` datum, normalizing it for cosine
/// (the stored vectors are normalized the same way).
unsafe fn extract_query_vector(datum: pg_sys::Datum, distance_type: DistanceType) -> Vec<f32> {
    let detoasted = pg_sys::pg_detoast_datum_copy(datum.cast_mut_ptr());
    let pg_vec = detoasted.cast::<PgVectorInternal>();
    let mut vector = (*pg_vec).to_slice().to_vec();
    if detoasted != datum.cast_mut_ptr() {
        pg_sys::pfree(detoasted.cast());
    }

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

    let state = AgentVecScanState::new();
    let state_ptr =
        pg_sys::palloc0(std::mem::size_of::<AgentVecScanState>()) as *mut AgentVecScanState;
    *state_ptr = state;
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

    let index_rel = PgRelation::from_pg((*scan).indexRelation);
    let meta = AgentVecMetaPage::fetch(&index_rel);

    if norderbys > 0 && !orderbys.is_null() {
        let orderby = &*orderbys;
        if !orderby.sk_argument.is_null() {
            state.query = extract_query_vector(orderby.sk_argument, meta.get_distance_type());
            let expected_dim = meta.get_num_dimensions() as usize;
            if state.query.len() != expected_dim {
                error!("different vector dimensions");
            }
        }
    }

    if norderbys > 1 {
        error!("agentvec: only one ORDER BY distance key is supported");
    }
}

/// Convert a scan-internal distance to the ordering operator's units.
///
/// `distance_l2` returns the *squared* distance — it skips the square root
/// because a caller that compares like-scaled values does not need it — while
/// the `<->` operator (and therefore the executor's own recomputation, and
/// `hnswsq`'s emission) returns the square root.  A scan that mixes segment
/// types must not mix the two units: the sorted order would be wrong, which is
/// what happened the moment HOT (`sqrt`) and reranked WARM (`squared`) values
/// met in one merge.
fn operator_units(distance_type: DistanceType, distance: f32) -> f64 {
    match distance_type {
        DistanceType::L2 => (distance.max(0.0) as f64).sqrt(),
        _ => distance as f64,
    }
}

/// Gather the candidates for the current scan keys: one snapshot of the
/// directory, then per-algorithm execution.
///
/// Nothing here computes an exact distance.  `FLAT` segments and `plain` HNSW
/// layouts carry exact values (they store the vector itself); every other
/// candidate carries its segment's estimate and is reranked on demand by
/// [`refill_tranche`].  This is the pass the old `compute_results` performed in
/// full — the difference is that a scan no longer pays for candidates the
/// executor never asks for.
unsafe fn begin_scan(scan: pg_sys::IndexScanDesc, state: &mut AgentVecScanState) {
    let index_rel = PgRelation::from_pg((*scan).indexRelation);
    let meta = AgentVecMetaPage::fetch(&index_rel);
    let options = TSVAgentVecOptions::from_relation(&index_rel);
    let bound = options.get_search_candidates();
    let dim = meta.get_num_dimensions() as usize;
    let distance_type = meta.get_distance_type();
    let distance_fn = distance_type.get_distance_function();
    let norm_q = state.query.iter().map(|x| x * x).sum::<f32>().sqrt();

    state.dim = dim;
    state.distance_type = distance_type;
    state.vector = Vec::with_capacity(dim);

    let directory = meta.load_directory(&index_rel);
    // The deterministic router (phase 3.5): navigate the centroid Vamana graph
    // once per scan and activate only the top `router_top_m` owned IVF
    // segments.  HOT/FLAT segments are always searched; external segments have
    // no owned centroids and are activated as a whole.
    let routed = router::route(
        &index_rel,
        &state.query,
        &directory,
        &options,
        meta.get_router_base(),
    );

    let mut estimates: Vec<DistTid> = Vec::new();
    // `search_candidates` bounds one *segment's* contribution — that is what
    // its reloption documents — so each segment fills a local list that is
    // truncated before the merge.  The rerank width is a separate bound.
    let mut segment_candidates: Vec<DistTid> = Vec::new();
    let mut vector_scratch: Vec<f32> = Vec::with_capacity(dim);

    for segment in directory.searchable() {
        segment_candidates.clear();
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
                        segment_candidates.push(DistTid {
                            dist: operator_units(distance_type, dist),
                            tid: flat::decode_tid(bytes),
                            exact: true,
                        });
                    });
                }
            }
            SegmentAlgorithm::Hnsw => {
                let base = segment.code_root.block_number;
                let support = utils::init_support(index_rel.as_ptr(), base);
                let q = if state.query.is_empty() {
                    None
                } else {
                    Some(state.query.as_slice())
                };
                let ef = match bound {
                    Some(k) => k,
                    None => (HNSW_EF_SEARCH.get() as usize).max(1),
                };
                // SQ8: quantize the query once per segment search (the same
                // convention as the hnswsq AM scan).
                let qstate = q
                    .map(|q| utils::sq8_query_state(&support, q, HNSW_SQ8_DISTANCE.get()))
                    .flatten();

                let mut m = 0usize;
                utils::get_meta_page_info(index_rel.as_ptr(), base, Some(&mut m), None);
                let mut visited = Visited::new(1000 * m * 2);
                let mut scratch = SearchScratch::new(m);
                let mut tuples: i64 = 0;
                let (candidates, _m) = crate::access_method::hnswsq::scan::region_candidates(
                    index_rel.as_ptr(),
                    base,
                    &support,
                    q,
                    ef,
                    &mut visited,
                    &mut scratch,
                    qstate.as_ref(),
                    &mut tuples,
                );
                // The search returns furthest-first; drain from the back so
                // candidates enter the merge in ascending bound order.
                let exact = support.precision == HnswPrecision::Plain;
                for sc in candidates.into_iter().rev() {
                    let element = crate::access_method::hnswsq::ptr::access::<Element>(
                        std::ptr::null_mut(),
                        sc.element,
                    );
                    if (*element).deleted != 0 {
                        continue;
                    }
                    let dist = crate::access_method::hnswsq::scan::emit_candidate(
                        &support,
                        &state.query,
                        norm_q,
                        &sc,
                    );
                    segment_candidates.push(DistTid {
                        dist,
                        tid: ItemPointer::with_item_pointer_data((*element).heaptid),
                        exact,
                    });
                }
            }
            SegmentAlgorithm::IvfRaBitQ => {
                // The router may have deactivated this segment: `route`
                // returns None (search all) when it cannot decide.
                if segment.ownership() == SegmentOwnership::Owned {
                    if let Some(active) = &routed {
                        if !active.contains(&segment.segment_id) {
                            continue;
                        }
                    }
                }
                // The immutable IVF payload: the same composition the ivf AM
                // scan performs, over the embedded region's meta/centroids/
                // list directory.
                let base = segment.code_root.block_number;
                let ivf_meta =
                    crate::access_method::ivf::meta_page::IvfMetaPage::fetch(&index_rel, base);
                let Some(centroid_pointer) = ivf_meta.get_centroids_pointer() else {
                    continue;
                };
                let centroid_page = crate::access_method::ivf::centroid_page::IvfCentroidPage::load(
                    &index_rel,
                    centroid_pointer,
                );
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

                let probes = options.get_ivf_probes() as usize;
                // Lists with no entries rank behind populated ones, so the
                // probe set can never be all-empty (a valid plan over a
                // populated segment otherwise returns zero rows with no error).
                let live = list_directory.live_lists(&index_rel, probes);
                let nearest = crate::access_method::ivf::simd::find_probe_lists(
                    &state.query,
                    &centroid_page.centroids,
                    meta.get_distance_type(),
                    probes,
                    &live,
                );
                // The RaBitQ estimate is not a guaranteed lower bound and is
                // not in the ordering operator's units, so it is never
                // published: it only ranks the candidates for the rerank.
                crate::access_method::ivf::scan::for_each_candidate(
                    &index_rel,
                    &ivf_meta,
                    &centroid_page,
                    &list_directory,
                    &state.query,
                    &nearest,
                    |dist, tid| {
                        // Only ranks candidates for the rerank, never published —
                        // but it must share the operator's units with the HOT
                        // estimates it is merged against, so the tranche holds
                        // the rows that matter.
                        segment_candidates.push(DistTid {
                            dist: operator_units(distance_type, dist),
                            tid,
                            exact: false,
                        });
                        true
                    },
                );
            }
        }
        if let Some(k) = bound {
            if segment_candidates.len() > k {
                segment_candidates.sort_unstable_by(|a, b| {
                    a.dist.total_cmp(&b.dist).then_with(|| a.tid.cmp(&b.tid))
                });
                segment_candidates.truncate(k);
            }
        }
        estimates.append(&mut segment_candidates);
    }

    // Estimate order *is* the rerank order: the closest estimates are checked
    // first and every tranche is a prefix of this list.  One global list, not
    // one per segment, so the rerank budget does not multiply with the number
    // of activated segments.
    estimates.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist).then_with(|| a.tid.cmp(&b.tid)));

    let rerank_k = options.get_rerank_k();
    state.stats = ScanStats {
        estimates: estimates.len(),
        ..ScanStats::default()
    };
    state.cursor = Some(ScanCursor {
        estimates,
        next: 0,
        rerank_k,
        width: rerank_k,
    });
}

/// Rerank the next tranche of candidates and make it the emission buffer.
///
/// The tranche is a prefix of the estimate-ordered list — `rerank_k` candidates
/// wide, doubling after each refill — so a query that stops after its LIMIT
/// pays for about `LIMIT + rerank_k` exact evaluations instead of for the whole
/// probed set.  Candidates are read in `(block, offset)` order, which turns the
/// scattered heap fetches into one ascending sweep.
///
/// Returns false when the candidate list is exhausted.
unsafe fn refill_tranche(scan: pg_sys::IndexScanDesc, state: &mut AgentVecScanState) -> bool {
    let Some(cursor) = state.cursor.as_mut() else {
        return false;
    };
    let total = cursor.estimates.len();
    if cursor.next >= total {
        return false;
    }
    // `rerank_k == 0` means "no bound": the whole remaining list becomes one
    // exhaustive tranche, which is what makes a full ordered scan return every
    // live row.
    let end = if cursor.rerank_k == 0 {
        total
    } else {
        cursor.next.saturating_add(cursor.width.max(1)).min(total)
    };
    let mut batch: Vec<DistTid> = cursor.estimates[cursor.next..end].to_vec();
    cursor.next = end;
    if cursor.rerank_k > 0 {
        cursor.width = cursor.width.saturating_mul(2);
    }
    state.stats.refills += 1;

    // Candidates whose segment already stores the exact distance (FLAT,
    // HNSW-plain) skip the heap entirely; the rest are fetched in physical
    // order so the reads ascend instead of scattering.
    let mut fetched: Vec<DistTid> = batch.iter().copied().filter(|c| !c.exact).collect();
    batch.retain(|c| c.exact);

    if !fetched.is_empty() {
        // The reader owns a palloc'd tuple slot, and `amgettuple` runs in the
        // executor's per-tuple context, which is reset between tuples: a reader
        // that outlived this call would be reading freed memory by the second
        // tuple.  Building it per tranche costs one `table_open` per tranche —
        // which is exactly why the tranche is worth having, since the old code
        // paid one per *candidate*.
        let index_rel = PgRelation::from_pg((*scan).indexRelation);
        let reader =
            super::insert::HeapVectorReader::new(&index_rel, state.dim, state.distance_type);
        fetched.sort_unstable_by_key(|c| (c.tid.block_number, c.tid.offset));
        reader.prefetch(fetched.iter().map(|c| c.tid));
        let distance_fn = state.distance_type.get_distance_function();
        for cand in fetched {
            let mut tid_data = pg_sys::ItemPointerData::default();
            cand.tid.to_item_pointer_data(&mut tid_data);
            if reader.fetch_into(tid_data, &mut state.vector) {
                state.stats.reranked += 1;
                batch.push(DistTid {
                    dist: operator_units(
                        state.distance_type,
                        distance_fn(&state.query, &state.vector),
                    ),
                    tid: cand.tid,
                    exact: true,
                });
            }
        }
    }

    batch.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist).then_with(|| a.tid.cmp(&b.tid)));
    // Emission must stay non-decreasing for the whole scan (`xs_recheckorderby`
    // is false), so a candidate that a later tranche discovers to be closer
    // than something already emitted can no longer be placed: drop it and count
    // it.  With `rerank_k` at or above the LIMIT this cannot fire on an
    // unfiltered query; it is the tradeoff pgvector's `strict_order` iterative
    // scan makes, and `skipped_out_of_order` makes it visible instead of
    // silent.
    let floor = state.last_emitted;
    let before = batch.len();
    batch.retain(|c| c.dist >= floor);
    state.stats.skipped_out_of_order += before - batch.len();

    state.tranche = batch;
    state.tranche_pos = 0;
    true
}

/// Return the next tuple of the scan.
#[pg_guard]
pub unsafe extern "C-unwind" fn amgettuple(
    scan: pg_sys::IndexScanDesc,
    _direction: pg_sys::ScanDirection::Type,
) -> bool {
    let state = &mut *((*scan).opaque as *mut AgentVecScanState);

    if state.query.is_empty() {
        // No ORDER BY key: this AM cannot produce an ordered candidate stream,
        // and an unordered one would silently undercount.
        return false;
    }
    if state.cursor.is_none() {
        begin_scan(scan, state);
    }

    // Pull tranches until one yields a tuple: a tranche can come back empty
    // when every row it reranked has been deleted or falls below the ordering
    // floor, and the executor then wants the next one.
    while state.tranche_pos >= state.tranche.len() {
        if !refill_tranche(scan, state) {
            LAST_SCAN_STATS = state.stats;
            return false;
        }
    }

    let cand = state.tranche[state.tranche_pos];
    state.tranche_pos += 1;
    state.last_emitted = cand.dist;
    state.stats.emitted += 1;

    let mut tid_data = pg_sys::ItemPointerData::default();
    cand.tid.to_item_pointer_data(&mut tid_data);
    (*scan).xs_heaptid = tid_data;
    // This AM evaluates no index quals of its own: anything the planner passed
    // as a scan key must be rechecked against the heap tuple.
    (*scan).xs_recheck = state.has_keys;
    // Every emitted candidate carries an exact distance, computed from the heap
    // vector during the rerank, and the stream is non-decreasing.  Publishing no
    // hint is what lets the executor skip `EvalOrderByExpressions`, its
    // reorder queue and its own heap fetch — so LIMIT terminates the scan
    // instead of materialising the probed set first.
    (*scan).xs_recheckorderby = false;
    (*scan).xs_orderbyvals = std::ptr::null_mut();
    (*scan).xs_orderbynulls = std::ptr::null_mut();

    LAST_SCAN_STATS = state.stats;
    true
}

/// End a scan.
#[pg_guard]
pub unsafe extern "C-unwind" fn amendscan(scan: pg_sys::IndexScanDesc) {
    let state = (*scan).opaque as *mut AgentVecScanState;
    if !state.is_null() {
        // Run the Rust destructor first: pfree only releases the palloc'd
        // struct, it does not drop the `Vec` buffers inside it.
        std::ptr::drop_in_place(state);
        pg_sys::pfree(state as *mut std::os::raw::c_void);
        (*scan).opaque = std::ptr::null_mut();
    }
}
