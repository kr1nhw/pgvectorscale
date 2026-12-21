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

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::sync::Arc;

use pgrx::*;

use crate::access_method::agentvec::directory::{
    AgentVecSegmentHeader, SegmentAlgorithm, SegmentOwnership,
};
use crate::access_method::agentvec::flat;
use crate::access_method::agentvec::meta_page::AgentVecMetaPage;
use crate::access_method::agentvec::options::{TSVAgentVecOptions, BOUND_SIGMA};
use crate::access_method::agentvec::router;
use crate::access_method::distance::{preprocess_cosine, DistanceType};
use crate::access_method::hnswsq::options::{HNSW_EF_SEARCH, HNSW_SQ8_DISTANCE};
use crate::access_method::hnswsq::quantize::HnswPrecision;
use crate::access_method::hnswsq::types::Element;
use crate::access_method::hnswsq::utils;
use crate::access_method::ivf::centroid_page::IvfCentroidPage;
use crate::access_method::pg_vector::PgVectorInternal;
use crate::util::ItemPointer;

/// Maximum number of immutable `IvfCentroidPage`s cached per backend.
const CENTROID_CACHE_CAPACITY: usize = 64;

thread_local! {
    /// Backend-local bounded LRU cache of immutable `IvfCentroidPage`s, keyed
    /// by `(index_rel_oid, centroid_pointer)`.  Each IVF segment allocates a
    /// fresh `centroid_pointer` on creation and never mutates it, so the key
    /// is sound without invalidation.
    static CENTROID_CACHE: std::cell::RefCell<Vec<((pg_sys::Oid, ItemPointer), Arc<IvfCentroidPage>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

unsafe fn load_centroids_cached(
    index: &PgRelation,
    centroid_pointer: ItemPointer,
) -> Arc<IvfCentroidPage> {
    let key = (index.oid(), centroid_pointer);
    if let Some(hit) = CENTROID_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(pos) = cache.iter().position(|(k, _)| *k == key) {
            let entry = cache.remove(pos);
            let arc = Arc::clone(&entry.1);
            cache.push(entry);
            Some(arc)
        } else {
            None
        }
    }) {
        return hit;
    }
    let loaded = Arc::new(IvfCentroidPage::load(index, centroid_pointer));
    CENTROID_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.len() >= CENTROID_CACHE_CAPACITY {
            cache.remove(0);
        }
        cache.push((key, Arc::clone(&loaded)));
    });
    loaded
}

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

/// How many candidates the scan reranks before re-checking the certificate.
///
/// Purely an I/O batch size: reranking a handful at a time keeps the physical
/// (block, offset) ordering that turns the scattered heap fetches into one
/// ascending sweep. It is *not* a recall knob — how many candidates are
/// reranked is decided by the bound (see [`ScanCursor`]).
const RERANK_BATCH: usize = 32;

/// The candidates of one scan, ordered as a min-heap by their **lower bound**.
///
/// Using `BinaryHeap<Reverse<DistTid>>` built via `BinaryHeap::from(estimates)`
/// gives $O(n)$ Floyd heapify instead of $O(n \log n)$ full sorting when the
/// query terminates early after a small `LIMIT`.
struct ScanCursor {
    /// Min-heap of un-reranked candidates in ascending lower-bound order.
    candidates: BinaryHeap<Reverse<DistTid>>,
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
    /// Rerank batches.
    pub batches: usize,
}

static mut LAST_SCAN_STATS: ScanStats = ScanStats {
    estimates: 0,
    reranked: 0,
    emitted: 0,
    batches: 0,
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
    /// Reranked candidates whose exact distance is already computed, ordered as
    /// a min-heap by exact distance.
    pending: BinaryHeap<Reverse<DistTid>>,
    stats: ScanStats,
    dim: usize,
    distance_type: DistanceType,
    /// Reused by the rerank, so a scan allocates once, not once per candidate.
    vector: Vec<f32>,
    /// Scan-lifetime heap vector reader whose tuple slot is allocated in
    /// `scan_ctx` (captured at `ambeginscan`, outliving per-tuple resets).
    reader: Option<super::insert::HeapVectorReader>,
    /// Per-query memory context active at `ambeginscan`.
    scan_ctx: pg_sys::MemoryContext,
}

impl AgentVecScanState {
    fn new(scan_ctx: pg_sys::MemoryContext) -> Self {
        Self {
            query: Vec::new(),
            has_keys: false,
            cursor: None,
            pending: BinaryHeap::new(),
            stats: ScanStats::default(),
            dim: 0,
            distance_type: DistanceType::L2,
            vector: Vec::new(),
            reader: None,
            scan_ctx,
        }
    }

    fn reset(&mut self) {
        self.cursor = None;
        self.pending.clear();
        self.stats = ScanStats::default();
        self.reader = None;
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
/// [`rerank_batch`].
unsafe fn begin_scan(scan: pg_sys::IndexScanDesc, state: &mut AgentVecScanState) {
    let index_rel = PgRelation::from_pg((*scan).indexRelation);
    let meta = AgentVecMetaPage::fetch(&index_rel);
    let options = TSVAgentVecOptions::from_relation(&index_rel);
    let bound = options.get_search_candidates();
    let dim = meta.get_num_dimensions() as usize;
    let distance_type = meta.get_distance_type();
    let distance_fn = distance_type.get_distance_function();
    let norm_q = state.query.iter().map(|x| x * x).sum::<f32>().sqrt();
    let bound_sigma = BOUND_SIGMA.get() as f32;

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

    let mut estimates: Vec<Reverse<DistTid>> = Vec::new();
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
                let exact = support.precision == HnswPrecision::Plain;
                let _scan_lock = router::RegionScanLockGuard::acquire(index_rel.as_ptr(), base);
                router::with_region_search_scratch(m, |visited, scratch| {
                    let mut tuples: i64 = 0;
                    let (candidates, _m) = crate::access_method::hnswsq::scan::region_candidates(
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
                    // The search returns furthest-first; drain from the back so
                    // candidates enter the merge in ascending bound order.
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
                        segment_candidates.push(DistTid {
                            dist,
                            tid: ItemPointer::with_item_pointer_data((*element).heaptid),
                            exact,
                        });
                    }
                });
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
                let centroid_page = load_centroids_cached(&index_rel, centroid_pointer);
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
                // Calibrated lower-bound stream from `ivf::scan` using
                // `agentvec.bound_sigma` (AV-01 Option A) and metric-correct
                // Cosine/InnerProduct handling (AV-02).
                crate::access_method::ivf::scan::for_each_candidate(
                    &index_rel,
                    &ivf_meta,
                    &centroid_page,
                    &list_directory,
                    &state.query,
                    &nearest,
                    bound_sigma,
                    |dist, tid| {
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
        estimates.extend(segment_candidates.drain(..).map(Reverse));
    }

    let num_estimates = estimates.len();
    // O(n) Floyd heapify instead of O(n log n) full sort.
    let heap = BinaryHeap::from(estimates);

    state.stats = ScanStats {
        estimates: num_estimates,
        ..ScanStats::default()
    };
    state.cursor = Some(ScanCursor { candidates: heap });
}

/// Rerank the next [`RERANK_BATCH`] candidates into the emission buffer.
///
/// Candidates that already carry an exact distance (`FLAT`, `plain` HNSW) skip
/// the heap entirely; the rest are fetched in physical order, which is why the
/// batch exists at all — it turns the scattered fetches into one ascending
/// sweep without weakening the certificate, since the bound check is per
/// candidate and happens after every batch.
///
/// Returns false when the candidate list is exhausted.
unsafe fn rerank_batch(scan: pg_sys::IndexScanDesc, state: &mut AgentVecScanState) -> bool {
    let Some(cursor) = state.cursor.as_mut() else {
        return false;
    };
    if cursor.candidates.is_empty() {
        return false;
    }
    let mut batch: Vec<DistTid> = Vec::with_capacity(RERANK_BATCH);
    for _ in 0..RERANK_BATCH {
        if let Some(Reverse(cand)) = cursor.candidates.pop() {
            batch.push(cand);
        } else {
            break;
        }
    }
    state.stats.batches += 1;

    let mut fetched: Vec<DistTid> = batch.iter().copied().filter(|c| !c.exact).collect();
    batch.retain(|c| c.exact);

    if !fetched.is_empty() {
        // Lazily initialize a scan-lifetime `HeapVectorReader` inside
        // `state.scan_ctx` (captured at `ambeginscan`) so its tuple slot
        // survives per-tuple memory context resets across `amgettuple` calls
        // without paying `table_open`/`table_close` per batch.
        if state.reader.is_none() {
            let index_rel = PgRelation::from_pg((*scan).indexRelation);
            let old_ctx = pg_sys::MemoryContextSwitchTo(state.scan_ctx);
            let r = if !(*scan).heapRelation.is_null() {
                super::insert::HeapVectorReader::from_heap_rel(
                    (*scan).heapRelation,
                    &index_rel,
                    state.dim,
                    state.distance_type,
                )
            } else {
                super::insert::HeapVectorReader::new(&index_rel, state.dim, state.distance_type)
            };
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

/// Distance below which no un-reranked candidate can be, or infinity when the
/// candidate list is exhausted (every candidate is then known exactly).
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

    if state.query.is_empty() {
        // No ORDER BY key: this AM cannot produce an ordered candidate stream,
        // and an unordered one would silently undercount.
        return false;
    }
    if state.cursor.is_none() {
        begin_scan(scan, state);
    }

    // Emit the smallest reranked candidate as soon as nothing un-reranked can
    // beat it: every candidate still in lower-bound order has a true distance
    // of at least `frontier`, so a pending distance below it is final.  Until
    // that holds, rerank another batch — and when the candidate list runs out
    // the frontier is infinite, so the remaining exact values flush in order.
    loop {
        let frontier = match state.cursor.as_ref() {
            Some(cursor) => frontier(cursor),
            None => f64::INFINITY,
        };
        if let Some(&Reverse(head)) = state.pending.peek() {
            if head.dist <= frontier {
                state.pending.pop();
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
        if !rerank_batch(scan, state) {
            // Candidates exhausted: `frontier` is infinite now, so the next
            // iteration flushes what is pending, or reports the end.
            if state.pending.is_empty() {
                LAST_SCAN_STATS = state.stats;
                return false;
            }
        }
    }
}

/// Publish one certified tuple to the executor.
unsafe fn emit(scan: pg_sys::IndexScanDesc, state: &AgentVecScanState, cand: DistTid) -> bool {
    let mut tid_data = pg_sys::ItemPointerData::default();
    cand.tid.to_item_pointer_data(&mut tid_data);
    (*scan).xs_heaptid = tid_data;
    // This AM evaluates no index quals of its own: anything the planner passed
    // as a scan key must be rechecked against the heap tuple.
    (*scan).xs_recheck = state.has_keys;
    // The distance is exact and the stream is non-decreasing, and the bound is
    // what proves it, so no orderby hint is published: the executor skips
    // `EvalOrderByExpressions`, its reorder queue and its own heap fetch, and
    // LIMIT terminates the scan.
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
        // Run the Rust destructor first: pfree only releases the palloc'd
        // struct, it does not drop the `Vec` buffers inside it.
        std::ptr::drop_in_place(state);
        pg_sys::pfree(state as *mut std::os::raw::c_void);
        (*scan).opaque = std::ptr::null_mut();
    }
}
