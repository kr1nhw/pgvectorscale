//! Deterministic segment router: a Vamana graph over the owned IVF segments'
//! centroids (phase 3.5 / design §18, M6).
//!
//! Every consolidation inserts the new segment's centroids as nodes of an
//! embedded hnswsq region — the ported DISANN greedy-search + robust-prune
//! machinery, so the centroid graph *is* a Vamana graph.  A query navigates
//! it from the region's entry points, and the segments owning the visited
//! centroids are ranked by their best centroid distance; the top
//! `router_top_m` are activated alongside the always-searched HOT (and
//! legacy FLAT) segments.  External segments have no owned centroids, so
//! they are routed at segment granularity: always activated as a whole.
//!
//! Crash safety: centroid nodes are inserted *before* the segment is
//! published.  A crash in that window leaves nodes whose segment id never
//! appears in the directory; `route` drops unknown ids, and a later rebuild
//! reclaims the garbage.  A segment can therefore never be published without
//! its centroids being routable.
//!
//! The region stores the element's heap-TID slot as a synthetic pointer
//! `(segment_id, list_id + 1)` — nothing in the router path ever fetches a
//! heap tuple through it.

use std::collections::HashSet;

use pgrx::*;

use crate::access_method::agentvec::directory::{
    AgentVecDirectory, SegmentAlgorithm, SegmentOwnership,
};
use crate::access_method::agentvec::meta_page::AgentVecMetaPage;
use crate::access_method::agentvec::options::TSVAgentVecOptions;
use crate::access_method::distance::{preprocess_cosine, DistanceType};
use crate::access_method::hnswsq::quantize::HnswPrecision;
use crate::access_method::hnswsq::types::{Element, Visited};
use crate::access_method::hnswsq::utils::{self, SearchScratch};
use crate::util::ItemPointer;

/// Graph degree of the centroid Vamana graph.
pub const ROUTER_M: usize = 16;
/// `ef_construction` used when inserting centroid nodes.
pub const ROUTER_EF_CONSTRUCTION: usize = 100;
/// `ef` of the router search (how many centroids the query visits).
pub const ROUTER_EF_SEARCH: usize = 64;

/// Create the router region if it does not exist and return its base block.
///
/// The creation happens inside the meta-page update, so concurrent
/// consolidations serialize on the meta lock and exactly one region is
/// created.
pub unsafe fn ensure_router_region(index: &PgRelation, dim: u32) -> pg_sys::BlockNumber {
    AgentVecMetaPage::update(index, |meta| {
        if meta.get_router_base() != 0 {
            return meta.get_router_base();
        }
        let base = create_region(index, dim);
        meta.set_router_base(base);
        base
    })
}

/// Allocate the region at the relation end: metapage at `base`, empty head
/// page at `base + 1` (the empty-graph convention the HOT regions use).
unsafe fn create_region(index: &PgRelation, dim: u32) -> pg_sys::BlockNumber {
    let _ext_lock = crate::util::buffer::LockRelationForExtension::new(index);
    let base =
        pg_sys::RelationGetNumberOfBlocksInFork(index.as_ptr(), pg_sys::ForkNumber::MAIN_FORKNUM);
    utils::init_region(
        index.as_ptr(),
        base,
        dim as usize,
        ROUTER_M,
        ROUTER_EF_CONSTRUCTION,
        HnswPrecision::Plain,
        ItemPointer::new_invalid(),
    );
    base
}

/// RAII guard acquiring the shared scan page lock on an embedded `hnswsq`
/// region so concurrent `vacuum_region` cannot zero elements while a scan or
/// router search traverses the graph.
pub(crate) struct RegionScanLockGuard {
    index: pg_sys::Relation,
    base: pg_sys::BlockNumber,
}

impl RegionScanLockGuard {
    pub(crate) unsafe fn acquire(index: pg_sys::Relation, base: pg_sys::BlockNumber) -> Self {
        pg_sys::LockPage(
            index,
            crate::access_method::hnswsq::types::scan_lock_page(base),
            pg_sys::ShareLock as pg_sys::LOCKMODE,
        );
        Self { index, base }
    }
}

impl Drop for RegionScanLockGuard {
    fn drop(&mut self) {
        unsafe {
            pg_sys::UnlockPage(
                self.index,
                crate::access_method::hnswsq::types::scan_lock_page(self.base),
                pg_sys::ShareLock as pg_sys::LOCKMODE,
            );
        }
    }
}

/// Backend-local scratch reused across router and HNSW segment scans so each
/// query does not allocate a 256 KiB `Visited` table and 64 KiB `ElementArena`.
pub(crate) struct RegionSearchScratch {
    pub(crate) visited: Visited,
    pub(crate) scratch: SearchScratch,
    m: usize,
}

thread_local! {
    static REGION_SEARCH_SCRATCH: std::cell::RefCell<Option<RegionSearchScratch>> =
        const { std::cell::RefCell::new(None) };
}

pub(crate) fn with_region_search_scratch<R>(
    m: usize,
    f: impl FnOnce(&mut Visited, &mut SearchScratch) -> R,
) -> R {
    REGION_SEARCH_SCRATCH.with(|cell| {
        let mut opt = cell.borrow_mut();
        let needs_init = match opt.as_ref() {
            None => true,
            Some(s) => s.m != m,
        };
        if needs_init {
            *opt = Some(RegionSearchScratch {
                visited: Visited::new(1000 * m.max(1) * 2),
                scratch: SearchScratch::new(m.max(1)),
                m,
            });
        }
        let s = opt.as_mut().unwrap();
        s.visited.clear();
        s.scratch.unvisited.clear();
        s.scratch.tids.clear();
        s.scratch.local.clear();
        s.scratch.elements.reset();
        f(&mut s.visited, &mut s.scratch)
    })
}

/// Insert one owned segment's centroids as router nodes, encoded as the
/// synthetic TID `(segment_id, list_id + 1)`.
pub unsafe fn add_segment_centroids(
    index: &PgRelation,
    router_base: pg_sys::BlockNumber,
    segment_id: u64,
    centroids: &[Vec<f32>],
) {
    assert!(
        (1..pg_sys::InvalidBlockNumber as u64).contains(&segment_id),
        "agentvec: segment id {segment_id} does not fit the router TID encoding"
    );
    assert!(
        centroids.len() <= crate::access_method::agentvec::options::MAX_IVF_LISTS as usize,
        "agentvec: centroid count {} exceeds router TID offset limit {}",
        centroids.len(),
        crate::access_method::agentvec::options::MAX_IVF_LISTS
    );
    let support = utils::init_support(index.as_ptr(), router_base);
    // Cosine centroids are normalized in place before encoding, so they need an
    // owned copy; for every other distance type the borrowed centroid is
    // encoded directly and the buffer is never touched.
    let mut normalized: Vec<f32> = Vec::new();
    for (list_id, centroid) in centroids.iter().enumerate() {
        let encoded = if support.dist_type == DistanceType::Cosine {
            normalized.clear();
            normalized.extend_from_slice(centroid);
            preprocess_cosine(&mut normalized);
            support.codec.encode(&normalized)
        } else {
            support.codec.encode(centroid)
        };
        let mut tid = pg_sys::ItemPointerData::default();
        pgrx::itemptr::item_pointer_set_all(
            &mut tid,
            segment_id as pg_sys::BlockNumber,
            (list_id + 1) as pg_sys::OffsetNumber,
        );
        crate::access_method::hnswsq::insert::insert_tuple_on_disk(
            index.as_ptr(),
            router_base,
            &support,
            &encoded,
            &tid,
            false,
            false,
        );
    }
}

/// Route the query against the centroid Vamana graph.
///
/// Returns `Some(segment ids to search)` — the top `router_top_m` owned IVF
/// segments by best visited-centroid distance — or `None` when every owned
/// IVF segment must be searched (no router region yet, or the region has no
/// usable nodes).
pub unsafe fn route(
    index: &PgRelation,
    query: &[f32],
    directory: &AgentVecDirectory,
    options: &TSVAgentVecOptions,
    router_base: pg_sys::BlockNumber,
) -> Option<HashSet<u64>> {
    if router_base == 0 {
        return None;
    }
    let support = utils::init_support(index.as_ptr(), router_base);

    let mut m = 0usize;
    utils::get_meta_page_info(index.as_ptr(), router_base, Some(&mut m), None);
    let top_m = options.get_router_top_m() as usize;
    let guc_ef = crate::access_method::agentvec::options::ROUTER_EF_SEARCH.get();
    let ef_search = if guc_ef > 0 {
        guc_ef as usize
    } else {
        (top_m.saturating_mul(8)).max(ROUTER_EF_SEARCH)
    };

    let _scan_lock = RegionScanLockGuard::acquire(index.as_ptr(), router_base);
    let norm_q = query.iter().map(|x| x * x).sum::<f32>().sqrt();
    let mut ranked: Vec<(u64, f32)> = Vec::new();
    with_region_search_scratch(m, |visited, scratch| {
        let mut tuples: i64 = 0;
        let (candidates, _m) = crate::access_method::hnswsq::scan::region_candidates(
            index.as_ptr(),
            router_base,
            &support,
            Some(query),
            ef_search,
            visited,
            scratch,
            None,
            &mut tuples,
        );

        // Rank segments by their best centroid distance.  The candidates come
        // back furthest-first, so the reversed drain is ascending: the first
        // time a segment is seen is its best distance.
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
            let segment_id =
                pgrx::itemptr::item_pointer_get_block_number(&(*element).heaptid) as u64;
            // Drop orphaned nodes (segment never published) and nodes of
            // segments this scan would not search anyway.
            let Some(seg) = directory.get(segment_id) else {
                continue;
            };
            if seg.algorithm() != SegmentAlgorithm::IvfRaBitQ
                || seg.ownership() != SegmentOwnership::Owned
            {
                continue;
            }
            if ranked.iter().any(|(id, _)| *id == segment_id) {
                continue;
            }
            let dist = crate::access_method::hnswsq::scan::emit_candidate(
                &support, query, norm_q, &sc,
            ) as f32;
            ranked.push((segment_id, dist));
        }
    });

    if ranked.is_empty() {
        // The region exists but holds no usable nodes (created by a crashed
        // consolidation, or nothing converted yet): search everything.
        return None;
    }

    ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
    Some(ranked.into_iter().take(top_m).map(|(id, _)| id).collect())
}
