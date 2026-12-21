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

use std::collections::HashSet;

use pgrx::*;

use crate::access_method::agentvec::directory::{
    AgentVecDirectory, SegmentAlgorithm, SegmentOwnership,
};
use crate::access_method::agentvec::meta_page::AgentVecMetaPage;
use crate::access_method::agentvec::options::TSVAgentVecOptions;
use crate::access_method::distance::{preprocess_cosine, DistanceType};
use crate::access_method::hnswsq::quantize::HnswPrecision;
use crate::access_method::hnswsq::types::{
    metapage_block, Element, ElementTupleData, Visited, ELEMENT_TUPLE_TYPE,
};
use crate::access_method::hnswsq::utils::{self, SearchScratch};
use crate::access_method::ivf::centroid_page::IvfCentroidPage;
use crate::access_method::ivf::meta_page::IvfMetaPage;
use crate::util::page::PageType;
use crate::util::ports::{PageGetItem, PageGetItemId, PageGetMaxOffsetNumber};
use crate::util::ItemPointer;

/// Graph degree of the centroid Vamana graph.
pub const ROUTER_M: usize = 16;
/// `ef_construction` used when inserting centroid nodes.
pub const ROUTER_EF_CONSTRUCTION: usize = 100;
/// `ef` of the router search (how many centroids the query visits).
pub const ROUTER_EF_SEARCH: usize = 64;

/// Minimum stale router nodes before a background router rebuild is considered.
const ROUTER_REBUILD_MIN_STALE_NODES: usize = 32;

/// Create the router region if it does not exist and return its base block.
pub unsafe fn ensure_router_region(index: &PgRelation, dim: u32) -> pg_sys::BlockNumber {
    AgentVecMetaPage::update(index, |meta| {
        if meta.get_router_base() != 0 {
            return meta.get_router_base();
        }
        let base = create_region_locked(index, meta, dim);
        meta.set_router_base(base);
        base
    })
}

/// Allocate a 2-block router region, reusing a reclaimed extent when available.
unsafe fn create_region_locked(
    index: &PgRelation,
    meta: &mut AgentVecMetaPage,
    dim: u32,
) -> pg_sys::BlockNumber {
    if let Some(reclaimed_base) = meta.allocate_range_locked(index, 2) {
        utils::init_region(
            index.as_ptr(),
            reclaimed_base,
            dim as usize,
            ROUTER_M,
            ROUTER_EF_CONSTRUCTION,
            HnswPrecision::Plain,
            ItemPointer::new_invalid(),
        );
        return reclaimed_base;
    }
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

/// Allocate a fresh 2-block router region outside `AgentVecMetaPage::update`.
unsafe fn create_region_standalone(index: &PgRelation, dim: u32) -> pg_sys::BlockNumber {
    if let Some(reclaimed_base) = AgentVecMetaPage::allocate_range(index, 2) {
        utils::init_region(
            index.as_ptr(),
            reclaimed_base,
            dim as usize,
            ROUTER_M,
            ROUTER_EF_CONSTRUCTION,
            HnswPrecision::Plain,
            ItemPointer::new_invalid(),
        );
        return reclaimed_base;
    }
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

/// Enumerate every physical block owned by an embedded `hnswsq` region at
/// `base`: the metapage, any `HnswCalibration` chain, and the entire linked
/// `nextblkno` graph chain (`AV-19`, `AV-22`).
pub unsafe fn collect_hnsw_region_blocks(
    index: &PgRelation,
    base: pg_sys::BlockNumber,
) -> Vec<pg_sys::BlockNumber> {
    if base == 0 || base == pg_sys::InvalidBlockNumber {
        return Vec::new();
    }
    let nblocks =
        pg_sys::RelationGetNumberOfBlocksInFork(index.as_ptr(), pg_sys::ForkNumber::MAIN_FORKNUM);
    if base >= nblocks {
        return Vec::new();
    }
    let mut blocks: Vec<pg_sys::BlockNumber> = vec![base];

    let mbuf = pg_sys::ReadBufferExtended(
        index.as_ptr(),
        pg_sys::ForkNumber::MAIN_FORKNUM,
        metapage_block(base),
        pg_sys::ReadBufferMode::RBM_NORMAL,
        crate::util::buffer::current_buffer_access_strategy(),
    );
    pg_sys::LockBuffer(mbuf, pg_sys::BUFFER_LOCK_SHARE as i32);
    let mpage = pg_sys::BufferGetPage(mbuf);
    let metap = utils::page_get_meta(mpage);
    let graph_head = (*metap).graph_head;
    let calib_blk = (*metap).calibration_blkno;
    let calib_off = (*metap).calibration_offno;
    pg_sys::UnlockReleaseBuffer(mbuf);

    if calib_blk != pg_sys::InvalidBlockNumber && calib_off != 0 && calib_blk < nblocks {
        let calib_blocks = crate::util::chain::collect_chain_blocks(
            index,
            PageType::HnswCalibration,
            ItemPointer::new(calib_blk, calib_off),
        );
        blocks.extend(calib_blocks);
    }

    let mut blkno = graph_head;
    let mut steps: u32 = 0;
    while blkno != pg_sys::InvalidBlockNumber && blkno < nblocks && steps <= nblocks {
        steps += 1;
        blocks.push(blkno);
        let buf = pg_sys::ReadBufferExtended(
            index.as_ptr(),
            pg_sys::ForkNumber::MAIN_FORKNUM,
            blkno,
            pg_sys::ReadBufferMode::RBM_NORMAL,
            crate::util::buffer::current_buffer_access_strategy(),
        );
        pg_sys::LockBuffer(buf, pg_sys::BUFFER_LOCK_SHARE as i32);
        let page = pg_sys::BufferGetPage(buf);
        let next = (*utils::page_opaque(page)).nextblkno;
        pg_sys::UnlockReleaseBuffer(buf);
        blkno = next;
    }

    blocks.sort_unstable();
    blocks.dedup();
    blocks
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
        let default_visited_slots = (1000 * m.max(1) * 2).max(65_536);
        if needs_init {
            *opt = Some(RegionSearchScratch {
                visited: Visited::new(1000 * m.max(1) * 2),
                scratch: SearchScratch::new(m.max(1)),
                m,
            });
        }
        let s = opt.as_mut().unwrap();
        s.visited.clear();
        s.scratch.reset();
        let out = f(&mut s.visited, &mut s.scratch);
        // AV-30b: Reclaim any extra arena chunks / oversized visited table from
        // a high-ef query so steady-state backend RSS stays bounded (< 1 MiB).
        s.scratch.reset();
        s.visited.shrink_if_oversized(default_visited_slots);
        out
    })
}

/// Insert one owned segment's centroids as router nodes, encoded as the
/// synthetic TID `(segment_id, list_id + 1)`.
///
/// Wraps each centroid insertion in a resettable temporary memory context
/// (`AV-27b`) so multi-thousand-centroid segments never accumulate transient
/// `palloc` neighbor buffers across centroids.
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
    let mut normalized: Vec<f32> = Vec::new();
    let mut encoded: Vec<u8> = vec![0u8; support.codec.vector_bytes()];
    let mut tmp_ctx = pgrx::PgMemoryContexts::new("agentvec router centroid insert tmp");

    for (list_id, centroid) in centroids.iter().enumerate() {
        if support.dist_type == DistanceType::Cosine {
            normalized.clear();
            normalized.extend_from_slice(centroid);
            preprocess_cosine(&mut normalized);
            support.codec.encode_into(&normalized, &mut encoded);
        } else {
            support.codec.encode_into(centroid, &mut encoded);
        }
        let mut tid = pg_sys::ItemPointerData::default();
        pgrx::itemptr::item_pointer_set_all(
            &mut tid,
            segment_id as pg_sys::BlockNumber,
            (list_id + 1) as pg_sys::OffsetNumber,
        );
        tmp_ctx.switch_to(|_| {
            crate::access_method::hnswsq::insert::insert_tuple_on_disk(
                index.as_ptr(),
                router_base,
                &support,
                &encoded,
                &tid,
                false,
                false,
            );
        });
        pg_sys::MemoryContextReset(tmp_ctx.value());
    }
}

/// Rebuild the router Vamana graph when >30% (and >32) of its centroid nodes
/// belong to retired or unlinked segments (`AV-22`), queuing the superseded
/// router blocks for reclamation on `VACUUM`.
pub unsafe fn maybe_rebuild_router(index: &PgRelation) -> bool {
    let meta = AgentVecMetaPage::fetch(index);
    let old_base = meta.get_router_base();
    if old_base == 0 {
        return false;
    }
    let directory = meta.load_directory(index);
    let live_ivf_ids: HashSet<u64> = directory
        .searchable()
        .filter(|s| {
            s.algorithm() == SegmentAlgorithm::IvfRaBitQ
                && s.ownership() == SegmentOwnership::Owned
        })
        .map(|s| s.segment_id)
        .collect();

    // Walk the router graph pages under BAS_BULKREAD to count live vs stale nodes.
    let (live_nodes, stale_nodes) = crate::util::buffer::with_buffer_access_strategy(
        pg_sys::BufferAccessStrategyType::BAS_BULKREAD,
        || {
            let nblocks = pg_sys::RelationGetNumberOfBlocksInFork(
                index.as_ptr(),
                pg_sys::ForkNumber::MAIN_FORKNUM,
            );
            if old_base >= nblocks {
                return (0usize, 0usize);
            }
            let mbuf = pg_sys::ReadBufferExtended(
                index.as_ptr(),
                pg_sys::ForkNumber::MAIN_FORKNUM,
                metapage_block(old_base),
                pg_sys::ReadBufferMode::RBM_NORMAL,
                crate::util::buffer::current_buffer_access_strategy(),
            );
            pg_sys::LockBuffer(mbuf, pg_sys::BUFFER_LOCK_SHARE as i32);
            let mpage = pg_sys::BufferGetPage(mbuf);
            let mut blkno = (*utils::page_get_meta(mpage)).graph_head;
            pg_sys::UnlockReleaseBuffer(mbuf);

            let mut live = 0usize;
            let mut stale = 0usize;
            let mut steps = 0u32;
            while blkno != pg_sys::InvalidBlockNumber && blkno < nblocks && steps <= nblocks {
                steps += 1;
                let buf = pg_sys::ReadBufferExtended(
                    index.as_ptr(),
                    pg_sys::ForkNumber::MAIN_FORKNUM,
                    blkno,
                    pg_sys::ReadBufferMode::RBM_NORMAL,
                    crate::util::buffer::current_buffer_access_strategy(),
                );
                pg_sys::LockBuffer(buf, pg_sys::BUFFER_LOCK_SHARE as i32);
                let page = pg_sys::BufferGetPage(buf);
                let maxoff = PageGetMaxOffsetNumber(page);
                for off in 1..=maxoff as pg_sys::OffsetNumber {
                    let item_id = PageGetItemId(page, off);
                    if (*item_id).lp_len() == 0 {
                        continue;
                    }
                    let tup = PageGetItem(page, item_id).cast::<ElementTupleData>();
                    if (*tup).type_ != ELEMENT_TUPLE_TYPE {
                        continue;
                    }
                    if (*tup).deleted != 0
                        || !pgrx::itemptr::item_pointer_is_valid(&(*tup).heaptid)
                    {
                        stale += 1;
                        continue;
                    }
                    let seg_id =
                        pgrx::itemptr::item_pointer_get_block_number(&(*tup).heaptid) as u64;
                    if live_ivf_ids.contains(&seg_id) {
                        live += 1;
                    } else {
                        stale += 1;
                    }
                }
                let next = (*utils::page_opaque(page)).nextblkno;
                pg_sys::UnlockReleaseBuffer(buf);
                blkno = next;
            }
            (live, stale)
        },
    );

    let total_nodes = live_nodes + stale_nodes;
    if stale_nodes <= ROUTER_REBUILD_MIN_STALE_NODES || stale_nodes * 10 <= total_nodes * 3 {
        return false;
    }

    // Build a clean router graph at a fresh 2-block base and insert centroids
    // for all currently searchable owned IVF segments.
    let dim = meta.get_num_dimensions();
    let new_base = create_region_standalone(index, dim);
    let mut populated_ids: HashSet<u64> = HashSet::new();
    for seg in directory.searchable() {
        if seg.algorithm() != SegmentAlgorithm::IvfRaBitQ
            || seg.ownership() != SegmentOwnership::Owned
        {
            continue;
        }
        let ivf_meta = IvfMetaPage::fetch(index, seg.code_root.block_number);
        if let Some(cptr) = ivf_meta.get_centroids_pointer() {
            let cpage = IvfCentroidPage::load(index, cptr);
            if !cpage.centroids.is_empty() {
                add_segment_centroids(index, new_base, seg.segment_id, &cpage.centroids);
            }
        }
        populated_ids.insert(seg.segment_id);
    }

    // Catch up any new owned IVF segment published concurrently while we built
    // the clean router region before swapping `router_base`.
    let latest_dir = AgentVecMetaPage::fetch(index).load_directory(index);
    for seg in latest_dir.searchable() {
        if seg.algorithm() == SegmentAlgorithm::IvfRaBitQ
            && seg.ownership() == SegmentOwnership::Owned
            && !populated_ids.contains(&seg.segment_id)
        {
            let ivf_meta = IvfMetaPage::fetch(index, seg.code_root.block_number);
            if let Some(cptr) = ivf_meta.get_centroids_pointer() {
                let cpage = IvfCentroidPage::load(index, cptr);
                if !cpage.centroids.is_empty() {
                    add_segment_centroids(index, new_base, seg.segment_id, &cpage.centroids);
                }
            }
            populated_ids.insert(seg.segment_id);
        }
    }

    let old_blocks = collect_hnsw_region_blocks(index, old_base);
    let swapped = AgentVecMetaPage::update(index, |m| {
        if m.get_router_base() != old_base {
            return false;
        }
        // Final check under the meta lock: if an unpopulated owned IVF segment
        // slipped in, abort the swap and queue `new_base`'s blocks instead.
        let dir = m.load_directory(index);
        let missing = dir.searchable().any(|s| {
            s.algorithm() == SegmentAlgorithm::IvfRaBitQ
                && s.ownership() == SegmentOwnership::Owned
                && !populated_ids.contains(&s.segment_id)
        });
        if missing {
            return false;
        }
        m.set_router_base(new_base);
        for blk in &old_blocks {
            m.record_pending_free_range(*blk, 1);
        }
        true
    });

    if !swapped {
        let abandoned = collect_hnsw_region_blocks(index, new_base);
        AgentVecMetaPage::update(index, |m| {
            for blk in abandoned {
                m.record_pending_free_range(blk, 1);
            }
        });
    }
    swapped
}

/// Route the query against the centroid Vamana graph.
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
    let mut tmp_ctx = pgrx::PgMemoryContexts::new("agentvec router search tmp");
    tmp_ctx.switch_to(|_| {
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
                let Some(seg) = directory.get(segment_id) else {
                    continue;
                };
                // Only rank currently searchable owned IVF segments!
                if !seg.is_searchable()
                    || seg.algorithm() != SegmentAlgorithm::IvfRaBitQ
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
    });
    drop(tmp_ctx);

    if ranked.is_empty() {
        return None;
    }

    ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
    Some(ranked.into_iter().take(top_m).map(|(id, _)| id).collect())
}
