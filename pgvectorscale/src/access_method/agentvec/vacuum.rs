//! AgentVec vacuum & physical block reclamation (`AV-19`).
//!
//! 1. `ambulkdelete` tombstones dead rows in `Flat` and `Hnsw` HOT segments and
//!    updates exact `dead_entries` counts on immutable `IvfRaBitQ` segment
//!    headers (enabling dead-ratio WARM compaction, `AV-24`).
//! 2. `amvacuumcleanup` acquires the exclusive per-index advisory lock
//!    (`advisory_keys(index)` — waiting for any in-flight `begin_scan` bursts
//!    to finish), harvests every physical block of `SegmentState::Retired`
//!    segments + queued `pending_free_ranges` (superseded directory chains and
//!    rebuilt router regions), prunes `Retired` entries from the published
//!    directory, stores contiguous multi-block extents in `AgentVecMetaPage`'s
//!    extent free list, and donates 1-block pages to PostgreSQL's index Free
//!    Space Map (`RecordFreeIndexPage` + `IndexFreeSpaceMapVacuum`).

use std::collections::HashSet;

use pgrx::pg_sys::{BlockNumber, OffsetNumber};
use pgrx::*;

use crate::access_method::agentvec::directory::{
    AgentVecSegmentHeader, AgentVecSegmentMeta, SegmentAlgorithm, SegmentOwnership, SegmentState,
};
use crate::access_method::agentvec::flat;
use crate::access_method::agentvec::meta_page::{advisory_keys, AgentVecMetaPage};
use crate::access_method::agentvec::router;
use crate::access_method::ivf::list_directory::IvfListDirectory;
use crate::access_method::ivf::meta_page::IvfMetaPage;
use crate::access_method::ivf::segment::{IvfFreeRange, IvfListHeader, IvfSegmentList};
use crate::util::buffer::{with_buffer_access_strategy, AdvisoryLockGuard};
use crate::util::chain;
use crate::util::page::{self, PageType};
use crate::util::ItemPointer;

/// Delete dead entries from the index.
#[pg_guard]
pub unsafe extern "C-unwind" fn ambulkdelete(
    info: *mut pg_sys::IndexVacuumInfo,
    stats: *mut pg_sys::IndexBulkDeleteResult,
    callback: pg_sys::IndexBulkDeleteCallback,
    callback_state: *mut std::os::raw::c_void,
) -> *mut pg_sys::IndexBulkDeleteResult {
    let results = if stats.is_null() {
        PgBox::<pg_sys::IndexBulkDeleteResult>::alloc0().into_pg()
    } else {
        stats
    };

    let index_rel = PgRelation::from_pg((*info).index);
    let meta = AgentVecMetaPage::fetch(&index_rel);
    let directory = meta.load_directory(&index_rel);

    let mut total_live: u64 = 0;
    let mut total_dead: u64 = 0;

    let mut entries: Vec<(BlockNumber, OffsetNumber, ItemPointer)> = Vec::new();
    let mut to_tombstone: Vec<(BlockNumber, OffsetNumber)> = Vec::new();

    for segment in directory.searchable() {
        match segment.algorithm() {
            SegmentAlgorithm::Flat => {
                let header = AgentVecSegmentHeader::load(&index_rel, segment.header);
                for chain_start in header.chain_starts() {
                    entries.clear();
                    flat::for_each_entry(&index_rel, chain_start, |block, offset, bytes| {
                        if flat::decode_state(bytes) != flat::STATE_LIVE {
                            return;
                        }
                        entries.push((block, offset, flat::decode_tid(bytes)));
                    });

                    to_tombstone.clear();
                    for &(block, offset, tid) in entries.iter() {
                        let is_dead = match callback {
                            Some(cb) => {
                                let mut tid_data = pg_sys::ItemPointerData::default();
                                tid.to_item_pointer_data(&mut tid_data);
                                cb(&mut tid_data, callback_state)
                            }
                            None => false,
                        };
                        if is_dead {
                            to_tombstone.push((block, offset));
                        } else {
                            total_live += 1;
                        }
                    }

                    if to_tombstone.is_empty() {
                        continue;
                    }
                    let num_dead = to_tombstone.len() as u64;
                    AgentVecSegmentHeader::update(
                        &index_rel,
                        segment.header.block_number,
                        |header| {
                            for &(block, offset) in to_tombstone.iter() {
                                flat::mark_dead(&index_rel, block, offset);
                            }
                            header.dead_entries += num_dead;
                        },
                    );
                    total_dead += num_dead;
                }
            }
            SegmentAlgorithm::Hnsw => {
                let base = segment.code_root.block_number;
                let res = crate::access_method::hnswsq::vacuum::vacuum_region(
                    index_rel.as_ptr(),
                    base,
                    callback,
                    callback_state,
                    std::ptr::null_mut(),
                );
                let removed = (*res).tuples_removed as u64;
                if removed > 0 {
                    AgentVecSegmentHeader::update(
                        &index_rel,
                        segment.header.block_number,
                        |header| {
                            header.dead_entries += removed;
                        },
                    );
                }
                total_dead += removed;
                let live = AgentVecSegmentHeader::load(&index_rel, segment.header).live_entries();
                total_live += live;
                pg_sys::pfree(res as *mut std::os::raw::c_void);
            }
            SegmentAlgorithm::IvfRaBitQ => {
                if segment.ownership() != SegmentOwnership::Owned {
                    continue;
                }
                let base = segment.code_root.block_number;
                let ivf_meta = IvfMetaPage::fetch(&index_rel, base);
                let Some(list_dir_ptr) = ivf_meta.get_list_directory_pointer() else {
                    let header = AgentVecSegmentHeader::load(&index_rel, segment.header);
                    total_live += header.live_entries();
                    continue;
                };
                let list_directory = IvfListDirectory::load_at(&index_rel, list_dir_ptr);
                let mut entry_reader =
                    crate::access_method::ivf::entry::IvfEntryReader::new(&index_rel);
                let mut tids: Vec<ItemPointer> = Vec::new();
                let mut seg_live: u64 = 0;
                let mut seg_dead: u64 = 0;

                for list_id in 0..list_directory.num_lists() {
                    let Some(list_meta) = list_directory.get_list(list_id as u16) else {
                        continue;
                    };
                    if !list_meta.header.is_valid() {
                        continue;
                    }
                    let list_header = IvfListHeader::load(&index_rel, list_meta.header);
                    if !list_header.segment_list.is_valid() {
                        continue;
                    }
                    let seg_list = IvfSegmentList::load(&index_rel, list_header.segment_list);
                    for ivf_seg in &seg_list.segments {
                        if ivf_seg.num_blocks == 0 {
                            continue;
                        }
                        tids.clear();
                        entry_reader.for_each_slice(
                            ivf_seg.start_page,
                            ivf_seg.num_blocks,
                            |view| {
                                for i in 0..view.len() {
                                    tids.push(view.tid(i));
                                }
                            },
                        );
                        for &tid in &tids {
                            let is_dead = match callback {
                                Some(cb) => {
                                    let mut tid_data = pg_sys::ItemPointerData::default();
                                    tid.to_item_pointer_data(&mut tid_data);
                                    cb(&mut tid_data, callback_state)
                                }
                                None => false,
                            };
                            if is_dead {
                                seg_dead += 1;
                            } else {
                                seg_live += 1;
                            }
                        }
                    }
                }

                AgentVecSegmentHeader::update(
                    &index_rel,
                    segment.header.block_number,
                    |header| {
                        header.dead_entries = seg_dead;
                    },
                );
                total_live += seg_live;
            }
        }
    }

    (*results).tuples_removed += total_dead as f64;
    (*results).num_index_tuples = total_live as f64;

    results
}

/// Enumerate every physical block range owned by one `SegmentState::Retired`
/// segment (`AV-19`).
unsafe fn collect_retired_segment_ranges(
    index: &PgRelation,
    segment: &AgentVecSegmentMeta,
) -> Vec<IvfFreeRange> {
    let mut ranges: Vec<IvfFreeRange> = Vec::new();
    if segment.header.is_valid() && segment.header.block_number != 0 {
        ranges.push(IvfFreeRange {
            start_block: segment.header.block_number,
            num_blocks: 1,
        });
    }
    if segment.ownership() != SegmentOwnership::Owned {
        return ranges;
    }

    match segment.algorithm() {
        SegmentAlgorithm::Flat => {
            if segment.header.is_valid() {
                let header = AgentVecSegmentHeader::load(index, segment.header);
                for chain_start in header.chain_starts() {
                    for blk in flat::collect_chain_blocks(index, chain_start) {
                        ranges.push(IvfFreeRange {
                            start_block: blk,
                            num_blocks: 1,
                        });
                    }
                }
            }
        }
        SegmentAlgorithm::Hnsw => {
            let base = segment.code_root.block_number;
            for blk in router::collect_hnsw_region_blocks(index, base) {
                ranges.push(IvfFreeRange {
                    start_block: blk,
                    num_blocks: 1,
                });
            }
        }
        SegmentAlgorithm::IvfRaBitQ => {
            let base = segment.code_root.block_number;
            if base == 0 || base == pg_sys::InvalidBlockNumber {
                return ranges;
            }
            ranges.push(IvfFreeRange {
                start_block: base,
                num_blocks: 1,
            });
            let ivf_meta = IvfMetaPage::fetch(index, base);
            if let Some(cptr) = ivf_meta.get_centroids_pointer() {
                for blk in chain::collect_chain_blocks(index, PageType::IvfCentroids, cptr) {
                    ranges.push(IvfFreeRange {
                        start_block: blk,
                        num_blocks: 1,
                    });
                }
            }
            if let Some(qptr) = ivf_meta.get_quantizer_metadata_pointer() {
                for blk in chain::collect_chain_blocks(index, PageType::IvfQuantizerMetadata, qptr)
                {
                    ranges.push(IvfFreeRange {
                        start_block: blk,
                        num_blocks: 1,
                    });
                }
            }
            if let Some(fptr) = ivf_meta.get_free_list_pointer() {
                for blk in chain::collect_chain_blocks(index, PageType::IvfFreeList, fptr) {
                    ranges.push(IvfFreeRange {
                        start_block: blk,
                        num_blocks: 1,
                    });
                }
            }
            if let Some(ld_ptr) = ivf_meta.get_list_directory_pointer() {
                let list_dir = IvfListDirectory::load_at(index, ld_ptr);
                for blk in chain::collect_chain_blocks(index, PageType::IvfListDirectory, ld_ptr) {
                    ranges.push(IvfFreeRange {
                        start_block: blk,
                        num_blocks: 1,
                    });
                }
                for list_id in 0..list_dir.num_lists() {
                    let Some(list_meta) = list_dir.get_list(list_id as u16) else {
                        continue;
                    };
                    if !list_meta.header.is_valid() {
                        continue;
                    }
                    ranges.push(IvfFreeRange {
                        start_block: list_meta.header.block_number,
                        num_blocks: 1,
                    });
                    let lh = IvfListHeader::load(index, list_meta.header);
                    if lh.segment_list.is_valid() {
                        let seg_list = IvfSegmentList::load(index, lh.segment_list);
                        for blk in chain::collect_chain_blocks(
                            index,
                            PageType::IvfSegmentList,
                            lh.segment_list,
                        ) {
                            ranges.push(IvfFreeRange {
                                start_block: blk,
                                num_blocks: 1,
                            });
                        }
                        for ivf_seg in &seg_list.segments {
                            if ivf_seg.num_blocks > 0 && ivf_seg.start_page != 0 {
                                ranges.push(IvfFreeRange {
                                    start_block: ivf_seg.start_page,
                                    num_blocks: ivf_seg.num_blocks,
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    ranges
}

/// Harvest all `SegmentState::Retired` segments and unlinked metadata/router
/// ranges under the exclusive per-index advisory lock (`AV-19`).
pub unsafe fn reclaim_retired_segments(index_rel: &PgRelation) -> u32 {
    // Give the router a chance to rebuild first so any stale router pages are
    // harvested in the very same VACUUM pass (`AV-22`).
    let _ = router::maybe_rebuild_router(index_rel);

    let (k1, k2) = advisory_keys(index_rel);
    let _reclaim_guard = AdvisoryLockGuard::acquire_exclusive(k1, k2);

    with_buffer_access_strategy(pg_sys::BufferAccessStrategyType::BAS_VACUUM, || {
        let meta = AgentVecMetaPage::fetch(index_rel);
        let directory = meta.load_directory(index_rel);

        let mut retired_ids: HashSet<u64> = HashSet::new();
        let mut harvested_ranges: Vec<IvfFreeRange> = Vec::new();

        for seg in &directory.segments {
            if seg.state() == SegmentState::Retired {
                retired_ids.insert(seg.segment_id);
                harvested_ranges.extend(collect_retired_segment_ranges(index_rel, seg));
            }
        }

        let (fsm_blocks, reclaimed_blocks) = AgentVecMetaPage::update(index_rel, |m| {
            let mut pending = m.take_pending_free_ranges();
            if retired_ids.is_empty() && pending.is_empty() && harvested_ranges.is_empty() {
                return (Vec::new(), 0u32);
            }
            if !retired_ids.is_empty() {
                let mut dir = m.load_directory(index_rel);
                dir.segments
                    .retain(|s| !retired_ids.contains(&s.segment_id));
                let (ptr, blocks) = dir.store(index_rel);
                // `set_directory` records the superseded directory chain into
                // `m.pending_free_ranges`; because we hold the exclusive
                // per-index advisory lock, zero scans are reading it and we can
                // drain it immediately.
                m.set_directory(ptr, blocks);
                pending.extend(m.take_pending_free_ranges());
            }
            harvested_ranges.extend(pending);
            let coalesced =
                crate::access_method::agentvec::meta_page::coalesce_ranges(harvested_ranges);
            let total_blocks: u32 = coalesced.iter().map(|r| r.num_blocks).sum();
            let fsm = m.store_free_extents_locked(index_rel, coalesced);
            (fsm, total_blocks)
        });

        if !fsm_blocks.is_empty() {
            for blk in fsm_blocks {
                page::mark_block_free_for_fsm(index_rel, blk);
            }
            pg_sys::IndexFreeSpaceMapVacuum(index_rel.as_ptr());
        }

        reclaimed_blocks
    })
}

/// Cleanup after vacuum: harvest retired segments & unlinked directory/router
/// ranges, recycle blocks into the extent free list + PostgreSQL FSM, and
/// return up-to-date relation page/tuple counts (`AV-19`).
#[pg_guard]
pub unsafe extern "C-unwind" fn amvacuumcleanup(
    info: *mut pg_sys::IndexVacuumInfo,
    stats: *mut pg_sys::IndexBulkDeleteResult,
) -> *mut pg_sys::IndexBulkDeleteResult {
    if info.is_null() {
        return stats;
    }
    if (*info).analyze_only {
        return stats;
    }

    let index_rel = PgRelation::from_pg((*info).index);
    let had_bulkdelete = !stats.is_null();
    let results = if had_bulkdelete {
        stats
    } else {
        PgBox::<pg_sys::IndexBulkDeleteResult>::alloc0().into_pg()
    };

    let reclaimed = reclaim_retired_segments(&index_rel);
    (*results).pages_deleted = (*results).pages_deleted.saturating_add(reclaimed);
    (*results).num_pages = pg_sys::RelationGetNumberOfBlocksInFork(
        index_rel.as_ptr(),
        pg_sys::ForkNumber::MAIN_FORKNUM,
    );

    if !had_bulkdelete {
        let meta = AgentVecMetaPage::fetch(&index_rel);
        let directory = meta.load_directory(&index_rel);
        let live: u64 = directory
            .searchable()
            .map(|seg| AgentVecSegmentHeader::load(&index_rel, seg.header).live_entries())
            .sum();
        (*results).num_index_tuples = live as f64;
    }

    results
}
