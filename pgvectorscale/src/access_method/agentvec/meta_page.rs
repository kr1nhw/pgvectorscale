//! The AgentVec meta page (block 0).
//!
//! It holds the index-wide state that changes only when the *set* of segments
//! changes — never on a plain insert:
//!
//! ```text
//! magic, version, extension version
//! distance type, dimensions
//! directory pointer (+ block count)   -> block 1, republished copy-on-write
//! router region base (0 = none)       -> embedded hnswsq Vamana graph over
//!                                         owned IVF segments' centroids
//! free_list (+ pending_free_ranges)   -> multi-block extent pool reclaimed on VACUUM
//! next_segment_id, hot_segment_id
//! epoch, generation, num_tuples
//! ```
//!
//! The page is a single-item page (item at offset 1) so it can be rewritten
//! atomically under its buffer content lock.  The lock protocol is strictly
//! **meta → segment header**: a plain INSERT only ever takes a segment
//! header's lock (so inserts do not serialize on the meta page), while the
//! rare paths that create or seal a segment take the meta lock first and the
//! header lock inside it.  Nothing ever takes the meta lock while holding a
//! header lock, which is what keeps the order deadlock-free.

use pgrx::*;
use pgvectorscale_derive::{Readable, Writeable};
use rkyv::{Archive, Deserialize, Serialize};
use semver::Version;

use crate::access_method::distance::DistanceType;
use crate::access_method::ivf::segment::{IvfFreeList, IvfFreeRange};
use crate::access_method::node::{ReadableNode, WriteableNode};
use crate::util::buffer::LockedBufferExclusive;
use crate::util::chain::ChainTapeWriter;
use crate::util::page::{self, PageType, ReadablePage, WritablePage};
use crate::util::*;

/// Block holding the meta page.
pub const META_BLOCK_NUMBER: pg_sys::BlockNumber = 0;
/// Offset of the meta item within its page.
pub const META_OFFSET: pg_sys::OffsetNumber = 1;

const AGENTVEC_MAGIC_NUMBER: u32 = 0x4156_4543; // "AVEC"
const AGENTVEC_FORMAT_VERSION: u32 = 3;

/// Maximum multi-block extents stored in the 1-page `IvfFreeList` (`512 * 8B`
/// fits comfortably in one 8 KiB page so `ChainTapeWriter::reinit` never spills
/// to a second page).  Surplus and 1-block fragments are donated to PG's FSM.
const MAX_FREE_LIST_EXTENTS: usize = 512;

/// Maximum inline `pending_free_ranges` kept inside `AgentVecMetaPage` between
/// `VACUUM` runs (`192 * 8B = 1.5 KiB`, keeping `AgentVecMetaPage` well below
/// `BLCKSZ / 2`).
const MAX_PENDING_FREE_RANGES: usize = 192;

/// Per-index advisory-lock keys used to synchronize `begin_scan` index reads
/// (shared) against `amvacuumcleanup` retired-block reclamation (exclusive).
pub fn advisory_keys(index: &PgRelation) -> (i64, i64) {
    (0x4156_4543_i64, u32::from(index.oid()) as i64)
}

/// Index-wide AgentVec metadata.
#[derive(Clone, Debug, PartialEq, Archive, Deserialize, Serialize, Readable, Writeable)]
#[archive(check_bytes)]
pub struct AgentVecMetaPage {
    /// Magic number for sanity checks.
    magic_number: u32,
    /// On-disk format version.
    version: u32,
    /// Extension version that built the index.
    extension_version_when_built: String,
    /// Distance metric (`DistanceType` as u16).
    distance_type: u16,
    /// Number of vector dimensions.
    num_dimensions: u32,
    /// Pointer to the current published directory item.
    directory: ItemPointer,
    /// Blocks the current directory item occupies (0 = unknown).
    directory_blocks: u32,
    /// Base block of the router region (embedded hnswsq Vamana graph over
    /// owned IVF segments' centroids); 0 = not created yet.
    router_base: pg_sys::BlockNumber,
    /// Pointer to the single-page multi-block extent free list (`IvfFreeList`).
    free_list: ItemPointer,
    /// Blocks occupied by `free_list` (0 or 1).
    free_list_blocks: u32,
    /// Unlinked metadata/router block ranges awaiting safe harvest once
    /// `amvacuumcleanup` acquires the exclusive per-index advisory lock.
    pending_free_ranges: Vec<IvfFreeRange>,
    /// Id to hand to the next segment created.
    next_segment_id: u64,
    /// Id of the segment foreground inserts currently target.
    hot_segment_id: u64,
    /// Monotonic publication epoch (design §7.1).
    epoch: u64,
    /// Monotonic generation of the whole index.
    generation: u64,
    /// Rows the index counts as indexed (maintained approximately).
    num_tuples: u64,
    /// Timestamp (µs) of the last maintenance pass (0 = never maintained;
    /// `ambuild` initializes it so a fresh index is not due immediately).
    last_maintenance_at: i64,
}

impl AgentVecMetaPage {
    /// Create the meta page for a new index and write it to block 0.
    pub unsafe fn create(
        index: &PgRelation,
        num_dimensions: u32,
        distance_type: DistanceType,
    ) -> AgentVecMetaPage {
        let meta = Self::new_empty(num_dimensions, distance_type);
        meta.store(index, true);
        meta
    }

    /// Create and WAL-log an empty meta page on `INIT_FORKNUM` block 0 for
    /// `ambuildempty` (unlogged index crash recovery, AV-10).
    pub unsafe fn create_init_fork(
        index: &PgRelation,
        num_dimensions: u32,
        distance_type: DistanceType,
    ) {
        let meta = Self::new_empty(num_dimensions, distance_type);
        let bytes = meta.serialize_to_vec();
        page::write_init_fork_single_item_page(index, PageType::AgentVecMeta, &bytes);
    }

    unsafe fn new_empty(num_dimensions: u32, distance_type: DistanceType) -> AgentVecMetaPage {
        let version = Version::parse(env!("CARGO_PKG_VERSION")).unwrap();
        AgentVecMetaPage {
            magic_number: AGENTVEC_MAGIC_NUMBER,
            version: AGENTVEC_FORMAT_VERSION,
            extension_version_when_built: version.to_string(),
            distance_type: distance_type as u16,
            num_dimensions,
            directory: ItemPointer::new_invalid(),
            directory_blocks: 0,
            router_base: 0,
            free_list: ItemPointer::new_invalid(),
            free_list_blocks: 0,
            pending_free_ranges: Vec::new(),
            next_segment_id: 1,
            hot_segment_id: 0,
            epoch: 1,
            generation: 0,
            num_tuples: 0,
            last_maintenance_at: pg_sys::GetCurrentTimestamp(),
        }
    }

    /// Write the meta page.  `first_time` writes a fresh page at block 0;
    /// otherwise the existing page is rewritten in place.
    pub unsafe fn store(&self, index: &PgRelation, first_time: bool) {
        assert_eq!(self.magic_number, AGENTVEC_MAGIC_NUMBER);
        assert_eq!(self.version, AGENTVEC_FORMAT_VERSION);

        let bytes = self.serialize_to_vec();
        if first_time {
            let mut page = WritablePage::new(index, PageType::AgentVecMeta);
            let block = page.get_block_number();
            let offset = page.add_item(&bytes);
            page.commit();
            assert_eq!(block, META_BLOCK_NUMBER, "agentvec: meta must be block 0");
            assert_eq!(offset, META_OFFSET);
        } else {
            let mut page = WritablePage::modify(index, META_BLOCK_NUMBER);
            page.reinit(PageType::AgentVecMeta);
            page.add_item(&bytes);
            page.commit();
        }
    }

    /// Read the meta page.
    pub fn fetch(index: &PgRelation) -> AgentVecMetaPage {
        unsafe {
            let page = ReadablePage::read(index, META_BLOCK_NUMBER);
            assert!(
                page.get_type() == PageType::AgentVecMeta,
                "agentvec: block 0 is not an agentvec meta page"
            );
            let item = page.get_item_unchecked(META_OFFSET);
            let result = rkyv::from_bytes::<AgentVecMetaPage>(item.get_data_slice())
                .unwrap_or_else(|e| {
                    crate::util::corrupt_data(format!("agentvec: meta parse failed: {:?}", e))
                });
            assert_eq!(result.magic_number, AGENTVEC_MAGIC_NUMBER);
            assert_eq!(result.version, AGENTVEC_FORMAT_VERSION);
            result
        }
    }

    /// Read-modify-write the meta page under its exclusive content lock.
    ///
    /// The closure receives the meta parsed under the lock, so it always sees
    /// the current state (a concurrent creator's result included) and can
    /// decide to do nothing — the pattern that keeps "only one transaction
    /// performs the seal" true without an extra lock.
    pub unsafe fn update<R, F: FnOnce(&mut AgentVecMetaPage) -> R>(index: &PgRelation, f: F) -> R {
        let buffer = LockedBufferExclusive::read(index, META_BLOCK_NUMBER);
        let page = pg_sys::BufferGetPage(*buffer);
        // The item's length is page metadata: bound it to the page first.
        let item = crate::util::ports::PageGetItemSlice(page, META_OFFSET);
        let mut meta = rkyv::from_bytes::<AgentVecMetaPage>(item).unwrap_or_else(|e| {
            crate::util::corrupt_data(format!("agentvec: meta update parse failed: {:?}", e))
        });
        assert_eq!(meta.magic_number, AGENTVEC_MAGIC_NUMBER);
        assert_eq!(meta.version, AGENTVEC_FORMAT_VERSION);

        let result = f(&mut meta);
        let bytes = meta.serialize_to_vec();
        page::write_single_item_page_locked(index, &buffer, PageType::AgentVecMeta, &bytes);
        result
    }

    pub fn get_num_dimensions(&self) -> u32 {
        self.num_dimensions
    }

    pub fn get_distance_type(&self) -> DistanceType {
        DistanceType::from_u16(self.distance_type)
    }

    /// Pointer to the published directory item, if any.
    pub fn get_directory_pointer(&self) -> Option<ItemPointer> {
        if self.directory.is_valid() {
            Some(self.directory)
        } else {
            None
        }
    }

    /// Blocks the published directory item occupies.
    pub fn get_directory_blocks(&self) -> u32 {
        self.directory_blocks
    }

    /// Base block of the router region (0 = none).
    pub fn get_router_base(&self) -> pg_sys::BlockNumber {
        self.router_base
    }

    /// Record the router region's base block.
    pub fn set_router_base(&mut self, router_base: pg_sys::BlockNumber) {
        self.router_base = router_base;
    }

    /// Pointer to the multi-block extent free list, if any.
    pub fn get_free_list_pointer(&self) -> Option<ItemPointer> {
        if self.free_list.is_valid() {
            Some(self.free_list)
        } else {
            None
        }
    }

    pub fn get_next_segment_id(&self) -> u64 {
        self.next_segment_id
    }

    pub fn get_hot_segment_id(&self) -> u64 {
        self.hot_segment_id
    }

    pub fn get_epoch(&self) -> u64 {
        self.epoch
    }

    pub fn get_generation(&self) -> u64 {
        self.generation
    }

    pub fn get_num_tuples(&self) -> u64 {
        self.num_tuples
    }

    /// Queue an unlinked range of blocks (superseded directory chain or old
    /// router region) for reclamation on the next `VACUUM`.
    pub fn record_pending_free_range(&mut self, start_block: pg_sys::BlockNumber, num_blocks: u32) {
        if start_block == 0 || start_block == pg_sys::InvalidBlockNumber || num_blocks == 0 {
            return;
        }
        self.pending_free_ranges.push(IvfFreeRange {
            start_block,
            num_blocks,
        });
        if self.pending_free_ranges.len() > MAX_PENDING_FREE_RANGES {
            self.pending_free_ranges = coalesce_ranges(std::mem::take(&mut self.pending_free_ranges));
            if self.pending_free_ranges.len() > MAX_PENDING_FREE_RANGES {
                // Keep the largest ranges so the single-page meta item never
                // overflows even if autovacuum is disabled indefinitely.
                self.pending_free_ranges
                    .sort_unstable_by(|a, b| b.num_blocks.cmp(&a.num_blocks));
                self.pending_free_ranges.truncate(MAX_PENDING_FREE_RANGES);
                self.pending_free_ranges
                    .sort_unstable_by_key(|r| r.start_block);
            }
        }
    }

    /// Drain queued unlinked block ranges.  Callers MUST hold the exclusive
    /// per-index advisory lock (`advisory_keys(index)`).
    pub fn take_pending_free_ranges(&mut self) -> Vec<IvfFreeRange> {
        std::mem::take(&mut self.pending_free_ranges)
    }

    /// Record a newly published directory item, queuing the superseded
    /// directory's contiguous block range (when known) for deferred reclamation.
    pub fn set_directory(&mut self, pointer: ItemPointer, blocks: u32) {
        if self.directory.is_valid()
            && self.directory_blocks > 0
            && self.directory.block_number != pointer.block_number
        {
            let old_start = self.directory.block_number;
            let old_blocks = self.directory_blocks;
            self.record_pending_free_range(old_start, old_blocks);
        }
        self.directory = pointer;
        self.directory_blocks = blocks;
    }

    /// Record the segment foreground inserts target from now on.
    pub fn set_hot_segment_id(&mut self, segment_id: u64) {
        self.hot_segment_id = segment_id;
    }

    /// Consume the next segment id.
    pub fn take_next_segment_id(&mut self) -> u64 {
        let id = self.next_segment_id;
        self.next_segment_id += 1;
        id
    }

    /// Advance the publication epoch.
    pub fn bump_epoch(&mut self) -> u64 {
        self.epoch += 1;
        self.epoch
    }

    /// Advance the index generation.
    pub fn bump_generation(&mut self) -> u64 {
        self.generation += 1;
        self.generation
    }

    /// Set the approximate indexed row count.
    pub fn set_num_tuples(&mut self, num_tuples: u64) {
        self.num_tuples = num_tuples;
    }

    /// Timestamp (µs) of the last maintenance pass.
    pub fn get_last_maintenance_at(&self) -> i64 {
        self.last_maintenance_at
    }

    /// Record a maintenance pass at the current time.
    pub fn mark_maintained(&mut self) {
        self.last_maintenance_at = unsafe { pg_sys::GetCurrentTimestamp() };
    }

    /// The published directory of this index.
    pub fn load_directory(&self, index: &PgRelation) -> super::directory::AgentVecDirectory {
        match self.get_directory_pointer() {
            Some(pointer) => super::directory::AgentVecDirectory::load(index, pointer),
            None => super::directory::AgentVecDirectory::new(),
        }
    }

    /// Republish `ranges` into this meta page's 1-block `IvfFreeList` (keeping
    /// up to `MAX_FREE_LIST_EXTENTS` multi-block extents and returning any
    /// 1-block fragments or overflow blocks so the caller can donate them to
    /// PostgreSQL's index Free Space Map).
    pub unsafe fn store_free_extents_locked(
        &mut self,
        index: &PgRelation,
        ranges: Vec<IvfFreeRange>,
    ) -> Vec<pg_sys::BlockNumber> {
        let mut combined = match self.get_free_list_pointer() {
            Some(p) => IvfFreeList::load(index, p).ranges,
            None => Vec::new(),
        };
        combined.extend(ranges);
        let coalesced = coalesce_ranges(combined);

        let mut extents: Vec<IvfFreeRange> = Vec::new();
        let mut fsm_blocks: Vec<pg_sys::BlockNumber> = Vec::new();
        for r in coalesced {
            if r.start_block == 0 || r.num_blocks == 0 {
                continue;
            }
            if r.num_blocks == 1 {
                fsm_blocks.push(r.start_block);
            } else {
                extents.push(r);
            }
        }

        if extents.len() > MAX_FREE_LIST_EXTENTS {
            // Keep the largest contiguous extents in the multi-block allocator
            // and donate the smallest surplus extents to PostgreSQL's FSM.
            extents.sort_unstable_by(|a, b| b.num_blocks.cmp(&a.num_blocks));
            for overflow in extents.drain(MAX_FREE_LIST_EXTENTS..) {
                for i in 0..overflow.num_blocks {
                    fsm_blocks.push(overflow.start_block + i as pg_sys::BlockNumber);
                }
            }
            extents.sort_unstable_by_key(|r| r.start_block);
        }

        let list = IvfFreeList { ranges: extents };
        let bytes = list.serialize_to_vec();
        let mut stats = crate::access_method::stats::WriteStats::default();
        let (ptr, blocks) = match self.get_free_list_pointer() {
            Some(old_ptr) => {
                let mut tape = ChainTapeWriter::reinit(
                    index,
                    PageType::IvfFreeList,
                    &mut stats,
                    old_ptr.block_number,
                );
                tape.write_counted(&bytes)
            }
            None if !list.ranges.is_empty() => {
                let page = WritablePage::new_recyclable(index, PageType::IvfFreeList);
                let blk = page.get_block_number();
                page.commit();
                let mut tape =
                    ChainTapeWriter::reinit(index, PageType::IvfFreeList, &mut stats, blk);
                tape.write_counted(&bytes)
            }
            None => (ItemPointer::new_invalid(), 0),
        };
        if ptr.is_valid() {
            self.free_list = ptr;
            self.free_list_blocks = blocks.min(1);
        }
        fsm_blocks
    }

    /// Reserve a contiguous extent of `need` blocks while already holding the
    /// meta page's exclusive content lock.  Any 1-block remainder left by
    /// splitting an extent is donated to PostgreSQL's index FSM.
    pub unsafe fn allocate_range_locked(
        &mut self,
        index: &PgRelation,
        need: u32,
    ) -> Option<pg_sys::BlockNumber> {
        if need == 0 {
            return None;
        }
        let ptr = self.get_free_list_pointer()?;
        let mut list = IvfFreeList::load(index, ptr);
        // Best-fit search to minimize fragmentation of large SoA extents.
        let pos = list
            .ranges
            .iter()
            .enumerate()
            .filter(|(_, r)| r.num_blocks >= need)
            .min_by_key(|(_, r)| r.num_blocks)
            .map(|(i, _)| i)?;
        let range = list.ranges.remove(pos);
        let rem = range.num_blocks - need;
        if rem >= 2 {
            list.ranges.push(IvfFreeRange {
                start_block: range.start_block + need as pg_sys::BlockNumber,
                num_blocks: rem,
            });
        } else if rem == 1 {
            page::mark_block_free_for_fsm(
                index,
                range.start_block + need as pg_sys::BlockNumber,
            );
        }
        let bytes = list.serialize_to_vec();
        let mut stats = crate::access_method::stats::WriteStats::default();
        let mut tape =
            ChainTapeWriter::reinit(index, PageType::IvfFreeList, &mut stats, ptr.block_number);
        let (new_ptr, blocks) = tape.write_counted(&bytes);
        self.free_list = new_ptr;
        self.free_list_blocks = blocks.min(1);
        Some(range.start_block)
    }

    /// Reserve a contiguous extent of `need` blocks from the index-level free
    /// list (acquiring the meta page lock).  Returns `None` when no extent of
    /// at least `need` blocks is available.
    pub unsafe fn allocate_range(index: &PgRelation, need: u32) -> Option<pg_sys::BlockNumber> {
        if need == 0 {
            return None;
        }
        if Self::fetch(index).get_free_list_pointer().is_none() {
            return None;
        }
        Self::update(index, |meta| meta.allocate_range_locked(index, need))
    }
}

/// Sort and coalesce adjacent or overlapping block ranges.
pub fn coalesce_ranges(mut ranges: Vec<IvfFreeRange>) -> Vec<IvfFreeRange> {
    ranges.retain(|r| r.start_block != 0 && r.start_block != pg_sys::InvalidBlockNumber && r.num_blocks > 0);
    ranges.sort_unstable_by_key(|r| r.start_block);
    let mut coalesced: Vec<IvfFreeRange> = Vec::with_capacity(ranges.len());
    for r in ranges {
        match coalesced.last_mut() {
            Some(last) => {
                let last_end = last.start_block.saturating_add(last.num_blocks);
                if r.start_block <= last_end {
                    let r_end = r.start_block.saturating_add(r.num_blocks);
                    if r_end > last_end {
                        last.num_blocks = r_end - last.start_block;
                    }
                } else {
                    coalesced.push(r);
                }
            }
            None => coalesced.push(r),
        }
    }
    coalesced
}
