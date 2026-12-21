//! A Page is a Postgres abstraction for a slice of memory you can write to
//! It is usually 8kb and has a special layout. See https://www.postgresql.org/docs/current/storage-page-layout.html

use pg_sys::Page;
use pgrx::{
    pg_sys::{BlockNumber, BufferGetPage, OffsetNumber, ReadBufferMode, BLCKSZ},
    *,
};
use std::ops::Deref;

use super::{
    buffer::{LockedBufferExclusive, LockedBufferShare},
    ports::PageGetItemChecked,
    ReadableBuffer,
};
pub struct WritablePage<'a> {
    buffer: LockedBufferExclusive<'a>,
    page: Page,
    state: *mut pg_sys::GenericXLogState,
    committed: bool,
}

pub const TSV_PAGE_ID: u16 = 0xAE24; /* magic number, generated randomly */

/// PageType identifies different types of pages in our index.
/// The layout of any one type should be consistent
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PageType {
    MetaV1 = 0,
    Node = 1,
    PqQuantizerDef = 2,
    PqQuantizerVector = 3,
    SbqMeansV1 = 4,
    SbqNode = 5,
    MetaV2 = 6,
    SbqMeans = 7,
    Meta = 8,
    RabitqNode = 9,
    RabitqMetadata = 10,
    IvfMeta = 11,
    IvfListDirectory = 12,
    IvfCentroids = 13,
    IvfQuantizerMetadata = 14,
    IvfEntry = 15,
    IvfListHeader = 16,
    IvfSegmentList = 17,
    IvfActiveBuffer = 18,
    IvfFreeList = 19,
    HnswMeta = 20,
    HnswNode = 21,
    HnswCalibration = 22,
    HnswFreePages = 23,
    AgentVecMeta = 24,
    AgentVecDirectory = 25,
    AgentVecSegmentHeader = 26,
    AgentVecFlatPage = 27,
}

impl PageType {
    pub fn from_u8(value: u8) -> Self {
        match value {
            0 => PageType::MetaV1,
            1 => PageType::Node,
            2 => PageType::PqQuantizerDef,
            3 => PageType::PqQuantizerVector,
            4 => PageType::SbqMeansV1,
            5 => PageType::SbqNode,
            6 => PageType::MetaV2,
            7 => PageType::SbqMeans,
            8 => PageType::Meta,
            9 => PageType::RabitqNode,
            10 => PageType::RabitqMetadata,
            11 => PageType::IvfMeta,
            12 => PageType::IvfListDirectory,
            13 => PageType::IvfCentroids,
            14 => PageType::IvfQuantizerMetadata,
            15 => PageType::IvfEntry,
            16 => PageType::IvfListHeader,
            17 => PageType::IvfSegmentList,
            18 => PageType::IvfActiveBuffer,
            19 => PageType::IvfFreeList,
            20 => PageType::HnswMeta,
            21 => PageType::HnswNode,
            22 => PageType::HnswCalibration,
            23 => PageType::HnswFreePages,
            24 => PageType::AgentVecMeta,
            25 => PageType::AgentVecDirectory,
            26 => PageType::AgentVecSegmentHeader,
            27 => PageType::AgentVecFlatPage,
            _ => panic!("Unknown PageType number {}", value),
        }
    }

    /// `ChainTape` supports chaining of pages that might contain large data.
    /// This is not supported for all page types.  Note that `Tape` requires
    /// that the page type not be chained.
    pub fn is_chained(self) -> bool {
        matches!(self, PageType::SbqMeans)
            || matches!(self, PageType::Meta)
            || matches!(self, PageType::IvfMeta)
            || matches!(self, PageType::IvfListDirectory)
            || matches!(self, PageType::IvfCentroids)
            || matches!(self, PageType::IvfQuantizerMetadata)
            || matches!(self, PageType::IvfEntry)
            || matches!(self, PageType::IvfListHeader)
            || matches!(self, PageType::IvfSegmentList)
            || matches!(self, PageType::IvfFreeList)
            || matches!(self, PageType::HnswCalibration)
            || matches!(self, PageType::AgentVecDirectory)
    }
}

/// This is the Tsv-specific data that goes on every "diskann-owned" page
/// It is placed at the end of a page in the "special" area
#[repr(C)]
struct TsvPageOpaqueData {
    page_type: u8, // stores the PageType enum as an integer (u8 because we doubt we'll have more than 256 types).
    _reserved: u8, // don't waste bytes, may be able to reuse later. For now: 0
    page_id: u16, //  A magic ID for debuging to identify the page as a "diskann-owned". Should be last.
}

impl TsvPageOpaqueData {
    fn new(page_type: PageType) -> Self {
        Self {
            page_type: page_type as u8,
            _reserved: 0,
            page_id: TSV_PAGE_ID,
        }
    }

    /// Safety: unsafe because no verification done. Blind cast.
    #[inline(always)]
    unsafe fn with_page(page: Page) -> *mut TsvPageOpaqueData {
        let sp = super::ports::PageGetSpecialPointer(page);
        sp.cast::<TsvPageOpaqueData>()
    }

    /// Safety: Safe because of the verify call that checks a magic number
    fn read_from_page(page: &Page) -> &TsvPageOpaqueData {
        unsafe {
            let ptr = Self::with_page(*page);
            (*ptr).verify();
            ptr.as_ref().unwrap()
        }
    }

    fn verify(&self) {
        assert_eq!(self.page_id, TSV_PAGE_ID);
        PageType::from_u8(self.page_type);
    }
}

/// WritablePage implements and RAII-guarded Page that you can write to.
/// All writes will be WAL-logged.
///
/// It is probably not a good idea to hold on to a WritablePage for a long time.
impl<'a> WritablePage<'a> {
    /// new creates a totally new page on a relation by extending the relation
    pub fn new(index: &'a PgRelation, page_type: PageType) -> Self {
        let buffer = LockedBufferExclusive::new(index);

        unsafe {
            let state = pg_sys::GenericXLogStart(index.as_ptr());
            let page = pg_sys::GenericXLogRegisterBuffer(state, *buffer, 0);
            let mut new = Self {
                buffer,
                page,
                state,
                committed: false,
            };
            new.reinit(page_type);
            new
        }
    }

    /// Allocate a single page, checking PostgreSQL's index Free Space Map
    /// (`GetFreeIndexPage`) first and verifying the `HnswFreePages` recyclable
    /// tag under `BUFFER_LOCK_EXCLUSIVE` before falling back to extending the
    /// relation (AV-19).  Never use this for block 0 or for contiguous runs.
    pub fn new_recyclable(index: &'a PgRelation, page_type: PageType) -> Self {
        unsafe {
            let nblocks = pg_sys::RelationGetNumberOfBlocksInFork(
                index.as_ptr(),
                pg_sys::ForkNumber::MAIN_FORKNUM,
            );
            for _ in 0..8 {
                let blk = pg_sys::GetFreeIndexPage(index.as_ptr());
                if blk == pg_sys::InvalidBlockNumber {
                    break;
                }
                if blk == 0 || blk >= nblocks {
                    continue;
                }
                let buffer = LockedBufferExclusive::read(index, blk);
                let raw_page = pg_sys::BufferGetPage(*buffer);
                if is_recyclable_free_page(raw_page) {
                    let state = pg_sys::GenericXLogStart(index.as_ptr());
                    let page = pg_sys::GenericXLogRegisterBuffer(
                        state,
                        *buffer,
                        pg_sys::GENERIC_XLOG_FULL_IMAGE as i32,
                    );
                    let mut reused = Self {
                        buffer,
                        page,
                        state,
                        committed: false,
                    };
                    reused.reinit(page_type);
                    return reused;
                }
                drop(buffer);
            }
        }
        Self::new(index, page_type)
    }

    /// Reinitialize an arbitrary existing block (e.g. from an extent free-list
    /// reservation whose previous `PageType` may have been an HNSW node page
    /// rather than a TSV page) as a fresh `page_type` page under `GenericXLog`.
    pub unsafe fn overwrite_existing(
        index: &'a PgRelation,
        block: BlockNumber,
        page_type: PageType,
    ) -> Self {
        let buffer = LockedBufferExclusive::read(index, block);
        let state = pg_sys::GenericXLogStart(index.as_ptr());
        let page = pg_sys::GenericXLogRegisterBuffer(
            state,
            *buffer,
            pg_sys::GENERIC_XLOG_FULL_IMAGE as i32,
        );
        let mut p = Self {
            buffer,
            page,
            state,
            committed: false,
        };
        p.reinit(page_type);
        p
    }

    pub fn reinit(&mut self, page_type: PageType) {
        unsafe {
            pg_sys::PageInit(
                self.page,
                pg_sys::BLCKSZ as usize,
                std::mem::size_of::<TsvPageOpaqueData>(),
            );
            *TsvPageOpaqueData::with_page(self.page) = TsvPageOpaqueData::new(page_type);
        }
    }

    pub fn modify(index: &'a PgRelation, block: BlockNumber) -> Self {
        let buffer = LockedBufferExclusive::read(index, block);
        Self::modify_with_buffer(index, buffer)
    }

    pub fn add_item(&mut self, data: &[u8]) -> OffsetNumber {
        let size = data.len();
        assert!(self.get_free_space() >= size);
        unsafe { self.add_item_unchecked(data) }
    }

    pub unsafe fn add_item_unchecked(&mut self, data: &[u8]) -> OffsetNumber {
        let size = data.len();
        assert!(size < BLCKSZ as usize);

        let offset_number = pg_sys::PageAddItemExtended(
            self.page,
            data.as_ptr() as _,
            size,
            pg_sys::InvalidOffsetNumber,
            0,
        );

        assert!(offset_number != pg_sys::InvalidOffsetNumber);
        offset_number
    }

    /// get a writable page for cleanup(vacuum) operations.
    pub unsafe fn cleanup(index: &'a PgRelation, block: BlockNumber) -> Self {
        let buffer = LockedBufferExclusive::read_for_cleanup(index, block);
        Self::modify_with_buffer(index, buffer)
    }

    // Safety: Safe because it verifies the page
    fn modify_with_buffer(index: &'a PgRelation, buffer: LockedBufferExclusive<'a>) -> Self {
        unsafe {
            let state = pg_sys::GenericXLogStart(index.as_ptr());
            let page = pg_sys::GenericXLogRegisterBuffer(state, *buffer, 0);
            //this check the page
            _ = TsvPageOpaqueData::read_from_page(&page);
            Self {
                buffer,
                page,
                state,
                committed: false,
            }
        }
    }

    pub fn get_buffer(&self) -> &LockedBufferExclusive<'_> {
        &self.buffer
    }

    pub fn get_block_number(&self) -> BlockNumber {
        self.buffer.get_block_number()
    }

    fn get_free_space(&self) -> usize {
        unsafe { pg_sys::PageGetFreeSpace(self.page) }
    }

    /// The actual free space that can be used to store data.
    /// See https://github.com/postgres/postgres/blob/0164a0f9ee12e0eff9e4c661358a272ecd65c2d4/src/backend/storage/page/bufpage.c#L304
    pub fn get_aligned_free_space(&self) -> usize {
        let free_space = self.get_free_space();
        free_space - (free_space % 8)
    }

    pub fn get_type(&self) -> PageType {
        unsafe {
            let opaque_data =
            //safe to do because self.page was already verified during construction
            TsvPageOpaqueData::with_page(self.page);

            PageType::from_u8((*opaque_data).page_type)
        }
    }

    pub fn set_types(&self, new: PageType) {
        unsafe {
            let opaque_data =
            //safe to do because self.page was already verified during construction
            TsvPageOpaqueData::with_page(self.page);

            (*opaque_data).page_type = new as u8;
        }
    }
    /// commit saves all the changes to the page.
    /// Note that this will consume the page and make it unusable after the call.
    pub fn commit(mut self) {
        unsafe {
            pg_sys::MarkBufferDirty(*self.buffer);
            pg_sys::GenericXLogFinish(self.state);
        }
        self.committed = true;
    }
}

impl Drop for WritablePage<'_> {
    // drop aborts the xlog if it has not been committed.
    fn drop(&mut self) {
        if !self.committed {
            unsafe {
                pg_sys::GenericXLogAbort(self.state);
            };
        }
    }
}

/// Mark a reclaimed index block as recyclable and register it in PostgreSQL's
/// index Free Space Map (`RecordFreeIndexPage`, AV-19).
pub unsafe fn mark_block_free_for_fsm(index: &PgRelation, block: pg_sys::BlockNumber) {
    if block == 0 || block == pg_sys::InvalidBlockNumber {
        return;
    }
    let nblocks =
        pg_sys::RelationGetNumberOfBlocksInFork(index.as_ptr(), pg_sys::ForkNumber::MAIN_FORKNUM);
    if block >= nblocks {
        return;
    }
    let buf = pg_sys::ReadBufferExtended(
        index.as_ptr(),
        pg_sys::ForkNumber::MAIN_FORKNUM,
        block,
        ReadBufferMode::RBM_NORMAL,
        super::buffer::current_buffer_access_strategy(),
    );
    pg_sys::LockBuffer(buf, pg_sys::BUFFER_LOCK_EXCLUSIVE as i32);
    let state = pg_sys::GenericXLogStart(index.as_ptr());
    let page = pg_sys::GenericXLogRegisterBuffer(
        state,
        buf,
        pg_sys::GENERIC_XLOG_FULL_IMAGE as i32,
    );
    pg_sys::PageInit(
        page,
        pg_sys::BLCKSZ as usize,
        std::mem::size_of::<TsvPageOpaqueData>(),
    );
    *TsvPageOpaqueData::with_page(page) = TsvPageOpaqueData::new(PageType::HnswFreePages);
    pg_sys::MarkBufferDirty(buf);
    pg_sys::GenericXLogFinish(state);
    pg_sys::UnlockReleaseBuffer(buf);
    pg_sys::RecordFreeIndexPage(index.as_ptr(), block);
}

/// Whether a locked page obtained from `GetFreeIndexPage` is genuinely free
/// and unclaimed (either an uninitialized zero page or tagged `HnswFreePages`).
#[inline]
pub unsafe fn is_recyclable_free_page(page: pg_sys::Page) -> bool {
    let header = page.cast::<pg_sys::PageHeaderData>();
    if (*header).pd_upper == 0 {
        return true;
    }
    if (*header).pd_special as usize
        != pg_sys::BLCKSZ as usize - std::mem::size_of::<TsvPageOpaqueData>()
    {
        return false;
    }
    let opaque = TsvPageOpaqueData::with_page(page);
    (*opaque).page_id == TSV_PAGE_ID && (*opaque).page_type == PageType::HnswFreePages as u8
}

/// Flush a contiguous block range of the relation's main fork to the kernel
/// (only dirty pages are written).  Unlike `FlushRelationBuffers`, this never
/// touches buffers the caller holds content locks on, so it is safe inside a
/// header/meta update closure (where `FlushRelationBuffers` would try to flush
/// the locked page and self-deadlock on its content lock).
pub unsafe fn flush_block_range(index: &PgRelation, start: pg_sys::BlockNumber, count: u32) {
    let nblocks =
        pg_sys::RelationGetNumberOfBlocksInFork(index.as_ptr(), pg_sys::ForkNumber::MAIN_FORKNUM);
    for i in 0..count {
        let block = start + i as pg_sys::BlockNumber;
        if block >= nblocks {
            break;
        }
        let buf = pg_sys::ReadBufferExtended(
            index.as_ptr(),
            pg_sys::ForkNumber::MAIN_FORKNUM,
            block,
            ReadBufferMode::RBM_NORMAL,
            super::buffer::current_buffer_access_strategy(),
        );
        pg_sys::FlushOneBuffer(buf);
        pg_sys::ReleaseBuffer(buf);
    }
}

/// The usable bytes for one item on a freshly initialized TSV page — exactly
/// what `WritablePage::get_aligned_free_space` reports on a fresh page.  Used
/// by callers that must size a block allocation for a multi-page item write
/// before writing it (e.g. the IVF reclamation allocator).
pub fn tsv_fresh_page_capacity() -> usize {
    let header = std::mem::offset_of!(pg_sys::PageHeaderData, pd_linp);
    let free = pg_sys::BLCKSZ as usize - header - std::mem::size_of::<TsvPageOpaqueData>();
    free - free % 8
}

/// Rewrite a page whose buffer is ALREADY pinned and exclusively locked by the
/// caller, replacing its content with `bytes` as its only item (offset 1).
///
/// This is for callers that must hold the buffer lock across a multi-step
/// operation (e.g. the IVF list-header read-modify-write under the header's
/// content lock).  WAL-logged via GenericXLog; the caller keeps the lock.
pub unsafe fn write_single_item_page_locked(
    index: &PgRelation,
    buffer: &LockedBufferExclusive,
    page_type: PageType,
    bytes: &[u8],
) {
    let state = pg_sys::GenericXLogStart(index.as_ptr());
    let page = pg_sys::GenericXLogRegisterBuffer(state, **buffer, 0);
    pg_sys::PageInit(
        page,
        pg_sys::BLCKSZ as usize,
        std::mem::size_of::<TsvPageOpaqueData>(),
    );
    *TsvPageOpaqueData::with_page(page) = TsvPageOpaqueData::new(page_type);
    let off = pg_sys::PageAddItemExtended(
        page,
        bytes.as_ptr() as _,
        bytes.len(),
        pg_sys::InvalidOffsetNumber,
        0,
    );
    assert!(off != pg_sys::InvalidOffsetNumber);
    pg_sys::MarkBufferDirty(**buffer);
    pg_sys::GenericXLogFinish(state);
}

/// Write block 0 of `INIT_FORKNUM` with a single item (used by `ambuildempty`
/// for unlogged indexes so crash recovery restores a valid empty index image).
///
/// Uses `log_newpage_buffer` rather than `GenericXLog` because `GenericXLog`
/// skips WAL emission for `RELPERSISTENCE_UNLOGGED` relations, whereas
/// PostgreSQL requires `INIT_FORKNUM` to be WAL-logged so crash recovery can
/// copy it over `MAIN_FORKNUM`.
pub unsafe fn write_init_fork_single_item_page(
    index: &PgRelation,
    page_type: PageType,
    bytes: &[u8],
) {
    let buf = pg_sys::ReadBufferExtended(
        index.as_ptr(),
        pg_sys::ForkNumber::INIT_FORKNUM,
        pg_sys::InvalidBlockNumber,
        ReadBufferMode::RBM_NORMAL,
        std::ptr::null_mut(),
    );
    pg_sys::LockBuffer(buf, pg_sys::BUFFER_LOCK_EXCLUSIVE as i32);
    let page = pg_sys::BufferGetPage(buf);
    pg_sys::PageInit(
        page,
        pg_sys::BLCKSZ as usize,
        std::mem::size_of::<TsvPageOpaqueData>(),
    );
    *TsvPageOpaqueData::with_page(page) = TsvPageOpaqueData::new(page_type);
    let off = pg_sys::PageAddItemExtended(
        page,
        bytes.as_ptr() as _,
        bytes.len(),
        pg_sys::InvalidOffsetNumber,
        0,
    );
    assert!(off != pg_sys::InvalidOffsetNumber);
    pg_sys::MarkBufferDirty(buf);
    pg_sys::log_newpage_buffer(buf, true);
    pg_sys::UnlockReleaseBuffer(buf);
}

impl Deref for WritablePage<'_> {
    type Target = Page;
    fn deref(&self) -> &Self::Target {
        &self.page
    }
}

pub struct ReadablePage<'a> {
    buffer: LockedBufferShare<'a>,
    page: Page,
}

impl<'a> ReadablePage<'a> {
    /// new creates a totally new page on a relation by extending the relation
    pub unsafe fn read(index: &'a PgRelation, block: BlockNumber) -> Self {
        let buffer = LockedBufferShare::read(index, block);
        let page = BufferGetPage(*buffer);
        Self { buffer, page }
    }

    pub fn get_type(&self) -> PageType {
        let opaque_data = TsvPageOpaqueData::read_from_page(&self.page);
        PageType::from_u8(opaque_data.page_type)
    }

    pub fn get_buffer(&self) -> &LockedBufferShare<'_> {
        &self.buffer
    }

    // Safety: unsafe because no verification of the offset is done.
    pub unsafe fn get_item_unchecked(
        self,
        offset: pgrx::pg_sys::OffsetNumber,
    ) -> ReadableBuffer<'a> {
        // The item's start and length both come off the page, so bound them
        // before handing the payload to a parser (`PageGetItem` alone does not).
        let (ptr, len) = PageGetItemChecked(self.page, offset);
        ReadableBuffer {
            _page: self,
            ptr,
            len,
        }
    }
}

/// Type of a raw page, for callers that hold a buffer rather than a
/// [`ReadablePage`] (the read-modify-write parsers).
///
/// The opaque area's magic is checked first: the parsers use this to reject a
/// pointer that does not name a page of the type they expect, and a page that
/// is not a vectorscale page at all has no meaningful type byte to compare.
///
/// # Safety
///
/// `page` must point to a valid page.
pub unsafe fn page_type_of(page: pg_sys::Page) -> PageType {
    let opaque_data = TsvPageOpaqueData::with_page(page);
    if (*opaque_data).page_id != TSV_PAGE_ID {
        crate::util::corrupt_data(format!(
            "page's special area is not a vectorscale opaque area (page_id = {:#06x})",
            (*opaque_data).page_id
        ));
    }
    PageType::from_u8((*opaque_data).page_type)
}

impl Deref for ReadablePage<'_> {
    type Target = Page;
    fn deref(&self) -> &Self::Target {
        &self.page
    }
}
