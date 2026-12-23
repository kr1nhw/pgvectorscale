//! IVF entry page management.
//!
//! Entry pages (Page 3+) store vectors assigned to each inverted list.
//!
//! A list's entries are serialized as a tightly-packed struct-of-arrays (SoA)
//! byte stream (see `serialize_entries` / `IvfEntrySlice`), then written as a
//! single chained item.

use pgrx::pg_sys::BlockNumber;
use pgrx::*;
use rkyv::{Archive, Deserialize, Serialize};

use crate::access_method::ivf::segment::{IvfActiveBuffer, IvfSegment};
use crate::access_method::quantization::rabitq::{margin_bit_scale, padded_dim, RabitqVector};
use crate::access_method::quantization::rabitq_fastscan::{transpose_1bit_batch_into, BATCH_SIZE};
use crate::util::page::{PageType, ReadablePage, WritablePage};
use crate::util::ports::{PageGetItem, PageGetItemChecked, PageGetItemId, PageGetMaxOffsetNumber};
use crate::util::*;

/// Magic for the SoA entry byte stream.
const IVF_ENTRY_MAGIC: u32 = 0x49564631; // "IVF1"

/// Header size: magic(4) + num_entries(4) + code_len(2) + num_bits(1) +
/// dim(2) + padding(3) = 16 bytes.
const ENTRY_HEADER_SIZE: usize = 16;

/// Packed heap-tid size: block number (u32) + offset (u16).
const TID_SIZE: usize = 6;

/// Hard upper bound on serialized byte size of a single sealed `IvfSegment`
/// (4 MiB).  Keeping individual SoA segments `<= 4 MiB` bounds both the
/// writer's `serialize_entries` buffer (AV-27a) and the reader's sticky
/// `IvfEntryReader.scratch` `smgrreadv` burst buffer (AV-30a) across all
/// dimensions and bit-widths.
pub const MAX_SOA_SEGMENT_BYTES: usize = 4 * 1024 * 1024;

/// Approximate in-memory RAM footprint of one buffered `IvfEntry` (accounting
/// for `padded_dim(dim)` on `RabitqVector::packed_code` and allocator header
/// overhead, AV-27a).
#[inline]
pub fn in_memory_entry_bytes(num_bits: u8, dim: usize) -> usize {
    let d_pad = padded_dim(dim);
    let code_bytes = (d_pad.saturating_mul(num_bits as usize)).div_ceil(8);
    std::mem::size_of::<IvfEntry>() + code_bytes + 32
}

/// Maximum entries a single sealed `IvfSegment` may hold while staying within
/// [`MAX_SOA_SEGMENT_BYTES`] (at least one 32-row SIMD FastScan batch, and at
/// most `hard_cap`).
#[inline]
pub fn max_entries_for_segment_cap(num_bits: u8, dim: usize, hard_cap: usize) -> usize {
    let d_pad = padded_dim(dim);
    let code_bytes = (d_pad.saturating_mul(num_bits as usize)).div_ceil(8);
    let disk_entry = TID_SIZE + code_bytes + 12;
    let by_bytes = MAX_SOA_SEGMENT_BYTES.saturating_sub(ENTRY_HEADER_SIZE) / disk_entry.max(1);
    let batch_aligned = (by_bytes / BATCH_SIZE) * BATCH_SIZE;
    batch_aligned.clamp(BATCH_SIZE, hard_cap.max(BATCH_SIZE))
}

/// A single entry in an IVF inverted list (in-memory representation).
#[derive(Clone, Debug, PartialEq)]
pub struct IvfEntry {
    /// Heap tuple ID (ctid) pointing to the original row
    pub heap_tid: ItemPointer,
    /// Centroid-relative RaBitQ code.
    pub code: RabitqVector,
}

impl IvfEntry {
    /// Create a new entry.
    pub fn new(heap_tid: ItemPointer, code: RabitqVector) -> Self {
        Self { heap_tid, code }
    }
}

/// Extract 8 bits of plane 0 (`ex_plane = false`, sign bits) or plane 1
/// (`ex_plane = true`, magnitude ex bits) at `plane_col` from a 2-bit packed
/// RaBitQ code (`4` dims per byte: bit `2j` = sign, bit `2j+1` = ex).
#[inline]
fn extract_2bit_plane_byte(packed: &[u8], plane_col: usize, ex_plane: bool) -> u8 {
    let shift = u8::from(ex_plane);
    let b0 = packed[plane_col * 2] >> shift;
    let b1 = packed[plane_col * 2 + 1] >> shift;
    let lo = (b0 & 1) | ((b0 >> 1) & 2) | ((b0 >> 2) & 4) | ((b0 >> 3) & 8);
    let hi = (b1 & 1) | ((b1 >> 1) & 2) | ((b1 >> 2) & 4) | ((b1 >> 3) & 8);
    lo | (hi << 4)
}

/// Serialize a list's entries to a packed struct-of-arrays byte stream.
///
/// Layout (all little-endian):
/// ```text
/// [16-byte header][tids: n*6][codes: n*code_len][sum_of_x2: n*4]
/// [scale: n*4][margin_factor: n*4]
/// ```
///
/// Streams 1-bit and 2-bit transpositions 32 rows at a time directly into the
/// pre-sized destination buffer with zero intermediate `row_major`,
/// `sign_plane`, `ex_plane`, or `transposed` allocations (AV-27a), and scales
/// `margin_factor` by bit-width (`margin_bit_scale(num_bits)`, AV-25).
pub fn serialize_entries(entries: &[IvfEntry]) -> Vec<u8> {
    let (num_bits, dim, code_len) = match entries.first() {
        Some(e) => (e.code.num_bits, e.code.dim as u16, e.code.packed_code.len()),
        None => (1u8, 0u16, 0usize),
    };
    let n = entries.len();
    let codes_bytes = if num_bits == 1 || num_bits == 2 {
        n.div_ceil(BATCH_SIZE) * BATCH_SIZE * code_len
    } else {
        n * code_len
    };
    let total_len = ENTRY_HEADER_SIZE + n * TID_SIZE + codes_bytes + n * 12;
    let mut buf = Vec::with_capacity(total_len);
    buf.extend_from_slice(&IVF_ENTRY_MAGIC.to_le_bytes());
    buf.extend_from_slice(&(n as u32).to_le_bytes());
    buf.extend_from_slice(&(code_len as u16).to_le_bytes());
    buf.push(num_bits);
    buf.extend_from_slice(&dim.to_le_bytes());
    buf.extend_from_slice(&[0u8; 3]); // pad header to 16 bytes
    debug_assert_eq!(buf.len(), ENTRY_HEADER_SIZE);

    let inv_sqrt_dim = 1.0 / (dim as f32).sqrt().max(1.0);
    let bit_scale = margin_bit_scale(num_bits);

    for e in entries {
        buf.extend_from_slice(&e.heap_tid.block_number.to_le_bytes());
        buf.extend_from_slice(&e.heap_tid.offset.to_le_bytes());
    }
    if num_bits == 1 {
        let n_batches = n.div_ceil(BATCH_SIZE);
        for batch in 0..n_batches {
            let row_base = batch * BATCH_SIZE;
            transpose_1bit_batch_into(code_len, &mut buf, |r, c| {
                let row = row_base + r;
                if row < n {
                    entries[row].code.packed_code[c]
                } else {
                    0
                }
            });
        }
    } else if num_bits == 2 {
        let plane_len = code_len / 2;
        let n_batches = n.div_ceil(BATCH_SIZE);
        // Plane 0 (sign bits) across all batches, then Plane 1 (ex bits) across
        // all batches — matching `code_batch_plane0` / `code_batch_plane1`.
        for ex_plane in [false, true] {
            for batch in 0..n_batches {
                let row_base = batch * BATCH_SIZE;
                transpose_1bit_batch_into(plane_len, &mut buf, |r, c| {
                    let row = row_base + r;
                    if row < n {
                        extract_2bit_plane_byte(&entries[row].code.packed_code, c, ex_plane)
                    } else {
                        0
                    }
                });
            }
        }
    } else {
        for e in entries {
            buf.extend_from_slice(&e.code.packed_code);
        }
    }
    for e in entries {
        buf.extend_from_slice(&e.code.sum_of_x2.to_le_bytes());
    }
    for e in entries {
        let scale = -2.0 * e.code.sum_of_x2 / e.code.l1_of_rotated.max(1e-9);
        buf.extend_from_slice(&scale.to_le_bytes());
    }
    for e in entries {
        let margin_factor = bit_scale * 2.0 * e.code.sum_of_x2.max(0.0).sqrt() * inv_sqrt_dim;
        buf.extend_from_slice(&margin_factor.to_le_bytes());
    }
    debug_assert_eq!(buf.len(), total_len);
    buf
}

/// A borrowed, zero-copy view over a serialized SoA entry byte stream.
pub struct IvfEntrySlice<'a> {
    num_entries: usize,
    code_len: usize,
    num_bits: u8,
    dim: u16,
    tids: &'a [u8],
    codes: &'a [u8],
    sums: &'a [u8],
    scales: &'a [u8],
    margin_factors: &'a [u8],
}

impl<'a> IvfEntrySlice<'a> {
    /// Parse an SoA byte stream, returning slices into `bytes` (zero-copy).
    pub fn parse(bytes: &'a [u8]) -> Self {
        assert!(bytes.len() >= ENTRY_HEADER_SIZE, "entry buffer too short");
        let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        assert_eq!(magic, IVF_ENTRY_MAGIC, "bad entry magic");
        let num_entries = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let code_len = u16::from_le_bytes(bytes[8..10].try_into().unwrap()) as usize;
        let num_bits = bytes[10];
        let dim = u16::from_le_bytes(bytes[11..13].try_into().unwrap());

        let tid_off = ENTRY_HEADER_SIZE;
        let code_off = tid_off + num_entries * TID_SIZE;
        let codes_len = if num_bits == 1 || num_bits == 2 {
            num_entries.div_ceil(32) * 32 * code_len
        } else {
            num_entries * code_len
        };
        let sum_off = code_off + codes_len;
        let scale_off = sum_off + num_entries * 4;
        let margin_off = scale_off + num_entries * 4;
        let end = margin_off + num_entries * 4;
        assert!(bytes.len() >= end, "entry buffer truncated");

        Self {
            num_entries,
            code_len,
            num_bits,
            dim,
            tids: &bytes[tid_off..code_off],
            codes: &bytes[code_off..sum_off],
            sums: &bytes[sum_off..scale_off],
            scales: &bytes[scale_off..margin_off],
            margin_factors: &bytes[margin_off..end],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.num_entries
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_entries == 0
    }

    #[inline]
    pub fn num_bits(&self) -> u8 {
        self.num_bits
    }

    #[inline]
    pub fn dim(&self) -> u16 {
        self.dim
    }

    #[inline]
    pub fn code_len(&self) -> usize {
        self.code_len
    }

    #[inline]
    pub fn tid(&self, i: usize) -> ItemPointer {
        let b = &self.tids[i * TID_SIZE..(i + 1) * TID_SIZE];
        ItemPointer::new(
            u32::from_le_bytes(b[0..4].try_into().unwrap()),
            u16::from_le_bytes(b[4..6].try_into().unwrap()),
        )
    }

    #[inline]
    pub fn code(&self, i: usize) -> &'a [u8] {
        &self.codes[i * self.code_len..(i + 1) * self.code_len]
    }

    #[inline]
    pub fn codes(&self) -> &'a [u8] {
        self.codes
    }

    #[inline]
    pub fn num_batches(&self) -> usize {
        self.num_entries.div_ceil(32)
    }

    #[inline]
    pub fn code_batch(&self, batch: usize) -> &'a [u8] {
        let b = 32 * self.code_len;
        &self.codes[batch * b..(batch + 1) * b]
    }

    #[inline]
    pub fn code_batch_plane0(&self, batch: usize) -> &'a [u8] {
        let half = self.code_len / 2;
        let start = batch * 32 * half;
        &self.codes[start..start + 32 * half]
    }

    #[inline]
    pub fn code_batch_plane1(&self, batch: usize) -> &'a [u8] {
        let half = self.code_len / 2;
        let plane_bytes = self.num_batches() * 32 * half;
        let start = plane_bytes + batch * 32 * half;
        &self.codes[start..start + 32 * half]
    }

    #[inline]
    pub fn sum_of_x2(&self, i: usize) -> f32 {
        f32::from_le_bytes(self.sums[i * 4..(i + 1) * 4].try_into().unwrap())
    }

    #[inline]
    pub fn sums_ptr(&self, base: usize) -> *const u8 {
        unsafe { self.sums.as_ptr().add(base * 4) }
    }

    #[inline]
    pub fn scales_ptr(&self, base: usize) -> *const u8 {
        unsafe { self.scales.as_ptr().add(base * 4) }
    }

    #[inline]
    pub fn margin_factors_ptr(&self, base: usize) -> *const u8 {
        unsafe { self.margin_factors.as_ptr().add(base * 4) }
    }

    #[inline]
    fn copy_f32_region(src: &'a [u8], base: usize, out: &mut [f32]) {
        assert!(
            base + out.len() <= src.len() / 4,
            "f32 region out of bounds"
        );
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr().add(base * 4),
                out.as_mut_ptr() as *mut u8,
                out.len() * 4,
            );
        }
    }

    #[inline]
    pub fn copy_sums(&self, base: usize, out: &mut [f32]) {
        Self::copy_f32_region(self.sums, base, out);
    }

    #[inline]
    pub fn copy_scales(&self, base: usize, out: &mut [f32]) {
        Self::copy_f32_region(self.scales, base, out);
    }

    #[inline]
    pub fn copy_margin_factors(&self, base: usize, out: &mut [f32]) {
        Self::copy_f32_region(self.margin_factors, base, out);
    }

    #[inline]
    pub fn scale(&self, i: usize) -> f32 {
        f32::from_le_bytes(self.scales[i * 4..(i + 1) * 4].try_into().unwrap())
    }

    #[inline]
    pub fn margin_factor(&self, i: usize) -> f32 {
        f32::from_le_bytes(self.margin_factors[i * 4..(i + 1) * 4].try_into().unwrap())
    }

    #[inline]
    pub fn l1_reconstructed(&self, i: usize) -> f32 {
        let sx2 = self.sum_of_x2(i);
        if sx2.abs() > f32::EPSILON {
            -2.0 * sx2 / self.scale(i)
        } else {
            0.0
        }
    }
}

/// Writer for IVF entry pages.
pub struct IvfEntryWriter<'a> {
    index: &'a PgRelation,
    #[allow(dead_code)] // retained from the per-list writer shape; not read
    list_id: u16,
    entries: Vec<IvfEntry>,
}

impl<'a> IvfEntryWriter<'a> {
    pub fn new(index: &'a PgRelation, list_id: u16) -> Self {
        Self {
            index,
            list_id,
            entries: Vec::new(),
        }
    }

    /// Take ownership of an already-built `Vec<IvfEntry>` directly without
    /// reallocating or copying entry-by-entry (AV-27a).
    pub fn from_entries(index: &'a PgRelation, list_id: u16, entries: Vec<IvfEntry>) -> Self {
        Self {
            index,
            list_id,
            entries,
        }
    }

    pub fn add_entry(&mut self, entry: IvfEntry) {
        self.entries.push(entry);
    }

    /// Finish writing and return `(first block, block count, total entries)`.
    ///
    /// Frees `self.entries` immediately after `serialize_entries` before
    /// extending pages so the in-memory `IvfEntry` vector and disk buffer pool
    /// writes do not overlap.
    pub fn finish(self) -> (Option<BlockNumber>, u32, usize) {
        let Self {
            index,
            list_id: _,
            entries,
        } = self;
        let total_entries = entries.len();
        if total_entries == 0 {
            return (None, 0, 0);
        }

        let bytes = serialize_entries(&entries);
        drop(entries);

        let _ext_lock = crate::util::buffer::LockRelationForExtension::new(index);

        let mut page = WritablePage::new(index, PageType::IvfEntry);
        let first_block = page.get_block_number();
        let mut num_blocks = 0u32;
        let mut remaining: &[u8] = &bytes;
        loop {
            let cap = page.get_aligned_free_space();
            let chunk_len = remaining.len().min(cap);
            page.add_item(&remaining[..chunk_len]);
            page.commit();
            num_blocks += 1;
            remaining = &remaining[chunk_len..];
            if remaining.is_empty() {
                break;
            }
            page = WritablePage::new(index, PageType::IvfEntry);
        }
        (Some(first_block), num_blocks, total_entries)
    }
}

/// Seal `entries` into one immutable SoA segment (a contiguous run of blocks
/// holding a single serialized byte stream).  `entries` is consumed directly.
pub fn seal_entries(index: &PgRelation, entries: Vec<IvfEntry>) -> IvfSegment {
    let writer = IvfEntryWriter::from_entries(index, 0, entries);
    let (start_page, num_blocks, count) = writer.finish();
    IvfSegment::new(
        start_page.unwrap_or(pg_sys::InvalidBlockNumber),
        num_blocks,
        count as u64,
    )
}

/// Exact serialized byte length of a seal of `n` entries.
pub fn seal_bytes_len(n: usize, num_bits: u8, dim_padded: u32) -> usize {
    let code_len = match num_bits {
        1 => dim_padded as usize / 8,
        2 => dim_padded as usize / 4,
        4 => dim_padded as usize / 2,
        _ => dim_padded as usize,
    };
    let codes = if num_bits == 1 || num_bits == 2 {
        n.div_ceil(32) * 32 * code_len
    } else {
        n * code_len
    };
    ENTRY_HEADER_SIZE + n * TID_SIZE + codes + n * 12
}

/// Number of blocks a seal of `n` entries occupies (exact for a fresh page).
pub fn seal_blocks_needed(n: usize, num_bits: u8, dim_padded: u32) -> u32 {
    let bytes = seal_bytes_len(n, num_bits, dim_padded);
    let cap = crate::util::page::tsv_fresh_page_capacity().max(1);
    bytes.div_ceil(cap) as u32
}

/// Seal `entries` into an immutable SoA segment written into reclaimed blocks
/// `[start_block, start_block + used)`, reinitializing any prior page layout
/// (including retired HNSW node pages, AV-19).
pub fn seal_entries_at(
    index: &PgRelation,
    entries: Vec<IvfEntry>,
    start_block: BlockNumber,
) -> u32 {
    if entries.is_empty() {
        return 0;
    }
    let bytes = serialize_entries(&entries);
    drop(entries);
    let mut remaining: &[u8] = &bytes;
    let mut used = 0u32;
    while !remaining.is_empty() {
        let mut page = unsafe {
            WritablePage::overwrite_existing(index, start_block + used as BlockNumber, PageType::IvfEntry)
        };
        let cap = page.get_aligned_free_space();
        let chunk_len = remaining.len().min(cap);
        page.add_item(&remaining[..chunk_len]);
        page.commit();
        used += 1;
        remaining = &remaining[chunk_len..];
    }
    used
}

// ---------------------------------------------------------------------------
// Active (append) buffer
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Archive, Deserialize, Serialize)]
#[archive(check_bytes)]
pub struct ActiveEntry {
    pub heap_tid: ItemPointer,
    pub code: RabitqVector,
}

pub fn serialize_active_entry(entry: IvfEntry) -> Vec<u8> {
    let active = ActiveEntry {
        heap_tid: entry.heap_tid,
        code: entry.code,
    };
    rkyv::to_bytes::<_, 256>(&active).unwrap().to_vec()
}

pub fn append_active_entry_bytes(
    index: &PgRelation,
    active: Option<IvfActiveBuffer>,
    bytes: &[u8],
    reserved_page: Option<BlockNumber>,
) -> (IvfActiveBuffer, bool) {
    let commit_new = |block: BlockNumber, bytes: &[u8]| unsafe {
        let mut new_page = WritablePage::overwrite_existing(index, block, PageType::IvfActiveBuffer);
        new_page.add_item(bytes);
        new_page.commit();
    };
    match active {
        Some(mut a) => {
            let tail_block = *a.pages.last().expect("active buffer has pages");
            let mut tail = WritablePage::modify(index, tail_block);
            if tail.get_aligned_free_space() >= bytes.len() {
                tail.add_item(bytes);
                tail.commit();
                a.num_entries += 1;
                (a, false)
            } else {
                drop(tail);
                match reserved_page {
                    Some(block) => {
                        commit_new(block, bytes);
                        a.pages.push(block);
                        a.num_entries += 1;
                        (a, true)
                    }
                    None => {
                        let mut new_page = WritablePage::new(index, PageType::IvfActiveBuffer);
                        let block = new_page.get_block_number();
                        new_page.add_item(bytes);
                        new_page.commit();
                        a.pages.push(block);
                        a.num_entries += 1;
                        (a, false)
                    }
                }
            }
        }
        None => match reserved_page {
            Some(block) => {
                commit_new(block, bytes);
                (IvfActiveBuffer::new(block), true)
            }
            None => {
                let mut new_page = WritablePage::new(index, PageType::IvfActiveBuffer);
                let block = new_page.get_block_number();
                new_page.add_item(bytes);
                new_page.commit();
                (IvfActiveBuffer::new(block), false)
            }
        },
    }
}

pub fn read_active_entries(index: &PgRelation, active: &IvfActiveBuffer) -> Vec<IvfEntry> {
    let mut out = Vec::with_capacity(active.num_entries as usize);
    unsafe {
        for &block in &active.pages {
            let page = ReadablePage::read(index, block);
            let page_ptr = *page;
            let max = PageGetMaxOffsetNumber(page_ptr);
            for off in 1..=max as pg_sys::OffsetNumber {
                let item_id = PageGetItemId(page_ptr, off);
                if (*item_id).lp_len() == 0 {
                    continue;
                }
                let item = PageGetItem(page_ptr, item_id);
                let len = (*item_id).lp_len() as usize;
                let bytes = std::slice::from_raw_parts(item as *const u8, len);
                let entry: ActiveEntry = rkyv::from_bytes(bytes).unwrap();
                out.push(IvfEntry {
                    heap_tid: entry.heap_tid,
                    code: entry.code,
                });
            }
        }
    }
    out
}

/// Compute the next `smgrreadv` chunk length starting at `start_block`,
/// capped by `remaining`, `max_burst`, and PostgreSQL's 1 GB relation segment
/// boundary (`RELSEG_SIZE`, AV-08).
#[inline]
pub(crate) fn next_burst_chunk(
    start_block: BlockNumber,
    remaining: usize,
    max_burst: usize,
) -> usize {
    let relseg = pg_sys::RELSEG_SIZE as usize;
    let seg_rem = relseg - ((start_block as usize) % relseg);
    remaining.min(max_burst).min(seg_rem)
}

/// Reader for IVF entry pages.
pub struct IvfEntryReader<'a> {
    index: &'a PgRelation,
    scratch: Vec<u8>,
}

impl<'a> IvfEntryReader<'a> {
    pub fn new(index: &'a PgRelation) -> Self {
        Self {
            index,
            scratch: Vec::new(),
        }
    }

    fn read_burst(&mut self, start_page: BlockNumber, num_blocks: u32) -> usize {
        if num_blocks == 0 {
            self.scratch.clear();
            return 0;
        }
        unsafe {
            let rel = self.index.as_ptr();
            let reln = (*rel).rd_smgr;
            let reln = if reln.is_null() {
                #[cfg(feature = "neon")]
                {
                    pg_sys::smgropen(
                        (*rel).rd_locator,
                        (*rel).rd_backend,
                        (*(*rel).rd_rel).relpersistence,
                    )
                }
                #[cfg(not(feature = "neon"))]
                {
                    pg_sys::smgropen((*rel).rd_locator, (*rel).rd_backend)
                }
            } else {
                reln
            };

            let n = num_blocks as usize;
            let blksz = pg_sys::BLCKSZ as usize;
            let need = n * blksz;
            if self.scratch.len() < need {
                self.scratch.resize(need, 0);
            }
            let base = self.scratch.as_mut_ptr();

            #[cfg(feature = "neon")]
            let max_burst: usize = 32;
            #[cfg(not(feature = "neon"))]
            let max_burst: usize = 1024;

            // Stack/reusable pointer slice of length <= max_burst instead of
            // allocating a fresh Vec per burst chunk.
            let mut ptrs = [std::ptr::null_mut::<std::os::raw::c_void>(); 1024];
            let mut off = 0usize;
            while off < n {
                let chunk = next_burst_chunk(start_page + off as BlockNumber, n - off, max_burst);
                for (i, slot) in ptrs[..chunk].iter_mut().enumerate() {
                    *slot = base.add((off + i) * blksz) as *mut std::os::raw::c_void;
                }
                pg_sys::smgrreadv(
                    reln,
                    pg_sys::ForkNumber::MAIN_FORKNUM,
                    start_page + off as BlockNumber,
                    ptrs.as_mut_ptr(),
                    chunk as BlockNumber,
                );
                off += chunk;
            }

            let mut dst = 0usize;
            for i in 0..n {
                let src_page = base.add(i * blksz) as pg_sys::Page;
                let (item, len) = PageGetItemChecked(src_page, 1);
                if dst + len > self.scratch.len() {
                    error!(
                        "IVF: entry burst overruns its buffer (page {} of {}, {} bytes at offset {})",
                        i, n, len, dst
                    );
                }
                std::ptr::copy(item, base.add(dst), len);
                dst += len;
            }
            dst
        }
    }

    pub fn read_entries(&mut self, start_page: BlockNumber, num_blocks: u32) -> Vec<IvfEntry> {
        let len = self.read_burst(start_page, num_blocks);
        if len == 0 {
            return Vec::new();
        }
        let view = IvfEntrySlice::parse(&self.scratch[..len]);
        let row_major: Vec<u8> = if view.num_bits() == 1 {
            crate::access_method::quantization::rabitq_fastscan::untranspose_1bit(
                view.codes(),
                view.len(),
                view.code_len(),
            )
        } else if view.num_bits() == 2 {
            let half = view.code_len() / 2;
            let n_batches = view.num_batches();
            let plane_bytes = n_batches * 32 * half;
            let p0 = crate::access_method::quantization::rabitq_fastscan::untranspose_1bit(
                &view.codes()[..plane_bytes],
                view.len(),
                half,
            );
            let p1 = crate::access_method::quantization::rabitq_fastscan::untranspose_1bit(
                &view.codes()[plane_bytes..plane_bytes * 2],
                view.len(),
                half,
            );
            let mut packed = vec![0u8; view.len() * view.code_len()];
            for i in 0..view.len() {
                for d in 0..half * 8 {
                    let sign = (p0[i * half + d / 8] >> (d % 8)) & 1;
                    let ex = (p1[i * half + d / 8] >> (d % 8)) & 1;
                    packed[i * view.code_len() + d / 4] |=
                        (sign << (2 * (d % 4))) | (ex << (2 * (d % 4) + 1));
                }
            }
            packed
        } else {
            Vec::new()
        };
        let out = (0..view.len())
            .map(|i| IvfEntry {
                heap_tid: view.tid(i),
                code: RabitqVector {
                    dim: view.dim() as u32,
                    sum_of_x2: view.sum_of_x2(i),
                    l1_of_rotated: view.l1_reconstructed(i),
                    packed_code: if view.num_bits() == 1 || view.num_bits() == 2 {
                        row_major[i * view.code_len()..(i + 1) * view.code_len()].to_vec()
                    } else {
                        view.code(i).to_vec()
                    },
                    num_bits: view.num_bits(),
                    cent_dot: 0.0,
                },
            })
            .collect();
        // If an older oversized segment (> 8 MiB) inflated `scratch`, shrink
        // back after reading so the reader never retains huge buffers (AV-30a).
        if self.scratch.capacity() > 2 * MAX_SOA_SEGMENT_BYTES {
            self.scratch = Vec::new();
        }
        out
    }

    pub fn for_each_slice<F: FnMut(&IvfEntrySlice)>(
        &mut self,
        start_page: BlockNumber,
        num_blocks: u32,
        mut f: F,
    ) {
        let len = self.read_burst(start_page, num_blocks);
        if len == 0 {
            return;
        }
        let view = IvfEntrySlice::parse(&self.scratch[..len]);
        f(&view);
        if self.scratch.capacity() > 2 * MAX_SOA_SEGMENT_BYTES {
            self.scratch = Vec::new();
        }
    }
}

#[cfg(test)]
mod two_bit_soa_tests {
    use super::*;
    use crate::access_method::quantization::rabitq::{padded_dim, RabitqQuantizer};

    #[test]
    fn two_bit_soa_roundtrip_and_sizing() {
        let dim = 128usize;
        let q = RabitqQuantizer::new(2, 5, dim);
        let mut entries = Vec::new();
        for i in 0..40usize {
            let v: Vec<f32> = (0..dim)
                .map(|d| ((i * 13 + d * 7) % 23) as f32 - 11.0)
                .collect();
            entries.push(IvfEntry {
                heap_tid: ItemPointer::new(i as u32, 1),
                code: q.quantize(&v),
            });
        }

        let bytes = serialize_entries(&entries);
        assert_eq!(
            bytes.len(),
            seal_bytes_len(entries.len(), 2, padded_dim(dim) as u32),
            "seal sizing must match the serialized length"
        );

        let view = IvfEntrySlice::parse(&bytes);
        assert_eq!(view.num_bits(), 2);
        assert_eq!(view.len(), 40);
        assert_eq!(view.num_batches(), 40usize.div_ceil(32));

        let parsed: Vec<ItemPointer> = (0..view.len()).map(|i| view.tid(i)).collect();
        assert_eq!(parsed.len(), 40);
        assert_eq!(parsed[7].block_number, 7);
    }

    #[test]
    fn av27a_av30a_segment_entry_cap_bounds_serialized_bytes() {
        for dim in [64usize, 768, 1536, 2000] {
            for bits in [1u8, 2, 4, 8] {
                let cap = max_entries_for_segment_cap(bits, dim, 10_000);
                let bytes = seal_bytes_len(cap, bits, padded_dim(dim) as u32);
                assert!(
                    bytes <= MAX_SOA_SEGMENT_BYTES + 4096,
                    "dim={dim} bits={bits}: cap={cap} produced {bytes} B > 4 MiB"
                );
                assert!(cap >= BATCH_SIZE);
            }
        }
    }
}

#[cfg(test)]
mod two_bit_plane_slice_tests {
    use super::*;
    use crate::access_method::quantization::rabitq::RabitqQuantizer;
    use crate::access_method::quantization::rabitq_fastscan::transpose_1bit;

    #[test]
    fn two_bit_plane_slices_match_manual_transpose() {
        let dim = 128usize;
        let q = RabitqQuantizer::new(2, 5, dim);
        let n = 100usize; // > 32 → multiple batches
        let mut entries = Vec::new();
        let mut sign_planes = vec![0u8; n * (dim / 8)];
        let mut ex_planes = vec![0u8; n * (dim / 8)];
        for i in 0..n {
            let v: Vec<f32> = (0..dim)
                .map(|d| ((i * 13 + d * 7) % 23) as f32 - 11.0)
                .collect();
            let code = q.quantize(&v);
            let sp = &mut sign_planes[i * (dim / 8)..(i + 1) * (dim / 8)];
            let ep = &mut ex_planes[i * (dim / 8)..(i + 1) * (dim / 8)];
            for (byte_idx, &b) in code.packed_code.iter().enumerate() {
                for j in 0..4usize {
                    let d = byte_idx * 4 + j;
                    if b & (1 << (2 * j)) != 0 {
                        sp[d / 8] |= 1 << (d % 8);
                    }
                    if b & (1 << (2 * j + 1)) != 0 {
                        ep[d / 8] |= 1 << (d % 8);
                    }
                }
            }
            entries.push(IvfEntry {
                heap_tid: ItemPointer::new(i as u32, 1),
                code,
            });
        }
        let bytes = serialize_entries(&entries);
        let view = IvfEntrySlice::parse(&bytes);
        let half = view.code_len() / 2;

        let p0 = transpose_1bit(&sign_planes, n, half);
        let p1 = transpose_1bit(&ex_planes, n, half);
        for batch in 0..view.num_batches() {
            assert_eq!(
                view.code_batch_plane0(batch),
                &p0[batch * 32 * half..(batch + 1) * 32 * half],
                "plane0 batch {} mismatch",
                batch
            );
            assert_eq!(
                view.code_batch_plane1(batch),
                &p1[batch * 32 * half..(batch + 1) * 32 * half],
                "plane1 batch {} mismatch",
                batch
            );
        }
    }
}

#[cfg(test)]
mod f32_region_alignment_tests {
    use super::*;
    use crate::access_method::quantization::rabitq::RabitqQuantizer;

    #[test]
    fn copy_accessors_match_scalar_for_misaligned_layouts() {
        for num_bits in [1u8, 2u8, 4u8, 8u8] {
            for n in [1usize, 3usize, 33usize, 100usize] {
                let dim = 128usize;
                let q = RabitqQuantizer::new(num_bits, 5, dim);
                let entries: Vec<IvfEntry> = (0..n)
                    .map(|i| {
                        let v: Vec<f32> = (0..dim)
                            .map(|d| ((i * 13 + d * 7) % 23) as f32 - 11.0)
                            .collect();
                        IvfEntry {
                            heap_tid: ItemPointer::new(i as u32, 1),
                            code: q.quantize(&v),
                        }
                    })
                    .collect();

                let bytes = serialize_entries(&entries);
                let view = IvfEntrySlice::parse(&bytes);
                assert_eq!(view.len(), n);

                let codes_len = if num_bits == 1 || num_bits == 2 {
                    n.div_ceil(32) * 32 * view.code_len()
                } else {
                    n * view.code_len()
                };
                let sums_off = ENTRY_HEADER_SIZE + n * TID_SIZE + codes_len;
                if num_bits == 1 {
                    assert_eq!(sums_off % 4, if n % 2 == 0 { 0 } else { 2 });
                }

                for base in (0..n).step_by(7) {
                    let count = (n - base).min(5);
                    let mut scales = [0f32; 5];
                    let mut sx2s = [0f32; 5];
                    let mut mfs = [0f32; 5];
                    view.copy_scales(base, &mut scales[..count]);
                    view.copy_sums(base, &mut sx2s[..count]);
                    view.copy_margin_factors(base, &mut mfs[..count]);
                    for r in 0..count {
                        assert_eq!(scales[r], view.scale(base + r));
                        assert_eq!(sx2s[r], view.sum_of_x2(base + r));
                        assert_eq!(mfs[r], view.margin_factor(base + r));
                    }
                }
            }
        }
    }

    #[test]
    fn av08_next_burst_chunk_respects_relseg_boundary() {
        let relseg = pg_sys::RELSEG_SIZE;
        assert_eq!(next_burst_chunk(relseg - 5, 32, 1024), 5);
        assert_eq!(next_burst_chunk(relseg - 5, 3, 1024), 3);
        assert_eq!(next_burst_chunk(relseg - 1, 100, 32), 1);
        assert_eq!(next_burst_chunk(relseg, 100, 32), 32);
        let start = relseg - 7;
        let total = 80usize;
        let mut off = 0usize;
        let mut chunks = Vec::new();
        while off < total {
            let blk = start + off as BlockNumber;
            let c = next_burst_chunk(blk, total - off, 32);
            assert!(c > 0);
            assert_eq!(
                blk / relseg,
                (blk + c as BlockNumber - 1) / relseg,
                "chunk [{blk}, {}) crossed RELSEG_SIZE",
                blk + c as BlockNumber
            );
            chunks.push(c);
            off += c;
        }
        assert_eq!(off, total);
        assert_eq!(chunks[0], 7);
    }
}
