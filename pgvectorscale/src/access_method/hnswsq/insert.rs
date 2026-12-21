//! hnswsq insert — the Rust translation of pgvector's `hnswinsert.c`.

use pgrx::pg_sys;
use pgrx::*;

use crate::access_method::distance::{preprocess_cosine, DistanceType};
use crate::access_method::hnswsq::types::*;
use crate::access_method::hnswsq::utils::*;
use crate::access_method::pg_vector::{validate_vector_slice, PgVectorInternal};
use crate::util::ports::{PageGetItem, PageGetItemId, PageGetMaxOffsetNumber};

/// `GetInsertPage` (hnswinsert.c): the append hint from the metapage.
pub unsafe fn get_insert_page(
    index: pg_sys::Relation,
    base: pg_sys::BlockNumber,
) -> pg_sys::BlockNumber {
    let buf = pg_sys::ReadBuffer(index, metapage_block(base));
    pg_sys::LockBuffer(buf, pg_sys::BUFFER_LOCK_SHARE as i32);
    let page = pg_sys::BufferGetPage(buf);
    let metap = page_get_meta(page);
    let insert_page = (*metap).insert_page;
    pg_sys::UnlockReleaseBuffer(buf);
    insert_page
}

/// The result of [`free_offset`] (pgvector `HnswFreeOffset`).
struct FreeOffsets {
    nbuf: pg_sys::Buffer,
    free_offno: pg_sys::OffsetNumber,
    free_neighbor_offno: pg_sys::OffsetNumber,
    tuple_version: u8,
}

/// `HnswFreeOffset` (hnswinsert.c): find a deleted element on `page` whose
/// element and neighbor slots fit the new tuples.
unsafe fn free_offset(
    index: pg_sys::Relation,
    buf: pg_sys::Buffer,
    page: pg_sys::Page,
    etup_size: usize,
    ntup_size: usize,
    new_insert_page: &mut pg_sys::BlockNumber,
) -> Option<FreeOffsets> {
    let maxoffno = PageGetMaxOffsetNumber(page);
    let mut offno = pg_sys::FirstOffsetNumber;

    while offno <= maxoffno as pg_sys::OffsetNumber {
        let eitemid = PageGetItemId(page, offno);
        let etup = PageGetItem(page, eitemid).cast::<ElementTupleData>();

        if (*etup).type_ != ELEMENT_TUPLE_TYPE {
            offno += 1;
            continue;
        }

        if (*etup).deleted != 0 {
            let element_page = pg_sys::BufferGetBlockNumber(buf);
            let neighbor_page = ip_block(&(*etup).neighbortid);
            let neighbor_offno = ip_offset(&(*etup).neighbortid);

            if *new_insert_page == pg_sys::InvalidBlockNumber {
                *new_insert_page = element_page;
            }

            let nbuf: pg_sys::Buffer;
            let npage: pg_sys::Page;
            if neighbor_page == element_page {
                nbuf = buf;
                npage = page;
            } else {
                nbuf = pg_sys::ReadBuffer(index, neighbor_page);
                pg_sys::LockBuffer(nbuf, pg_sys::BUFFER_LOCK_EXCLUSIVE as i32);
                npage = pg_sys::BufferGetPage(nbuf);
            }

            let nitemid = PageGetItemId(npage, neighbor_offno);

            let mut page_free = (*eitemid).lp_len() as usize + pg_sys::PageGetFreeSpace(page);
            let mut npage_free = (*nitemid).lp_len() as usize;
            if neighbor_page != element_page {
                npage_free += pg_sys::PageGetFreeSpace(npage);
            } else if page_free >= etup_size {
                npage_free += page_free - etup_size;
            }

            if page_free >= etup_size && npage_free >= ntup_size {
                return Some(FreeOffsets {
                    nbuf,
                    free_offno: offno,
                    free_neighbor_offno: neighbor_offno,
                    tuple_version: (*etup).version,
                });
            } else if nbuf != buf {
                pg_sys::UnlockReleaseBuffer(nbuf);
            }
        }

        offno += 1;
    }

    None
}

/// `HnswInsertAppendPage` (hnswinsert.c): add a new page after `page` (whose
/// buffer the caller holds exclusively) and link it.
unsafe fn insert_append_page(
    index: pg_sys::Relation,
    nbuf: &mut pg_sys::Buffer,
    npage: &mut pg_sys::Page,
    state: *mut pg_sys::GenericXLogState,
    page: pg_sys::Page,
    building: bool,
) {
    // Add a new page (recycling FSM free blocks first, `AV-19`).
    pg_sys::LockRelationForExtension(index, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);
    *nbuf = new_buffer_recyclable(index);
    pg_sys::UnlockRelationForExtension(index, pg_sys::ExclusiveLock as pg_sys::LOCKMODE);

    if building {
        *npage = pg_sys::BufferGetPage(*nbuf);
    } else {
        *npage =
            pg_sys::GenericXLogRegisterBuffer(state, *nbuf, pg_sys::GENERIC_XLOG_FULL_IMAGE as i32);
    }

    init_page(*nbuf, *npage);

    (*page_opaque(page)).nextblkno = pg_sys::BufferGetBlockNumber(*nbuf);
}

/// `AddElementOnDisk` (hnswinsert.c): the page-packing loop.
#[allow(clippy::too_many_arguments)]
pub unsafe fn add_element_on_disk(
    index: pg_sys::Relation,
    support: &Support,
    e: *mut Element,
    m: usize,
    insert_page: pg_sys::BlockNumber,
    updated_insert_page: &mut pg_sys::BlockNumber,
    building: bool,
) {
    let vec_bytes = support.codec.vector_bytes();
    let etup_size = element_tuple_size(vec_bytes);
    let ntup_size = neighbor_tuple_size((*e).level as usize, m);
    let combined_size = etup_size + ntup_size + std::mem::size_of::<pg_sys::ItemIdData>();
    let max_size = max_page_item_size();
    let min_combined_size =
        etup_size + neighbor_tuple_size(0, m) + std::mem::size_of::<pg_sys::ItemIdData>();

    let mut etup = vec![0u8; etup_size];
    set_element_tuple(
        std::ptr::null_mut(),
        etup.as_mut_ptr().cast::<ElementTupleData>(),
        e,
        support.precision as u8,
        vec_bytes,
    );

    let mut ntup = vec![0u8; ntup_size];
    set_neighbor_tuple(
        std::ptr::null_mut(),
        ntup.as_mut_ptr().cast::<NeighborTupleData>(),
        e,
        m,
    );

    let mut current_page = insert_page;
    let mut free_offno = pg_sys::InvalidOffsetNumber;
    let mut free_neighbor_offno = pg_sys::InvalidOffsetNumber;
    let mut new_insert_page = pg_sys::InvalidBlockNumber;
    let mut tuple_version: u8 = 0;

    let mut buf: pg_sys::Buffer;
    let mut page: pg_sys::Page;
    let mut nbuf: pg_sys::Buffer;
    let mut npage: pg_sys::Page;
    let mut state: *mut pg_sys::GenericXLogState;

    loop {
        buf = pg_sys::ReadBuffer(index, current_page);
        pg_sys::LockBuffer(buf, pg_sys::BUFFER_LOCK_EXCLUSIVE as i32);

        if building {
            state = std::ptr::null_mut();
            page = pg_sys::BufferGetPage(buf);
        } else {
            state = pg_sys::GenericXLogStart(index);
            page = pg_sys::GenericXLogRegisterBuffer(state, buf, 0);
        }

        if new_insert_page == pg_sys::InvalidBlockNumber
            && pg_sys::PageGetFreeSpace(page) >= min_combined_size
        {
            new_insert_page = current_page;
        }

        if pg_sys::PageGetFreeSpace(page) >= combined_size {
            nbuf = buf;
            npage = page;
            break;
        }

        if let Some(f) = free_offset(index, buf, page, etup_size, ntup_size, &mut new_insert_page) {
            if f.nbuf != buf {
                if building {
                    npage = pg_sys::BufferGetPage(f.nbuf);
                } else {
                    npage = pg_sys::GenericXLogRegisterBuffer(state, f.nbuf, 0);
                }
            } else {
                npage = page;
            }
            nbuf = f.nbuf;
            free_offno = f.free_offno;
            free_neighbor_offno = f.free_neighbor_offno;
            tuple_version = f.tuple_version;

            (*etup.as_mut_ptr().cast::<ElementTupleData>()).version = tuple_version;
            (*ntup.as_mut_ptr().cast::<NeighborTupleData>()).version = tuple_version;

            break;
        }

        if combined_size > max_size
            && pg_sys::PageGetFreeSpace(page) >= etup_size
            && (*page_opaque(page)).nextblkno == pg_sys::InvalidBlockNumber
        {
            nbuf = 0;
            npage = std::ptr::null_mut();
            insert_append_page(index, &mut nbuf, &mut npage, state, page, building);
            break;
        }

        current_page = (*page_opaque(page)).nextblkno;

        if current_page != pg_sys::InvalidBlockNumber {
            if !building {
                pg_sys::GenericXLogAbort(state);
            }
            pg_sys::UnlockReleaseBuffer(buf);
        } else {
            let mut newbuf: pg_sys::Buffer = 0;
            let mut newpage: pg_sys::Page = std::ptr::null_mut();
            insert_append_page(index, &mut newbuf, &mut newpage, state, page, building);

            if building {
                pg_sys::MarkBufferDirty(buf);
            } else {
                pg_sys::GenericXLogFinish(state);
            }

            pg_sys::UnlockReleaseBuffer(buf);

            buf = newbuf;
            if building {
                state = std::ptr::null_mut();
                page = pg_sys::BufferGetPage(buf);
            } else {
                state = pg_sys::GenericXLogStart(index);
                page = pg_sys::GenericXLogRegisterBuffer(state, buf, 0);
            }

            if pg_sys::PageGetFreeSpace(page) < combined_size {
                nbuf = 0;
                npage = std::ptr::null_mut();
                insert_append_page(index, &mut nbuf, &mut npage, state, page, building);
            } else {
                nbuf = buf;
                npage = page;
            }

            break;
        }
    }

    (*e).blkno = pg_sys::BufferGetBlockNumber(buf);
    (*e).neighbor_page = pg_sys::BufferGetBlockNumber(nbuf);

    if new_insert_page == pg_sys::InvalidBlockNumber {
        new_insert_page = (*e).neighbor_page;
    }

    if free_offno != pg_sys::InvalidOffsetNumber {
        (*e).offno = free_offno;
        (*e).neighbor_offno = free_neighbor_offno;
    } else {
        (*e).offno = (PageGetMaxOffsetNumber(page) + 1) as pg_sys::OffsetNumber;
        if nbuf == buf {
            (*e).neighbor_offno = (*e).offno + 1;
        } else {
            (*e).neighbor_offno = pg_sys::FirstOffsetNumber;
        }
    }

    pgrx::itemptr::item_pointer_set_all(
        &mut (*etup.as_mut_ptr().cast::<ElementTupleData>()).neighbortid,
        (*e).neighbor_page,
        (*e).neighbor_offno,
    );

    if free_offno != pg_sys::InvalidOffsetNumber {
        if !pg_sys::PageIndexTupleOverwrite(page, (*e).offno, etup.as_mut_ptr().cast(), etup_size) {
            error!("hnswsq: failed to add index item");
        }

        if !pg_sys::PageIndexTupleOverwrite(
            npage,
            (*e).neighbor_offno,
            ntup.as_mut_ptr().cast(),
            ntup_size,
        ) {
            error!("hnswsq: failed to add index item");
        }
    } else {
        if pg_sys::PageAddItemExtended(
            page,
            etup.as_mut_ptr().cast(),
            etup_size,
            pg_sys::InvalidOffsetNumber,
            0,
        ) != (*e).offno
        {
            error!("hnswsq: failed to add index item");
        }

        if pg_sys::PageAddItemExtended(
            npage,
            ntup.as_mut_ptr().cast(),
            ntup_size,
            pg_sys::InvalidOffsetNumber,
            0,
        ) != (*e).neighbor_offno
        {
            error!("hnswsq: failed to add index item");
        }
    }

    if building {
        pg_sys::MarkBufferDirty(buf);
        if nbuf != buf {
            pg_sys::MarkBufferDirty(nbuf);
        }
    } else {
        pg_sys::GenericXLogFinish(state);
    }
    pg_sys::UnlockReleaseBuffer(buf);
    if nbuf != buf {
        pg_sys::UnlockReleaseBuffer(nbuf);
    }

    if new_insert_page != pg_sys::InvalidBlockNumber && new_insert_page != insert_page {
        *updated_insert_page = new_insert_page;
    }
}

// ---------------------------------------------------------------------------
// Backlinks
// ---------------------------------------------------------------------------

unsafe fn load_neighbors_into(
    element: *mut Element,
    index: pg_sys::Relation,
    m: usize,
    lm: usize,
    lc: usize,
    array: &mut Vec<u8>,
    tids: &mut Vec<pg_sys::ItemPointerData>,
    elements: &mut ElementArena,
) -> i32 {
    array.clear();
    array.resize(neighbor_array_size(lm), 0);
    let na = array.as_mut_ptr().cast::<NeighborArray>();
    (*na).length = 0;
    (*na).closer_set = false;

    tids.clear();
    tids.resize(lm, pg_sys::ItemPointerData::default());
    if !load_neighbor_tids(element, tids, index, m, lm, lc) {
        return -1;
    }

    for tid in tids.iter().take(lm) {
        let blkno = ip_block(tid);
        if blkno == pg_sys::InvalidBlockNumber {
            break;
        }
        let offno = ip_offset(tid);

        let eptr = elements.alloc();
        init_element_at(eptr, blkno, offno);
        let mut hp = crate::access_method::hnswsq::ptr::HnswPtr {
            ptr: std::ptr::null_mut(),
        };
        crate::access_method::hnswsq::ptr::store(std::ptr::null_mut(), &mut hp, eptr);

        let items = neighbor_items(na).add((*na).length as usize);
        *items = Candidate {
            element: hp,
            distance: 0.0,
            closer: false,
        };
        (*na).length += 1;
    }

    (*na).length as i32
}

unsafe fn load_elements_for_insert(
    array: &mut Vec<u8>,
    q: &[f32],
    index: pg_sys::Relation,
    support: &Support,
    vec_arena: &mut ByteArena,
) -> i32 {
    let na = array.as_mut_ptr().cast::<NeighborArray>();
    let qstate = sq8_query_state(
        support,
        q,
        crate::access_method::hnswsq::utils::mutation_distance_mode(
            support,
            crate::access_method::hnswsq::options::HNSW_SQ8_DISTANCE.get(),
        ),
    );
    for i in 0..(*na).length as usize {
        let hc = &mut *neighbor_items(na).add(i);
        let element =
            crate::access_method::hnswsq::ptr::access::<Element>(std::ptr::null_mut(), hc.element);
        let mut distance = 0.0f32;
        load_element_with_arena(
            element,
            Some(&mut distance),
            Some(q),
            index,
            support,
            true,
            None,
            qstate.as_ref(),
            Some(vec_arena),
        );
        hc.distance = distance;

        if (*element).heaptid_set == 0 {
            return i as i32;
        }
    }
    -1
}

#[allow(clippy::too_many_arguments)]
unsafe fn get_update_index(
    element: *mut Element,
    new_element: *mut Element,
    distance: f32,
    m: usize,
    lm: usize,
    lc: usize,
    index: pg_sys::Relation,
    support: &Support,
    vec_bytes: usize,
    pair_scratch: &mut Vec<f32>,
    decode: &mut Vec<f32>,
    na_array: &mut Vec<u8>,
    na_tids: &mut Vec<pg_sys::ItemPointerData>,
    na_elements: &mut ElementArena,
    na_vectors: &mut ByteArena,
) -> i32 {
    let mut idx: i32;

    let len = load_neighbors_into(element, index, m, lm, lc, na_array, na_tids, na_elements);
    let na = na_array.as_mut_ptr().cast::<NeighborArray>();

    if len < 0 || (*na).length < lm as u32 {
        idx = -2;
    } else {
        let q_bytes = get_value(std::ptr::null_mut(), element, vec_bytes);
        decode.clear();
        decode.resize(support.codec.dim(), 0.0);
        support.codec.decode_into(q_bytes, decode.as_mut_slice());

        na_vectors.reset();
        idx = load_elements_for_insert(na_array, decode.as_slice(), index, support, na_vectors);

        if idx == -1 {
            update_connection(
                std::ptr::null_mut(),
                na,
                new_element,
                distance,
                lm,
                Some(&mut idx),
                Some(index),
                support,
                pair_scratch,
            );
        }
    }

    idx
}

unsafe fn connection_exists(
    e: *mut Element,
    tids: *mut pg_sys::ItemPointerData,
    count: usize,
    start_idx: usize,
    lm: usize,
) -> bool {
    for i in 0..lm {
        let slot = start_idx + i;
        if slot >= count {
            break;
        }
        let indextid = &*tids.add(slot);
        if ip_block(indextid) == pg_sys::InvalidBlockNumber {
            break;
        }
        if ip_block(indextid) == (*e).blkno && ip_offset(indextid) == (*e).offno {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
unsafe fn update_neighbor_on_disk(
    element: *mut Element,
    new_element: *mut Element,
    mut idx: i32,
    m: usize,
    lm: usize,
    lc: usize,
    index: pg_sys::Relation,
    building: bool,
) {
    let buf = pg_sys::ReadBuffer(index, (*element).neighbor_page);
    pg_sys::LockBuffer(buf, pg_sys::BUFFER_LOCK_EXCLUSIVE as i32);
    let state = if building {
        std::ptr::null_mut()
    } else {
        pg_sys::GenericXLogStart(index)
    };
    let page = if building {
        pg_sys::BufferGetPage(buf)
    } else {
        pg_sys::GenericXLogRegisterBuffer(state, buf, 0)
    };

    let (_ntup, tids, count) = neighbor_tids(page, (*element).neighbor_offno);
    let start_idx = ((*element).level as usize - lc) * m;

    if connection_exists(new_element, tids, count, start_idx, lm) {
        idx = -1;
    } else if idx == -2 {
        for j in 0..lm {
            let slot = start_idx + j;
            if slot >= count {
                break;
            }
            if ip_block(&*tids.add(slot)) == pg_sys::InvalidBlockNumber {
                idx = slot as i32;
                break;
            }
        }
    } else {
        idx += start_idx as i32;
    }

    if idx >= 0 && (idx as usize) < count {
        let indextid = &mut *tids.add(idx as usize);
        pgrx::itemptr::item_pointer_set_all(indextid, (*new_element).blkno, (*new_element).offno);

        if building {
            pg_sys::MarkBufferDirty(buf);
        } else {
            pg_sys::GenericXLogFinish(state);
        }
    } else if !building {
        pg_sys::GenericXLogAbort(state);
    }

    pg_sys::UnlockReleaseBuffer(buf);
}

/// `HnswUpdateNeighborsOnDisk` (hnswinsert.c).
#[allow(clippy::too_many_arguments)]
pub unsafe fn update_neighbors_on_disk(
    index: pg_sys::Relation,
    base: pg_sys::BlockNumber,
    support: &Support,
    e: *mut Element,
    m: usize,
    building: bool,
    pair_scratch: &mut Vec<f32>,
    decode: &mut Vec<f32>,
    na_array: &mut Vec<u8>,
    na_tids: &mut Vec<pg_sys::ItemPointerData>,
    na_elements: &mut ElementArena,
) {
    let mut na_vectors = ByteArena::new();
    update_neighbors_on_disk_with_arena(
        index,
        base,
        support,
        e,
        m,
        building,
        pair_scratch,
        decode,
        na_array,
        na_tids,
        na_elements,
        &mut na_vectors,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn update_neighbors_on_disk_with_arena(
    index: pg_sys::Relation,
    base: pg_sys::BlockNumber,
    support: &Support,
    e: *mut Element,
    m: usize,
    building: bool,
    pair_scratch: &mut Vec<f32>,
    decode: &mut Vec<f32>,
    na_array: &mut Vec<u8>,
    na_tids: &mut Vec<pg_sys::ItemPointerData>,
    na_elements: &mut ElementArena,
    na_vectors: &mut ByteArena,
) {
    let vec_bytes = support.codec.vector_bytes();

    for lc in (0..=(*e).level as usize).rev() {
        let lm = get_layer_m(m, lc);
        let neighbors = get_neighbors(std::ptr::null_mut(), e, lc);

        for i in 0..(*neighbors).length as usize {
            let hc = &*neighbor_items(neighbors).add(i);
            let neighbor = crate::access_method::hnswsq::ptr::access::<Element>(
                std::ptr::null_mut(),
                hc.element,
            );
            let idx = get_update_index(
                neighbor,
                e,
                hc.distance,
                m,
                lm,
                lc,
                index,
                support,
                vec_bytes,
                pair_scratch,
                decode,
                na_array,
                na_tids,
                na_elements,
                na_vectors,
            );

            if idx == -1 {
                continue;
            }

            update_neighbor_on_disk(neighbor, e, idx, m, lm, lc, index, building);
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn update_graph_on_disk(
    index: pg_sys::Relation,
    base: pg_sys::BlockNumber,
    support: &Support,
    element: *mut Element,
    m: usize,
    entry_point: Option<&Element>,
    building: bool,
    pair_scratch: &mut Vec<f32>,
    decode: &mut Vec<f32>,
    na_array: &mut Vec<u8>,
    na_tids: &mut Vec<pg_sys::ItemPointerData>,
    na_elements: &mut ElementArena,
    na_vectors: &mut ByteArena,
) {
    let mut new_insert_page = pg_sys::InvalidBlockNumber;

    add_element_on_disk(
        index,
        support,
        element,
        m,
        get_insert_page(index, base),
        &mut new_insert_page,
        building,
    );

    if new_insert_page != pg_sys::InvalidBlockNumber {
        update_meta_page(index, base, 0, None, new_insert_page, building);
    }

    update_neighbors_on_disk_with_arena(
        index,
        base,
        support,
        element,
        m,
        building,
        pair_scratch,
        decode,
        na_array,
        na_tids,
        na_elements,
        na_vectors,
    );

    if entry_point.is_none() || (*element).level > entry_point.unwrap().level {
        update_meta_page(
            index,
            base,
            UPDATE_ENTRY_GREATER,
            Some(element),
            pg_sys::InvalidBlockNumber,
            building,
        );
    }
}

// ---------------------------------------------------------------------------
// Insert entry points
// ---------------------------------------------------------------------------

struct InsertScratch {
    search: SearchScratch,
    decode: Vec<f32>,
    pair: Vec<f32>,
    visited: Visited,
    na_array: Vec<u8>,
    na_tids: Vec<pg_sys::ItemPointerData>,
    na_elements: ElementArena,
    na_vectors: ByteArena,
    dim: usize,
    m: usize,
    ef: usize,
}

thread_local! {
    static INSERT_SCRATCH: std::cell::RefCell<Option<InsertScratch>> =
        const { std::cell::RefCell::new(None) };
}

fn with_insert_scratch(dim: usize, m: usize, ef: usize, f: impl FnOnce(&mut InsertScratch)) {
    INSERT_SCRATCH.with(|cell| {
        let mut opt = cell.borrow_mut();
        let needs_init = match opt.as_ref() {
            None => true,
            Some(s) => s.dim != dim || s.m != m || s.ef != ef,
        };
        if needs_init {
            let mut s = InsertScratch {
                search: SearchScratch::new(m),
                decode: Vec::new(),
                pair: Vec::new(),
                visited: Visited::new(ef * m * 2),
                na_array: Vec::new(),
                na_tids: Vec::new(),
                na_elements: ElementArena::new(),
                na_vectors: ByteArena::new(),
                dim,
                m,
                ef,
            };
            s.decode.resize(dim, 0.0);
            s.pair.resize(dim, 0.0);
            *opt = Some(s);
        }
        let s = opt.as_mut().unwrap();
        s.visited.clear();
        s.search.reset();
        s.na_array.clear();
        s.na_tids.clear();
        s.na_elements.reset();
        s.na_vectors.reset();
        f(s);
        // AV-30b: cap retained thread-local scratch capacity after every insert.
        let max_visited_slots = (ef.saturating_mul(m).saturating_mul(4)).clamp(4096, 262_144);
        s.visited.shrink_if_oversized(max_visited_slots);
        s.search.reset();
        s.na_elements.reset();
        s.na_vectors.reset();
        if s.na_array.capacity() > 64 * 1024 {
            s.na_array.shrink_to(4096);
        }
    });
}

/// `HnswInsertTupleOnDisk` (hnswinsert.c): insert one already-encoded vector.
pub unsafe fn insert_tuple_on_disk(
    index: pg_sys::Relation,
    base: pg_sys::BlockNumber,
    support: &Support,
    value: &[u8],
    heaptid: &pg_sys::ItemPointerData,
    building: bool,
    clamped: bool,
) -> bool {
    insert_tuple_on_disk_checked(index, base, support, value, heaptid, building, clamped, || {
        false
    })
}

/// Variant of [`insert_tuple_on_disk`] that runs `is_sealed` after acquiring
/// the region update lock.
#[allow(clippy::too_many_arguments)]
pub unsafe fn insert_tuple_on_disk_checked(
    index: pg_sys::Relation,
    base: pg_sys::BlockNumber,
    support: &Support,
    value: &[u8],
    heaptid: &pg_sys::ItemPointerData,
    building: bool,
    clamped: bool,
    is_sealed: impl Fn() -> bool,
) -> bool {
    let mut lockmode = pg_sys::ShareLock as pg_sys::LOCKMODE;

    pg_sys::LockPage(index, update_lock_page(base), lockmode);

    if is_sealed() {
        pg_sys::UnlockPage(index, update_lock_page(base), lockmode);
        return false;
    }

    let mut m = 0usize;
    let mut entry = None;
    get_meta_page_info(index, base, Some(&mut m), Some(&mut entry));

    let level = build_level(
        crate::access_method::hnswsq::options::HNSW_BUILD_SEED.get(),
        get_ml(m),
        get_max_level(m),
        *heaptid,
    );
    let allocator = Allocator::Palloc;
    let element = init_element(std::ptr::null_mut(), heaptid, m, level, &allocator);
    (*element).clamped = clamped as u8;
    let value_ptr = pg_sys::palloc(value.len()).cast::<u8>();
    std::ptr::copy_nonoverlapping(value.as_ptr(), value_ptr, value.len());
    crate::access_method::hnswsq::ptr::store(
        std::ptr::null_mut(),
        &mut (*element).value,
        value_ptr,
    );

    if entry.is_none() || (*element).level > entry.as_ref().unwrap().level {
        pg_sys::UnlockPage(index, update_lock_page(base), lockmode);

        lockmode = pg_sys::ExclusiveLock as pg_sys::LOCKMODE;
        pg_sys::LockPage(index, update_lock_page(base), lockmode);

        if is_sealed() {
            pg_sys::UnlockPage(index, update_lock_page(base), lockmode);
            return false;
        }

        entry = get_entry_point(index, base);
    }

    let (_m_metapage, ef_construction) =
        crate::access_method::hnswsq::utils::region_params(index, base);
    let entry_ptr = entry.as_deref_mut().map(|e| e as *mut Element);
    with_insert_scratch(support.codec.dim(), m, ef_construction, |s| {
        let sq8_mode = crate::access_method::hnswsq::options::HNSW_SQ8_DISTANCE.get();
        find_element_neighbors(
            std::ptr::null_mut(),
            element,
            entry_ptr,
            Some(index),
            support,
            m,
            ef_construction,
            false,
            &mut s.search,
            &mut s.decode,
            &mut s.pair,
            &mut s.visited,
            sq8_mode,
        );

        update_graph_on_disk(
            index,
            base,
            support,
            element,
            m,
            entry.as_deref(),
            building,
            &mut s.pair,
            &mut s.decode,
            &mut s.na_array,
            &mut s.na_tids,
            &mut s.na_elements,
            &mut s.na_vectors,
        );
    });

    pg_sys::UnlockPage(index, update_lock_page(base), lockmode);
    true
}

/// `hnswinsert` (hnswinsert.c): the AM insert entry point.
#[pg_guard]
pub unsafe extern "C-unwind" fn aminsert(
    index: pg_sys::Relation,
    values: *mut pg_sys::Datum,
    isnull: *mut bool,
    heap_tid: pg_sys::ItemPointer,
    _heap: pg_sys::Relation,
    _check_unique: pg_sys::IndexUniqueCheck::Type,
    _index_unchanged: bool,
    _index_info: *mut pg_sys::IndexInfo,
) -> bool {
    if *isnull {
        return false;
    }

    let mut insert_ctx = PgMemoryContexts::new("hnswsq insert temporary context");
    insert_ctx.switch_to(|_| {
        let support = init_support(index, HNSW_STANDALONE_BASE);

        let datum = *values;
        let detoasted = pg_sys::pg_detoast_datum_copy(datum.cast_mut_ptr());
        let pg_vec = detoasted.cast::<PgVectorInternal>();
        let mut vec = (*pg_vec).to_slice().to_vec();
        pg_sys::pfree(detoasted.cast());
        validate_vector_slice(&vec, support.codec.dim(), "hnswsq");
        if support.dist_type == DistanceType::Cosine {
            preprocess_cosine(&mut vec);
        }

        let mut encoded = Vec::with_capacity(support.codec.vector_bytes());
        let clamped = support.codec.encode_into(&vec, &mut encoded);

        insert_tuple_on_disk(
            index,
            HNSW_STANDALONE_BASE,
            &support,
            &encoded,
            &*heap_tid,
            false,
            clamped,
        );
    });
    drop(insert_ctx);

    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_connection_exists() {
        unsafe {
            let mut storage = vec![0u8; NEIGHBOR_TUPLE_HEADER_SIZE + 3 * 6];
            let ntup = storage.as_mut_ptr().cast::<NeighborTupleData>();
            let tids = ntup
                .cast::<u8>()
                .add(NEIGHBOR_TUPLE_HEADER_SIZE)
                .cast::<pg_sys::ItemPointerData>();
            pgrx::itemptr::item_pointer_set_all(&mut *tids, 10, 1);
            pgrx::itemptr::item_pointer_set_all(&mut *tids.add(1), 11, 2);
            pgrx::itemptr::item_pointer_set_all(
                &mut *tids.add(2),
                pg_sys::InvalidBlockNumber,
                pg_sys::InvalidOffsetNumber,
            );

            let mut e = init_element_from_block(11, 2);
            assert!(connection_exists(&mut *e, tids, 3, 0, 3));

            let mut e2 = init_element_from_block(12, 3);
            assert!(!connection_exists(&mut *e2, tids, 3, 0, 3));

            assert!(!connection_exists(&mut *e, tids, 1, 0, 3));
        }
    }
}
