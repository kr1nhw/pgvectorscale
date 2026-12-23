//! Neon's storage layer keeps per-page LSN bookkeeping that a bulk index build
//! bypasses when it writes whole pages straight to the relation. The pages land
//! with LSN 0, and the first checkpoint after the build aborts the entire
//! compute:
//!
//! ```text
//! LOG:  checkpoint starting: immediate force wait
//! PANIC: [NEON_SMGR] Page 174 of relation 1663/16389/16910.0 is evicted with zero LSN
//! ```
//!
//! Neon's fork exposes `smgr_{start,finish_phase_1,end}_unlogged_build` for
//! exactly this case: build the fork outside the redo path, then hand the
//! finished pages over in one go. `pgvector`'s HNSW build needs the same hooks
//! (see the Neon install notes), and every access method here builds its own
//! regions the same way, so this is the single place they call it from.
//!
//! The hooks only exist in Neon's fork; on vanilla PostgreSQL the build path is
//! unchanged.
#![cfg(feature = "neon")]

use pgrx::pg_sys;

/// Run `build` with the index's smgr in unlogged-build mode, then WAL-log the
/// whole finished main fork and leave that mode.
///
/// * `smgr_start_unlogged_build` — pages written from here on are not sent
///   through walredo one at a time.
/// * `smgr_finish_unlogged_build_phase_1` — the build stops appending; from now
///   on the pages are stable and can be logged as a range.
/// * `log_newpage_range` — assign LSNs to the finished pages (this is the step
///   whose absence leaves zero-LSN pages behind).
/// * `smgr_end_unlogged_build` — hand the fork back to normal operation.
///
/// # Safety
/// Must be called while building `index` (an index build's exclusive lock is
/// held), and `build` must not itself call any of these hooks.
pub unsafe fn with_unlogged_build<T>(index: pg_sys::Relation, build: impl FnOnce() -> T) -> T {
    // Only permanent relations may WAL-log MAIN_FORKNUM. Logging MAIN_FORKNUM
    // for an UNLOGGED index causes crash recovery redo to recreate the main
    // fork before ResetUnloggedRelations(UNLOGGED_RELATION_INIT) copies
    // INIT_FORKNUM over it, failing startup with "File exists" (AV-10).
    if (*(*index).rd_rel).relpersistence != pg_sys::RELPERSISTENCE_PERMANENT as std::os::raw::c_char
    {
        return build();
    }

    let smgr = pg_sys::RelationGetSmgr(index);
    let forknum = pg_sys::ForkNumber::MAIN_FORKNUM;

    pg_sys::smgr_start_unlogged_build(smgr);
    // Panic/error safety: no Rust cleanup guard is needed (or correct) here.
    // If `build()` panics, pgrx's #[pg_guard] converts it to ereport(ERROR); any
    // PG error (including the invariant `error!` below) longjmps. Either way the
    // (sub)transaction aborts, and Neon's AtEOXact_neon xact callback resets
    // unlogged_build_rel_info/phase on XACT_EVENT_ABORT while smgrDoPendingDeletes
    // unlinks the orphaned fork. A Drop guard would NOT run on longjmp, and on
    // unwind would call smgr_end_unlogged_build in the wrong phase (it asserts
    // PHASE_2), risking the very crash it aims to prevent.
    let out = build();

    // The size must be read *before* phase 1 ends, and from the smgr rather than
    // the relcache: Neon's smgr answers `smgrnblocks()` from the local file only
    // while the relation is the unlogged-build target (`unlogged_build_rel_info`
    // in pagestore_smgr.c); afterwards it answers from its relsize cache, and if
    // that cache is a page behind — which it was on a 4.2M-page build — the
    // logging range below silently stops short of the last page.  The page then
    // keeps LSN 0, and the next checkpoint aborts the whole compute:
    //
    //     PANIC: [NEON_SMGR] Page 4206465 of relation 1663/16384/24578.0
    //            is evicted with zero LSN
    //
    // `log_newpage_range` does not clamp the range itself, so what we pass here
    // is what gets logged.
    let mut logged = pg_sys::smgrnblocks(smgr, forknum);

    pg_sys::smgr_finish_unlogged_build_phase_1(smgr);
    if logged > 0 {
        pg_sys::log_newpage_range(index, forknum, 0, logged, true);
    }

    // A build that is still appending when phase 1 lands would leave a gap the
    // range above cannot cover; log whatever arrived late rather than assume.
    let nblocks = pg_sys::smgrnblocks(smgr, forknum);
    if nblocks > logged {
        pg_sys::log_newpage_range(index, forknum, logged, nblocks, true);
        logged = nblocks;
    }

    // Now that every page carries an LSN, hand the relation back.  A zero-LSN
    // page surviving to here is a hard error rather than a checkpoint-time crash
    // hours later, so check the cheap invariant while it is still attributable.
    let after = pg_sys::smgrnblocks(smgr, forknum);
    if after > logged {
        pgrx::error!(
            "vectorscale: unlogged index build logged {logged} of {after} pages; \
             refusing to publish an index with zero-LSN tail pages"
        );
    }

    pg_sys::smgr_end_unlogged_build(smgr);
    out
}
