//! A buffer is a Postgres abstraction to identify a slot in memory, almost always shared memory.
//! Under the hood, it is just an index into the shared memory array.
//! To use the slot, certain pins and locks need to be taken
//! See src/backend/storage/buffer/README in the Postgres src.

use std::cell::Cell;
use std::ops::Deref;

use pgrx::*;

use pgrx::pg_sys::{
    BlockNumber, Buffer, BufferGetBlockNumber, ForkNumber, InvalidBlockNumber, ReadBufferMode,
};

thread_local! {
    /// Active `BufferAccessStrategy` (`BAS_BULKWRITE` / `BAS_BULKREAD`) for bulk
    /// build, consolidation, or sequential scan scopes on this backend so bulk
    /// page reads/writes use a bounded ring buffer instead of polluting the
    /// entire `shared_buffers` pool (AV-29c, AV-30b).
    static ACTIVE_BAS: Cell<pg_sys::BufferAccessStrategy> =
        const { Cell::new(std::ptr::null_mut()) };
}

/// Return the currently active `BufferAccessStrategy` on this backend (or null
/// for PostgreSQL's default clock-sweep replacement).
#[inline]
pub fn current_buffer_access_strategy() -> pg_sys::BufferAccessStrategy {
    ACTIVE_BAS.with(|c| c.get())
}

struct BasScopeGuard {
    prev: pg_sys::BufferAccessStrategy,
    owned: pg_sys::BufferAccessStrategy,
}

impl Drop for BasScopeGuard {
    fn drop(&mut self) {
        ACTIVE_BAS.with(|c| c.set(self.prev));
        if !self.owned.is_null() {
            unsafe {
                pg_sys::FreeAccessStrategy(self.owned);
            }
        }
    }
}

/// Execute `f` with a PostgreSQL `BufferAccessStrategy` ring buffer installed
/// for `LockedBufferExclusive` / `LockedBufferShare` reads and extensions.
///
/// The strategy is freed via RAII `Drop` even if `f` unwinds via `ereport!`.
pub unsafe fn with_buffer_access_strategy<R>(
    strategy_type: pg_sys::BufferAccessStrategyType::Type,
    f: impl FnOnce() -> R,
) -> R {
    let owned = pg_sys::GetAccessStrategy(strategy_type);
    let prev = ACTIVE_BAS.with(|c| {
        let old = c.get();
        c.set(owned);
        old
    });
    let _guard = BasScopeGuard { prev, owned };
    f()
}

pub struct LockRelationForExtension<'a> {
    relation: &'a PgRelation,
}

impl<'a> LockRelationForExtension<'a> {
    pub fn new(index: &'a PgRelation) -> Self {
        unsafe {
            pg_sys::LockRelationForExtension(
                index.as_ptr(),
                pg_sys::ExclusiveLock as pg_sys::LOCKMODE,
            )
        }
        Self { relation: index }
    }
}

impl Drop for LockRelationForExtension<'_> {
    /// drop both unlock and unpins the buffer.
    fn drop(&mut self) {
        unsafe {
            // Only unlock while in a transaction state. Should not be unlocking during abort or commit.
            // During abort, the system will unlock stuff itself. During commit, the release should have already happened.
            if pgrx::pg_sys::IsTransactionState() {
                pg_sys::UnlockRelationForExtension(
                    self.relation.as_ptr(),
                    pg_sys::ExclusiveLock as pg_sys::LOCKMODE,
                );
            }
        }
    }
}

/// LockedBufferExclusive is an RAII-guarded buffer that
/// has been locked for exclusive access.
///
/// It is probably not a good idea to hold on to this too long.
pub struct LockedBufferExclusive<'a> {
    _relation: &'a PgRelation,
    buffer: Buffer,
}

impl<'a> LockedBufferExclusive<'a> {
    /// new return an allocated buffer for a new block in a relation.
    /// The block is obtained by extending the relation.
    ///
    /// The returned block will be pinned and locked in exclusive mode
    ///
    /// Safety: safe because it locks the relation for extension.
    pub fn new(index: &'a PgRelation) -> Self {
        //ReadBufferExtended requires the caller to ensure that only one backend extends the relation at one time.
        let _lock = LockRelationForExtension::new(index);
        //should really be using  ExtendBufferedRel but it's not in pgrx so go thru the read path with InvalidBlockNumber
        unsafe { Self::read_unchecked(index, InvalidBlockNumber) }
    }

    /// Safety: Safe because it checks the block number doesn't overflow. ReadBufferExtended will throw an error if the block number is out of range for the relation
    pub fn read(index: &'a PgRelation, block: BlockNumber) -> Self {
        unsafe { Self::read_unchecked(index, block) }
    }

    /// Safety: unsafe because the block number is not verified
    unsafe fn read_unchecked(index: &'a PgRelation, block: BlockNumber) -> Self {
        let fork_number = ForkNumber::MAIN_FORKNUM;

        let buf = pg_sys::ReadBufferExtended(
            index.as_ptr(),
            fork_number,
            block,
            ReadBufferMode::RBM_NORMAL,
            current_buffer_access_strategy(),
        );

        pg_sys::LockBuffer(buf, pg_sys::BUFFER_LOCK_EXCLUSIVE as i32);
        LockedBufferExclusive {
            _relation: index,
            buffer: buf,
        }
    }

    /// Get an exclusive lock for cleanup (vacuum) operations.
    /// Obtaining this lock is more restrictive. It will only be obtained once the pin
    /// count is 1. Refer to the PG code for `LockBufferForCleanup` for more info
    pub unsafe fn read_for_cleanup(index: &'a PgRelation, block: BlockNumber) -> Self {
        let fork_number = ForkNumber::MAIN_FORKNUM;

        let buf = pg_sys::ReadBufferExtended(
            index.as_ptr(),
            fork_number,
            block,
            ReadBufferMode::RBM_NORMAL,
            current_buffer_access_strategy(),
        );

        pg_sys::LockBufferForCleanup(buf);
        LockedBufferExclusive {
            _relation: index,
            buffer: buf,
        }
    }

    pub fn get_block_number(&self) -> BlockNumber {
        unsafe { BufferGetBlockNumber(self.buffer) }
    }
}

impl Drop for LockedBufferExclusive<'_> {
    /// drop both unlock and unpins the buffer.
    fn drop(&mut self) {
        unsafe {
            // Only unlock while in a transaction state. Should not be unlocking during abort or commit.
            // During abort, the system will unlock stuff itself. During commit, the release should have already happened.
            if pgrx::pg_sys::IsTransactionState() {
                pg_sys::UnlockReleaseBuffer(self.buffer);
            }
        }
    }
}

impl Deref for LockedBufferExclusive<'_> {
    type Target = Buffer;
    fn deref(&self) -> &Self::Target {
        &self.buffer
    }
}

/// LockedBufferShare is an RAII-guarded buffer that
/// has been locked for share access.
///
/// This lock uses a LWLock so it really should not be held for too long.
pub struct LockedBufferShare<'a> {
    _relation: &'a PgRelation,
    buffer: Buffer,
}

impl<'a> LockedBufferShare<'a> {
    /// read return buffer for the given blockNumber in a relation.
    ///
    /// The returned block will be pinned and locked in share mode
    ///
    /// Safety: Safe because it checks the block number doesn't overflow. ReadBufferExtended will throw an error if the block number is out of range for the relation
    pub fn read(index: &'a PgRelation, block: BlockNumber) -> Self {
        let fork_number = ForkNumber::MAIN_FORKNUM;

        unsafe {
            let buf = pg_sys::ReadBufferExtended(
                index.as_ptr(),
                fork_number,
                block,
                ReadBufferMode::RBM_NORMAL,
                current_buffer_access_strategy(),
            );

            pg_sys::LockBuffer(buf, pg_sys::BUFFER_LOCK_SHARE as i32);
            LockedBufferShare {
                _relation: index,
                buffer: buf,
            }
        }
    }
}

impl Drop for LockedBufferShare<'_> {
    /// drop both unlock and unpins the buffer.
    fn drop(&mut self) {
        unsafe {
            // Only unlock while in a transaction state. Should not be unlocking during abort or commit.
            // During abort, the system will unlock stuff itself. During commit, the release should have already happened.
            if pgrx::pg_sys::IsTransactionState() {
                pg_sys::UnlockReleaseBuffer(self.buffer);
            }
        }
    }
}

impl Deref for LockedBufferShare<'_> {
    type Target = Buffer;
    fn deref(&self) -> &Self::Target {
        &self.buffer
    }
}

/// A transaction-level advisory lock (LOCKTAG_ADVISORY) used by the IVF and
/// AgentVec read-burst (shared) / reclamation (exclusive) protocol.
///
/// Packs the 32-bit namespace magic `key1` and 32-bit relation OID `key2` into
/// one 64-bit `pg_advisory_xact_lock_int8` key so locks are per-index rather
/// than cluster-wide.
pub struct AdvisoryLockGuard {
    _held: (),
}

impl AdvisoryLockGuard {
    #[inline]
    fn pack_key(key1: i64, key2: i64) -> i64 {
        ((key1 & 0xFFFF_FFFF) << 32) | (key2 & 0xFFFF_FFFF)
    }

    /// Acquire the shared (read burst) lock.  Self-compatible: concurrent
    /// scans do not contend.
    pub fn acquire_shared(key1: i64, key2: i64) -> Self {
        let key = Self::pack_key(key1, key2);
        unsafe {
            pgrx::direct_function_call::<()>(
                pg_sys::pg_advisory_xact_lock_shared_int8,
                &[key.into_datum()],
            );
        }
        Self { _held: () }
    }

    /// Acquire the exclusive (reclamation) lock: waits for all in-flight read
    /// bursts before the caller frees/reuses retired blocks.
    pub fn acquire_exclusive(key1: i64, key2: i64) -> Self {
        let key = Self::pack_key(key1, key2);
        unsafe {
            pgrx::direct_function_call::<()>(
                pg_sys::pg_advisory_xact_lock_int8,
                &[key.into_datum()],
            );
        }
        Self { _held: () }
    }

    /// Non-blocking attempt to acquire the exclusive reclamation lock.
    #[allow(dead_code)] // wanted by the reclamation design (§4.4); no caller yet
    pub fn try_acquire_exclusive(key1: i64, key2: i64) -> Option<Self> {
        let key = Self::pack_key(key1, key2);
        let acquired = unsafe {
            pgrx::direct_function_call::<bool>(
                pg_sys::pg_try_advisory_xact_lock_int8,
                &[key.into_datum()],
            )
            .unwrap_or(false)
        };
        acquired.then_some(Self { _held: () })
    }
}

/// PinnerBuffer is an RAII-guarded buffer that
/// has been pinned but not locked.
///
/// It is probably not a good idea to hold on to this too long except during an index scan.
/// Does not use a LWLock. Note a pinned buffer is valid whether or not the relation that read it
/// is still open.
pub struct PinnedBufferShare {
    buffer: Buffer,
}

impl PinnedBufferShare {
    /// read return buffer for the given blockNumber in a relation.
    ///
    /// The returned block will be pinned
    ///
    /// Safety: Safe because it checks the block number doesn't overflow. ReadBufferExtended will throw an error if the block number is out of range for the relation
    pub fn read(index: &PgRelation, block: BlockNumber) -> Self {
        let fork_number = ForkNumber::MAIN_FORKNUM;

        unsafe {
            let buf = pg_sys::ReadBufferExtended(
                index.as_ptr(),
                fork_number,
                block,
                ReadBufferMode::RBM_NORMAL,
                current_buffer_access_strategy(),
            );
            PinnedBufferShare { buffer: buf }
        }
    }
}

impl Drop for PinnedBufferShare {
    /// drop both unlock and unpins the buffer.
    fn drop(&mut self) {
        unsafe {
            // Only unlock while in a transaction state. Should not be unlocking during abort or commit.
            // During abort, the system will unlock stuff itself. During commit, the release should have already happened.
            if pgrx::pg_sys::IsTransactionState() {
                pg_sys::ReleaseBuffer(self.buffer);
            }
        }
    }
}
