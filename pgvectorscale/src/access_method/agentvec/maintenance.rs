//! Phase 4: the AgentVec maintenance worker.
//!
//! One dynamic background worker per database that contains `agentvec`
//! indexes.  It is launched on demand from `ambuild` and whenever a live DML
//! insert seals a HOT segment (`AV-26`), using a session-level PostgreSQL
//! advisory lock `(0x4156_574B, MyDatabaseId)` held for the worker's lifetime
//! so liveness probes from `aminsert` are O(1) and completely SPI-free.

use std::cell::Cell;
use std::ffi::CStr;
use std::time::Duration;

use pgrx::bgworkers::{
    BackgroundWorker, BackgroundWorkerBuilder, BgWorkerStartTime, SignalWakeFlags,
};
use pgrx::*;

/// `pg_stat_activity.backend_type` of the worker.
pub const WORKER_TYPE: &str = "agentvec maintenance worker";

/// Minimum cooldown (µs) between dynamic worker launch attempts on one backend.
const LAUNCH_COOLDOWN_US: i64 = 2_000_000;

thread_local! {
    static LAST_LAUNCH_ATTEMPT_US: Cell<i64> = const { Cell::new(0) };
}

#[inline]
fn worker_advisory_key(db_oid: pg_sys::Oid) -> i64 {
    (0x4156_574B_i64 << 32) | (u32::from(db_oid) as i64)
}

/// The exported entry point the postmaster loads from the extension library.
#[pg_guard]
#[unsafe(no_mangle)]
pub extern "C-unwind" fn agentvec_maintenance_worker_main(_arg: pg_sys::Datum) {
    BackgroundWorker::attach_signal_handlers(SignalWakeFlags::SIGHUP | SignalWakeFlags::SIGTERM);
    BackgroundWorker::connect_worker_to_spi(Some(BackgroundWorker::get_extra()), None);

    // Hold a session-level advisory lock for our entire lifetime (`AV-26`):
    // prevents duplicate workers when two backends launch concurrently, is
    // automatically released by PostgreSQL on worker exit/crash, and lets
    // foreground `aminsert` probe liveness in O(1) without SPI.
    let acquired = BackgroundWorker::transaction(|| unsafe {
        let key = worker_advisory_key(pg_sys::MyDatabaseId);
        pgrx::direct_function_call::<bool>(pg_sys::pg_try_advisory_lock_int8, &[key.into_datum()])
            .unwrap_or(false)
    });
    if !acquired {
        return;
    }

    let first_interval = BackgroundWorker::transaction(|| pass_interval_ms());
    BackgroundWorker::wait_latch(Some(Duration::from_millis(first_interval)));

    loop {
        let converted = BackgroundWorker::transaction(|| maintenance_pass());
        if converted > 0 {
            pgrx::log!(
                "agentvec maintenance worker converted {converted} rows in database {}",
                BackgroundWorker::get_extra()
            );
        }

        let interval_ms = BackgroundWorker::transaction(|| pass_interval_ms()).max(0) as u64;
        let mut slept = 0u64;
        while slept < interval_ms {
            let slice = (interval_ms - slept).min(SLEEP_SLICE_MS);
            BackgroundWorker::wait_latch(Some(Duration::from_millis(slice)));
            if exit_requested() {
                pgrx::log!("agentvec maintenance worker exiting");
                return;
            }
            slept += slice;
        }
        if exit_requested() {
            break;
        }
    }
    pgrx::log!("agentvec maintenance worker exiting");
}

const SLEEP_SLICE_MS: u64 = 1_000;

fn exit_requested() -> bool {
    BackgroundWorker::sigterm_received()
        || BackgroundWorker::sigint_received()
        || unsafe { pg_sys::ShutdownRequestPending != 0 }
}

/// SPI-free, rate-limited worker launch check safe to call directly from
/// foreground `aminsert` (`seal_hot_and_open_new`, `AV-26`) as well as
/// `ambuild`.
pub fn maybe_launch_worker_nonblocking() {
    if !super::options::MAINTENANCE_WORKER_ENABLED.get() {
        return;
    }
    unsafe {
        let now = pg_sys::GetCurrentTimestamp();
        let throttled = LAST_LAUNCH_ATTEMPT_US.with(|c| {
            let prev = c.get();
            if prev != 0 && (now - prev) < LAUNCH_COOLDOWN_US {
                true
            } else {
                c.set(now);
                false
            }
        });
        if throttled {
            return;
        }

        if pg_sys::MyDatabaseId == pg_sys::InvalidOid {
            return;
        }
        let key = worker_advisory_key(pg_sys::MyDatabaseId);
        let worker_absent = pgrx::direct_function_call::<bool>(
            pg_sys::pg_try_advisory_lock_int8,
            &[key.into_datum()],
        )
        .unwrap_or(false);
        if !worker_absent {
            // The worker currently holds the session lock -> already running.
            return;
        }
        // Immediately release our probe lock before registering the worker.
        let _ = pgrx::direct_function_call::<bool>(
            pg_sys::pg_advisory_unlock_int8,
            &[key.into_datum()],
        );

        let db_ptr = pg_sys::get_database_name(pg_sys::MyDatabaseId);
        if db_ptr.is_null() {
            return;
        }
        let dbname = CStr::from_ptr(db_ptr)
            .to_str()
            .unwrap_or_default()
            .to_string();
        if !dbname.is_empty() {
            pg_sys::pfree(db_ptr.cast());
        } else {
            pg_sys::pfree(db_ptr.cast());
            return;
        }

        let result = BackgroundWorkerBuilder::new("agentvec maintenance worker")
            .set_type(WORKER_TYPE)
            .set_function("agentvec_maintenance_worker_main")
            .set_library(concat!(
                env!("CARGO_PKG_NAME"),
                "-",
                env!("CARGO_PKG_VERSION")
            ))
            .set_extra(&dbname)
            .enable_spi_access()
            .set_start_time(BgWorkerStartTime::ConsistentState)
            .set_restart_time(None)
            .load_dynamic();
        if result.is_err() {
            pgrx::log!(
                "agentvec: could not start the maintenance worker (dynamic background workers unavailable?): maintenance stays manual via agentvec_run_maintenance()"
            );
        }
    }
}

/// Launch the maintenance worker for the current database unless one is
/// already running.
pub fn launch_worker_for_current_database() {
    LAST_LAUNCH_ATTEMPT_US.with(|c| c.set(0));
    maybe_launch_worker_nonblocking();
}

pub(super) fn maintenance_pass() -> i64 {
    let indexes = list_indexes();
    let mut converted_total: i64 = 0;
    for oid in indexes {
        converted_total += maintain_one_index(oid).unwrap_or(0);
    }
    converted_total
}

pub(super) fn maintain_one_index(oid: pg_sys::Oid) -> Option<i64> {
    unsafe {
        let saved_ctx = pg_sys::CurrentMemoryContext;
        let saved_owner = pg_sys::CurrentResourceOwner;
        pg_sys::BeginInternalSubTransaction(std::ptr::null());
        pg_sys::CurrentMemoryContext = saved_ctx;

        let outcome: Result<Result<Option<i64>, spi::Error>, ()> = PgTryBuilder::new(|| {
            Ok(Spi::get_one::<i64>(&format!(
                "SELECT agentvec_maybe_maintain({oid}::regclass)"
            )))
        })
        .catch_others(|caught| {
            pg_sys::CurrentMemoryContext = saved_ctx;
            pg_sys::RollbackAndReleaseCurrentSubTransaction();
            pg_sys::CurrentMemoryContext = saved_ctx;
            pg_sys::CurrentResourceOwner = saved_owner;
            pgrx::log!(
                "agentvec maintenance: index {oid} failed: {}",
                caught_message(&caught)
            );
            Err(())
        })
        .execute();

        let converted = match outcome {
            Ok(Ok(n)) => n.unwrap_or(0),
            Ok(Err(err)) => {
                pgrx::log!("agentvec maintenance: index {oid} failed: {err}");
                0
            }
            Err(()) => return None,
        };

        pg_sys::ReleaseCurrentSubTransaction();
        pg_sys::CurrentMemoryContext = saved_ctx;
        pg_sys::CurrentResourceOwner = saved_owner;
        Some(converted)
    }
}

fn caught_message(caught: &pg_sys::panic::CaughtError) -> String {
    match caught {
        pg_sys::panic::CaughtError::PostgresError(report)
        | pg_sys::panic::CaughtError::ErrorReport(report) => report.message().to_string(),
        pg_sys::panic::CaughtError::RustPanic { ereport, .. } => ereport.message().to_string(),
    }
}

fn list_indexes() -> Vec<pg_sys::Oid> {
    Spi::connect(|client| {
        let mut indexes = Vec::new();
        let sql = "SELECT c.oid FROM pg_class c JOIN pg_am a ON a.oid = c.relam \
                   WHERE a.amname = 'agentvec' AND c.relkind = 'i'";
        let table = client.select(sql, None, &[])?;
        for row in table {
            indexes.push(row.get::<pg_sys::Oid>(1)?.expect("oid"));
        }
        Ok::<_, spi::Error>(indexes)
    })
    .unwrap_or_default()
}

fn pass_interval_ms() -> u64 {
    Spi::connect(|client| {
        let sql = "SELECT COALESCE(MIN((SELECT o.option_value::int FROM pg_options_to_table(c.reloptions) o \
                                        WHERE o.option_name = 'maintenance_interval')), 60000)::bigint \
                   FROM pg_class c JOIN pg_am a ON a.oid = c.relam \
                   WHERE a.amname = 'agentvec' AND c.relkind = 'i'";
        client
            .select(sql, None, &[])
            .ok()
            .and_then(|mut t| t.next())
            .and_then(|row| row.get::<i64>(1).ok().flatten())
            .map(|ms| ms.max(50) as u64)
            .unwrap_or(60_000)
    })
}

/// Run one bounded maintenance batch on an index regardless of schedule —
/// the manual counterpart of the worker (tests, ops, Neon fallback).
#[pg_extern]
fn agentvec_run_maintenance(index: PgRelation, budget_rows: default!(i64, "-1")) -> i64 {
    let budget = if budget_rows < 0 {
        super::options::TSVAgentVecOptions::from_relation(&index).get_migration_batch_rows() as i64
    } else {
        budget_rows
    };
    let converted = unsafe { maintain_inner(&index, budget) };
    unsafe {
        super::meta_page::AgentVecMetaPage::update(&index, |meta| meta.mark_maintained());
    }
    converted
}

#[pg_extern]
fn agentvec_maybe_maintain(index: PgRelation) -> i64 {
    let meta = super::meta_page::AgentVecMetaPage::fetch(&index);
    let options = super::options::TSVAgentVecOptions::from_relation(&index);
    let due = {
        let interval_ms = options.get_maintenance_interval() as i64;
        interval_ms <= 0
            || (unsafe { pg_sys::GetCurrentTimestamp() } - meta.get_last_maintenance_at())
                >= interval_ms * 1000
    };
    if !due {
        return 0;
    }
    let budget = options.get_migration_batch_rows() as i64;
    let converted = unsafe { maintain_inner(&index, budget) };
    unsafe {
        super::meta_page::AgentVecMetaPage::update(&index, |meta| meta.mark_maintained());
    }
    converted
}

/// Convert sealed HOT segments first; when row budget remains, compact
/// high-dead-ratio or fragmented WARM segments (`AV-24`) and garbage-collect
/// stale router centroids (`AV-22`).
unsafe fn maintain_inner(index: &PgRelation, budget: i64) -> i64 {
    let mut converted: i64 = 0;
    loop {
        let n = super::consolidate::consolidate_inner(index);
        if n <= 0 {
            break;
        }
        converted += n;
        if converted >= budget {
            break;
        }
    }
    if converted < budget {
        converted += super::consolidate::compact_warm_segments(index);
    }
    let _ = super::router::maybe_rebuild_router(index);
    converted
}
