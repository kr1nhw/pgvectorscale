#![allow(unexpected_cfgs)]
use pgrx::prelude::*;

pgrx::pg_module_magic!();

// On Linux, `cargo pgrx test` links a standalone unit-test executable that
// references PostgreSQL backend symbols from `#[pg_test]` bodies that
// `--gc-sections` cannot discard.  Those symbols exist only inside the
// postgres executable, so test builds link weak stub definitions (compiled
// by build.rs from test_stubs.c; see its module docs).  This link attribute
// applies only when the crate is compiled as a test on Linux — the extension
// shared library never sees the stubs, so the real backend symbols are used
// inside postgres.
#[cfg(all(test, target_os = "linux"))]
#[link(name = "test_stubs", kind = "static")]
extern "C" {}

pub mod access_method;
mod util;

// ---------------------------------------------------------------------------
// ABI ("magic block") guard
// ---------------------------------------------------------------------------
//
// `pg_module_magic!()` emits a magic block whose `abi_extra` field is
// `pg_sys::FMGR_ABI_EXTRA`, and pgrx generates `pg_sys` from whichever
// `pg_config` the active pgrx configuration points at.  A PostgreSQL fork that
// changes the ABI therefore refuses an artifact built against vanilla headers,
// and vanilla refuses an artifact built against the fork:
//
//     ERROR:  incompatible library ".../vectorscale-0.9.0.so":
//             magic block mismatch
//
// That error appears when the extension is first loaded on the target server,
// which is the wrong moment to discover it.  Neon's fork is such a case:
// `smgropen()` gains a `relpersistence` argument and `FMGR_ABI_EXTRA` is
// "Neon Postgres" (pg_config_manual.h).  pgrx checks the vanilla ABI itself,
// but the `neon` feature needs `pgrx/unsafe-postgres` to build against a fork
// at all, which disables that check — so it is re-established here, in both
// directions, at build time.  `VECTORSCALE_EXPECT_ABI` overrides the expected
// name for some other fork (or a differently-named Neon build).
#[cfg(any(feature = "pg15", feature = "pg16", feature = "pg17", feature = "pg18"))]
const fn abi_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// `--features neon`: the bindings must come from the fork's headers, otherwise
/// the artifact's magic block cannot match a Neon compute.
#[cfg(all(
    any(feature = "pg15", feature = "pg16", feature = "pg17", feature = "pg18"),
    feature = "neon"
))]
const _: () =
    {
        const EXPECTED: &str = match option_env!("VECTORSCALE_EXPECT_ABI") {
            Some(abi) => abi,
            None => "Neon Postgres",
        };
        assert!(
        abi_eq(::pgrx::pg_sys::FMGR_ABI_EXTRA.to_bytes(), EXPECTED.as_bytes()),
        "vectorscale: the neon feature targets Neon's ABI, but pg_sys was generated from other \
         PostgreSQL headers. Generate the bindings from the fork and rebuild: \"cargo pgrx init \
         --pg17 <neon pg_config>\" (or .design/neon/scripts/build-neon.sh, which does it for you). \
         Otherwise the .so loads nowhere: \"magic block mismatch\" on CREATE EXTENSION."
    );
    };

/// Vanilla build: the bindings must not come from a fork, or the same magic
/// block mismatch hits vanilla servers instead.
#[cfg(all(
    any(feature = "pg15", feature = "pg16", feature = "pg17", feature = "pg18"),
    not(feature = "neon")
))]
const _: () =
    {
        const EXPECTED: &str = match option_env!("VECTORSCALE_EXPECT_ABI") {
            Some(abi) => abi,
            None => "PostgreSQL",
        };
        assert!(
        abi_eq(::pgrx::pg_sys::FMGR_ABI_EXTRA.to_bytes(), EXPECTED.as_bytes()),
        "vectorscale: pg_sys was generated from a PostgreSQL fork, but this build targets vanilla \
         PostgreSQL (the neon feature is off). Build for that fork with --features neon, or set \
         VECTORSCALE_EXPECT_ABI to the fork's FMGR_ABI_EXTRA, then rebuild. Otherwise the .so \
         loads nowhere: \"magic block mismatch\" on CREATE EXTENSION."
    );
    };

/// The name of the extension, for use with code that needs to reference the extension library path.
const EXTENSION_NAME: *const pgrx::ffi::c_char = {
    static NAME: &str = concat!(env!("CARGO_PKG_NAME"), "-", env!("CARGO_PKG_VERSION"), "\0");
    NAME.as_ptr() as *const pgrx::ffi::c_char
};

/// Module initializer — PostgreSQL calls this once per backend, when the
/// library is first loaded.
///
/// It is load-bearing: `add_string_reloption`/`add_int_reloption` and
/// `DefineCustom*Variable` run only from here, so without it every
/// `CREATE INDEX ... WITH (ivf_lists = ..., search_candidates = ...)` fails with
/// `unrecognized parameter "ivf_lists"`, and every `agentvec.*` / `ivf.*` /
/// `hnswsq.*` GUC is missing.  The failure is silent at build time and only
/// appears at CREATE INDEX time on a fresh server, so
/// `test_pg_init_registers_reloptions_and_gucs` guards against losing it again.
#[allow(non_snake_case)]
#[pg_guard]
pub unsafe extern "C-unwind" fn _PG_init() {
    access_method::distance::init();
    access_method::options::init();
    access_method::guc::init();
    access_method::ivf::options::init();
    access_method::hnswsq::options::init();
    access_method::agentvec::options::init();
}

#[allow(non_snake_case)]
#[pg_guard]
pub extern "C-unwind" fn _PG_fini() {
    // noop
}

/// What this artifact was built for, and whether the server it is running on
/// agrees — the post-deploy counterpart of the build-time ABI guard above.
///
/// The magic block already proves the ABI matches (a mismatch cannot load), so
/// the interesting rows here are the ones it cannot cover: which PostgreSQL
/// major this `.so` was compiled for versus the server it loaded into (a stale
/// copy in `$libdir` after an upgrade, or a package built for the wrong
/// version), and which ABI string and feature set produced it.
///
/// ```sql
/// SELECT * FROM vectorscale_build_info();
/// ```
#[pg_extern]
fn vectorscale_build_info() -> TableIterator<
    'static,
    (
        name!(field, String),
        name!(value, String),
        name!(status, String),
    ),
> {
    let built_for = pgrx::pg_sys::PG_VERSION_NUM as i32;
    let server = pgrx::Spi::get_one::<i32>("SELECT current_setting('server_version_num')::int")
        .ok()
        .flatten()
        .unwrap_or(0);
    let same_major = server / 10000 == built_for / 10000;
    let abi = pgrx::pg_sys::FMGR_ABI_EXTRA.to_string_lossy().into_owned();
    let rows = vec![
        (
            "version".to_string(),
            env!("CARGO_PKG_VERSION").to_string(),
            String::new(),
        ),
        (
            "built_for_postgres".to_string(),
            built_for.to_string(),
            String::new(),
        ),
        (
            "server_postgres".to_string(),
            server.to_string(),
            if same_major {
                String::new()
            } else {
                "MISMATCH".to_string()
            },
        ),
        (
            "abi".to_string(),
            abi.clone(),
            if pgrx::pg_sys::FMGR_ABI_EXTRA.to_bytes() == b"PostgreSQL" {
                "vanilla".to_string()
            } else {
                "fork".to_string()
            },
        ),
        (
            "neon_feature".to_string(),
            cfg!(feature = "neon").to_string(),
            String::new(),
        ),
        (
            "target".to_string(),
            format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
            String::new(),
        ),
    ];
    TableIterator::new(rows)
}

/// This module is required by `cargo pgrx test` invocations.
/// It must be visible at the root of your extension crate.
#[cfg(test)]
pub mod pg_test {
    pub fn setup(_options: Vec<&str>) {
        //let (mut client, _) = pgrx_tests::client().unwrap();

        // perform one-off initialization when the pg_test framework starts
    }

    #[cfg(feature = "build_parallel")]
    pub fn postgresql_conf_options() -> Vec<&'static str> {
        vec![
            "maintenance_work_mem = '640MB'",
            // The maintenance worker must not convert sealed segments of
            // in-flight tests; the worker's own test re-enables it per session.
            "agentvec.maintenance_worker = off",
        ]
    }
    #[cfg(not(feature = "build_parallel"))]
    pub fn postgresql_conf_options() -> Vec<&'static str> {
        vec!["agentvec.maintenance_worker = off"]
    }
}
