#!/usr/bin/env bash
# Build pgvectorscale against a Neon PostgreSQL fork install.
#
# Usage: build-neon.sh [NEON_PG_CONFIG]
#   NEON_PG_CONFIG   path to the Neon fork's pg_config
#                    (default: /data1/neon-test/pg_install/v17/bin/pg_config)
#
# Environment:
#   CARGO_TARGET_DIR  separate cargo target dir (default: <repo>/target-neon)
#   PGRX_HOME         pgrx home (default: ~/.pgrx)
#
# Prerequisites:
#   - cargo-pgrx == the pgrx version pinned in pgvectorscale/Cargo.toml
#     (cargo install --locked cargo-pgrx --version 0.16.1)
#   - a writable PGRX_HOME
#   - the pgvectorscale source already carries the `neon` feature
#     (run scripts/patch_neon.py first if it is an older checkout)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
NEON_PG_CONFIG="${1:-/data1/neon-test/pg_install/v17/bin/pg_config}"
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target-neon}"
PGRX_HOME="${PGRX_HOME:-$HOME/.pgrx}"
export PGRX_HOME

if [ ! -x "$NEON_PG_CONFIG" ]; then
    echo "error: pg_config not found at $NEON_PG_CONFIG" >&2
    exit 1
fi

# Preflight the ABI. pgrx generates pg_sys from THIS pg_config, and the magic
# block it emits carries that build's FMGR_ABI_EXTRA. Building against a
# vanilla pg_config with --features neon produces an artifact that loads
# nowhere ("magic block mismatch" at CREATE EXTENSION), so fail here instead.
INC="$("$NEON_PG_CONFIG" --includedir-server)"
MANUAL="$INC/pg_config_manual.h"
if [ ! -f "$MANUAL" ]; then
    echo "error: $MANUAL not found (is $NEON_PG_CONFIG a full install with headers?)" >&2
    exit 1
fi
ABI="$(sed -n 's/^#define[[:space:]]\{1,\}FMGR_ABI_EXTRA[[:space:]]\{1,\}"\(.*\)".*/\1/p' "$MANUAL" | head -1)"
if [ "$ABI" != "Neon Postgres" ]; then
    echo "error: $NEON_PG_CONFIG is not a Neon fork build (FMGR_ABI_EXTRA=\"$ABI\")." >&2
    echo "       A Neon artifact must be built against the fork, or its magic block cannot" >&2
    echo "       match a Neon compute; see the troubleshooting section in .design/neon/README.md" >&2
    exit 1
fi
echo "ABI: $ABI ($("$NEON_PG_CONFIG" --version))"

mkdir -p "$PGRX_HOME"

# Register the fork in pgrx. This validates the pg_config, writes
# $PGRX_HOME/config.toml, and runs initdb under $PGRX_HOME/data-17
# (harmless for packaging, and the Neon fork's initdb works standalone).
cargo pgrx init --pg17 "$NEON_PG_CONFIG"

cd "$REPO_ROOT"

# The crate refuses to build on x86 without AVX2+FMA (the distance kernels have
# no scalar fallback there): `compile_error!` in distance/distance_x86.rs.  Neon
# computes are x86_64, so set it here instead of leaving the build to fail with
# three "On x86, the AVX2 feature must be enabled" errors.
if [ "$(uname -m)" = "x86_64" ]; then
    case "${RUSTFLAGS:-}" in
        *target-feature=*avx2*) ;;
        *) export RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+avx2,+fma" ;;
    esac
    echo "RUSTFLAGS: ${RUSTFLAGS}"
fi

# Feature notes:
#   pg17              - compile against PostgreSQL 17 headers
#   neon              - portability gate for Neon's 3-arg smgropen(), and it
#                       implies pgrx/unsafe-postgres (pgrx refuses the fork's
#                       FMGR_ABI_EXTRA without that escape hatch).  src/lib.rs
#                       also fails the build if the bindings are not the fork's,
#                       so a bad-magic artifact cannot be produced silently.
#                       Order matters: `cargo pgrx init` above must have written
#                       the fork into $PGRX_HOME/config.toml *before* this runs.
#   --no-default-features
#                     - the crate's default is pg18
CARGO_TARGET_DIR="$TARGET_DIR" cargo pgrx package \
    --pg-config "$NEON_PG_CONFIG" \
    --package vectorscale \
    --features "pg17 build_parallel neon" \
    --no-default-features

# Post-build check: the magic block carries the ABI string of the headers that
# generated pg_sys.  A vanilla build would put "PostgreSQL" in the artifact and
# then fail on every Neon compute with "magic block mismatch", so assert the
# artifact's ABI here — before it is copied anywhere.  `src/lib.rs` already
# fails the *build* for this, so a mismatch reaching here means a stale artifact
# (e.g. an old libvectorscale.so left in the package dir).
echo
echo "pgrx config: $(grep -E '^pg17' "$PGRX_HOME/config.toml" 2>/dev/null || echo '<no pg17 entry>')"
ARTIFACTS="$(find "$TARGET_DIR/release/vectorscale-pg17" -name 'vectorscale-*.so')"
if [ -z "$ARTIFACTS" ]; then
    echo "error: no packaged .so found under $TARGET_DIR/release/vectorscale-pg17" >&2
    exit 1
fi
for so in $ARTIFACTS; do
    if ! strings -a "$so" | grep -q "Neon Postgres"; then
        echo "error: $so does not carry the Neon ABI in its magic block" >&2
        echo "       (stale artifact? remove $TARGET_DIR/release/vectorscale-pg17 and rebuild)" >&2
        exit 1
    fi
    if strings -a "$so" | grep -qx "PostgreSQL"; then
        echo "error: $so carries the vanilla PostgreSQL ABI string as well" >&2
        exit 1
    fi
    echo "ok: $(basename "$so") magic ABI = \"Neon Postgres\""
done

echo "Artifacts written under: $TARGET_DIR/release/vectorscale-pg17/"
echo "Verify on the target server with: SELECT * FROM vectorscale_build_info();"
echo "  (abi should read \"Neon Postgres\" and server_postgres must not be MISMATCH)"
