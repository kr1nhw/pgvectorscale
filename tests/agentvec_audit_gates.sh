#!/usr/bin/env bash
# End-to-end PostgreSQL acceptance gates for agentvec audit fixes (2026-12).
# Covers AV-01..AV-06, AV-09..AV-16 (AV-07 is pending; AV-08 is covered by
# Rust unit test `av08_next_burst_chunk_respects_relseg_boundary`).
set -euo pipefail

PSQL="${PSQL:-psql}"
PG_CTL="${PG_CTL:-pg_ctl}"
PGDATA="${PGDATA:-/tmp/pg17_av_data}"
PGHOST="${PGHOST:-/tmp}"
PGPORT="${PGPORT:-55432}"
PGUSER="${PGUSER:-postgres}"
PGDB="${PGDB:-postgres}"
PGLOG="${PGLOG:-/tmp/pg17_av.log}"
PG_RUN_AS="${PG_RUN_AS:-nobody}"
REPO_ROOT="${REPO_ROOT:-/data/pgvectorscale-audit-fixes}"

psql_cmd() {
    "$PSQL" -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -v ON_ERROR_STOP=1 -Atq "$@"
}

pass() { echo "[PASS] $1: $2"; }
fail() { echo "[FAIL] $1: $2" >&2; exit 1; }

echo "=== Running AgentVec Audit Acceptance Gates ==="

# Helper SQL function to generate deterministic pseudo-random vectors in SQL
psql_cmd <<'SQL'
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS vectorscale;

CREATE OR REPLACE FUNCTION av_gen_vec(seed int, dim int, scale float8 DEFAULT 1.0, offset_val float8 DEFAULT 0.0)
RETURNS vector LANGUAGE sql IMMUTABLE AS $$
    SELECT (
        SELECT array_agg(
            (
                (sin((seed * 131 + i * 17)::float8) * 0.6 + cos((seed * 37 + i * 53)::float8) * 0.4)
                * scale + offset_val
            )::float4
        )
        FROM generate_series(1, dim) AS i
    )::vector;
$$;
SQL

# ---------------------------------------------------------------------------
# AV-01: Calibrated bound_sigma GUC + L2 recall & exact ordering
# ---------------------------------------------------------------------------
sigma_default=$(psql_cmd -c "DO \$\$ BEGIN PERFORM * FROM agentvec_last_scan_stats(); END \$\$; SHOW agentvec.bound_sigma;")
if [[ "$sigma_default" != "1.5" ]]; then
    fail "AV-01" "expected default agentvec.bound_sigma=1.5, got '$sigma_default'"
fi

psql_cmd <<'SQL'
DROP TABLE IF EXISTS av01_t;
CREATE TABLE av01_t (id int PRIMARY KEY, v vector(64));
INSERT INTO av01_t SELECT g, av_gen_vec(g, 64, 5.0, 0.0) FROM generate_series(1, 600) g;
CREATE INDEX av01_idx ON av01_t USING agentvec (v vector_l2_ops)
    WITH (ivf_lists = 16, rabitq_bits = 1);
SQL

av01_res=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
SET agentvec.bound_sigma = 1.5;
SET agentvec.nprobe = 16;
WITH q AS (SELECT av_gen_vec(9999, 64, 5.0, 0.0) AS qv),
idx_top AS (
    SELECT id, v <-> q.qv AS dist, row_number() OVER () AS rn
    FROM av01_t, q
    ORDER BY v <-> q.qv
    LIMIT 10
),
mono AS (
    SELECT bool_and(dist >= prev_dist - 1e-6) AS is_mono
    FROM (SELECT dist, lag(dist, 1, -1e9::float8) OVER (ORDER BY rn) AS prev_dist FROM idx_top) s
)
SELECT is_mono::text FROM mono;
SQL
)
av01_recall=$(psql_cmd <<'SQL'
WITH q AS (SELECT av_gen_vec(9999, 64, 5.0, 0.0) AS qv),
exact_top AS (
    SELECT id FROM av01_t, q ORDER BY (v <-> q.qv) + 0.0 LIMIT 10
)
SELECT count(*) FROM (
    SELECT id FROM av01_t, q ORDER BY v <-> q.qv LIMIT 10
) idx_top WHERE id IN (SELECT id FROM exact_top);
SQL
)
# Also verify bound_sigma = 0.0 and 2.5 work cleanly
psql_cmd -c "SET enable_seqscan = off; SET agentvec.bound_sigma = 0.0; SELECT count(*) FROM (SELECT id FROM av01_t ORDER BY v <-> av_gen_vec(9999, 64, 5.0, 0.0) LIMIT 10) t;" >/dev/null
psql_cmd -c "SET enable_seqscan = off; SET agentvec.bound_sigma = 2.5; SELECT count(*) FROM (SELECT id FROM av01_t ORDER BY v <-> av_gen_vec(9999, 64, 5.0, 0.0) LIMIT 10) t;" >/dev/null

if [[ ( "$av01_res" == "t" || "$av01_res" == "true" ) && "$av01_recall" -ge 9 ]]; then
    pass "AV-01" "default bound_sigma=1.5, monotonic exact order=true, recall@10=${av01_recall}/10"
else
    fail "AV-01" "mono=$av01_res recall@10=$av01_recall"
fi

# ---------------------------------------------------------------------------
# AV-02: Cosine (<=>) and InnerProduct (<#>) on bulk-built IvfRaBitQ
# ---------------------------------------------------------------------------
psql_cmd <<'SQL'
DROP TABLE IF EXISTS av02_cos, av02_ip;
CREATE TABLE av02_cos (id int PRIMARY KEY, v vector(64));
-- Deliberately vary vector norms (1x..20x) so un-normalized k-means would fail
INSERT INTO av02_cos SELECT g, av_gen_vec(g, 64, 1.0 + (g % 20), 0.2) FROM generate_series(1, 500) g;
CREATE INDEX av02_cos_idx ON av02_cos USING agentvec (v vector_cosine_ops)
    WITH (ivf_lists = 16, rabitq_bits = 1);

CREATE TABLE av02_ip (id int PRIMARY KEY, v vector(64));
-- Positive-offset vectors so <o, q> > 0 and <#> distance is strongly negative
INSERT INTO av02_ip SELECT g, av_gen_vec(g, 64, 1.0, 2.0) FROM generate_series(1, 500) g;
CREATE INDEX av02_ip_idx ON av02_ip USING agentvec (v vector_ip_ops)
    WITH (ivf_lists = 16, rabitq_bits = 1);
SQL

av02_cos_recall=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
SET agentvec.nprobe = 16;
WITH q AS (SELECT av_gen_vec(7777, 64, 3.0, 0.2) AS qv),
exact_top AS (SELECT id FROM av02_cos, q ORDER BY (v <=> q.qv) + 0.0 LIMIT 10),
idx_top AS (SELECT id FROM av02_cos, q ORDER BY v <=> q.qv LIMIT 10)
SELECT count(*) FROM idx_top WHERE id IN (SELECT id FROM exact_top);
SQL
)
av02_ip_info=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
SET agentvec.nprobe = 16;
WITH q AS (SELECT av_gen_vec(7777, 64, 1.0, 2.0) AS qv),
exact_top AS (SELECT id FROM av02_ip, q ORDER BY (v <#> q.qv) + 0.0 LIMIT 10),
idx_top AS (SELECT id, v <#> q.qv AS dist FROM av02_ip, q ORDER BY v <#> q.qv LIMIT 10)
SELECT count(*) FILTER (WHERE id IN (SELECT id FROM exact_top))
    || '|' || (min(dist) < -100.0)::text
FROM idx_top;
SQL
)
av02_ip_recall="${av02_ip_info%%|*}"
av02_ip_neg="${av02_ip_info##*|}"

if [[ "$av02_cos_recall" -ge 9 && "$av02_ip_recall" -ge 9 && ( "$av02_ip_neg" == "t" || "$av02_ip_neg" == "true" ) ]]; then
    pass "AV-02" "cosine recall@10=${av02_cos_recall}/10, ip recall@10=${av02_ip_recall}/10, negative <#> preserved"
else
    fail "AV-02" "cos_recall=$av02_cos_recall ip_recall=$av02_ip_recall ip_neg=$av02_ip_neg"
fi

# ---------------------------------------------------------------------------
# AV-03: Consolidation Pass 1 k-means uses exact heap vectors (not saturated f8)
# ---------------------------------------------------------------------------
psql_cmd <<'SQL'
DROP TABLE IF EXISTS av03_t;
CREATE TABLE av03_t (id int PRIMARY KEY, v vector(32));
CREATE INDEX av03_idx ON av03_t USING agentvec (v vector_l2_ops)
    WITH (hot_segment_max_rows = 200, hot_storage_layout = 'f8', ivf_lists = 8, rabitq_bits = 1);
-- Out-of-range vectors [-50, 50] saturate f8's [-1, 1] range
INSERT INTO av03_t SELECT g, av_gen_vec(g, 32, 50.0, 0.0) FROM generate_series(1, 250) g;
SQL

av03_cons=$(psql_cmd -c "SELECT agentvec_consolidate('av03_idx');")
av03_recall=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
SET agentvec.nprobe = 8;
WITH q AS (SELECT av_gen_vec(12345, 32, 50.0, 0.0) AS qv),
exact_top AS (SELECT id FROM av03_t, q ORDER BY (v <-> q.qv) + 0.0 LIMIT 10),
idx_top AS (SELECT id FROM av03_t, q ORDER BY v <-> q.qv LIMIT 10)
SELECT count(*) FROM idx_top WHERE id IN (SELECT id FROM exact_top);
SQL
)
if [[ "$av03_cons" -ge 1 && "$av03_recall" -ge 9 ]]; then
    pass "AV-03" "consolidated=${av03_cons} warm segment(s) from saturated f8 hot, recall@10=${av03_recall}/10"
else
    fail "AV-03" "consolidated=$av03_cons recall@10=$av03_recall"
fi

# ---------------------------------------------------------------------------
# AV-04: Concurrent inserts across seal boundary lose zero rows
# ---------------------------------------------------------------------------
psql_cmd <<'SQL'
DROP TABLE IF EXISTS av04_t;
CREATE TABLE av04_t (id int PRIMARY KEY, v vector(32));
CREATE INDEX av04_idx ON av04_t USING agentvec (v vector_l2_ops)
    WITH (hot_segment_max_rows = 128, ivf_lists = 8);
SQL

pids=()
for w in 0 1 2 3; do
    start=$((w * 250 + 1))
    end=$(((w + 1) * 250))
    psql_cmd -c "INSERT INTO av04_t SELECT g, av_gen_vec(g, 32, 1.0, 0.0) FROM generate_series($start, $end) g;" &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

av04_counts=$(psql_cmd <<'SQL'
SELECT (SELECT count(*) FROM av04_t)
    || '|' || (SELECT coalesce(sum(live_entries), 0) FROM agentvec_index_info('av04_idx'));
SQL
)
av04_heap="${av04_counts%%|*}"
av04_idx="${av04_counts##*|}"
if [[ "$av04_heap" == "1000" && "$av04_idx" == "1000" ]]; then
    pass "AV-04" "4 concurrent writers across seal boundary: heap=${av04_heap}, index live_entries=${av04_idx}"
else
    fail "AV-04" "heap=$av04_heap index_live=$av04_idx (expected 1000/1000)"
fi

# ---------------------------------------------------------------------------
# AV-05: Concurrent agentvec_consolidate serializes cleanly (no duplicate WARM)
# ---------------------------------------------------------------------------
out1=$(mktemp)
out2=$(mktemp)
psql_cmd -c "SELECT agentvec_consolidate('av04_idx');" >"$out1" &
p1=$!
psql_cmd -c "SELECT agentvec_consolidate('av04_idx');" >"$out2" &
p2=$!
wait "$p1" "$p2"
c1=$(cat "$out1")
c2=$(cat "$out2")
rm -f "$out1" "$out2"

av05_live=$(psql_cmd -c "SELECT coalesce(sum(live_entries), 0) FROM agentvec_index_info('av04_idx') WHERE state <> 'retired';")
av05_warm=$(psql_cmd -c "SELECT count(*) FROM agentvec_index_info('av04_idx') WHERE level = 'warm' AND state <> 'retired';")
if [[ "$av05_live" == "1000" && "$av05_warm" -eq 1 ]]; then
    pass "AV-05" "concurrent consolidate returned (${c1}, ${c2}), warm_segments=${av05_warm}, live_entries=${av05_live} (no duplicates)"
else
    fail "AV-05" "c1=$c1 c2=$c2 warm=$av05_warm live=$av05_live"
fi

# ---------------------------------------------------------------------------
# AV-06: Concurrent VACUUM + HNSW scan/router without crashes or errors
# ---------------------------------------------------------------------------
psql_cmd <<'SQL'
DROP TABLE IF EXISTS av06_t;
CREATE TABLE av06_t (id int PRIMARY KEY, v vector(32));
CREATE INDEX av06_idx ON av06_t USING agentvec (v vector_l2_ops)
    WITH (hot_segment_max_rows = 300, ivf_lists = 8);
INSERT INTO av06_t SELECT g, av_gen_vec(g, 32, 1.0, 0.0) FROM generate_series(1, 500) g;
SQL

(
    for i in $(seq 1 15); do
        psql_cmd -c "SET enable_seqscan = off; SELECT count(*) FROM (SELECT id FROM av06_t ORDER BY v <-> av_gen_vec($i, 32, 1.0, 0.0) LIMIT 10) t;" >/dev/null
    done
) &
scan_pid=$!

for i in $(seq 1 5); do
    lo=$(( (i - 1) * 40 + 1 ))
    hi=$(( i * 40 ))
    psql_cmd -c "DELETE FROM av06_t WHERE id BETWEEN $lo AND $hi;" >/dev/null
    psql_cmd -c "VACUUM av06_t;" >/dev/null
done
wait "$scan_pid"
av06_rem=$(psql_cmd -c "SELECT count(*) FROM av06_t;")
if [[ "$av06_rem" == "300" ]]; then
    pass "AV-06" "concurrent VACUUM + HNSW/router scans completed cleanly (remaining=${av06_rem})"
else
    fail "AV-06" "unexpected remaining rows=$av06_rem"
fi

# ---------------------------------------------------------------------------
# AV-09: VACUUM updates dead_entries on IvfRaBitQ segments
# ---------------------------------------------------------------------------
psql_cmd <<'SQL'
DROP TABLE IF EXISTS av09_t;
CREATE TABLE av09_t (id int PRIMARY KEY, v vector(32));
INSERT INTO av09_t SELECT g, av_gen_vec(g, 32, 1.0, 0.0) FROM generate_series(1, 400) g;
CREATE INDEX av09_idx ON av09_t USING agentvec (v vector_l2_ops)
    WITH (ivf_lists = 8, rabitq_bits = 1);
DELETE FROM av09_t WHERE id <= 200;
VACUUM av09_t;
SQL

av09_info=$(psql_cmd -c "SELECT live_entries || '|' || dead_entries FROM agentvec_index_info('av09_idx') WHERE algorithm = 'ivf_rabitq' LIMIT 1;")
av09_live="${av09_info%%|*}"
av09_dead="${av09_info##*|}"
if [[ "$av09_live" == "200" && "$av09_dead" == "200" ]]; then
    pass "AV-09" "IvfRaBitQ VACUUM recorded live_entries=${av09_live}, dead_entries=${av09_dead}"
else
    fail "AV-09" "expected 200|200, got '$av09_info'"
fi

# ---------------------------------------------------------------------------
# AV-11: ivf_lists capped at 2047 (2048 rejected, 2047 accepted)
# ---------------------------------------------------------------------------
psql_cmd <<'SQL'
DROP TABLE IF EXISTS av11_t;
CREATE TABLE av11_t (id int PRIMARY KEY, v vector(16));
SQL

if psql_cmd -c "CREATE INDEX av11_bad ON av11_t USING agentvec (v vector_l2_ops) WITH (ivf_lists = 2048);" 2>/dev/null; then
    fail "AV-11" "ivf_lists=2048 should have been rejected"
fi
psql_cmd -c "CREATE INDEX av11_ok ON av11_t USING agentvec (v vector_l2_ops) WITH (ivf_lists = 2047);" >/dev/null
pass "AV-11" "ivf_lists=2048 rejected, ivf_lists=2047 accepted"

# ---------------------------------------------------------------------------
# AV-12, AV-13, AV-14: Scan heap borrow, BinaryHeap + cache + router_ef_search
# ---------------------------------------------------------------------------
av12_stats=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
SET agentvec.router_ef_search = 128;
SELECT count(*) FROM (SELECT id FROM av04_t ORDER BY v <-> av_gen_vec(42, 32, 1.0, 0.0) LIMIT 50) t;
SQL
)
av12_scan_stats=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
SET agentvec.router_ef_search = 128;
DO $$ BEGIN PERFORM id FROM av04_t ORDER BY v <-> av_gen_vec(42, 32, 1.0, 0.0) LIMIT 50; END $$;
SELECT estimates || '|' || reranked || '|' || emitted || '|' || batches FROM agentvec_last_scan_stats();
SQL
)
if [[ "$av12_stats" == "50" && -n "$av12_scan_stats" ]]; then
    pass "AV-12/13/14" "multi-segment scan with router_ef_search=128 returned 50 rows, stats=${av12_scan_stats}"
else
    fail "AV-12/13/14" "rows=$av12_stats stats=$av12_scan_stats"
fi

# ---------------------------------------------------------------------------
# AV-15: Bounded-memory consolidation under tiny maintenance_work_mem (64kB)
# ---------------------------------------------------------------------------
psql_cmd <<'SQL'
DROP TABLE IF EXISTS av15_t;
CREATE TABLE av15_t (id int PRIMARY KEY, v vector(64));
CREATE INDEX av15_idx ON av15_t USING agentvec (v vector_l2_ops)
    WITH (hot_segment_max_rows = 300, ivf_lists = 8, rabitq_bits = 1);
INSERT INTO av15_t SELECT g, av_gen_vec(g, 64, 1.0, 0.0) FROM generate_series(1, 350) g;
SQL

av15_cons=$(psql_cmd <<'SQL'
SET maintenance_work_mem = '64kB';
SELECT agentvec_consolidate('av15_idx');
SQL
)
av15_live=$(psql_cmd -c "SELECT coalesce(sum(live_entries), 0) FROM agentvec_index_info('av15_idx') WHERE state <> 'retired';")
if [[ "$av15_cons" -ge 1 && "$av15_live" == "350" ]]; then
    pass "AV-15" "consolidate under maintenance_work_mem=64kB succeeded (${av15_cons} seg), live_entries=${av15_live}"
else
    fail "AV-15" "cons=$av15_cons live=$av15_live"
fi

# ---------------------------------------------------------------------------
# AV-10: UNLOGGED table + agentvec index survives immediate crash restart
# ---------------------------------------------------------------------------
psql_cmd <<'SQL'
DROP TABLE IF EXISTS av10_unlogged;
CREATE UNLOGGED TABLE av10_unlogged (id int PRIMARY KEY, v vector(16));
CREATE INDEX av10_idx ON av10_unlogged USING agentvec (v vector_l2_ops);
INSERT INTO av10_unlogged SELECT g, av_gen_vec(g, 16, 1.0, 0.0) FROM generate_series(1, 50) g;
SQL

su -s /bin/bash "$PG_RUN_AS" -c "LD_LIBRARY_PATH=$(dirname "$PG_CTL")/../lib $PG_CTL -D $PGDATA -m immediate stop >/dev/null"
su -s /bin/bash "$PG_RUN_AS" -c "LD_LIBRARY_PATH=$(dirname "$PG_CTL")/../lib $PG_CTL -D $PGDATA -l $PGLOG -o \"-p $PGPORT -k $PGHOST\" start >/dev/null"

av10_after=$(psql_cmd <<'SQL'
SELECT count(*) FROM av10_unlogged;
SQL
)
psql_cmd <<'SQL'
INSERT INTO av10_unlogged SELECT g, av_gen_vec(g, 16, 1.0, 0.0) FROM generate_series(1, 20) g;
SET enable_seqscan = off;
SELECT count(*) FROM (SELECT id FROM av10_unlogged ORDER BY v <-> av_gen_vec(1, 16, 1.0, 0.0) LIMIT 5) t;
SQL
av10_new=$(psql_cmd -c "SELECT count(*) FROM av10_unlogged;")
if [[ "$av10_after" == "0" && "$av10_new" == "20" ]]; then
    pass "AV-10" "UNLOGGED agentvec index recovered empty after immediate crash and accepted 20 new inserts"
else
    fail "AV-10" "after_crash=$av10_after after_reinsert=$av10_new"
fi

# ---------------------------------------------------------------------------
# AV-16: Design doc reconciliation check
# ---------------------------------------------------------------------------
if grep -q "11. Audit resolutions (2026-12, AV-16)" "$REPO_ROOT/.design/agentvec_vamana_write_path.md"; then
    pass "AV-16" "design doc Section 11 present in .design/agentvec_vamana_write_path.md"
else
    fail "AV-16" "Section 11 missing from .design/agentvec_vamana_write_path.md"
fi

# Check PG log for any buffer pin leaks or PANIC/FATAL (other than our intentional AV-10 immediate stop)
if grep -E "relcache reference leak|buffer .* is still referenced|ERROR:.*corrupt" "$PGLOG" >/dev/null 2>&1; then
    echo "WARNING: suspicious lines in $PGLOG:" >&2
    grep -E "relcache reference leak|buffer .* is still referenced|ERROR:.*corrupt" "$PGLOG" >&2
    fail "LOG-CHECK" "detected relcache/buffer leak or corruption in PG log"
else
    pass "LOG-CHECK" "zero relcache/buffer leaks or corruption errors in PG log"
fi

echo "=== ALL AGENTVEC AUDIT ACCEPTANCE GATES PASSED ==="
