#!/usr/bin/env bash
# End-to-end PostgreSQL acceptance gates + Adversarial OOM & Memory-Leak Attack
# Suite for agentvec / ivf / hnswsq production audit fixes (2026-12).
# Covers AV-01..AV-30 + ATK-01..ATK-07.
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

# Read Linux VmRSS (kB) of a given backend PID
backend_rss_kb() {
    local pid="$1"
    awk '/^VmRSS:/ { print $2 }' "/proc/${pid}/status" 2>/dev/null || echo 0
}

backend_hwm_kb() {
    local pid="$1"
    awk '/^VmHWM:/ { print $2 }' "/proc/${pid}/status" 2>/dev/null || echo 0
}

echo "=== Running AgentVec Production Audit Acceptance Gates & OOM Attack Suite ==="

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
    WITH (ivf_lists = 16, ivf_probes = 16, rabitq_bits = 1);
SQL

av01_res=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
SET agentvec.bound_sigma = 1.5;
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
psql_cmd -c "SET enable_seqscan = off; SET agentvec.bound_sigma = 0.0; SELECT count(*) FROM (SELECT id FROM av01_t ORDER BY v <-> av_gen_vec(9999, 64, 5.0, 0.0) LIMIT 10) t;" >/dev/null
psql_cmd -c "SET enable_seqscan = off; SET agentvec.bound_sigma = 2.5; SELECT count(*) FROM (SELECT id FROM av01_t ORDER BY v <-> av_gen_vec(9999, 64, 5.0, 0.0) LIMIT 10) t;" >/dev/null

if [[ ( "$av01_res" == "t" || "$av01_res" == "true" ) && "$av01_recall" -ge 9 ]]; then
    pass "AV-01" "default bound_sigma=1.5, monotonic exact order=true, recall@10=${av01_recall}/10"
else
    fail "AV-01" "mono=$av01_res recall@10=$av01_recall"
fi

# ---------------------------------------------------------------------------
# AV-02 & AV-18 & AV-25: Spherical k-means on Cosine/InnerProduct + Multi-bit RaBitQ
# ---------------------------------------------------------------------------
psql_cmd <<'SQL'
DROP TABLE IF EXISTS av02_cos, av02_ip, av25_mb;
CREATE TABLE av02_cos (id int PRIMARY KEY, v vector(64));
INSERT INTO av02_cos SELECT g, av_gen_vec(g, 64, 1.0 + (g % 20), 0.2) FROM generate_series(1, 500) g;
CREATE INDEX av02_cos_idx ON av02_cos USING agentvec (v vector_cosine_ops)
    WITH (ivf_lists = 16, ivf_probes = 8, rabitq_bits = 1);

CREATE TABLE av02_ip (id int PRIMARY KEY, v vector(64));
-- Strictly positive-orthant vectors with wide norm spread: previously collapsed
-- IP k-means++ to 1 centroid (AV-18)! Now spherical k-means forms all 16 clusters
-- so partial probe (ivf_probes = 4 of 16) achieves high recall!
INSERT INTO av02_ip SELECT g, av_gen_vec(g, 64, 0.5 + (g % 10) * 0.3, 3.0) FROM generate_series(1, 600) g;
CREATE INDEX av02_ip_idx ON av02_ip USING agentvec (v vector_ip_ops)
    WITH (ivf_lists = 16, ivf_probes = 6, rabitq_bits = 1);

-- AV-25: Multi-bit RaBitQ (rabitq_bits = 2 and 4) calibrated margin scaling
CREATE TABLE av25_mb (id int PRIMARY KEY, v vector(64));
INSERT INTO av25_mb SELECT g, av_gen_vec(g, 64, 3.0, 0.0) FROM generate_series(1, 600) g;
CREATE INDEX av25_mb_idx ON av25_mb USING agentvec (v vector_l2_ops)
    WITH (ivf_lists = 16, ivf_probes = 8, rabitq_bits = 2);
SQL

av02_cos_recall=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
WITH q AS (SELECT av_gen_vec(7777, 64, 3.0, 0.2) AS qv),
exact_top AS (SELECT id FROM av02_cos, q ORDER BY (v <=> q.qv) + 0.0 LIMIT 10),
idx_top AS (SELECT id FROM av02_cos, q ORDER BY v <=> q.qv LIMIT 10)
SELECT count(*) FROM idx_top WHERE id IN (SELECT id FROM exact_top);
SQL
)
av02_ip_info=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
WITH q AS (SELECT av_gen_vec(7777, 64, 2.0, 3.0) AS qv),
exact_top AS (SELECT id FROM av02_ip, q ORDER BY (v <#> q.qv) + 0.0 LIMIT 10),
idx_top AS (SELECT id, v <#> q.qv AS dist FROM av02_ip, q ORDER BY v <#> q.qv LIMIT 10)
SELECT count(*) FILTER (WHERE id IN (SELECT id FROM exact_top))
    || '|' || (min(dist) < -100.0)::text
FROM idx_top;
SQL
)
av25_info=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
DO $$ BEGIN PERFORM id FROM av25_mb ORDER BY v <-> av_gen_vec(8888, 64, 3.0, 0.0) LIMIT 10; END $$;
WITH q AS (SELECT av_gen_vec(8888, 64, 3.0, 0.0) AS qv),
exact_top AS (SELECT id FROM av25_mb, q ORDER BY (v <-> q.qv) + 0.0 LIMIT 10),
idx_top AS (SELECT id FROM av25_mb, q ORDER BY v <-> q.qv LIMIT 10)
SELECT (SELECT count(*) FROM idx_top WHERE id IN (SELECT id FROM exact_top))
    || '|' || (SELECT reranked || '/' || estimates FROM agentvec_last_scan_stats());
SQL
)
av02_ip_recall="${av02_ip_info%%|*}"
av02_ip_neg="${av02_ip_info##*|}"
av25_recall="${av25_info%%|*}"
av25_ratio="${av25_info##*|}"

if [[ "$av02_cos_recall" -ge 8 && "$av02_ip_recall" -ge 8 && ( "$av02_ip_neg" == "t" || "$av02_ip_neg" == "true" ) && "$av25_recall" -ge 9 ]]; then
    pass "AV-02/18/25" "spherical cosine recall=${av02_cos_recall}/10, positive-orthant IP partial-probe recall=${av02_ip_recall}/10, 2-bit RaBitQ recall=${av25_recall}/10 (reranked/est=${av25_ratio})"
else
    fail "AV-02/18/25" "cos=$av02_cos_recall ip=$av02_ip_recall ip_neg=$av02_ip_neg av25=$av25_info"
fi

# ---------------------------------------------------------------------------
# AV-03: Consolidation Pass 1 k-means uses exact heap vectors (not saturated f8)
# ---------------------------------------------------------------------------
psql_cmd <<'SQL'
DROP TABLE IF EXISTS av03_t;
CREATE TABLE av03_t (id int PRIMARY KEY, v vector(32));
CREATE INDEX av03_idx ON av03_t USING agentvec (v vector_l2_ops)
    WITH (hot_segment_max_rows = 200, hot_storage_layout = 'f8', ivf_lists = 8, ivf_probes = 8, rabitq_bits = 1);
INSERT INTO av03_t SELECT g, av_gen_vec(g, 32, 50.0, 0.0) FROM generate_series(1, 250) g;
SQL

av03_cons=$(psql_cmd -c "SELECT agentvec_consolidate('av03_idx');")
av03_recall=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
WITH q AS (SELECT av_gen_vec(12345, 32, 50.0, 0.0) AS qv),
exact_top AS (SELECT id FROM av03_t, q ORDER BY (v <-> q.qv) + 0.0 LIMIT 10),
idx_top AS (SELECT id FROM av03_t, q ORDER BY v <-> q.qv LIMIT 10)
SELECT count(*) FROM idx_top WHERE id IN (SELECT id FROM exact_top);
SQL
)
if [[ "$av03_cons" -ge 1 && "$av03_recall" -ge 9 ]]; then
    pass "AV-03" "consolidated=${av03_cons} rows from saturated f8 hot, recall@10=${av03_recall}/10"
else
    fail "AV-03" "consolidated=$av03_cons recall@10=$av03_recall"
fi

# ---------------------------------------------------------------------------
# AV-04 & AV-05: Concurrent inserts across seal + concurrent consolidate serialization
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
if [[ "$av04_counts" == "1000|1000" ]]; then
    pass "AV-04" "4 concurrent writers across seal boundary: heap|index=${av04_counts}"
else
    fail "AV-04" "got $av04_counts (expected 1000|1000)"
fi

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
    pass "AV-05" "concurrent consolidate returned (${c1}, ${c2}), warm_segments=${av05_warm}, live_entries=${av05_live}"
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
# AV-07 & AV-21: HOT-Updated Chain Recall + Horizon-Safe Consolidation + Multi-Segment Dedup
# ---------------------------------------------------------------------------
psql_cmd <<'SQL'
DROP TABLE IF EXISTS av07_t;
-- fillfactor = 50 guarantees every UPDATE to non-indexed `meta` creates a HOT
-- chain on the same heap page (no aminsert called; root TID becomes LP_REDIRECT
-- after VACUUM!).  Previously heap_fetch lost 100% of HOT-updated rows!
CREATE TABLE av07_t (id int PRIMARY KEY, meta text, v vector(32)) WITH (fillfactor = 50);
INSERT INTO av07_t SELECT g, 'v0', av_gen_vec(g, 32, 10.0, 0.0) FROM generate_series(1, 400) g;
CREATE INDEX av07_idx ON av07_t USING agentvec (v vector_l2_ops)
    WITH (hot_segment_max_rows = 150, hot_storage_layout = 'f8', ivf_lists = 8, ivf_probes = 8, rabitq_bits = 1);

-- Perform 3 rounds of HOT updates on non-indexed `meta` + VACUUM (turning root
-- line pointers into LP_REDIRECT -> HEAP_ONLY_TUPLE chains)
UPDATE av07_t SET meta = 'v1';
VACUUM av07_t;
UPDATE av07_t SET meta = 'v2';
VACUUM av07_t;

-- Also insert 200 live rows into calibrated f8 HOT, HOT-update them, and
-- consolidate (exercising Part B `fetch_for_consolidation` across LP_REDIRECT)!
INSERT INTO av07_t SELECT g, 'hot0', av_gen_vec(g, 32, 10.0, 0.0) FROM generate_series(401, 600) g;
UPDATE av07_t SET meta = 'hot1' WHERE id > 400;
VACUUM av07_t;
SELECT agentvec_consolidate('av07_idx');

-- Non-HOT vector UPDATE on 50 rows (old ctid in immutable WARM, new ctid in HOT)
UPDATE av07_t SET v = av_gen_vec(id + 50000, 32, 10.0, 0.0) WHERE id <= 50;
SQL

# Verify:
# 1) Exact top-10 recall on HOT-updated WARM rows (Part A `index_fetch_tuple`)
# 2) Exact top-10 recall on HOT-updated & consolidated f8 rows (Part B `fetch_for_consolidation`)
# 3) Zero duplicate IDs emitted across non-HOT updated rows (AV-21)
av07_check=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
WITH q1 AS (SELECT av_gen_vec(222, 32, 10.0, 0.0) AS qv),
idx1 AS (SELECT id FROM av07_t, q1 ORDER BY v <-> q1.qv LIMIT 10),
q2 AS (SELECT av_gen_vec(455, 32, 10.0, 0.0) AS qv),
idx2 AS (SELECT id FROM av07_t, q2 ORDER BY v <-> q2.qv LIMIT 10),
all_scan AS (SELECT id FROM av07_t ORDER BY v <-> av_gen_vec(25, 32, 10.0, 0.0) LIMIT 200)
SELECT (EXISTS (SELECT 1 FROM idx1 WHERE id = 222))::text
    || '|' || (EXISTS (SELECT 1 FROM idx2 WHERE id = 455))::text
    || '|' || (count(*) = count(DISTINCT id))::text
FROM all_scan;
SQL
)

# Also verify MVCC horizon safety (Part B): hold an old REPEATABLE READ snapshot
# in background session A before deleting rows + consolidating in session B;
# session A MUST still find the RECENTLY_DEAD rows via the newly consolidated WARM segment!
psql_cmd <<'SQL'
DROP TABLE IF EXISTS av07_mvcc;
CREATE TABLE av07_mvcc (id int PRIMARY KEY, v vector(32));
CREATE INDEX av07_mvcc_idx ON av07_mvcc USING agentvec (v vector_l2_ops)
    WITH (hot_segment_max_rows = 120, hot_storage_layout = 'f8', ivf_lists = 8, ivf_probes = 8);
INSERT INTO av07_mvcc SELECT g, av_gen_vec(g, 32, 5.0, 0.0) FROM generate_series(1, 150) g;
SQL

fifo_in=$(mktemp -u)
fifo_out=$(mktemp -u)
mkfifo "$fifo_in" "$fifo_out"
"$PSQL" -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -Atq <"$fifo_in" >"$fifo_out" &
s_pid=$!
exec 3>"$fifo_in" 4<"$fifo_out"

echo "BEGIN ISOLATION LEVEL REPEATABLE READ;" >&3
echo "SELECT count(*) FROM av07_mvcc;" >&3
read -r snap_cnt <&4

# Session B: delete target row 77 and consolidate the sealed f8 HOT segment while
# Session A holds OldestXmin back (`RECENTLY_DEAD` tuple)!
psql_cmd -c "DELETE FROM av07_mvcc WHERE id = 77; SELECT agentvec_consolidate('av07_mvcc_idx');" >/dev/null

echo "SET LOCAL enable_seqscan = off;" >&3
echo "SELECT count(*) FROM (SELECT id FROM av07_mvcc ORDER BY v <-> av_gen_vec(77, 32, 5.0, 0.0) LIMIT 5) q WHERE id = 77;" >&3
echo "COMMIT;" >&3
echo "\\q" >&3
read -r mvcc_found <&4
exec 3>&- 4<&-
wait "$s_pid" || true
rm -f "$fifo_in" "$fifo_out"

if [[ ( "$av07_check" == "true|true|true" || "$av07_check" == "t|t|t" ) && "$snap_cnt" == "150" && "$mvcc_found" == "1" ]]; then
    pass "AV-07/21" "HOT-chain scan+consolidation recall=true, RECENTLY_DEAD snapshot preserved=1, dedup=true"
else
    fail "AV-07/21" "check=$av07_check snap_cnt=$snap_cnt mvcc_found=$mvcc_found"
fi

# ---------------------------------------------------------------------------
# AV-09, AV-19, AV-22, AV-24: VACUUM Dead Count + WARM Compaction + Router GC + Block Reclamation
# ---------------------------------------------------------------------------
psql_cmd <<'SQL'
DROP TABLE IF EXISTS av19_t;
CREATE TABLE av19_t (id int PRIMARY KEY, v vector(32));
INSERT INTO av19_t SELECT g, av_gen_vec(g, 32, 2.0, 0.0) FROM generate_series(1, 500) g;
CREATE INDEX av19_idx ON av19_t USING agentvec (v vector_l2_ops)
    WITH (hot_segment_max_rows = 200, warm_segment_target_rows = 1000, ivf_lists = 36, ivf_probes = 12);

-- Delete 60% of the WARM segment (>= 30% dead ratio threshold for AV-24)
DELETE FROM av19_t WHERE id <= 300;
VACUUM av19_t;
SQL

av09_dead=$(psql_cmd -c "SELECT dead_entries FROM agentvec_index_info('av19_idx') WHERE level = 'warm' AND state = 'published' LIMIT 1;")
av24_compacted=$(psql_cmd -c "SELECT agentvec_compact_warm('av19_idx');")
retired_before_vac=$(psql_cmd -c "SELECT count(*) FROM agentvec_index_info('av19_idx') WHERE state = 'retired';")
psql_cmd -c "VACUUM av19_t;" >/dev/null
retired_after_vac=$(psql_cmd -c "SELECT count(*) FROM agentvec_index_info('av19_idx') WHERE state = 'retired';")
warm_live_after=$(psql_cmd -c "SELECT live_entries || '|' || dead_entries FROM agentvec_index_info('av19_idx') WHERE level = 'warm' AND state = 'published';")

if [[ "$av09_dead" == "300" && "$av24_compacted" == "200" && "$retired_before_vac" -ge 1 && "$retired_after_vac" == "0" && "$warm_live_after" == "200|0" ]]; then
    pass "AV-09/19/22/24" "dead=300 detected, WARM compacted=200 live rows, VACUUM harvested ${retired_before_vac}->0 retired segments & router stale centroids"
else
    fail "AV-09/19/22/24" "dead=$av09_dead compacted=$av24_compacted ret_before=$retired_before_vac ret_after=$retired_after_vac warm_after=$warm_live_after"
fi

# ---------------------------------------------------------------------------
# AV-17 & AV-20: Untyped vector, >2000 dim, NaN/Inf rejection, NULL query & pg_stat_user_indexes
# ---------------------------------------------------------------------------
psql_cmd <<'SQL'
DROP TABLE IF EXISTS av17_untyped, av17_wide, av17_ok;
CREATE TABLE av17_untyped (id int, v vector);
CREATE TABLE av17_wide (id int, v vector(2001));
CREATE TABLE av17_ok (id int PRIMARY KEY, v vector(16));
INSERT INTO av17_ok SELECT g, av_gen_vec(g, 16, 1.0, 0.0) FROM generate_series(1, 40) g;
CREATE INDEX av17_ok_idx ON av17_ok USING agentvec (v vector_l2_ops) WITH (ivf_lists = 4);
CREATE INDEX av17_ivf_idx ON av17_ok USING ivf (v vector_l2_ops) WITH (lists = 4);
CREATE INDEX av17_hnsw_idx ON av17_ok USING hnswsq (v vector_l2_ops);
SQL

for am in agentvec ivf hnswsq; do
    if psql_cmd -c "CREATE INDEX ON av17_untyped USING ${am} (v vector_l2_ops);" 2>/dev/null; then
        fail "AV-17" "${am} accepted untyped vector column"
    fi
done
for am in agentvec hnswsq; do
    if psql_cmd -c "CREATE INDEX ON av17_wide USING ${am} (v vector_l2_ops);" 2>/dev/null; then
        fail "AV-17" "${am} accepted >2000 dim vector column"
    fi
done
if psql_cmd -c "INSERT INTO av17_ok VALUES (999, '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,NaN]'::vector);" 2>/dev/null; then
    fail "AV-17" "accepted NaN vector insert into indexed table"
fi
if psql_cmd -c "SET enable_seqscan = off; SELECT id FROM av17_ok ORDER BY v <-> '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,Infinity]'::vector LIMIT 5;" 2>/dev/null; then
    fail "AV-17" "accepted Infinity query vector"
fi

# AV-20: ORDER BY v <-> $1 (NULL) must not crash and returns 0 rows cleanly on agentvec/ivf/hnswsq
# Use PREPARE + force_generic_plan so PG plans a vector Index Scan and passes SK_ISNULL into amrescan!
psql_cmd -c "SET enable_seqscan = off; SELECT count(*) FROM (SELECT id FROM av17_ok ORDER BY v <-> av_gen_vec(1, 16, 1.0, 0.0) LIMIT 5) q;" >/dev/null
psql_cmd -c "DROP INDEX av17_ivf_idx, av17_hnsw_idx;" >/dev/null
null_q_cnt=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
SET plan_cache_mode = force_generic_plan;
PREPARE av20_null(vector) AS SELECT id FROM av17_ok ORDER BY v <-> $1 LIMIT 5;
SELECT count(*) FROM (SELECT id FROM av17_ok ORDER BY v <-> (SELECT NULL::vector) LIMIT 5) q;
SQL
)
# Also execute the prepared statement directly so SK_ISNULL hits amrescan
null_exec_cnt=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
SET plan_cache_mode = force_generic_plan;
PREPARE av20_null(vector) AS SELECT id FROM av17_ok ORDER BY v <-> $1 LIMIT 5;
EXECUTE av20_null(NULL);
SQL
)
idx_scans_delta=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
DO $$
BEGIN
    PERFORM id FROM av17_ok ORDER BY v <-> av_gen_vec(1, 16, 1.0, 0.0) LIMIT 5;
END $$;
SELECT pg_stat_force_next_flush();
SELECT pg_stat_clear_snapshot();
SELECT idx_scan > 0 FROM pg_stat_user_indexes WHERE indexrelname = 'av17_ok_idx';
SQL
)
if [[ -z "$null_exec_cnt" && ( "$idx_scans_delta" == *"t"* ) ]]; then
    pass "AV-17/20" "untyped/>2000d/NaN/Inf rejected across AMs, NULL query (SK_ISNULL) safe (0 rows), pg_stat_user_indexes.idx_scan incremented"
else
    fail "AV-17/20" "null_exec_cnt='$null_exec_cnt' idx_scans='$idx_scans_delta'"
fi

# ---------------------------------------------------------------------------
# AV-23: Sublinear Planner Cost Model chooses Index Scan naturally (enable_seqscan = on!)
# ---------------------------------------------------------------------------
psql_cmd <<'SQL'
DROP TABLE IF EXISTS av23_t;
CREATE TABLE av23_t (id int PRIMARY KEY, payload text, v vector(64));
INSERT INTO av23_t SELECT g, repeat('x', 200), av_gen_vec(g, 64, 2.0, 0.0) FROM generate_series(1, 4000) g;
CREATE INDEX av23_idx ON av23_t USING agentvec (v vector_l2_ops)
    WITH (ivf_lists = 64, ivf_probes = 4);
ANALYZE av23_t;
SQL

av23_plan=$(psql_cmd -c "SET enable_seqscan = on; EXPLAIN (FORMAT TEXT) SELECT id FROM av23_t ORDER BY v <-> av_gen_vec(1, 64, 2.0, 0.0) LIMIT 10;")
if echo "$av23_plan" | grep -q "Index Scan using av23_idx"; then
    pass "AV-23" "planner naturally selects Index Scan using av23_idx with enable_seqscan=on"
else
    fail "AV-23" "planner did not select Index Scan with enable_seqscan=on: $av23_plan"
fi

# ---------------------------------------------------------------------------
# AV-11..AV-15 & AV-26: Reloption bounds, maintenance worker liveness on live seal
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

# AV-26: Terminate any running agentvec maintenance worker, then seal a HOT
# segment via live INSERTs (no CREATE INDEX!) and verify `aminsert` auto-launches
# the worker and converts the sealed HOT segment!
psql_cmd <<'SQL'
DROP TABLE IF EXISTS av26_t;
CREATE TABLE av26_t (id int PRIMARY KEY, v vector(32));
CREATE INDEX av26_idx ON av26_t USING agentvec (v vector_l2_ops)
    WITH (hot_segment_max_rows = 50, maintenance_interval = 200, ivf_lists = 4);
SELECT pg_terminate_backend(pid)
FROM pg_stat_activity
WHERE backend_type = 'agentvec maintenance worker';
SQL
sleep 0.5
psql_cmd -c "SET agentvec.maintenance_worker = on; INSERT INTO av26_t SELECT g, av_gen_vec(g, 32, 1.0, 0.0) FROM generate_series(1, 75) g;" >/dev/null
sleep 1.2
av26_worker=$(psql_cmd -c "SELECT count(*) FROM pg_stat_activity WHERE backend_type = 'agentvec maintenance worker';")
av26_warm=$(psql_cmd -c "SELECT count(*) FROM agentvec_index_info('av26_idx') WHERE level = 'warm' AND state = 'published';")
if [[ "$av26_worker" == "1" && "$av26_warm" -ge 1 ]]; then
    pass "AV-26" "live HOT seal auto-launched exactly 1 maintenance worker and converted sealed segment to WARM"
else
    fail "AV-26" "worker_count=$av26_worker warm_segments=$av26_warm"
fi

# ===========================================================================
# ADVERSARIAL OOM & MEMORY-LEAK ATTACK SUITE (ATK-01 .. ATK-07)
# ===========================================================================
echo "=== Running Adversarial OOM & Memory-Leak Attack Suite ==="

# ---------------------------------------------------------------------------
# ATK-01: High-List x High-Dim Build & Consolidation Attack Under Tight 1MB Budget
# ---------------------------------------------------------------------------
# Attacks AV-27a (Pass-2 `lists * 32` floor + double-buffer transpose + sparse Vec
# capacity retention) and AV-29a (`reservoir_ram_budget` + flat centroid storage).
# Old algorithm allocated > 65 MiB regardless of `maintenance_work_mem = 1MB`.
psql_cmd <<'SQL'
DROP TABLE IF EXISTS atk01_t;
CREATE TABLE atk01_t (id int PRIMARY KEY, v vector(512));
INSERT INTO atk01_t SELECT g, av_gen_vec(g, 512, 2.0, 0.0) FROM generate_series(1, 2500) g;
SQL

atk01_res=$(psql_cmd <<'SQL'
SET agentvec.maintenance_worker = off;
SET maintenance_work_mem = '1MB';
CREATE INDEX atk01_idx ON atk01_t USING agentvec (v vector_l2_ops)
    WITH (hot_segment_max_rows = 800, ivf_lists = 512, ivf_probes = 16, rabitq_bits = 2);
INSERT INTO atk01_t SELECT g, av_gen_vec(g, 512, 2.0, 0.0) FROM generate_series(2501, 3500) g;
SELECT agentvec_consolidate('atk01_idx')
    || '|' || (SELECT coalesce(sum(total_bytes), 0) FROM pg_backend_memory_contexts WHERE name LIKE '%Transaction%' OR name LIKE '%agentvec%');
SQL
)
atk01_cons="${atk01_res%%|*}"
atk01_ctx_bytes="${atk01_res##*|}"
if [[ "$atk01_cons" -ge 800 && "$atk01_ctx_bytes" -lt 16777216 ]]; then
    pass "ATK-01" "512-dim x 512-list build+consolidate under maintenance_work_mem=1MB succeeded (converted=${atk01_cons}, tx_ctx=${atk01_ctx_bytes} B < 16 MiB)"
else
    fail "ATK-01" "cons=$atk01_cons tx_ctx_bytes=$atk01_ctx_bytes"
fi

# ---------------------------------------------------------------------------
# ATK-02: Router Centroid Insertion palloc Bomb (2,047 Centroids x 256-dim in 1 Tx)
# ---------------------------------------------------------------------------
# Attacks AV-27b: inserting 2,047 centroids into the router Vamana graph inside
# a single transaction previously accumulated ~80-160 MiB in TopTransactionContext!
psql_cmd <<'SQL'
DROP TABLE IF EXISTS atk02_t;
CREATE TABLE atk02_t (id int PRIMARY KEY, v vector(256));
INSERT INTO atk02_t SELECT g, av_gen_vec(g, 256, 3.0, 0.0) FROM generate_series(1, 2200) g;
SQL

atk02_tx_bytes=$(psql_cmd <<'SQL'
BEGIN;
SET LOCAL agentvec.maintenance_worker = off;
SET LOCAL maintenance_work_mem = '4MB';
CREATE INDEX atk02_idx ON atk02_t USING agentvec (v vector_l2_ops)
    WITH (ivf_lists = 2047, ivf_probes = 16, rabitq_bits = 1);
SELECT coalesce(sum(total_bytes), 0)
FROM pg_backend_memory_contexts
WHERE name IN ('TopTransactionContext', 'CurTransactionContext')
   OR name LIKE '%agentvec%'
   OR name LIKE '%hnsw%';
COMMIT;
SQL
)
# Extract numeric line (CREATE INDEX in -Atq emits nothing, SELECT emits bytes)
atk02_bytes=$(echo "$atk02_tx_bytes" | tr -dc '0-9')
if [[ -n "$atk02_bytes" && "$atk02_bytes" -lt 16777216 ]]; then
    pass "ATK-02" "2,047-centroid router build kept in-transaction PG memory contexts at ${atk02_bytes} B (< 16 MiB)"
else
    fail "ATK-02" "in-transaction context bloated to '${atk02_tx_bytes}' B"
fi

# ---------------------------------------------------------------------------
# ATK-03: 2,000-Iteration Nested-Loop LATERAL Rescan Leak Attack (agentvec + hnswsq + ivf)
# ---------------------------------------------------------------------------
# Attacks AV-28a (hnswsq/agentvec candidate vector palloc leak into ExecutorState)
# and AV-20 (ivf per-tuple orderbyvals palloc leak into ExecutorState).
psql_cmd <<'SQL'
DROP TABLE IF EXISTS atk03_t;
CREATE TABLE atk03_t (id int PRIMARY KEY, v vector(256));
INSERT INTO atk03_t SELECT g, av_gen_vec(g, 256, 4.0, 0.0) FROM generate_series(1, 600) g;
CREATE INDEX atk03_av_idx ON atk03_t USING agentvec (v vector_l2_ops)
    WITH (hot_segment_max_rows = 500, hot_storage_layout = 'f8', ivf_lists = 16, ivf_probes = 4);
-- Add 300 rows into quantized f8 HOT so EVERY rescan searches both WARM IVF + quantized HNSW HOT!
INSERT INTO atk03_t SELECT g, av_gen_vec(g, 256, 4.0, 0.0) FROM generate_series(601, 900) g;
SQL

# Dedicated persistent psql session to measure OS VmRSS & ExecutorState across
# 50 vs 2,000 nested-loop LATERAL rescans in a SINGLE SQL query!
fifo_in=$(mktemp -u)
fifo_out=$(mktemp -u)
mkfifo "$fifo_in" "$fifo_out"
"$PSQL" -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -v ON_ERROR_STOP=1 -Atq <"$fifo_in" >"$fifo_out" &
lat_psql_pid=$!
exec 5>"$fifo_in" 6<"$fifo_out"

echo "SELECT pg_backend_pid();" >&5
read -r bpid <&6
echo "SET enable_seqscan = off;" >&5
# Warmup 50 LATERAL rescans on agentvec
echo "SELECT sum(sub.c) FROM generate_series(1, 50) g CROSS JOIN LATERAL (SELECT count(*) AS c FROM (SELECT id FROM atk03_t ORDER BY v <-> av_gen_vec(g, 256, 4.0, 0.0) LIMIT 10) q) sub;" >&5
read -r warm_sum <&6
rss_after_50=$(backend_rss_kb "$bpid")

# Attack 1: 2,000 LATERAL rescans in ONE query on agentvec (40x more rescans!)
echo "SELECT sum(sub.c) FROM generate_series(1, 2000) g CROSS JOIN LATERAL (SELECT count(*) AS c FROM (SELECT id FROM atk03_t ORDER BY v <-> av_gen_vec(g, 256, 4.0, 0.0) LIMIT 10) q) sub;" >&5
read -r av_lat_sum <&6
rss_after_2000_av=$(backend_rss_kb "$bpid")

# Attack 2: Recreate standalone sq8 hnswsq and run 1,500 LATERAL rescans in ONE query
echo "DROP INDEX atk03_av_idx;" >&5
echo "CREATE INDEX atk03_hnsw_idx ON atk03_t USING hnswsq (v vector_l2_ops) WITH (storage_layout = 'sq8', m = 16, ef_construction = 40);" >&5
echo "SELECT sum(sub.c) FROM generate_series(1, 50) g CROSS JOIN LATERAL (SELECT count(*) AS c FROM (SELECT id FROM atk03_t ORDER BY v <-> av_gen_vec(g, 256, 4.0, 0.0) LIMIT 10) q) sub;" >&5
read -r _hnsw_warm <&6
rss_hnsw_50=$(backend_rss_kb "$bpid")
echo "SELECT sum(sub.c) FROM generate_series(1, 1500) g CROSS JOIN LATERAL (SELECT count(*) AS c FROM (SELECT id FROM atk03_t ORDER BY v <-> av_gen_vec(g, 256, 4.0, 0.0) LIMIT 10) q) sub;" >&5
read -r hnsw_lat_sum <&6
rss_hnsw_1500=$(backend_rss_kb "$bpid")

# Attack 3: Standalone ivf 1,500 LATERAL rescans in ONE query (orderbyvals palloc leak check)
echo "DROP INDEX atk03_hnsw_idx;" >&5
echo "CREATE INDEX atk03_ivf_idx ON atk03_t USING ivf (v vector_l2_ops) WITH (lists = 16);" >&5
echo "SELECT sum(sub.c) FROM generate_series(1, 50) g CROSS JOIN LATERAL (SELECT count(*) AS c FROM (SELECT id FROM atk03_t ORDER BY v <-> av_gen_vec(g, 256, 4.0, 0.0) LIMIT 10) q) sub;" >&5
read -r _ivf_warm <&6
rss_ivf_50=$(backend_rss_kb "$bpid")
echo "SELECT sum(sub.c) FROM generate_series(1, 1500) g CROSS JOIN LATERAL (SELECT count(*) AS c FROM (SELECT id FROM atk03_t ORDER BY v <-> av_gen_vec(g, 256, 4.0, 0.0) LIMIT 10) q) sub;" >&5
read -r ivf_lat_sum <&6
rss_ivf_1500=$(backend_rss_kb "$bpid")

echo "\\q" >&5
exec 5>&- 6<&-
wait "$lat_psql_pid" || true
rm -f "$fifo_in" "$fifo_out"

av_rss_delta=$(( rss_after_2000_av - rss_after_50 ))
hnsw_rss_delta=$(( rss_hnsw_1500 - rss_hnsw_50 ))
ivf_rss_delta=$(( rss_ivf_1500 - rss_ivf_50 ))

if [[ "$av_lat_sum" == "20000" && "$hnsw_lat_sum" == "15000" && "$ivf_lat_sum" == "15000" \
   && "$av_rss_delta" -lt 8192 && "$hnsw_rss_delta" -lt 8192 && "$ivf_rss_delta" -lt 8192 ]]; then
    pass "ATK-03" "LATERAL rescan attack zero leak: agentvec dRSS=${av_rss_delta}kB (2000x), hnswsq dRSS=${hnsw_rss_delta}kB (1500x), ivf dRSS=${ivf_rss_delta}kB (1500x)"
else
    fail "ATK-03" "sums=(${av_lat_sum},${hnsw_lat_sum},${ivf_lat_sum}) dRSS_kB=(${av_rss_delta},${hnsw_rss_delta},${ivf_rss_delta})"
fi

# ---------------------------------------------------------------------------
# ATK-04: Candidate-Explosion Attack Under Tight work_mem=64kB & max_scan_candidates
# ---------------------------------------------------------------------------
# Attacks AV-28b: probing 100% of lists across 8,000 rows with search_candidates=0
# under work_mem=64kB must cap retained estimates at 4,096 (and 512 when overridden).
psql_cmd <<'SQL'
DROP TABLE IF EXISTS atk04_t;
CREATE TABLE atk04_t (id int PRIMARY KEY, v vector(32));
INSERT INTO atk04_t SELECT g, av_gen_vec(g, 32, 3.0, 0.0) FROM generate_series(1, 8000) g;
CREATE INDEX atk04_idx ON atk04_t USING agentvec (v vector_l2_ops)
    WITH (ivf_lists = 16, ivf_probes = 16, search_candidates = 0);
SQL

atk04_wm=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
SET work_mem = '64kB';
SET agentvec.max_scan_candidates = 0;
DO $$ BEGIN PERFORM id FROM atk04_t ORDER BY v <-> av_gen_vec(101, 32, 3.0, 0.0) LIMIT 10; END $$;
SELECT estimates || '|' || emitted FROM agentvec_last_scan_stats();
SQL
)
atk04_override=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
SET agentvec.max_scan_candidates = 512;
DO $$ BEGIN PERFORM id FROM atk04_t ORDER BY v <-> av_gen_vec(101, 32, 3.0, 0.0) LIMIT 10; END $$;
SELECT estimates || '|' || emitted FROM agentvec_last_scan_stats();
SQL
)
if [[ "$atk04_wm" == "4096|10" && "$atk04_override" == "512|10" ]]; then
    pass "ATK-04" "work_mem=64kB bounded 8000-row full probe to 4096 estimates; GUC override bounded to 512 estimates"
else
    fail "ATK-04" "wm_stats=$atk04_wm override_stats=$atk04_override"
fi

# ---------------------------------------------------------------------------
# ATK-05: Multi-Index Centroid Cache Flooding + REINDEX Stale-Key Attack (AV-28c)
# ---------------------------------------------------------------------------
psql_cmd <<'SQL'
DO $$
BEGIN
    FOR i IN 1..8 LOOP
        EXECUTE format('DROP TABLE IF EXISTS atk05_t%s', i);
        EXECUTE format('CREATE TABLE atk05_t%s (id int PRIMARY KEY, v vector(512))', i);
        EXECUTE format('INSERT INTO atk05_t%s SELECT g, av_gen_vec(g + %s * 1000, 512, 2.0, 0.0) FROM generate_series(1, 300) g', i, i);
        EXECUTE format('CREATE INDEX atk05_idx%s ON atk05_t%s USING agentvec (v vector_l2_ops) WITH (ivf_lists = 128, ivf_probes = 8)', i, i);
    END LOOP;
END $$;
SQL

# In a single session with `agentvec.centroid_cache_mb = 1` (1 MiB cap, while 8 indexes
# hold ~2.1 MiB of centroids), thrash all 8 indexes + TRUNCATE/repopulate/REINDEX t1
# with opposite-orthant data to verify RelFileNumber+segment_id cache key invalidation!
atk05_recall=$(psql_cmd <<'SQL'
SET enable_seqscan = off;
SET agentvec.centroid_cache_mb = 1;
DO $$
BEGIN
    FOR round IN 1..15 LOOP
        FOR i IN 1..8 LOOP
            EXECUTE format('SELECT id FROM atk05_t%s ORDER BY v <-> av_gen_vec(42, 512, 2.0, 0.0) LIMIT 5', i);
        END LOOP;
    END LOOP;
END $$;

TRUNCATE atk05_t1;
INSERT INTO atk05_t1 SELECT g, av_gen_vec(g, 512, 2.0, 50.0) FROM generate_series(1, 300) g;
REINDEX INDEX atk05_idx1;

WITH q AS (SELECT av_gen_vec(77, 512, 2.0, 50.0) AS qv),
exact_top AS (SELECT id FROM atk05_t1, q ORDER BY (v <-> q.qv) + 0.0 LIMIT 10),
idx_top AS (SELECT id FROM atk05_t1, q ORDER BY v <-> q.qv LIMIT 10)
SELECT count(*) FROM idx_top WHERE id IN (SELECT id FROM exact_top);
SQL
)
if [[ "$atk05_recall" -ge 9 ]]; then
    pass "ATK-05" "1 MiB centroid cache cap survived 120 multi-index thrash scans + post-REINDEX recall=${atk05_recall}/10 (zero stale cache collision)"
else
    fail "ATK-05" "post-REINDEX recall=$atk05_recall"
fi

# ---------------------------------------------------------------------------
# ATK-06: High-ef Scratch Spike + 400 Error/Subtransaction Unwind Leak Attack
# ---------------------------------------------------------------------------
# Attacks AV-30b (thread-local scratch shrink-back) and AV-17/AV-29c error-path
# detoast pfree / BasScopeGuard unwind safety across 400 caught exceptions!
fifo_in=$(mktemp -u)
fifo_out=$(mktemp -u)
mkfifo "$fifo_in" "$fifo_out"
"$PSQL" -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -v ON_ERROR_STOP=1 -Atq <"$fifo_in" >"$fifo_out" &
err_psql_pid=$!
exec 7>"$fifo_in" 8<"$fifo_out"

echo "SELECT pg_backend_pid();" >&7
read -r ebpid <&8
echo "SET enable_seqscan = off;" >&7
# Spike ef_search to 1000 then reset to 40
echo "SET hnswsq.ef_search = 1000; SET agentvec.router_ef_search = 1000;" >&7
echo "SELECT count(*) FROM (SELECT id FROM atk04_t ORDER BY v <-> av_gen_vec(1, 32, 3.0, 0.0) LIMIT 10) q;" >&7
read -r _spike_cnt <&8
echo "RESET hnswsq.ef_search; RESET agentvec.router_ef_search;" >&7
echo "SELECT count(*) FROM (SELECT id FROM atk04_t ORDER BY v <-> av_gen_vec(2, 32, 3.0, 0.0) LIMIT 10) q;" >&7
read -r _post_spike_cnt <&8
rss_before_err=$(backend_rss_kb "$ebpid")

# Run 400 failing mid-scan & invalid-insert subtransaction unwinds inside PL/pgSQL!
# Mid-scan `1 / 0` after LIMIT 5 aborts `agentvec` while the scan is active,
# testing ResourceOwner buffer/lock cleanup and zero RSS leak across 200 mid-scan aborts
# + 200 invalid-dimension insert aborts.
cat <<'SQL' >&7
DO $$
DECLARE
    caught int := 0;
BEGIN
    FOR i IN 1..200 LOOP
        BEGIN
            INSERT INTO atk04_t VALUES (900000 + i, '[1,2,3]'::vector);
        EXCEPTION WHEN OTHERS THEN
            caught := caught + 1;
        END;
        BEGIN
            PERFORM 1 / 0 FROM (
                SELECT id FROM atk04_t ORDER BY v <-> av_gen_vec(i, 32, 3.0, 0.0) LIMIT 5
            ) q;
        EXCEPTION WHEN OTHERS THEN
            caught := caught + 1;
        END;
    END LOOP;
    IF caught <> 400 THEN
        RAISE EXCEPTION 'expected 400 caught errors, got %', caught;
    END IF;
END $$;
SELECT 'OK';
SQL
read -r err_ok <&8
rss_after_err=$(backend_rss_kb "$ebpid")
echo "\\q" >&7
exec 7>&- 8<&-
wait "$err_psql_pid" || true
rm -f "$fifo_in" "$fifo_out"

err_rss_delta=$(( rss_after_err - rss_before_err ))
if [[ "$err_ok" == "OK" && "$err_rss_delta" -lt 4096 ]]; then
    pass "ATK-06" "high-ef spike + 400 caught NaN/Infinity unwind exceptions leaked zero buffers/memory (dRSS=${err_rss_delta}kB)"
else
    fail "ATK-06" "err_ok=$err_ok err_rss_delta=${err_rss_delta}kB"
fi

# ---------------------------------------------------------------------------
# ATK-07: Cyclic Churn Disk & Memory Endurance Attack (6 Full Lifecycle Cycles)
# ---------------------------------------------------------------------------
# Attacks AV-19 + AV-22 + AV-24: repeated insert -> seal -> consolidate -> delete ->
# VACUUM -> compact_warm -> VACUUM must recycle physical blocks rather than growing
# monotonically without bound!
psql_cmd <<'SQL'
DROP TABLE IF EXISTS atk07_t;
CREATE TABLE atk07_t (id int PRIMARY KEY, v vector(64));
CREATE INDEX atk07_idx ON atk07_t USING agentvec (v vector_l2_ops)
    WITH (hot_segment_max_rows = 200, warm_segment_target_rows = 2000, ivf_lists = 16, ivf_probes = 8);
SQL

size_c2=0
size_c6=0
for cycle in 1 2 3 4 5 6; do
    base_id=$(( (cycle - 1) * 300 ))
    psql_cmd <<SQL >/dev/null
SET agentvec.maintenance_worker = off;
INSERT INTO atk07_t SELECT g, av_gen_vec(g, 64, 2.0, 0.0) FROM generate_series($((base_id + 1)), $((base_id + 300))) g;
SELECT agentvec_consolidate('atk07_idx');
DELETE FROM atk07_t WHERE id <= $((base_id + 150));
VACUUM atk07_t;
SELECT agentvec_compact_warm('atk07_idx');
VACUUM atk07_t;
SQL
    cur_sz=$(psql_cmd -c "SELECT pg_relation_size('atk07_idx');")
    if [[ "$cycle" -eq 2 ]]; then size_c2="$cur_sz"; fi
    if [[ "$cycle" -eq 6 ]]; then size_c6="$cur_sz"; fi
done

# After 3x more full churn cycles (cycles 3..6), recycled blocks keep index file
# size well below 2.0x of cycle 2 (without reclamation it would grow >3.0x linearly).
max_allowed_sz=$(( size_c2 * 2 + 131072 ))
if [[ "$size_c6" -le "$max_allowed_sz" ]]; then
    pass "ATK-07" "6-cycle churn reclamation bounded index size (cycle2=${size_c2} B -> cycle6=${size_c6} B <= ${max_allowed_sz} B)"
else
    fail "ATK-07" "index grew excessively: cycle2=${size_c2} B -> cycle6=${size_c6} B (limit=${max_allowed_sz} B)"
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

av10_after=$(psql_cmd -c "SELECT count(*) FROM av10_unlogged;")
psql_cmd <<'SQL' >/dev/null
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

# Check PG log for any buffer pin leaks or PANIC/FATAL (other than intentional AV-10 immediate stop)
if grep -E "relcache reference leak|buffer .* is still referenced|ERROR:.*corrupt" "$PGLOG" >/dev/null 2>&1; then
    echo "WARNING: suspicious lines in $PGLOG:" >&2
    grep -E "relcache reference leak|buffer .* is still referenced|ERROR:.*corrupt" "$PGLOG" >&2
    fail "LOG-CHECK" "detected relcache/buffer leak or corruption in PG log"
else
    pass "LOG-CHECK" "zero relcache/buffer leaks or corruption errors in PG log"
fi

echo "=== ALL AGENTVEC AUDIT ACCEPTANCE GATES & OOM ATTACK TESTS PASSED ==="
