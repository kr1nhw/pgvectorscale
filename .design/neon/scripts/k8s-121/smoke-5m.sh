#!/bin/bash
# Smoke test: 5M rows of BIGANN-1B from the local PG into the Neon-on-k3s compute,
# agentvec index at the benchmark parameters, and a few index queries.
set -uo pipefail
NEON="/data1/neon1711/pg_install/v17/bin/psql -h 127.0.0.1 -p 55432 -U cloud_admin -X"
SRC="/root/pg17-release/bin/psql -h 127.0.0.1 -p 54331 -U pgtest -X -d postgres"
DB=smoke5m
N=${1:-5000000}
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "== fresh database $DB =="
$NEON -d postgres -q -c "DROP DATABASE IF EXISTS $DB" -c "CREATE DATABASE $DB"
$NEON -d $DB -q -c "CREATE EXTENSION vector; CREATE EXTENSION vectorscale;"
$NEON -d $DB -tAc "select version()"
$NEON -d $DB -q -c "CREATE TABLE items(id bigint primary key, embedding vector(128));"
$NEON -d $DB -q -c "CREATE TABLE bench_queries(qid bigint, q vector(128));"
$NEON -d $DB -q -c "CREATE TABLE gt_1b(qid int, ids int[]);"

log "== copy $N rows (binary) from the local 1B table into Neon =="
T0=$(date +%s)
$SRC -c "COPY (SELECT id, embedding FROM items_1b WHERE id <= $N) TO STDOUT (FORMAT binary)" \
  | $NEON -d $DB -c "COPY items FROM STDIN (FORMAT binary)" || { log "COPY FAILED"; exit 1; }
T1=$(date +%s)
log "copy of $N rows took $((T1-T0))s"

log "== copy bench_queries / gt_1b (small) =="
$SRC -c "COPY bench_queries TO STDOUT (FORMAT binary)" | $NEON -d $DB -c "COPY bench_queries FROM STDIN (FORMAT binary)"
$SRC -c "COPY gt_1b TO STDOUT (FORMAT binary)" | $NEON -d $DB -c "COPY gt_1b FROM STDIN (FORMAT binary)"
$NEON -d $DB -tAc "select 'rows='||(select count(*) from items)||' queries='||(select count(*) from bench_queries)||' gt='||(select count(*) from gt_1b)"
$NEON -d $DB -tAc "select 'table='||pg_size_pretty(pg_total_relation_size('items'))"

log "== build agentvec index (lists=64, bits=1, sc=8000, probes=256) =="
T0=$(date +%s)
$NEON -d $DB -c "CREATE INDEX items_av ON items USING agentvec (embedding vector_l2_ops)
  WITH (ivf_lists=64, rabitq_bits=1, hot_segment_max_rows=50000, search_candidates=8000, ivf_probes=256)" 2>&1 | tail -3
T1=$(date +%s)
log "index build took $((T1-T0))s"
$NEON -d $DB -tAc "select 'index='||pg_size_pretty(pg_relation_size('items_av'))"

log "== query check (index scan + top-5 distances) =="
$NEON -d $DB -c "SET enable_seqscan=off" \
  -c "EXPLAIN (COSTS OFF) SELECT id, embedding <-> (SELECT q FROM bench_queries WHERE qid=1) AS d FROM items ORDER BY embedding <-> (SELECT q FROM bench_queries WHERE qid=1) LIMIT 5" \
  -c "SELECT id, round((embedding <-> (SELECT q FROM bench_queries WHERE qid=1))::numeric,2) AS d FROM items ORDER BY embedding <-> (SELECT q FROM bench_queries WHERE qid=1) LIMIT 5" 2>&1 | tail -20

log "== recall vs brute force on 20 queries (top-10) =="
$NEON -d $DB -q <<'SQL'
CREATE OR REPLACE FUNCTION kr_recall(k int) RETURNS TABLE(qid int, exact_overlap int) AS $$
DECLARE
  r record; exact_ids bigint[]; ann_ids bigint[];
BEGIN
  FOR r IN SELECT bq.qid, bq.q FROM bench_queries bq WHERE bq.qid BETWEEN 1 AND 20 ORDER BY bq.qid LOOP
    SET LOCAL enable_seqscan = on;
    SET LOCAL enable_indexscan = off;
    SELECT array_agg(id ORDER BY d) INTO exact_ids FROM (
      SELECT id, embedding <-> r.q AS d FROM items ORDER BY embedding <-> r.q LIMIT k) s;
    SET LOCAL enable_seqscan = off;
    SET LOCAL enable_indexscan = on;
    SELECT array_agg(id ORDER BY d) INTO ann_ids FROM (
      SELECT id, embedding <-> r.q AS d FROM items ORDER BY embedding <-> r.q LIMIT k) s;
    qid := r.qid;
    exact_overlap := (SELECT count(*) FROM unnest(exact_ids) e WHERE e = ANY(ann_ids));
    RETURN NEXT;
  END LOOP;
END $$ LANGUAGE plpgsql;
SELECT round(avg(exact_overlap)::numeric,1) AS avg_overlap_of_10, count(*) AS queries FROM kr_recall(10);
SQL
log "SMOKE_DONE"
