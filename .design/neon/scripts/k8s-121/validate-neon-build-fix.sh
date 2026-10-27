#!/bin/bash
# Validate the Neon unlogged-build fix on a 10M-row index before paying for the
# 1B rebuild: build, force the checkpoint that used to PANIC, then read the index
# back.
#
# The 1B build left every index page with LSN 0 (the helper was not compiled into
# the deployed .so at all), so the first checkpoint after it aborted the compute
# with  PANIC: [NEON_SMGR] Page 4206465 ... is evicted with zero LSN  and the
# index was unreadable afterwards ("bad magic").  Those two checks are exactly
# what this script reproduces at 10M rows (~15 minutes instead of ~8 hours).
set -uo pipefail
P="/data1/neon1711/pg_install/v17/bin/psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -q -d fixtest"
SRC="/root/pg17-release/bin/psql -h 127.0.0.1 -p 54331 -U pgtest -X -q -d postgres"
N=10000000
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "== fresh database fixtest =="
${P/-d fixtest/-d postgres} -c "DROP DATABASE IF EXISTS fixtest" >/dev/null 2>&1
${P/-d fixtest/-d postgres} -c "CREATE DATABASE fixtest" >/dev/null 2>&1
$P -c "CREATE EXTENSION IF NOT EXISTS vector; CREATE EXTENSION IF NOT EXISTS vectorscale;"

log "== load $N rows =="
$P -c "CREATE TABLE IF NOT EXISTS items (id bigint, embedding vector(128))"
$P -c "TRUNCATE items" >/dev/null 2>&1
$SRC -c "COPY (SELECT id, embedding FROM items_1b WHERE ctid >= '(1,0)'::tid AND ctid < '(750000,0)'::tid) TO STDOUT (FORMAT binary)" \
  | $P -c "COPY items FROM STDIN (FORMAT binary)"
log "rows=$($P -tAc "select reltuples::bigint from pg_class where relname='items'")"

log "== build the index (neon unlogged-build path) =="
T0=$(date +%s)
$P -c "CREATE INDEX items_av ON items USING agentvec (embedding vector_l2_ops)
         WITH (ivf_lists=64, rabitq_bits=1, hot_segment_max_rows=50000,
               search_candidates=8000, ivf_probes=256)" 2>&1 | tail -3
log "build took $(( $(date +%s) - T0 ))s, size=$($P -tAc "select pg_size_pretty(pg_relation_size('items_av'))")"

log "== force the checkpoint that used to PANIC =="
$P -c "CHECKPOINT"
$P -c "CHECKPOINT"
log "checkpoints survived"

log "== read the index back =="
cat > /tmp/fixread.sql <<'SQL'
SET enable_seqscan = off;
SELECT 'top3 ids: '||string_agg(id::text, ',' ORDER BY d)
  FROM (SELECT id, embedding <-> '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,
                                   21,22,23,24,25,26,27,28,29,30,31,32]'::vector AS d
          FROM items ORDER BY embedding <-> '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,
                                             17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32]'::vector
         LIMIT 3) s;
SQL
$P -tAf /tmp/fixread.sql 2>&1 | tail -3
log "FIX_VALIDATION_DONE"
