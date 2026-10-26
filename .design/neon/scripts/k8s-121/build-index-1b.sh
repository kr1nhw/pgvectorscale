#!/bin/bash
# Build the agentvec index over the loaded 1B rows on the Neon-on-k3s compute,
# at the benchmark parameters (ivf_lists=2000, rabitq_bits=1,
# hot_segment_max_rows=50000, search_candidates=8000, ivf_probes=256), then
# ANALYZE and report size/timing.
set -uo pipefail
P="/data1/neon1711/pg_install/v17/bin/psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -q -d ${DB:-krbench}"
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "== settings =="
$P -c "SHOW shared_buffers" -c "SHOW maintenance_work_mem" -c "SHOW max_parallel_maintenance_workers" \
   -c "SHOW neon.max_file_cache_size" -c "SHOW neon.file_cache_size_limit" -c "SHOW fsync" 2>&1 | grep -E "=" | tr '\n' ' '
echo

log "== ANALYZE (before build) =="
$P -c "ANALYZE items_1b" || exit 1

log "== CREATE INDEX (this takes hours at 1B) =="
T0=$(date +%s)
$P -c "CREATE INDEX items_1b_av ON items_1b USING agentvec (embedding vector_l2_ops)
         WITH (ivf_lists=2000, rabitq_bits=1, hot_segment_max_rows=50000,
               search_candidates=8000, ivf_probes=256)" 2>&1 | tail -3
RC=$?
T1=$(date +%s)
if [ $RC -ne 0 ]; then log "INDEX BUILD FAILED rc=$RC"; exit 1; fi
log "index build took $((T1-T0))s"

log "== index facts =="
$P -tAc "select 'size='||pg_size_pretty(pg_relation_size('items_1b_av'))||' reloptions='||array_to_string(reloptions,',') from pg_class where relname='items_1b_av'"
$P -c "ANALYZE items_1b" >/dev/null 2>&1
log "INDEX_1B_DONE"
