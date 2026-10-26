#!/bin/bash
# Wait for load-1b.sh to finish, verify that every chunk committed, ANALYZE the
# table, and leave the compute ready for the index build.
set -uo pipefail
N="/data1/neon1711/pg_install/v17/bin/psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -q -d krbench"
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "waiting for the load"
while pgrep -f "load-1b\.s[h] 1" >/dev/null; do sleep 60; done

DONE=$(wc -l < /data1/kr/load.done)
TOTAL=179
ROWS=$(awk '{s+=$3} END{print s+0}' /data1/kr/load.done)
log "load done: $DONE/$TOTAL chunks, $ROWS rows committed"
if [ "$DONE" -ne "$TOTAL" ]; then
    log "LOAD INCOMPLETE — not analysing/building"
    exit 1
fi

log "ANALYZE items_1b"
$N -c "ANALYZE items_1b"
$N -tAc "select 'rows='||reltuples::bigint||' size='||pg_size_pretty(pg_total_relation_size('items_1b'))
          from pg_class where relname='items_1b'"
df -h /data1 / | tail -2
log "LOAD_VERIFIED"
