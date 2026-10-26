#!/bin/bash
# Wait for the pageserver to finish materialising the load's WAL, then prune the
# safekeeper, ANALYZE and build the agentvec index — unattended, because the
# catch-up alone runs for hours.
#
# Catch-up is "done" when `last_record_lsn` stops advancing: the load's WAL is
# fully in layers, so page reads stop blocking on it.
set -uo pipefail
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
T="http://127.0.0.1:9898/v1/tenant/33cdad73bc1c9ad4235419846635fa0b/timeline/b31ee9a87ef5bc4c71f18c77f2acbf6d"
LOG=/data1/kr/after-catchup.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

lsn() { curl -s -m 8 "$T" | python3 -c "
import json,sys
d=json.load(sys.stdin)
v=d.get('last_record_lsn','0/0')
h,o=v.split('/')
print(int(h,16)*2**32+int(o,16))" 2>/dev/null || echo 0; }

log "waiting for the pageserver to finish ingesting"
prev=$(lsn); quiet=0
while [ "$quiet" -lt 3 ]; do
    sleep 120
    cur=$(lsn)
    delta=$(( (cur - prev) / 1048576 ))
    phys=$(curl -s -m 8 "$T" | python3 -c "import json,sys; print(int(json.load(sys.stdin).get('current_physical_size',0)/1e9))" 2>/dev/null)
    log "ingest ${delta}MB/2min phys=${phys}GB quiet=${quiet}/3"
    if [ "$delta" -lt 40 ]; then quiet=$((quiet+1)); else quiet=0; fi
    prev=$cur
done
log "catch-up complete (phys=${phys}GB)"

log "pruning the safekeeper"
bash /root/prune-safekeeper.sh >> "$LOG" 2>&1

log "ANALYZE items_1b"
P="/data1/neon1711/pg_install/v17/bin/psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -q -A -t -d krbench"
t0=$(date +%s)
$P -c "ANALYZE items_1b" >> "$LOG" 2>&1
log "ANALYZE took $(( $(date +%s) - t0 ))s"
$P -c "select 'rows='||reltuples::bigint||' size='||pg_size_pretty(pg_total_relation_size('items_1b')) from pg_class where relname='items_1b'" | tee -a "$LOG"

log "building the agentvec index"
bash /root/build-index-1b.sh >> /tmp/kr_build_index.log 2>&1
rc=$?
log "build-index exit=$rc"
tail -6 /tmp/kr_build_index.log | tee -a "$LOG"
df -h /data1 / | tail -2 | tee -a "$LOG"
log "AFTER_CATCHUP_DONE"
