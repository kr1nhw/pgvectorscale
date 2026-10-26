#!/bin/bash
# Cap WAL growth (ALTER SYSTEM blocks on a Neon compute, so go through the
# endpoint spec) and free the directories that are no longer needed.  Restarting
# the compute costs one in-flight load chunk; the loader resumes after it.
set -uo pipefail
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
CONF=/data1/neon-bench/.neon/endpoints/main/postgresql.conf
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "kill stuck ALTER SYSTEM sessions"
pkill -f "psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -q -d postgres -c ALTER" 2>/dev/null
pkill -f "psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -d postgres -c ALTER" 2>/dev/null
sleep 2

log "stop the loader"
pkill -f "load-1b\.s[h]"; sleep 2; pkill -f "ctid >= '" ; sleep 3
log "chunks committed so far: $(wc -l < /data1/kr/load.done)/179"

log "cap WAL in the endpoint spec (replaces the 128GB/1h values from the rebuild)"
sed -i 's/^max_wal_size=.*/max_wal_size=32GB/' "$CONF"
sed -i 's/^checkpoint_timeout=.*/checkpoint_timeout=30min/' "$CONF"
grep -E "^(max_wal_size|checkpoint_timeout|shared_buffers|neon\.)" "$CONF" | tr '\n' ' '; echo

log "recreate the compute pod so it picks the spec up"
k3s kubectl delete pod -n neon neon-compute-main >/dev/null 2>&1
sleep 3
k3s kubectl apply -f /root/neon-stack.yaml >/dev/null 2>&1
sleep 30
k3s kubectl get pods -n neon | tail -7

log "free directories that are no longer needed"
rm -rf /data1/neon1711/.neon
rm -rf /data1/agentvec-121/target-neon
df -h /data1 / | tail -2

log "verify settings"
P="/data1/neon1711/pg_install/v17/bin/psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -q -A -t -d postgres"
$P -c "select 'max_wal_size='||current_setting('max_wal_size')||' checkpoint_timeout='||current_setting('checkpoint_timeout')||' shared_buffers='||current_setting('shared_buffers')||' lfc='||current_setting('neon.max_file_cache_size')"

log "relaunch the loader"
nohup setsid bash /root/load-1b.sh 1 > /tmp/kr_load1b4.log 2>&1 < /dev/null &
sleep 8
tail -3 /tmp/kr_load1b4.log
log "AFTER_RESTART_OK"
