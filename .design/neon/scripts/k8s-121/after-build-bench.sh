#!/bin/bash
# Wait for the index build to finish, verify the index, then run the benchmark and
# record everything in one place.
set -uo pipefail
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
P="/data1/neon1711/pg_install/v17/bin/psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -q -A -t -d krbench"
LOG=/data1/kr/after-build-bench.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

log "waiting for CREATE INDEX to finish"
while pgrep -f "CREATE INDEX" >/dev/null; do sleep 60; done
while pgrep -f "build-index-1b\.s[h]" >/dev/null; do sleep 30; done
sleep 10

log "build log tail:"; tail -5 /tmp/kr_build_index.log | tee -a "$LOG"

IDX=$($P -c "select count(*) from pg_class where relname='items_1b_av'")
if [ "${IDX:-0}" != "1" ]; then log "NO INDEX — not benchmarking"; exit 1; fi
VALID=$($P -c "select indisvalid from pg_index where indexrelid = 'items_1b_av'::regclass")
log "index present, indisvalid=$VALID"
$P -c "select 'index='||pg_size_pretty(pg_relation_size('items_1b_av'))||' reloptions='||array_to_string(reloptions,',') from pg_class where relname='items_1b_av'" | tee -a "$LOG"

log "benchmark: recall + latency + QPS"
bash /root/bench-1b.sh 200 >> /tmp/kr_neon_bench.log 2>&1
rc=$?
log "bench-1b exit=$rc"
cat /tmp/kr_neon_bench.log | tee -a "$LOG"
log "AFTER_BUILD_BENCH_DONE"
