#!/bin/bash
# Recall + latency percentiles + parallel QPS for the 1B agentvec index running on
# the Neon-on-k3s compute (page server + safekeeper as k8s pods, LFC on).
#
#   bench-1b.sh [N_LATENCY_QUERIES]
set -uo pipefail
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
PGBIN=/data1/neon1711/pg_install/v17/bin
P="$PGBIN/psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -q -d ${DB:-krbench}"
PGB="$PGBIN/pgbench"
N="${1:-200}"
OUT="${OUT:-/tmp/kr_neon_bench}"
log() { echo "[$(date +%H:%M:%S)] $*"; }

pct() { sort -n | awk '{a[NR]=$1; s+=$1} END {
  if (NR==0) { print "no samples"; exit }
  printf "n=%d mean=%.1f p50=%.1f p90=%.1f p99=%.1f min=%.1f max=%.1f\n",
    NR, s/NR, a[int(NR*0.50)], a[int(NR*0.90)], a[int(NR*0.99)], a[1], a[NR] }'; }

# ------------------------------------------------------------------- settings
log "== deployment / buffer settings =="
k3s kubectl get pods -n neon -o wide 2>/dev/null | sed 's/^/   /'
$P -c "select 'server='||version()" -tA
for g in shared_buffers effective_io_concurrency work_mem maintenance_work_mem \
         max_parallel_maintenance_workers fsync max_wal_size checkpoint_timeout \
         wal_level max_connections synchronous_commit \
         neon.max_file_cache_size neon.file_cache_size_limit; do
    printf "   %-34s = %s\n" "$g" "$($P -tAc "show $g")"
done
printf "   %-34s = %s\n" "items_1b rows (reltuples)" "$($P -tAc "select reltuples::bigint from pg_class where relname='items_1b'")"
printf "   %-34s = %s\n" "items_1b size" "$($P -tAc "select pg_size_pretty(pg_total_relation_size('items_1b'))")"
printf "   %-34s = %s\n" "items_1b_av size" "$($P -tAc "select pg_size_pretty(pg_relation_size('items_1b_av'))")"
printf "   %-34s = %s\n" "items_1b_av reloptions" "$($P -tAc "select array_to_string(reloptions,', ') from pg_class where relname='items_1b_av'")"
printf "   %-34s = %s\n" "LFC file on disk" "$(du -h /data1/neon-bench/.neon/endpoints/main/pgdata/file.cache 2>/dev/null | cut -f1)"
printf "   %-34s = %s\n" "compute pg_wal" "$(du -sh /data1/neon-bench/.neon/endpoints/main/pgdata/pg_wal 2>/dev/null | cut -f1)"
printf "   %-34s = %s\n" "pageserver local layers" "$(du -sh /data1/neon-bench/.neon/pageserver_1 2>/dev/null | cut -f1)"
printf "   %-34s = %s\n" "pageserver durable copy" "$(du -sh /var/lib/neon-remote 2>/dev/null | cut -f1)"

$P -c "CREATE INDEX IF NOT EXISTS bench_queries_qid ON bench_queries(qid)" >/dev/null 2>&1

# --------------------------------------------------------------------- recall
log "== recall vs exact ground truth (gt_1b, 200 queries) =="
$P -tAc "
  SET enable_seqscan = off;
  SET jit = off;
  SELECT 'recall@10  = '||round(avg(hit)::numeric,4)||'  over '||count(*)||' queries'
  FROM (
    SELECT (SELECT count(*) FROM (SELECT id FROM items_1b ORDER BY embedding <-> bq.q LIMIT 10) a
             WHERE a.id = ANY (g.ids[1:10]))::numeric / 10 AS hit
    FROM gt_1b g JOIN bench_queries bq ON bq.qid = g.qid) s;"
$P -tAc "
  SET enable_seqscan = off;
  SET jit = off;
  SELECT 'recall@100 = '||round(avg(hit)::numeric,4)||'  over '||count(*)||' queries'
  FROM (
    SELECT (SELECT count(*) FROM (SELECT id FROM items_1b ORDER BY embedding <-> bq.q LIMIT 100) a
             WHERE a.id = ANY (g.ids[1:100]))::numeric / 100 AS hit
    FROM gt_1b g JOIN bench_queries bq ON bq.qid = g.qid) s;"

# --------------------------------------------- sequential per-query latency
log "== sequential latency: $N queries =="
{
    echo '\timing on'
    echo 'SET enable_seqscan = off;'
    echo 'SET jit = off;'
    for q in $(seq 1 "$N"); do
        echo "SELECT id FROM items_1b ORDER BY embedding <-> (SELECT q FROM bench_queries WHERE qid=$q) LIMIT 10;"
    done
} > /tmp/kr_neon_pct.sql
PGOPTIONS='-c enable_seqscan=off -c jit=off' $P -t \
  -c "SELECT id FROM items_1b ORDER BY embedding <-> (SELECT q FROM bench_queries WHERE qid=1) LIMIT 10" >/dev/null 2>&1
$P -A -t -f /tmp/kr_neon_pct.sql 2>&1 | grep -oE '^Time: [0-9.]+ ms' | awk '{print $2}' > "${OUT}_lat_ms.txt"
log "   ms/query ${OUT}_lat_ms.txt: $(pct < "${OUT}_lat_ms.txt")"

# ------------------------------------------------------------ parallel QPS
cat > /tmp/kr_neon_knn.sql <<'SQL'
\set qid random(1, 10000)
SELECT id FROM items_1b ORDER BY embedding <-> (SELECT q FROM bench_queries WHERE qid = :qid) LIMIT 10;
SQL
log "== parallel QPS (60s per concurrency, -M prepared) =="
rm -rf "${OUT}_pgb"; mkdir -p "${OUT}_pgb"
for C in ${CONCURRENCY:-1 4 8 16 32}; do
    PGOPTIONS='-c enable_seqscan=off -c jit=off' $PGB -h 127.0.0.1 -p 55432 -U cloud_admin -d "${DB:-krbench}" \
        -n -M prepared -c "$C" -j "$C" -T 60 -f /tmp/kr_neon_knn.sql \
        --log --log-prefix="${OUT}_pgb/c${C}." 2>&1 \
        | grep -E 'number of transactions actually processed|latency average|tps \(|number of failed|connection time' \
        | sed "s/^/   c=$C /; s/^[[:space:]]*//"
    # pgbench log: field 3 is the latency in microseconds
    lat="${OUT}_pgb/c${C}.*.log"
    if compgen -G "$lat" >/dev/null; then
        cat $lat | awk '{print $3/1000}' | pct | sed "s/^/   c=$C latency ms /"
    fi
done
log "BENCH_1B_DONE"
