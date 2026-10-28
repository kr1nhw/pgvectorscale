#!/bin/bash
# Benchmark the 1B agentvec index on the Neon-on-k3s compute.
#
# Scaled for a deployment whose pageserver is concurrently compacting: recall for
# both cutoffs comes out of ONE index pass per GT query (the scan cost is set by
# search_candidates, not by LIMIT), and the latency/QPS sections are smaller than
# the plain-PostgreSQL harness.
#
#   bench-1b-neon.sh [N_LATENCY] [QPS_SECONDS] [CONCURRENCY...]
set -uo pipefail
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
PGBIN=/data1/neon1711/pg_install/v17/bin
P="$PGBIN/psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -q -d ${DB:-krbench}"
PGB="$PGBIN/pgbench"
N="${1:-60}"
QTIME="${2:-40}"
shift 2 2>/dev/null || true
CONC="${*:-1 4 8}"
OUT=/tmp/kr_neon_bench1b
log() { echo "[$(date +%H:%M:%S)] $*"; }
pct() { sort -n | awk '{a[NR]=$1; s+=$1} END {
  if (NR==0) { print "no samples"; exit }
  printf "n=%d mean=%.1f p50=%.1f p90=%.1f p99=%.1f min=%.1f max=%.1f\n",
    NR, s/NR, a[int(NR*0.50)], a[int(NR*0.90)], a[int(NR*0.99)], a[1], a[NR] }'; }

log "== deployment / buffer settings =="
k3s kubectl get pods -n neon --no-headers 2>/dev/null | awk '{printf "   pod %-22s %s %s\n", $1, $2, $3}'
for g in shared_buffers effective_io_concurrency work_mem maintenance_work_mem \
         max_parallel_maintenance_workers fsync max_wal_size checkpoint_timeout wal_level \
         neon.max_file_cache_size neon.file_cache_size_limit neon.readahead_buffer_size; do
    printf "   %-32s = %s\n" "$g" "$($P -tAc "show $g")"
done
printf "   %-32s = %s\n" "items_1b rows (reltuples)" "$($P -tAc "select reltuples::bigint from pg_class where relname='items_1b'")"
printf "   %-32s = %s\n" "items_1b size" "$($P -tAc "select pg_size_pretty(pg_total_relation_size('items_1b'))")"
printf "   %-32s = %s\n" "items_1b_av size / options" "$($P -tAc "select pg_size_pretty(pg_relation_size('items_1b_av'))||' '||array_to_string(reloptions,',') from pg_class where relname='items_1b_av'")"
printf "   %-32s = %s\n" "LFC file on disk" "$(du -h /data1/neon-bench/.neon/endpoints/main/pgdata/file.cache 2>/dev/null | cut -f1)"
printf "   %-32s = %s\n" "pageserver local layers" "$(du -sh /data1/neon-bench/.neon/pageserver_1 2>/dev/null | cut -f1)"
printf "   %-32s = %s\n" "pageserver durable copy" "$(du -sh /var/lib/neon-remote 2>/dev/null | cut -f1)"

$P -c "CREATE INDEX IF NOT EXISTS bench_queries_qid ON bench_queries(qid)" >/dev/null 2>&1

log "== recall@10 and recall@100 over the 200 GT queries (one index pass each) =="
$P -tA <<'SQL' | tee "${OUT}_recall.txt"
SET enable_seqscan = off;
SET jit = off;
SELECT 'recall@10  = '||round(avg(h10)::numeric,4)
       ||'   recall@100 = '||round(avg(h100)::numeric,4)
       ||'   queries = '||count(*)
FROM (
    SELECT (SELECT count(*) FROM unnest(r.ann) x WHERE x = ANY (g.ids[1:10]))::numeric / 10  AS h10,
           (SELECT count(*) FROM unnest(r.ann) x WHERE x = ANY (g.ids[1:100]))::numeric / 100 AS h100
    FROM gt_1b g
    JOIN bench_queries bq ON bq.qid = g.qid
    CROSS JOIN LATERAL (
        SELECT array_agg(id ORDER BY d) AS ann
        FROM (SELECT id, embedding <-> bq.q AS d
              FROM items_1b ORDER BY embedding <-> bq.q LIMIT 100) t
    ) r
) s;
SQL

log "== sequential latency: $N queries =="
{
    echo '\timing on'
    echo 'SET enable_seqscan = off;'
    echo 'SET jit = off;'
    for q in $(seq 1 "$N"); do
        echo "SELECT id FROM items_1b ORDER BY embedding <-> (SELECT q FROM bench_queries WHERE qid=$q) LIMIT 10;"
    done
} > /tmp/kr_neon1b_pct.sql
PGOPTIONS='-c enable_seqscan=off -c jit=off' $P -t \
  -c "SELECT id FROM items_1b ORDER BY embedding <-> (SELECT q FROM bench_queries WHERE qid=1) LIMIT 10" >/dev/null 2>&1
$P -A -t -f /tmp/kr_neon1b_pct.sql 2>&1 | grep -oE '^Time: [0-9.]+ ms' | awk '{print $2}' > "${OUT}_lat_ms.txt"
log "   latency ms ${OUT}_lat_ms.txt: $(pct < "${OUT}_lat_ms.txt")"

log "== parallel QPS ($QTIME s per concurrency: $CONC) =="
cat > /tmp/kr_neon1b_knn.sql <<'SQL'
\set qid random(1, 10000)
SELECT id FROM items_1b ORDER BY embedding <-> (SELECT q FROM bench_queries WHERE qid = :qid) LIMIT 10;
SQL
rm -rf "${OUT}_pgb"; mkdir -p "${OUT}_pgb"
for C in $CONC; do
    PGOPTIONS='-c enable_seqscan=off -c jit=off' $PGB -h 127.0.0.1 -p 55432 -U cloud_admin -d "${DB:-krbench}" \
        -n -M prepared -c "$C" -j "$C" -T "$QTIME" -f /tmp/kr_neon1b_knn.sql \
        --log --log-prefix="${OUT}_pgb/c${C}." 2>&1 \
        | grep -E 'number of transactions actually processed|latency average|tps \(|number of failed|connection time' \
        | sed "s/^/   c=$C /; s/^[[:space:]]*//"
    if compgen -G "${OUT}_pgb/c${C}.*.log" >/dev/null; then
        cat ${OUT}_pgb/c${C}.*.log | awk '{print $3/1000}' | pct | sed "s/^/   c=$C latency ms /"
    fi
done
log "BENCH_1B_NEON_DONE"
