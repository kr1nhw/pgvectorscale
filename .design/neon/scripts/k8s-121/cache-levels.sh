#!/bin/bash
# Report cache-level hit/miss rates for a workload on the Neon-on-k3s deployment.
#
#   cache-levels.sh search <N>          N vector-search queries on the 1B index
#   cache-levels.sh mixed  <N> <INS>    N queries interleaved with INS inserts
#
# Levels, top to bottom:
#   L0  PostgreSQL shared_buffers      pg_statio_user_tables (hit vs buffer read)
#   L1  compute local file cache       what the compute did not ask the pageserver
#                                      for, derived: buffer reads - pages requested
#   L2  pageserver page cache          vsc_page_cache_{hits,misses}_total
#   L3  layer visits (reconstruction)  vsc_layer_visits_total + vsc_layer_read_seconds
#   L4  remote-storage fetches         vsc_layer_remote_fetches_total
#
# All pageserver counters are labelled task_kind, and only "PageRequestHandler" is
# counted here, so background compaction does not pollute the numbers.
set -uo pipefail
PGBIN=/data1/neon1711/pg_install/v17/bin
P="$PGBIN/psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -q -d ${DB:-krbench}"
M=http://127.0.0.1:9898/metrics
WORKLOAD="${1:?usage: cache-levels.sh search N | mixed N INS}"
N="${2:-10}"
INS="${3:-0}"
QID0="${QID0:-1}"   # first query id: use a fresh offset for a cold run
OUT=/tmp/cache-levels
mkdir -p "$OUT"
TAG="${WORKLOAD}_n${N}_i${INS}_q${QID0}"

psql() { $P -tAc "$1" 2>/dev/null | tr -d ' '; }
metric() { curl -s -m 10 "$M" | awk -v pat="^$1" '$0 ~ pat {s+=$NF} END{print s+0}'; }
metric_kind() {  # metric name, task_kind
    curl -s -m 10 "$M" \
      | awk -v m="^$1" -v k="task_kind=\"$2\"" '$0 ~ m && index($0,k) {s+=$NF} END{print s+0}'
}

snapshot() {
    local tag="$1"
    local f="$OUT/$TAG.$tag.txt"
    {
        echo "heap_blks_hit $(psql "select coalesce(sum(heap_blks_hit),0) from pg_statio_user_tables where relname='items_1b'")"
        echo "heap_blks_read $(psql "select coalesce(sum(heap_blks_read),0) from pg_statio_user_tables where relname='items_1b'")"
        echo "idx_blks_hit $(psql "select coalesce(sum(idx_blks_hit),0) from pg_statio_user_indexes where relname='items_1b_av'")"
        echo "idx_blks_read $(psql "select coalesce(sum(idx_blks_read),0) from pg_statio_user_indexes where relname='items_1b_av'")"
        echo "lfc_hits $(psql "select coalesce(max(v),0) from neon_get_lfc_stats() as t(k text, v bigint) where k='file_cache_hits'")"
        echo "lfc_misses $(psql "select coalesce(max(v),0) from neon_get_lfc_stats() as t(k text, v bigint) where k='file_cache_misses'")"
        for m in vsc_page_cache_hits_total vsc_page_cache_misses_total \
                 vsc_pagestream_pages_requested_total vsc_layer_visits_total \
                 vsc_layer_remote_fetches_total; do
            echo "${m} $(metric_kind "$m" PageRequestHandler)"
        done
        echo "layer_read_seconds_sum $(metric_kind vsc_layer_read_seconds_sum PageRequestHandler)"
        echo "layer_read_seconds_count $(metric_kind vsc_layer_read_seconds_count PageRequestHandler)"
        # histogram buckets, for the latency percentiles
        curl -s -m 10 "$M" | awk '/^vsc_layer_read_seconds_bucket/ && /task_kind="PageRequestHandler"/ {
            match($0, /le="[0-9.e-]+"/); le=substr($0, RSTART+4, RLENGTH-5); print "bucket " le " " $NF }'
    } > "$f"
    echo "$f"
}

# the LFC counters live in Neon's own extension, which our benchmark databases
# created themselves
$P -c "CREATE EXTENSION IF NOT EXISTS neon" >/dev/null 2>&1
echo "== workload $WORKLOAD: n=$N inserts=$INS first_qid=$QID0 =="
before=$(snapshot before)
t0=$(date +%s)

case "$WORKLOAD" in
search)
    {
        echo '\timing on'
        echo 'SET enable_seqscan = off;'
        echo 'SET jit = off;'
        for i in $(seq 1 "$N"); do
            q=$(( QID0 + i - 1 ))
            echo "SELECT id FROM items_1b ORDER BY embedding <-> (SELECT q FROM bench_queries WHERE qid=$q) LIMIT 10;"
        done
    } > /tmp/cl_search.sql
    $P -A -t -f /tmp/cl_search.sql 2>&1 | grep -oE '^Time: [0-9.]+ ms' | awk '{print $2}' > "$OUT/$TAG.lat_ms.txt"
    echo "   queries done: $(wc -l < "$OUT/$TAG.lat_ms.txt")"
    ;;
mixed)
    # one query, then INS/N inserts, repeated: search traffic and write traffic
    # interleave, so the rerank reads compete with index/HOT-segment writes.
    per=$(( N > 0 ? (INS / N > 0 ? INS / N : 1) : 1 ))
    {
        echo '\timing on'
        echo 'SET enable_seqscan = off;'
        echo 'SET jit = off;'
        for i in $(seq 1 "$N"); do
            q=$(( QID0 + i - 1 ))
            echo "SELECT id FROM items_1b ORDER BY embedding <-> (SELECT q FROM bench_queries WHERE qid=$q) LIMIT 10;"
            for k in $(seq 1 "$per"); do
                echo "INSERT INTO items_1b (id, embedding) SELECT 2000000000 + $q * 1000 + $k, embedding FROM items_1b WHERE ctid = '($(( q * 7 )),1)'::tid;"
            done
        done
        echo 'SET enable_seqscan = on;'
    } > /tmp/cl_mixed.sql
    $P -A -t -f /tmp/cl_mixed.sql 2>&1 | grep -oE '^Time: [0-9.]+ ms' | awk '{print $2}' > "$OUT/$TAG.lat_ms.txt"
    echo "   statements done: $(wc -l < "$OUT/$TAG.lat_ms.txt")"
    ;;
*) echo "unknown workload $WORKLOAD"; exit 1 ;;
esac

t1=$(date +%s)
after=$(snapshot after)
echo "   wall clock: $((t1-t0)) s"

python3 /root/cache-levels-report.py "$before" "$after" "$TAG (${wall:-}${wall:+s}, n=$N, ins=$INS)"
