#!/bin/bash
# Load BIGANN-1B rows from the local PostgreSQL (port 54331) into the Neon-on-k3s
# compute (port 55432).
#
#   load-1b.sh [PARALLEL_WORKERS]
#
# Chunks are **physical heap ranges** (`ctid`), not id ranges: the table was
# COPY-ed in id order, so ctid order is id order, and a ctid range is a pure
# sequential read (`Tid Range Scan`).  An `id BETWEEN` range instead drives the
# primary-key index and reads the heap through random fetches.
#
# Chunk k covers pages [1 + k*CHUNK_PAGES, 1 + (k+1)*CHUNK_PAGES), is assigned
# round-robin to the workers (worker w takes k % PAR == w), and is recorded in
# load.done when it commits, so a re-run resumes where the previous one stopped.
#
#   RANGE_MODE=ctid   (default) Tid Range Scan over the heap pages
#   RANGE_MODE=id     primary-key range, comparable when ctid is unavailable
set -uo pipefail

PAR="${1:-4}"
CHUNK_PAGES="${CHUNK_PAGES:-400000}"      # 400k pages = 3.2 GB ~= 6.3M rows
HEAP_BYTES="${HEAP_BYTES:-585333153792}"  # pg_relation_size('items_1b') on the source
RANGE_MODE="${RANGE_MODE:-ctid}"          # ctid (Tid Range Scan) | id (PK range)
ROWS_PER_PAGE="${ROWS_PER_PAGE:-14}"      # ~520B rows -> 14-15 rows per 8KB page
WORK="${WORK:-/data1/kr}"
DB="${DB:-krbench}"
PSRC="/root/pg17-release/bin/psql -h 127.0.0.1 -p 54331 -U pgtest -X -A -t -q -d postgres -v ON_ERROR_STOP=1"
PNEON="/data1/neon1711/pg_install/v17/bin/psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -q -d $DB -v ON_ERROR_STOP=1"
# same client without -q: the COPY command tag ("COPY <rows>") is the row count
PNEON_TAG="${PNEON/ -q / }"

mkdir -p "$WORK"
DONE="$WORK/load.done"
RANGES="$WORK/ranges.txt"
touch "$DONE"

log() { echo "[$(date +%H:%M:%S)] $*"; }

# ---------------------------------------------------------------- schema (once)
have_table() { [ -n "$($PNEON -tAc "select 1 from pg_class where relname='items_1b'")" ]; }
if ! have_table; then
    log "creating schema in $DB"
    # No primary key on purpose: nothing in the benchmark looks rows up by id
    # (recall compares the ids the ANN scan returns against gt_1b), and the
    # btree's random inserts cost 30% of the load rate here (41k -> 58k rows/s).
    $PNEON -c "CREATE TABLE IF NOT EXISTS items_1b (id bigint, embedding vector(128));"
    $PNEON -c "CREATE TABLE IF NOT EXISTS bench_queries (qid bigint, q vector(128));"
    $PNEON -c "CREATE TABLE IF NOT EXISTS gt_1b (qid int, ids bigint[]);"
    # copy the small side tables only when they are empty: a re-run must not
    # duplicate them (qid must stay unique for the benchmark queries)
    for t in bench_queries gt_1b; do
        n=$($PNEON -tAc "select count(*) from $t")
        if [ "$n" = "0" ]; then
            log "copying $t"
            $PSRC -c "COPY $t TO STDOUT (FORMAT binary)" | $PNEON -c "COPY $t FROM STDIN (FORMAT binary)"
        else
            log "$t already has $n rows, not copying again"
        fi
    done
    log "queries=$($PNEON -tAc 'select count(*) from bench_queries') gt=$($PNEON -tAc 'select count(*) from gt_1b')"
fi

# ------------------------------------------------------------------ chunk list
if [ ! -s "$RANGES" ]; then
    TOTAL_PAGES=$(( HEAP_BYTES / 8192 ))
    lo=1
    while [ "$lo" -le "$TOTAL_PAGES" ]; do
        hi=$(( lo + CHUNK_PAGES ))
        echo "$lo $hi"
        lo=$hi
    done > "$RANGES"
    log "chunk plan: $TOTAL_PAGES heap pages / $CHUNK_PAGES pages = $(wc -l < "$RANGES") chunks"
fi
TOTAL=$(wc -l < "$RANGES")
log "plan: $TOTAL chunks (mode=$RANGE_MODE) x $CHUNK_PAGES pages, parallel=$PAR, workdir=$WORK"
log "measured ceiling on this box: ~58k rows/s (28 MB/s) regardless of PAR"

is_done() { awk -v l="$1" '$1==l{f=1} END{exit(f?0:1)}' "$DONE"; }

# --------------------------------------------------------------- copy one chunk
chunk_sql() {
    local lo="$1" hi="$2"
    if [ "$RANGE_MODE" = "id" ]; then
        local idlo=$(( lo * ROWS_PER_PAGE )) idhi=$(( hi * ROWS_PER_PAGE ))
        echo "SELECT id, embedding FROM items_1b WHERE id >= $idlo AND id < $idhi"
    else
        echo "SELECT id, embedding FROM items_1b
               WHERE ctid >= '($lo,0)'::tid AND ctid < '($hi,0)'::tid"
    fi
}

copy_chunk() {
    local lo="$1" hi="$2" wid="$3" idx="$4"
    local t0 t1 rows out mbs sql
    sql="$(chunk_sql "$lo" "$hi")"
    t0=$(date +%s)
    out=$( { $PSRC -c "COPY ($sql) TO STDOUT (FORMAT binary)" \
             | $PNEON_TAG -c "COPY items_1b FROM STDIN (FORMAT binary)"; } 2>&1 )
    local rc=$?
    t1=$(date +%s)
    if [ $rc -ne 0 ]; then
        log "worker$wid chunk $idx [$lo,$hi) FAILED rc=$rc: $(echo "$out" | grep -v '^$' | tail -2 | tr '\n' ' ')"
        return 1
    fi
    rows=$(echo "$out" | grep -oE 'COPY [0-9]+' | tail -1 | awk '{print $2}')
    [ -z "${rows:-}" ] && rows=0
    echo "$lo $hi $rows $((t1-t0))" >> "$DONE"
    mbs=0
    [ $((t1-t0)) -gt 0 ] && mbs=$(( rows * 520 / (t1-t0) / 1048576 ))
    log "worker$wid chunk $idx/$TOTAL pages[$lo,$hi) rows=$rows ${mbs}MB/s elapsed=$((t1-t0))s done=$(wc -l < "$DONE")/$TOTAL"
    return 0
}

run_worker() {
    local wid="$1" idx=0 lo hi
    while read -r lo hi; do
        idx=$((idx+1))
        [ $(( idx % PAR )) -eq $(( wid % PAR )) ] || continue
        is_done "$lo" && continue
        copy_chunk "$lo" "$hi" "$wid" "$idx" || exit 1
    done < "$RANGES"
}

log "loading $DB"
for w in $(seq 1 "$PAR"); do run_worker "$w" & done
wait

log "== load finished =="
$PNEON -tAc "select 'rows='||reltuples::bigint||' size='||pg_size_pretty(pg_total_relation_size('items_1b'))
              from pg_class where relname='items_1b'"
df -h /data1 | tail -1
log "LOAD_1B_DONE"
