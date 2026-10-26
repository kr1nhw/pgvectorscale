#!/bin/bash
# Where does the load ceiling come from?  Compare, over 60s each, single-stream
# COPY into (a) a table without a primary key and (b) one with, and sample the
# device throughput + per-process CPU/IO at the same time.
set -uo pipefail
S="/root/pg17-release/bin/psql -h 127.0.0.1 -p 54331 -U pgtest -X -A -t -q -d postgres -v ON_ERROR_STOP=1"
N="/data1/neon1711/pg_install/v17/bin/psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -A -t -q -d loadtest -v ON_ERROR_STOP=1"
meas() { $N -c "select coalesce(sum(tuples_processed),0) from pg_stat_progress_copy"; }

disk() {
    local a b; a=$(grep " vdb " /proc/diskstats); sleep 5; b=$(grep " vdb " /proc/diskstats)
    set -- $a; local ra=$6 wa=$10; set -- $b; local rb=$6 wb=$10
    echo "   disk: read $(( (rb-ra)*512/5/1048576 )) MB/s, write $(( (wb-wa)*512/5/1048576 )) MB/s"
}

cpu() {
    echo "   cpu: $(top -bn1 | awk 'NR==3{print "user "$2" sys "$4" idle "$8" iowait "$10}')"
    echo "   top: $(ps -eo pcpu,comm --sort=-pcpu | awk 'NR<=4{printf "%s=%s%% ", $2, $1}')"
}

run_case() {
    local label="$1" tbl="$2" pk="$3" lo="$4"
    $N -c "DROP TABLE IF EXISTS $tbl" >/dev/null 2>&1
    if [ "$pk" = pk ]; then
        $N -c "CREATE TABLE $tbl (id bigint primary key, embedding vector(128))" >/dev/null 2>&1
    else
        $N -c "CREATE TABLE $tbl (id bigint, embedding vector(128))" >/dev/null 2>&1
    fi
    ( $S -c "COPY (SELECT id, embedding FROM items_1b WHERE ctid >= '($lo,0)'::tid AND ctid < '($(( lo + 1500000 )),0)'::tid) TO STDOUT (FORMAT binary)" \
        | $N -c "COPY $tbl FROM STDIN (FORMAT binary)" ) >/tmp/case_$tbl.log 2>&1 &
    local pid=$!
    sleep 20
    local r1 r2 t1 t2
    r1=$(meas); t1=$(date +%s)
    disk; cpu
    sleep 45
    r2=$(meas); t2=$(date +%s)
    local rate=$(( (r2-r1) / (t2-t1) ))
    echo "   $label: ${rate} rows/s (~$(( rate*520/1048576 )) MB/s)"
    pkill -f "ctid >= '($lo,0)'" 2>/dev/null; kill $pid 2>/dev/null
    pkill -f "COPY $tbl" 2>/dev/null
    sleep 8
}

echo "=== A: no PK, single stream ==="
run_case "nopk"  nopk   nopk   100000
echo "=== B: PK, single stream ==="
run_case "pk"    pk_tbl pk     100000
echo "=== C: no PK, 4 streams (aggregate) ==="
$N -c "DROP TABLE IF EXISTS nopk4" >/dev/null 2>&1
$N -c "CREATE TABLE nopk4 (id bigint, embedding vector(128))" >/dev/null 2>&1
for i in 0 1 2 3; do
    lo=$(( 200000 + i * 400000 ))
    ( $S -c "COPY (SELECT id, embedding FROM items_1b WHERE ctid >= '($lo,0)'::tid AND ctid < '($(( lo + 1500000 )),0)'::tid) TO STDOUT (FORMAT binary)" \
        | $N -c "COPY nopk4 FROM STDIN (FORMAT binary)" ) >/tmp/case_nopk4_$i.log 2>&1 &
done
sleep 20
r1=$(meas); t1=$(date +%s)
disk; cpu
sleep 45
r2=$(meas); t2=$(date +%s)
echo "   nopk4: $(( (r2-r1)/(t2-t1) )) rows/s (~$(( (r2-r1)*520/(t2-t1)/1048576 )) MB/s)"
pkill -f "ctid >= '(200000,0)'" 2>/dev/null
pkill -f "COPY nopk4" 2>/dev/null
echo CEILING_TEST_DONE
