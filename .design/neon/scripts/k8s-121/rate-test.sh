#!/bin/bash
# Measure the sustained load rate of load-1b.sh for several (RANGE_MODE, PAR)
# combinations, so the 1B load runs in its fastest safe configuration.
set -uo pipefail
N="/data1/neon1711/pg_install/v17/bin/psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -A -t -q -d loadtest"
meas() { $N -c "select coalesce(sum(tuples_processed),0) from pg_stat_progress_copy"; }

eval_one() {
    local mode="$1" par="$2" w=/data1/kr/rate-$1-$2
    rm -rf "$w"; mkdir -p "$w"
    $N -c "TRUNCATE items_1b" >/dev/null 2>&1
    DB=loadtest WORK="$w" RANGE_MODE="$mode" nohup setsid bash /root/load-1b.sh "$par" > "$w/load.log" 2>&1 < /dev/null &
    local pid=$!
    sleep 25                                  # warm-up / pipeline fill
    local r1 t1 r2 t2
    r1=$(meas); t1=$(date +%s)
    sleep 60
    r2=$(meas); t2=$(date +%s)
    local rate=$(( (r2 - r1) / (t2 - t1) ))
    echo "MODE=$mode PAR=$par : ${rate} rows/s  (~$(( rate * 520 / 1048576 )) MB/s)  [rows $r1 -> $r2]"
    pkill -f "load-1b.sh $par" 2>/dev/null
    sleep 1
    pkill -f "ctid >=" 2>/dev/null; pkill -f "id >= " 2>/dev/null
    sleep 6
    pgrep -af "load-1b.sh" | grep -v pgrep | head -2
    $N -c "select count(*) from pg_stat_activity where state='active' and query like 'COPY%'" >/dev/null 2>&1
}

P="/data1/neon1711/pg_install/v17/bin/psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -q -d postgres"
$P -c "DROP DATABASE IF EXISTS loadtest" >/dev/null 2>&1
$P -c "CREATE DATABASE loadtest" >/dev/null 2>&1
$N -c "CREATE EXTENSION IF NOT EXISTS vector; CREATE EXTENSION IF NOT EXISTS vectorscale;" >/dev/null 2>&1
$N -c "CREATE TABLE IF NOT EXISTS items_1b (id bigint primary key, embedding vector(128));" >/dev/null 2>&1

eval_one ctid 1
eval_one id 1
eval_one ctid 2
eval_one ctid 4
echo RATE_TEST_DONE
