#!/bin/bash
# Append one progress line per 10 minutes for the 1B load, so a long run can be
# checked at a glance (tail -5 /data1/kr/progress.log).
WORK="${WORK:-/data1/kr}"
TOTAL=179
N="/data1/neon1711/pg_install/v17/bin/psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -A -t -q -d ${DB:-krbench}"
while :; do
    done_n=$(wc -l < "$WORK/load.done" 2>/dev/null || echo 0)
    rows=$(awk '{s+=$3} END{print s+0}' "$WORK/load.done" 2>/dev/null)
    rows_now=$($N -c "select coalesce(sum(tuples_processed),0) from pg_stat_progress_copy" 2>/dev/null)
    free=$(( $(df -B1G --output=avail /data1 | tail -1) ))
    eta=""
    if [ "$rows" -gt 0 ] && [ "$done_n" -gt 0 ]; then
        first=$(head -1 "$WORK/load.done" | awk '{print $4}')
        eta_min=$(( (TOTAL - done_n) * ${first:-100} / 60 ))
        eta="${eta_min}min"
    fi
    echo "[$(date +%H:%M:%S)] chunks=$done_n/$TOTAL chunk_rows=$rows in_flight=$rows_now free_disk=${free}GB eta_remaining=${eta}" \
        >> "$WORK/progress.log"
    tail -1 "$WORK/progress.log"
    sleep 600
done
