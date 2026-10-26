#!/bin/bash
# Keep the safekeeper's WAL bounded while the 1B load runs.
#
# This safekeeper never removes segments by itself (no S3 to back WAL up to), so
# its timeline grows with every byte of WAL written — ~3 GB/min at the measured
# load rate.  Every 10 minutes, if it is over the threshold, prune it and restart
# the load (the prune stops the loader; chunks are resumable).
set -uo pipefail
THRESHOLD_MB="${THRESHOLD_MB:-45000}"
while :; do
    sleep 600
    sz=$(du -sm /var/lib/neon-sk 2>/dev/null | cut -f1)
    sz="${sz:-0}"
    echo "[$(date +%H:%M:%S)] sk=${sz}MB threshold=${THRESHOLD_MB}MB" >> /data1/kr/autoprune.log
    if [ "$sz" -gt "$THRESHOLD_MB" ]; then
        echo "[$(date +%H:%M:%S)] pruning" >> /data1/kr/autoprune.log
        bash /root/prune-safekeeper.sh >> /data1/kr/autoprune.log 2>&1
        if ! pgrep -f "load-1b\.s[h]" >/dev/null; then
            done_n=$(wc -l < /data1/kr/load.done 2>/dev/null || echo 179)
            if [ "$done_n" -lt 179 ]; then
                nohup setsid bash /root/load-1b.sh 1 >> /tmp/kr_load_autoresume.log 2>&1 < /dev/null &
                echo "[$(date +%H:%M:%S)] load resumed at $done_n/179" >> /data1/kr/autoprune.log
            fi
        fi
    fi
done
