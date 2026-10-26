#!/bin/bash
# Log the pageserver's flush/compaction catch-up every 5 minutes after the bulk
# load, so the index build starts when the pageserver is actually idle instead of
# fighting it for page reads.
T="http://127.0.0.1:9898/v1/tenant/33cdad73bc1c9ad4235419846635fa0b/timeline/b31ee9a87ef5bc4c71f18c77f2acbf6d"
while :; do
    ps=$(curl -s -m 8 "$T" | python3 -c "
import json,sys
d=json.load(sys.stdin)
def g(x): return int(x.replace('/',''),16) if x else 0
lr, rc = g(d.get('last_record_lsn')), g(d.get('remote_consistent_lsn'))
print(f\"phys={d.get('current_physical_size',0)/1e9:.0f}GB lag={(lr-rc)/1e6:.0f}MB state={d.get('state')}\")" 2>/dev/null)
    remote=$(du -sm /var/lib/neon-remote 2>/dev/null | cut -f1)
    local=$(du -sm /data1/neon-bench/.neon/pageserver_1 2>/dev/null | cut -f1)
    sk=$(du -sm /var/lib/neon-sk 2>/dev/null | cut -f1)
    free1=$(df -B1G --output=avail /data1 | tail -1)
    free2=$(df -B1G --output=avail / | tail -1)
    echo "[$(date +%H:%M:%S)] $ps remote=${remote}MB local=${local}MB sk=${sk}MB free:/data1=${free1}GB free:/=${free2}GB" >> /data1/kr/watch.log
    tail -1 /data1/kr/watch.log
    sleep 300
done
