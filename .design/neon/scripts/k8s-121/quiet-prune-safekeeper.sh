#!/bin/bash
# Delete the safekeeper's obsolete WAL segments WITHOUT restarting it.
#
# The restart-free variant matters while the index build is running: restarting
# the safekeeper makes the compute's walproposer reconnect, which can abort an
# index build that has been running for hours.  Segments that end before
# (pageserver last_record_lsn - MARGIN) are never read again — the pageserver has
# materialised them, the compute only appends WAL forward — so removing the files
# under a live safekeeper is safe.
#
#   quiet-prune-safekeeper.sh [MARGIN_MB]
set -uo pipefail
MARGIN_MB="${1:-1024}"
SKROOT=/var/lib/neon-sk/sk1
SPEC=/data1/neon-bench/.neon/endpoints/main/config.json

read -r TENANT TIMELINE < <(python3 -c "
import json
s = json.load(open('$SPEC'))['spec']
print(s['tenant_id'], s['timeline_id'])")
LSN=$(curl -s -m 8 "http://127.0.0.1:9898/v1/tenant/$TENANT/timeline/$TIMELINE" \
    | python3 -c "import json,sys; print(json.load(sys.stdin)['last_record_lsn'])" 2>/dev/null)
[ -z "${LSN:-}" ] && { echo "no pageserver LSN, skipping"; exit 1; }

CUTOFF=$(python3 - "$LSN" "$MARGIN_MB" <<'PY'
import sys
lsn, margin = sys.argv[1], int(sys.argv[2])
h, o = lsn.split('/')
val = max(0, ((int(h,16) << 32) | int(o,16)) - margin * 1024 * 1024)
print(f"{1:08X}{(val >> 32):08X}{(val >> 24) & 0xFF:08X}")
PY
)
before=$(du -sm "$SKROOT" 2>/dev/null | cut -f1)
deleted=0
for tl in "$SKROOT"/*/*/; do
    [ -d "$tl" ] || continue
    for f in "$tl"*; do
        [ -f "$f" ] || continue
        base=$(basename "$f"); name="${base%.partial}"
        case "$name" in
            [0-9A-F][0-9A-F][0-9A-F][0-9A-F]*) ;;
            *) continue ;;
        esac
        [[ "$name" < "$CUTOFF" ]] && { rm -f "$f"; deleted=$((deleted+1)); }
    done
done
after=$(du -sm "$SKROOT" 2>/dev/null | cut -f1)
echo "[$(date +%H:%M:%S)] quiet-prune: lsn=$LSN cutoff=$CUTOFF deleted=$deleted segs, ${before}MB -> ${after}MB"
