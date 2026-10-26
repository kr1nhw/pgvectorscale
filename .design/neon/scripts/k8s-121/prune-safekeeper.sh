#!/bin/bash
# Prune the safekeeper's obsolete WAL.
#
# With no S3 to back WAL up to, this safekeeper never removes segments on its own
# (`--disable-wal-backup` only changes the horizon it would use), so its timeline
# grows with the total WAL written — 118 GB after 230M loaded rows — and the root
# disk cannot hold that plus the pageserver's durable layer copy.
#
# The WAL below the pageserver's `last_record_lsn` is redundant: the pageserver
# already materialised it into layers, the compute only ever appends WAL forward,
# and the pageserver's walreceiver reads forward from its own position.  So: stop
# the safekeeper, delete every segment that ends before
# (pageserver last_record_lsn - MARGIN), start it again — its own truncation point
# is already at or past that LSN, so it comes up consistent.
#
#   prune-safekeeper.sh [MARGIN_MB]     (default 512)
set -uo pipefail
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
MARGIN_MB="${1:-512}"
SKROOT=/var/lib/neon-sk/sk1
TENANT_HINT="/data1/neon-bench/.neon/pageserver_1/tenants"
log() { echo "[$(date +%H:%M:%S)] $*"; }

# tenant/timeline ids come from the compute spec written by neon_local
SPEC=/data1/neon-bench/.neon/endpoints/main/config.json
read -r TENANT TIMELINE < <(python3 -c "
import json
s = json.load(open('$SPEC'))['spec']
print(s['tenant_id'], s['timeline_id'])")
LSN=$(curl -s -m 8 "http://127.0.0.1:9898/v1/tenant/$TENANT/timeline/$TIMELINE" \
    | python3 -c "import json,sys; print(json.load(sys.stdin)['last_record_lsn'])" 2>/dev/null)
if [ -z "${LSN:-}" ]; then log "could not read the pageserver LSN — not pruning"; exit 1; fi
log "pageserver last_record_lsn=$LSN, tenant=$TENANT"

# segment name for (LSN - margin): tli + log + seg, 16 MB segments
CUTOFF_SEG=$(python3 - "$LSN" "$MARGIN_MB" <<'PY'
import sys
lsn, margin_mb = sys.argv[1], int(sys.argv[2])
log_hi, off = lsn.split('/')
val = (int(log_hi, 16) << 32) | int(off, 16)
val = max(0, val - margin_mb * 1024 * 1024)
tli, log, seg = 1, val >> 32, (val >> 24) & 0xFF
print(f"{tli:08X}{log:08X}{seg:08X}")
PY
)
log "cutoff segment: $CUTOFF_SEG"

before=$(du -sh "$SKROOT" 2>/dev/null | cut -f1)
log "stopping the safekeeper"
k3s kubectl delete pod -n neon neon-safekeeper >/dev/null 2>&1
for i in $(seq 1 30); do pgrep -f "release/safekeepe[r]" >/dev/null || break; sleep 2; done
pgrep -af "release/safekeepe[r]" | grep -v pgrep | head -2

deleted=0
while IFS= read -r tenantdir; do
    for tl in "$tenantdir"/*; do
        [ -d "$tl" ] || continue
        while IFS= read -r f; do
            base=$(basename "$f")
            case "$base" in
                [0-9A-F][0-9A-F][0-9A-F][0-9A-F]*) ;;
                *) continue ;;
            esac
            name="${base%.partial}"
            if [[ "$name" < "$CUTOFF_SEG" ]]; then
                rm -f "$f"; deleted=$((deleted+1))
            fi
        done < <(find "$tl" -maxdepth 1 -type f)
    done
done < <(find "$SKROOT" -maxdepth 1 -mindepth 1 -type d)
log "deleted $deleted obsolete segments"

log "restarting the safekeeper"
k3s kubectl apply -f /root/neon-stack.yaml 2>&1 | grep safekeeper
sleep 25
ss -lnt 2>/dev/null | grep -c ":5454\b"
k3s kubectl logs -n neon neon-safekeeper --tail=5 2>&1 | cut -c1-150
log "safekeeper dir: $before -> $(du -sh "$SKROOT" 2>/dev/null | cut -f1)"
df -h / /data1 | tail -2
log "PRUNE_DONE"
