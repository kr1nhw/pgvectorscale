#!/bin/bash
# Move the safekeeper's data directory to the root disk and point its pod at the
# new path.  The safekeeper's WAL is the third consumer of /data1 during a bulk
# load (pageserver layers + compute pg_wal + LFC are the others) and it grows to
# ~70+ GB, which /data1 cannot spare for a 1B load while the root disk is idle.
set -uo pipefail
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
OLD=/data1/neon-bench/.neon/safekeepers/sk1
NEWROOT=/var/lib/neon-sk
NEW=$NEWROOT/sk1
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "stop the loader and the safekeeper"
pkill -f "load-1b\.s[h]"; sleep 2; pkill -f "ctid >= '"; sleep 2
k3s kubectl delete pod -n neon neon-safekeeper >/dev/null 2>&1
for i in $(seq 1 20); do pgrep -f "release/safekeepe[r]" >/dev/null || break; sleep 2; done
pgrep -af "release/safekeepe[r]" | grep -v pgrep | head -2

log "copy $(du -sh "$OLD" | cut -f1) to $NEW"
mkdir -p "$NEWROOT"; chown neon1711:neon1711 "$NEWROOT"
rm -rf "$NEW"
cp -a "$OLD" "$NEW" || { log "COPY FAILED — leaving the old dir in place"; exit 1; }
chown -R neon1711:neon1711 "$NEW"
log "copied: $(du -sh "$NEW" | cut -f1); removing the copy on /data1"
rm -rf "$OLD"
ln -sfn "$NEW" "$OLD"   # keep neon_local's view intact

log "re-apply the manifests (safekeeper now uses /var/lib/neon-sk)"
k3s kubectl apply -f /root/neon-stack.yaml 2>&1 | tail -6
sleep 20
k3s kubectl get pods -n neon | tail -7
ss -lnt 2>/dev/null | grep -c ":5454\b"
df -h /data1 / | tail -2
log "SAFEKEEPER_MOVED"
