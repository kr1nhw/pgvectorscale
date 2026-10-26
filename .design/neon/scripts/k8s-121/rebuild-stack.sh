#!/bin/bash
# Rebuild the Neon-on-k3s stack on 121 from scratch, with the pageserver's
# durable layer copy on the root disk from the very beginning, then leave the
# compute ready for the 1B load.
#
# Why from scratch: the first attempt pointed `remote_storage` at
# /data1/neon-bench/.neon/local_fs_remote_storage and that directory was later
# removed by hand.  The pageserver's gc then saw layers whose remote copy had
# "disappeared" and reclaimed the local ones, i.e. the timeline lost its data.
# Never delete the remote copy of a live timeline; move it instead.
set -uo pipefail

NEON=/data1/neon1711/target/release/neon_local
REPO=/data1/neon-bench
REMOTE=/var/lib/neon-remote/pageserver
PG=/data1/neon1711/pg_install/v17
K="k3s kubectl"
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "== stop the load and the stack =="
pkill -f "load-1b\.s[h]"; sleep 2; pkill -f "ctid >= '" ; sleep 3
$K delete -f /root/neon-stack.yaml --wait=true >/dev/null 2>&1
sleep 3
pkill -f "release/pageserve[r]"; pkill -f "release/safekeepe[r]"; pkill -f "release/storage_broke[r]"
pkill -f "release/storage_controlle[r]"; pkill -f "storage_controller_d[b]"; pkill -f "compute_ct[l]"
sleep 3

log "== wipe repo + remote copies =="
rm -rf "$REPO" "$REMOTE"
mkdir -p "$REPO" "$REMOTE"
chown -R neon1711:neon1711 "$REPO" /var/lib/neon-remote
rm -f /data1/kr/load.done /data1/kr/ranges.txt /data1/kr/progress.log /data1/kr/rate-*

log "== neon_local init (fresh repository) =="
sudo -u neon1711 bash -c "cd $REPO && $NEON init" 2>&1 | tail -3
ln -sfn $PG "$REPO/pg_install"
chown -h neon1711:neon1711 "$REPO/pg_install"

log "== point the pageserver's durable copy at the root disk BEFORE it starts =="
PSTOML=$REPO/.neon/pageserver_1/pageserver.toml
sed -i '/^remote_storage/d' "$PSTOML"
echo "remote_storage ={local_path=\"$REMOTE\"}" >> "$PSTOML"
grep remote_storage "$PSTOML"

log "== start services (host), then move them into pods =="
sudo -u neon1711 bash -c "cd $REPO && $NEON start" 2>&1 | tail -4

log "== tenant + timeline + endpoint =="
sudo -u neon1711 bash -c "cd $REPO && $NEON tenant create --set-default" 2>&1 | tail -2
sudo -u neon1711 bash -c "cd $REPO && $NEON endpoint create main --pg-port 55432 --config-only true" 2>&1 | tail -2

CONF=$REPO/.neon/endpoints/main/postgresql.conf
cat >> "$CONF" <<'PGCONF'
shared_buffers=8GB
neon.max_file_cache_size=48GB
neon.file_cache_size_limit=48GB
effective_io_concurrency=64
maintenance_work_mem=4GB
work_mem=32MB
max_parallel_maintenance_workers=4
fsync=on
autovacuum=off
checkpoint_timeout=1h
max_wal_size=128GB
wal_level=replica
max_replication_write_lag=512MB
PGCONF
chown neon1711:neon1711 "$CONF"
log "compute config:"; grep -E "^(shared_buffers|neon\.|fsync|autovacuum|max_wal_size|wal_level|checkpoint_timeout|max_replication_write_lag|maintenance_work_mem|max_parallel)" "$CONF" | tr '\n' ' '; echo

# one endpoint start on the host so neon_local writes config.json (the compute
# spec the pod's compute_ctl reads), then hand everything to k8s
sudo -u neon1711 bash -c "cd $REPO && $NEON endpoint start main" 2>&1 | tail -2
sleep 5
log "== stop host processes, start pods =="
pkill -f "release/compute_ct[l]"; pkill -f "release/safekeepe[r]"; pkill -f "release/pageserve[r]"
pkill -f "release/storage_controlle[r]"; pkill -f "release/storage_broke[r]"; pkill -f "storage_controller_d[b]"
sleep 8
pgrep -af "release/(pageserver|safekeeper|storage_broker|storage_controller)|compute_ct[l]" | grep -v pgrep | head -5
$K apply -f /root/neon-stack.yaml 2>&1 | tail -7
sleep 30
$K get pods -n neon | tail -7
ss -lnt 2>/dev/null | grep -cE ":(9898|6400|5454|50051|1234|1235|55432)\b"

log "== database + extension =="
P="$PG/bin/psql -h 127.0.0.1 -p 55432 -U cloud_admin -X -q -d postgres"
$P -c "DROP DATABASE IF EXISTS krbench" 2>&1 | tail -1
$P -c "CREATE DATABASE krbench" 2>&1 | tail -1
$P -d krbench -c "CREATE EXTENSION vector; CREATE EXTENSION vectorscale;" 2>&1 | tail -2
$P -d krbench -tAc "select 'extensions: '||string_agg(extname||' '||extversion,', ') from pg_extension"
$P -tAc "select 'shared_buffers='||current_setting('shared_buffers')||' lfc='||current_setting('neon.max_file_cache_size')||' lfc_limit='||current_setting('neon.file_cache_size_limit')||' fsync='||current_setting('fsync')"
df -h /data1 / | tail -2
log "STACK_READY"
