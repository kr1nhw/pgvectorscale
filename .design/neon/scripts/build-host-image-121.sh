#!/usr/bin/env bash
# Build a self-contained container image from the host's own userland and import
# it into k3s' containerd, so Neon storage/compute pods can run the host's own
# binaries with the host's own glibc (no registry access needed on the box).
#
#   image: neonhost/rootfs:1
#   contents: /usr, /etc, and the FHS symlinks; data lives on hostPath /data1
#
# Usage: build-host-image-121.sh [WORKDIR] [TAG]
set -euo pipefail

WORKDIR="${1:-/var/tmp/krimg}"
TAG="${2:-neonhost/rootfs:1}"
LAYER="$WORKDIR/layer.tar"
ARCHIVE="$WORKDIR/image.tar"

mkdir -p "$WORKDIR"
rm -f "$LAYER" "$ARCHIVE" "$WORKDIR/config.json" "$WORKDIR/manifest.json"

echo "[1/4] packing host userland into a layer ($WORKDIR)"
# /usr carries the loader and glibc; /etc the identity/ssl config. Everything
# else (pg_install, the Neon binaries, pgdata) is bind-mounted from /data1.
tar -C / -cf "$LAYER" \
    --exclude='usr/share/doc' \
    --exclude='usr/share/man' \
    --exclude='usr/share/i18n/locales' \
    usr etc
# FHS symlinks + empty runtime dirs, without recursing into the live ones.
tar -C / -rf "$LAYER" --no-recursion \
    bin sbin lib lib64 \
    tmp proc sys dev root run var/tmp

echo "[2/4] computing layer digests"
DIFF_ID="$(sha256sum "$LAYER" | cut -d' ' -f1)"
SIZE="$(stat -c %s "$LAYER")"

cat > "$WORKDIR/config.json" <<JSON
{
  "architecture": "amd64",
  "os": "linux",
  "created": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "config": {
    "Env": ["PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "LANG=C.UTF-8"],
    "WorkingDir": "/",
    "Cmd": ["/bin/bash"]
  },
  "rootfs": {"type": "layers", "diff_ids": ["sha256:$DIFF_ID"]},
  "history": [{"created": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
               "created_by": "build-host-image-121.sh (host userland snapshot)"}]
}
JSON

cat > "$WORKDIR/manifest.json" <<JSON
[{"Config": "config.json", "RepoTags": ["$TAG"], "Layers": ["layer.tar"]}]
JSON

echo "[3/4] assembling docker-format archive ($(du -h "$LAYER" | cut -f1) layer)"
tar -C "$WORKDIR" -cf "$ARCHIVE" config.json manifest.json layer.tar

echo "[4/4] importing into k3s containerd"
k3s ctr -n k8s.io images import "$ARCHIVE" 2>&1 | tail -2
k3s ctr -n k8s.io images ls | grep -F "$TAG" || true
rm -f "$LAYER" "$ARCHIVE"
echo "IMAGE_OK tag=$TAG size_bytes=$SIZE diff_id=$DIFF_ID"
