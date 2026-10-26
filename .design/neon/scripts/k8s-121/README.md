# Neon-on-k3s on 121.37.117.106 — deployment recipe for the 1B agentvec benchmark

The box: 32 vCPU, 121 GB RAM, `/dev/vdb` (2.0 TB) mounted at `/data1`, Huawei Cloud
EulerOS 2.0, no container runtime to begin with. It also hosts the plain-PostgreSQL
1B copy of BIGANN (`items_1b`, port 54331) that the earlier benchmark used; that
instance is read-only for this work.

The goal is the same 1B workload as
[`../../README.md`](../../README.md#6-validation-results), but on Neon's storage
architecture: compute + pageserver + safekeeper as **pods in a k3s cluster**, with
the compute's local file cache (LFC) enabled and `shared_buffers` non-zero.

```
                        k3s cluster (single node, k3s v1.29.10+k3s1)
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  neon namespace, hostNetwork: true, hostPath /data1                      │
  │                                                                          │
  │  neon-compute-main   compute_ctl → postgres 17.5 (Neon fork)             │
  │                      LFC 48 GB, shared_buffers 8 GB, :55432              │
  │  neon-pageserver     pageserver -D .neon/pageserver_1   :9898/:64000     │
  │                      local layers on /data1, durable copy on /           │
  │  neon-safekeeper     safekeeper -D .neon/safekeepers/sk1   :5454         │
  │  neon-broker         storage_broker                       :50051         │
  │  neon-controller     storage_controller                   :1234          │
  │  neon-controller-db  postgres for the controller metadata :1235          │
  └──────────────────────────────────────────────────────────────────────────┘
                     all of it under /data1/neon-bench/.neon
```

Every pod runs the host's own Neon binaries from `/data1/neon1711` with the host's
own glibc, because the image is a snapshot of the host userland (`/usr`, `/etc`).
That keeps the deployment offline (no registry access: `registry-1.docker.io` is
unreachable from this box) and means an extension rebuild is just a file copy into
`/data1/neon1711/pg_install/v17/lib/postgresql` — no image rebuild.

## Bring-up

```bash
# 1. cluster (China mirror: github.com downloads stall from this box)
curl -sS -o /usr/local/bin/k3s https://rancher-mirror.rancher.cn/k3s/v1.29.10-k3s1/k3s
chmod 755 /usr/local/bin/k3s
INSTALL_K3S_SKIP_DOWNLOAD=true INSTALL_K3S_VERSION=v1.29.10+k3s1 \
  bash k3s-install-cn.sh --disable traefik --write-kubeconfig-mode 644

# 2. namespace image: the host userland, imported straight into containerd
#    (the pause image has to be imported too — the kubelet cannot pull it)
scripts/build-host-image-121.sh            # -> neonhost/rootfs:1
k3s ctr -n k8s.io images import pause.tar

# 3. Neon repository + services
mkdir -p /data1/neon-bench && chown neon1711:neon1711 /data1/neon-bench
su neon1711 -c 'cd /data1/neon-bench && /data1/neon1711/target/release/neon_local init'
ln -s /data1/neon1711/pg_install /data1/neon-bench/pg_install   # controller metadata DB
su neon1711 -c 'cd /data1/neon-bench && /data1/neon1711/target/release/neon_local start'

# 4. hand the processes to k8s: capture their argv, stop them, run the pods
k3s kubectl apply -f scripts/neon-stack.yaml

# 5. extension built for the fork
scripts/../scripts/build-neon.sh /data1/neon1711/pg_install/v17/bin/pg_config
scripts/../scripts/install-neon.sh /data1/neon1711/pg_install/v17
```

The pods reproduce exactly what `neon_local` started, so `neon_local` still talks to
them (`hostNetwork` keeps the 127.0.0.1 ports). Pod restarts are handled by the
kubelet; `kubectl apply -f neon-stack.yaml` recreates a deleted pod.

## Compute configuration (the buffer settings asked for)

`/data1/neon-bench/.neon/endpoints/main/postgresql.conf` (last value wins over the
`neon_local` template):

| setting | value | why |
|---|---|---|
| `shared_buffers` | **8 GB** | non-zero shared buffers on the compute |
| `neon.max_file_cache_size` | **48 GB** | LFC **on** — the compute-side page cache |
| `neon.file_cache_size_limit` | **48 GB** | same ceiling, no resizing |
| `effective_io_concurrency` | 64 | matches the earlier 1B run |
| `maintenance_work_mem` | 4 GB | index build |
| `max_parallel_maintenance_workers` | 4 | index build |
| `work_mem` | 32 MB | |
| `fsync` | on | durability through the safekeeper |
| `autovacuum` | off | bulk load, no vacuum churn |
| `max_wal_size` / `checkpoint_timeout` | 128 GB / 1 h | fewer checkpoints during the bulk load (needs the free space; the earlier run used 64 GB / 30 min) |
| `wal_level` | replica | the load does not need logical decoding |
| `max_replication_write_lag` | 512 MB | let the compute run ahead of the safekeeper |

`SHOW` them with:

```bash
/data1/neon1711/pg_install/v17/bin/psql -h 127.0.0.1 -p 55432 -U cloud_admin \
  -c "show shared_buffers" -c "show neon.max_file_cache_size" \
  -c "show neon.file_cache_size_limit" -c "show fsync"
```

## Disk layout (this is the part that bites)

The pageserver keeps **two** copies of every layer: the local one it reads from and a
durable one in "remote storage". `neon_local` points remote storage at
`local_fs_remote_storage` next to the tenant dirs, i.e. 2× the dataset on one
volume — for 1B rows that is ~1.3 TB against ~0.9 TB free after the 1B plain-GP
table and the BIGANN files.

Two changes make it fit:

* `pageserver.toml`: `remote_storage ={local_path="/var/lib/neon-remote/pageserver"}`
  — the durable copy lives on the root disk (946 GB free), the read path stays on
  `/data1`.
* `neon-stack.yaml` mounts `/var/lib/neon-remote` into the pageserver pod.

Also: the pageserver refuses to start with `remote_storage` unset
(`no remote storage configured, this is a deprecated configuration`), so removing
it is not an option.

The compute's LFC is a real file (`pgdata/file.cache`, grows to
`neon.max_file_cache_size`) and `pg_wal` grows to `max_wal_size`, so budget those
on top of the dataset.

During the 1B load the volume that needed watching was `/data1`, because **three**
things grow there at once: pageserver layers (~1.1x the table), compute `pg_wal`
(capped by `max_wal_size`) and the safekeeper's WAL retention (which tracked
`pg_wal` almost exactly). With the dataset at 585 GB that overflows 2 TB minus the
source table. Two changes made the load fit:

* `max_wal_size` 128 GB → **32 GB** (`checkpoint_timeout` 30 min). On a Neon
  compute `ALTER SYSTEM SET` may block on the config file, so it is applied
  through the endpoint's `postgresql.conf`; when the compute is already running,
  `ALTER SYSTEM` + `pg_reload_conf()` works and takes effect for the checkpointer
  without a restart.
* the safekeeper's data directory moved to the root disk
  (`scripts/move-safekeeper.sh`, pod arg `-D /var/lib/neon-sk/sk1`).

Also learned the hard way: **a compute restart on a large timeline is not cheap**.
The pod's `pgdata` is ephemeral, so `compute_ctl` asks the pageserver for a fresh
basebackup of the whole timeline, and it refuses to start until the pageserver has
ingested up to the safekeeper's LSN. If the pageserver is behind (it was ~22 GB
behind after a killed load), the compute sits in `Timed out while waiting for WAL
record at LSN … to arrive` for as long as that takes. Restart the compute before
the table gets large, or budget the catch-up plus basebackup time.

## Load pipeline and its measured ceiling

`load-1b.sh` streams `COPY … TO STDOUT (FORMAT binary)` from the local PostgreSQL
into `COPY … FROM STDIN` on the Neon compute, in **physical heap ranges**
(`ctid >= '(lo,0)' AND ctid < '(hi,0)'` → `Tid Range Scan`, a pure sequential read;
an `id BETWEEN` range instead drives the primary key and reads the heap randomly).

Measured on this box (60 s windows, `pg_stat_progress_copy`):

| configuration | rows/s | MB/s |
|---|---|---|
| `ctid` ranges, 1 stream, **no primary key** | **58,100** | 28 |
| `ctid` ranges, 4 streams, no primary key | 57,600 | 28 |
| `ctid` ranges, 1 stream, with primary key | 35,800 | 17 |
| `id` ranges, 1 stream, with primary key | 38,300 | 19 |
| `ctid` ranges, 4 streams, with primary key | 20,200 | 10 |

So: **no primary key** (nothing in the benchmark looks rows up by id — recall
compares the ids the ANN scan returns against `gt_1b`), and parallelism does not pay
because the ingest path is serialised per timeline. ~58k rows/s ⇒ ~5 h for 1B rows.
CPU stays ~85 % idle and the device ~28 MB/s during the load: the ceiling is the
WAL → safekeeper → pageserver ingest path, not the source or the disk.

## Benchmark

```bash
scripts/build-index-1b.sh     # ivf_lists=2000, rabitq_bits=1, sc=8000, ivf_probes=256
scripts/bench-1b.sh 200       # recall@10/@100, latency p50/p90/p99, QPS 1/4/8/16/32
```
