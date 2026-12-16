# Benchmark run book — agentvec v2 vs. the field (Cohere 768-d)

Companion to [`../.design/agentvec_vamana_write_path.md`](../.design/agentvec_vamana_write_path.md).
This is the experiment the v2 design has to win: index size and storage amplification,
latency, throughput, and peak memory, across pod shapes and dataset sizes, with and
without churn.

Hosts (fixed by the team):

| role | host | shape | what it is for |
|---|---|---|---|
| development / correctness | `root@116.204.102.142` (`pgvector-arm`) | 16 c, 60 GB | vanilla PostgreSQL 17.11 at `/data1/pg17`, cluster `/data1/pgdata` (port 5432, socket `/tmp`), built from `/data1/av-vamana`; `cargo pgrx test pg17` |
| benchmark | `root@119.3.235.35` (`bms-a9af`) | 48 c, 187 GB | datasets under `/data`; **a single-node k3s cluster running a Neon fork ("lakeon")** — PostgreSQL exists only inside ephemeral `compute-db-*` pods |

### 1.1 What the bench host actually is (it is not a bare-metal PostgreSQL box)

An inventory of 119.3.235.35 invalidated the obvious plan, so it is recorded here:

* **No host-side PostgreSQL.** `psql`, `pg_config`, `postgres`, `pg_ctl`, `initdb` are all
  absent (`rpm -qa | grep postgres` is empty). A "cluster" is a `compute-db-*` pod created
  through the control plane (`/data/lab/bin/lab cell` / `lab fleet`) and supervised by
  `compute_ctl`: data dir `/var/db/postgres/compute`, **port 55433**, superuser
  `cloud_admin`, PostgreSQL 17.5 in image `lakeon-compute-v17` (tag `c16`); pod create
  ≈ 8 s. Clients connect directly (`psql -h <pod-ip> -p 55433 -U cloud_admin`) or through
  the lakeon proxy at `192.168.0.100:4432`.
* **Extensions are baked into the image**, not installed at run time. `/data/extbuild/`
  builds `vectorscale-0.9.0.so` (AMs `agentvec`, `hnswsq`, `ivf`, `ivfrq`, `diskann`) from
  `/data/pgvectorscale-src-new/pgvectorscale` with pgrx 0.16.1 (features
  `pg17 build_parallel neon`) and stages pgvector `vector.so` **0.8.6** beside it, copied
  into `/usr/local/v17/{lib,share}/postgresql` with explicit `chmod` at image build.
  **Consequence: benchmarking a new branch means rebuilding the image and re-verifying a
  pod — there is no "install the .so and restart".**
* **Pod shapes are real k3s resource limits, requests = limits**, so a pod cannot borrow a
  core it was never granted — that is what makes the numbers publishable. From
  `ComputeSize.java`: `0.25cu = 250m / 512Mi`, `1cu = 1 / 2Gi`, `4cu = 4 / 8Gi`,
  `8cu = 8 / 16Gi`. `shared_buffers` is paired per shape (0.25cu → 64 MB, 0.25c1g → 256 MB,
  1c4g → 1 GB) — exactly the variable the v2 budget rule keys on, so the pod sweep is the
  test of that rule.
* **cgroup v1**, written by kubelet from the pod spec (not by a script):
  `/sys/fs/cgroup/memory/memory.limit_in_bytes`, `cpu/cpu.cfs_quota_us`. The measuring
  scripts already exist under `/data/lab` (`rss.sh`, `rss_pod.sh`, `memsweep*.sh`,
  `verify512.sh`, `oom.sh`) and read `memory.stat` `rss`, `/proc/<pid>/status` `VmHWM`,
  and `dmesg | grep 'Memory cgroup out of memory'`.
* **Build big, serve small** is already a first-class lever: `lab cell -build-size` vs
  `-serve-size` resizes the pod after the build while keeping the index.
* **The host is shared.** At inventory time `load average` was 36 with nine compute pods
  and long-running queries. Timing runs must be scheduled on a drained host.

## 1.2 Engines

| # | engine | build | state on the bench host |
|---|---|---|---|
| 1 | **pgvector `hnsw`** | `USING hnsw (embedding vector_l2_ops)`; `hnsw.ef_search` swept per recall point | **ready** — pgvector **0.8.6** in the image; note the existing A/B (`/data/lab/40-index.sh`) uses `m=32, efc=100` to match agentvec's params, so the gate must be stated either way (§7 gap 4) |
| 2 | **agentvec v1** | the parent of this branch: `USING agentvec` (hnswsq HOT + `ivfrq` + Vamana centroid router) | **ready** — built from `/data/pgvectorscale-src-new` into the image; existing 10 k/100 k/1 M cohere numbers exist under `/data/lab` (build 6.58 s / 77.17 s / 608.74 s; p50 probes=1 at 1cu: 2.63 / 7.47 / 534.89 ms) |
| 3 | **agentvec v2** | the vamana write path of this design | **not built** — needs V1–V5, an image rebuild, and re-verification |
| 4 | **Milvus** | `pymilvus` + Milvus standalone (etcd + MinIO) | **absent** — 0 of 159 docker and 67 crictl images match; no binary, no compose |
| 5 | **Lance / LanceDB** | `lancedb`: `IVF_RQ` (1-bit) and `IVF_HNSW_RQ` | **absent**, and blocked by the interpreter: `python3` is **3.7.4**, with no conda/uv/venv on the box; `import lance` → `ModuleNotFoundError` |

Recall is measured against exact ground truth at **top-100**; every engine is reported at
fixed recall targets (0.90 / 0.95) rather than at a fixed `ef`, so latency comparisons are
honest.

## 2. Data

Source on the bench host (verified byte-for-byte):

```
/data/datasets/cohere_large_10m/fbin/base.fbin      30 720 000 008 B = 8 + 10 000 000 × 768 × 4
/data/datasets/cohere_large_10m/fbin/base_head.bin   3 072 000 008 B = 8 + 1 000 000 × 768 × 4   (first 1M rows)
/data/datasets/cohere_large_10m/fbin/queries.fbin        3 072 008 B = 8 + 1 000 × 768 × 4
/data/datasets/cohere_large_10m/gt/gt_100.fbin             800 008 B = 8 + 2 × 1 000 × 100 × 4
```

Two facts that must not be got wrong:

* **`gt_100.fbin` is a two-array file, not an id matrix.** Offset 0: `uint32 n = 1000`,
  offset 4: `uint32 dim = 100`, offset 8: `int32 ids[1000][100]`, offset 400 008:
  `float32 dists[1000][100]` (squared L2, ascending — values ≈ 59.8, 60.2, …). The metric
  is therefore **squared L2**, so recall must be computed against `<->`, not cosine.
* **`queries.fbin` holds 1 000 queries**, not the 10 000 the bundled README claims. All
  recall and latency percentiles are over ≤ 1 000 queries.

Sizes 10 k / 100 k / 1 M are **prefixes** loaded with the lab loader
(`lab fbinload -db … -table items_co -file base_head.bin -rows N`, cf.
`/data/lab/cohere_bench.sh`); no subset files exist yet. A prefix's true 100-NN set is
*not* the 10 M ground truth, so ground truth is recomputed per size:

* 10 k / 100 k: brute force in numpy (1 000 × n × 768 flops — seconds);
* 1 M: chunked matmul as in `.design/neon/bench/lance_bench_1m.py`;
* 10 M: reuse `gt_100.fbin`, verified on a 20-query exact sample (which also validates the
  loader).

Warehouse layout: one PostgreSQL table per (size, workload), `REINDEX`-clean, with the
`vector(768)` column plus a `bigserial` id; heap and index sizes are recorded so index
size can be reported both absolutely and as a fraction of the heap.

## 3. Workloads

| id | shape |
|---|---|
| `static` | load `size` rows, build the index, run the query set. Nothing mutates. |
| `churn-50` | 50 % of the rows are the static core; insert 25 %, delete 25 % of the final size |
| `churn-75` | 75 % static core; insert 12.5 %, delete 12.5 % |
| `churn-90` | 90 % static core; insert 5 %, delete 5 % |

Churn is driven as a *concurrent* workload — one insert stream (deleted-then-reinserted
"noisy" rows) and one delete stream — while the query stream runs, so the index is never
idle. Deletes target a random 5–25 % of the non-core rows by primary key (`DELETE …
WHERE id = ANY(...)` batches of 500) so VACUUM has to do real work.

## 4. Pod shapes

Real k3s resource limits (requests = limits, §1.1) applied per compute pod — this *is* the
emulation, so the numbers are what the tier actually provisions:

| CU | pod spec | cgroup v1 | heap/vector budget |
|---|---|---|---|
| 0.25 | `250m / 512Mi` | `cpu.cfs_quota_us = 25000`, `memory.limit_in_bytes = 536870912` | 512 MiB total — the shape where the graph footprint matters most |
| 1 | `1 / 2Gi` | `100000`, 2 GiB | |
| 4 | `4 / 8Gi` | 8 GiB | |
| 8 | `8 / 16Gi` | 16 GiB | |

`shared_buffers` is paired per shape by the platform (0.25cu → 64 MB, 0.25c1g → 256 MB,
1c4g → 1 GB); it is recorded per run and the v2 budget rule is derived from it, so the
`0.25 → 8` sweep is the test of that rule. `max_connections` fixed at 20; query
concurrency 1 / 4 / 8 / 16.

Peak memory is read from `/sys/fs/cgroup/memory/memory.stat` (`rss`, `max_usage_in_bytes` —
cgroup v1 has no `memory.peak`) and from per-backend `/proc/<pid>/smaps_rollup`
(`Anonymous`, the only part that can OOM a backend), plus `dmesg | grep 'Memory cgroup out
of memory'` to timestamp an OOM. Record both: they answer different questions (pod vs.
backend), and on the dev host they disagreed by 50× (2.4 MB private vs 130 MB of shared
pages).

## 5. Metrics

Per cell, emitted as one JSON line:

| metric | how |
|---|---|
| `build_s` | wall clock of `CREATE INDEX` (and `create_index` for Milvus/Lance) |
| `index_bytes` | `pg_relation_size` / on-disk directory size |
| `index_amp_vs_heap` | index bytes ÷ heap bytes |
| `write_amp` | bytes written to the relation (page writes) ÷ logical rows × row bytes during the churn phase |
| `space_amp` | index bytes after churn ÷ index bytes at the same recall on the static set |
| `lat_p50/p95/p99_ms` | per query, at recall 0.90 and 0.95 |
| `qps` | queries/second at fixed recall, fixed thread count |
| `recall@100` | vs. exact ground truth |
| `peak_rss_backend_kb` | max `Anonymous` across query backends |
| `peak_cgroup_bytes` | `memory.peak` |
| `ins_rows_s` p50/p95 | per-second row counts during the insert stream |
| `del_rows_s` p50/p95 | per-second row counts during the delete stream |
| `index_bytes_at_phases` | after build / after insert / after vacuum / after delete (the storage-amplification curve the task asks for) |

The `index_bytes_at_phases` series is what makes "index storage amplification when
inserting and deleting" measurable: it is the curve, not a single number.

## 6. Run order and cost (from measured lab numbers)

Measured on the bench host already (`/data/lab` logs, agentvec v1 + cohere, 1 CU):
build 10 k **6.58 s**, 100 k **77.17 s**, 1 M **608.74 s**; load 0.08 ms/row;
p50 at probes=1: 10 k **2.63 ms**, 100 k **7.47 ms** (100 k @0.25cu: **100.03 ms**),
1 M **534.89 ms**. Two empirical ratios drive the schedule: **≈7.2× cost per decade of
rows**, and **0.25 CU is ≈13× slower than 1 CU**.

Per-cell wall clock = `1.15 × (load + build + 1.25 × p50)`:

| rows | 0.25 CU | 1 CU | 4 CU | 8 CU |
|---|---|---|---|---|
| 10 k | 59 s | 13 s | 11 s | 10 s |
| 100 k | 231 s | 98 s | 95 s | 93 s |
| 1 M | 10 936 s | 1 643 s | 1 305 s | 1 233 s |
| 10 M | 80 615 s | 14 276 s | 11 615 s | 10 896 s |

So the full requested matrix (5 engines × 4 sizes × 4 shapes × 4 workloads) is **≈15 days
serial**, and **0.25 CU alone is 69 %** of it. The plan therefore runs a *feasible* matrix
first and treats the 10 M corner as a separate provisioning decision (§7 gap 5):

1. **Correctness gate** (dev host): `cargo pgrx test pg17` + the crash-injection tests.
2. **Provisioning** (§7): Milvus, a ≥3.9 Python with `lancedb`+`pyarrow`, the churn
   workload driver (nothing exists today), and an image rebuild for the v2 branch.
3. **Sanity slice**: 10 k + 100 k, `static` + `churn-75`, 1 CU, all five engines — catches
   loader and index-parameter mistakes before any long run.
4. **Feasible matrix**: 3 engines with code × {10 k, 100 k, 1 M} × 4 shapes ×
   {static, churn-50/75/90} — **≈1.1 days serial**, ≈**12.4 h** if the probe sweep is
   trimmed to 3 points × 50 queries, ≈**3 h** at 4× pod parallelism (the host runs dozens
   of concurrent pods, and four 1 CU pods fit one 4 CU budget).
5. **Pod sweep at 1 M** is where the design question is answered: whether v2's
   memory-derived budget makes 0.25 CU behave like a 0.25 CU index instead of like v1's
   fixed-size graph.
6. **10 M corner** only after gap 5 is resolved (it needs a ≥96 GiB shape or an out-of-pod
   build); failures at 0.25 CU are results — record the OOM, the phase, and peak memory.
7. **Repetition**: 3 runs for every cell that feeds a headline number (best-of-3 latency,
   median throughput), on a **drained** host (`load < 5`; at inventory time it was 36).

## 7. Prerequisites / gaps

| # | item | state | action |
|---|---|---|---|
| 1 | Cohere 10M + queries + gt | present, verified byte-for-byte | note `gt_100.fbin` is ids-then-dists (squared L2) and holds **1 000** queries |
| 2 | prefix subsets + per-size ground truth | absent | load prefixes with `lab fbinload -rows N`; recompute gt for 10 k/100 k/1 M |
| 3 | **v2 build on the bench host** | absent (image builds `/data/pgvectorscale-src-new`) | V1–V5, then rebuild the image and re-verify a pod (`verify512.sh` re-check) — extensions are baked in, not installed |
| 4 | pgvector parameter gate | **undecided** | the existing A/B (`/data/lab/40-index.sh`) uses `m=32, efc=100` to match agentvec's params, not the requested `m=16, efc=64`; pick "same params" or "same recall" before running |
| 5 | **10 M at any pod shape** | **impossible today** | 1 M cohere already peaks at 8 GiB (the 4 CU ceiling) and fails at 2 CU; the largest shape is 16 GiB while 10 M × 768 × 4 B is 30.7 GB of raw vectors alone. Needs a ≥96 GiB compute shape, or an out-of-pod build (`-build-size` only helps if a big enough size exists) |
| 6 | churn (insert+delete) workload | **no tooling exists** | `lab cell` has no insert/delete flags; the only insert numbers on the host come from a different experiment. Build the driver (also needed to produce `index_bytes_at_phases`) |
| 7 | Milvus | **absent** (0/159 docker, 0/67 crictl images) | `milvus-standalone` + etcd + MinIO; docker is active and `/data` has 3.5 TB free, so it is a download, not a platform change |
| 8 | Lance / LanceDB | **absent**, blocked by the interpreter | `python3` is 3.7.4 and there is no conda/uv/venv — build a ≥3.9 environment first, then `pyarrow` + `lancedb`. Most under-estimated prerequisite |
| 9 | host contention | `load average` 36 at inventory time, 9 compute pods live | schedule timing runs on a drained host; re-measure, do not reuse today's numbers |
| 10 | cross-host version skew | bench host PG 17.5 + pgvector 0.8.6; dev host PG 17.11 + pgvector 0.8.5 | never compare numbers across hosts; the dev host is for correctness only |
| 11 | harness code | `bench/agentvec-insert/`, `.design/neon/bench/lance_bench_1m.py`, `/data/lab/bin/lab` (`cell -build-size`/`-serve-size`) | unify into one driver emitting the JSON line of §5 |

**Bottom line on the experiment:** provisioning (gaps 3, 6, 7, 8) is **1–2 days of work and
gates everything**. After it, the feasible 10 k–1 M matrix is **≈1.1 days serial, ≈3 h at
4× parallelism**; the 10 M tier costs a further **+8 days for three engines** and needs a
new compute shape (gap 5). The run order is deliberately arranged so that steps 3–5 answer
the design question — *does v2 beat v1 and pgvector, and at which pod shape does v1 fall
over* — without waiting for the 10 M corner.
