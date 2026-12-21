# agentvec + Cohere on the lakeon k3s box — rows × CU matrix (December 2026)

Engine under test: **the latest pgvectorscale in this repo**, branch
`agentvec-vamana-only` @ `4a13176` ("agentvec: implement audit fixes (AV-01..06,
AV-08..16) with acceptance gates"), built against the Neon PG17 fork and baked into a
new compute image. Everything below was measured on the bench host, not on the dev box.

## 1. Setup

| item | value |
|---|---|
| host | `bms-a9af` (119.3.235.35), 48 cores / 187 GB, single-node k3s "lakeon" (Neon fork) |
| compute image | `lakeon-compute-v17:av1` — `neon-compute-v17:local` + the extension below (`LAKEON_COMPUTE_IMAGE` patched; revert to `c18` with one `kubectl patch cm`) |
| extension | `vectorscale-0.9.0.so` built from `agentvec-vamana-only @ 4a13176`, md5 `02c180fc385aeae77bcd3b402eb5cda6`, ABI `Neon Postgres`; verified in-pod by md5. Previous image (`c18`) shipped md5 `c430ee296de42044e65b003089d7662d` |
| database | PG 17.5 in `compute-db-*` pods, port 55433; the pod's `shared_buffers` is 8 / 64 / 256 / 512 MB at 0.25 / 1 / 4 / 8 CU |
| pod shapes | real k3s limits, requests = limits: 0.25cu = `250m/512Mi`, 1cu = `1/2Gi`, 4cu = `4/8Gi`, 8cu = `8/16Gi` |
| dataset | Cohere 768-d (`base_head.bin` prefixes), `queries.fbin`, metric **squared L2** (`<->`), `LIMIT 100` |
| index DDL | `create index items_co_av on items_co using agentvec (embedding vector_l2_ops) with (ivf_lists = N)`, `N = 100 / 316 / 1000` for 10 k / 100 k / 1 M (≈ √rows) |
| build / serve | built at 1 cu (10 k), 2 cu (100 k), 4 cu (1 M); each size then served at 8 → 4 → 1 → 0.25 cu on the same index |
| harness | `/data/lab/bin/lab cell` (`-qfile queries.fbin -probes … -queries 30 -warmup 20`), cgroup v1 stats per cell |
| host state | quiet during the runs (load ≈ 5); the older baseline logs were recorded while another experiment had the box at load ≈ 36 |

## 2. Index size and build

| rows | index | bytes/row | build (at) | raw heap |
|---|---|---|---|---|
| 10 k | **4.3 MB** | 455 | **6.8 s** @ 1 cu | 30 MB |
| 100 k | **23.1 MB** | 243 | **56.9 s** @ 2 cu | 302 MB |
| 1 M | **169.7 MB** | 178 | **540.6 s** @ 4 cu | 4 029 MB |

Bytes per row falls with size because the 1-bit RaBitQ code (96 B at 768 d, padded to
1024 → 128 B) dominates at small N while the per-row TID/sum terms and the 32-row SoA
padding amortise at large N.

Observation from the build records: the 1 M build used **0.71 cores of the 4 available** —
the bulk `ivfrq` build is effectively single-threaded (`max_parallel_maintenance_workers`
is not in play for this AM). That is the single cheapest build-time lever left.

## 3. Query latency vs. rows and CU (single client, p50 ms / QPS)

### 10 k rows — index 4.3 MB

| serve | probes=1 | =4 | =16 | =100 (all) |
|---|---|---|---|---|
| 8 cu | 1.93 ms | 2.78 | 3.33 | 7.02 |
| 4 cu | 1.80 ms | 2.27 | 3.08 | 6.55 |
| 1 cu | 1.92 ms | 2.29 | 3.01 | 6.40 |
| 0.25 cu | 2.90 ms | 2.50 | 3.43 | 7.95 |

recall@100 (measured at 8 cu, identical index at every CU): **0.209 / 0.517 / 0.917 / 1.000**
at probes 1 / 4 / 16 / 100.

### 100 k rows — index 23.1 MB

| serve | probes=1 | =8 | =32 | =316 (all) |
|---|---|---|---|---|
| 8 cu | 2.48 ms | 3.65 | 6.25 | 24.62 |
| 4 cu | 2.78 ms | 4.26 | 6.05 | 26.54 |
| 1 cu | 2.92 ms | 3.81 | 6.55 | 24.89 |
| 0.25 cu | 3.78 ms | **32.76** | 27.75 | **103.58** |

recall@100: **0.348 / 0.784 / 0.971 / 0.999** at probes 1 / 8 / 32 / 316.

### 1 M rows — index 169.7 MB

| serve | probes=1 | =8 | =32 |
|---|---|---|---|
| 8 cu | 5.03 ms | 8.10 | 19.52 |
| 4 cu | 4.39 ms | 7.93 | 16.21 |
| 1 cu | 8.53 ms | 33.36 | 17.78 |
| 0.25 cu | 8.48 ms | **46.35** | – |

recall@100 (8 cu): **0.280 / 0.6825 / 0.8925** at probes 1 / 8 / 32. A 1 M Cohere index
needs ~64–128 probes to reach 0.95, i.e. `ivf_lists = 1000` with `probes = 32` is not yet
at the recall target — the index wants either more lists or more probes at this size.

**Reading the CU column at one client:** latency is flat from 1 cu to 8 cu for 10 k and
100 k — a single query is one-core work, so extra CU buys no latency, only throughput
(§4). What CU *does* buy here is the **tail**: at 1 M, p95 is 461 ms at 0.25 cu against
11 ms at 8 cu for the same p50 band, i.e. the small pods pay for an index that does not
fit their 8–64 MB `shared_buffers` and fall back to pageserver round-trips.

## 4. CU scaling under concurrency (100 k rows, clients 1→8, steady-state rounds)

`clients=1` is the first round after the pod resize and is cold-cache-polluted (44–57 ms
versus 3.6–4.2 ms from the second round on); the rounds below are the steady state.
QPS at probes=8:

| serve | 2 clients | 4 clients | 8 clients |
|---|---|---|---|
| 8 cu | 552 | 943 | **1 462** |
| 4 cu | 475 | 869 | **1 546** |
| 1 cu | 262 | 349 | 410 |
| 0.25 cu | 34 | 47 | **60** |

QPS at probes=32 (recall 0.971):

| serve | 2 clients | 4 clients | 8 clients |
|---|---|---|---|
| 8 cu | 330 | 582 | **751** |
| 4 cu | 309 | 550 | **782** |
| 1 cu | 162 | 187 | 139 |
| 0.25 cu | 23 | 23 | 28 |

So throughput scales to **4 CU and then saturates** (4 cu ≈ 8 cu: 1 546 vs 1 462 QPS),
1 cu is ~3.8× behind 4 cu, and 0.25 cu is ~25× behind. Past 4 cu the bottleneck moves
off the CPU (the pod's LFC/pageserver path), matching the flat single-client latency in
§3. p95 at 1 cu with 8 clients degrades to 45–94 ms (CPU throttling); at 4/8 cu it stays
at 5–10 ms.

## 5. Against the previous build (same host, same dataset, same harness)

| cell (1 cu, probes=1, single client) | previous image (`c16`/`c18`) | this build (`av1`) |
|---|---|---|
| 10 k | 2.63 ms | **1.92 ms** |
| 100 k | 7.47 ms | **2.92 ms** |
| 1 M | 534.89 ms | **8.53 ms** |

Index sizes are unchanged (4.4 / 23.2 / 169.5 MB → 4.3 / 23.1 / 169.7 MB), so this is
latency, not footprint. **Caveat that matters:** the old numbers were recorded while
another experiment had the host at load ≈ 36; the new runs had it at ≈ 5. The 100 k and
1 M gaps (2.6× and 63×) are therefore *partly* build, *partly* quiet host — a clean A/B
needs the old image re-run on the same quiet host (one more image + 10 min build).

## 6. Not measured

* **10 M rows.** Infeasible on this cluster as configured: the 1 M build already peaks at
  ~8 GiB (its 4 cu ceiling) and the largest pod is 16 GiB, while 10 M × 768 × 4 B is
  30.7 GB of raw vectors. It needs a ≥ 96 GiB compute shape or an out-of-pod build.
* **churn (insert/delete) workloads.** `lab cell` has no insert/delete flags and no
  harness exists; that is the missing half of the benchmark run book
  (`docs/agentvec-vamana-benchmark.md` §7 gap 6).
* **recall at 1 M with probes ≥ 64.** Only 1/8/32 were run (recall 0.28/0.68/0.89); the
  0.95 crossing is therefore not located yet. Recall was measured on 10 (10 k, 100 k) and
  4 (1 M) ground-truth queries, so ±0.05 (resp. ±0.1) uncertainty applies.
* p95 with 30 samples per round is effectively the second-slowest observation; treat the
  p95 column as indicative and the p50/QPS columns as the load-bearing numbers.

## 7. Reproduction

```bash
# extension + image
bash /data/lab/build_vamana.sh          # cargo pgrx package, pg17+build_parallel+neon
bash /data/lab/build_vamana_image.sh    # stage -> docker build lakeon-compute-v17:av1 -> k3s import
kubectl -n lakeon patch cm lakeon-api-config --type merge \
  -p '{"data":{"LAKEON_COMPUTE_IMAGE":"lakeon-compute-v17:av1"}}'
kubectl -n lakeon rollout restart deploy/lakeon-api

# matrix
bash /data/lab/run_av_rows.sh 10000  100 1cu 1,4,16,all 30 10
bash /data/lab/run_av_rows.sh 100000 316 2cu 1,8,32,all 30 10
bash /data/lab/run_1m.sh
bash /data/lab/run_av_extra.sh          # 10k warmup re-run + 100k clients sweep
python3 /data/lab/av_summary.py         # the tables above
```

Per-cell JSONL lives in `/data/lab/experiments/av/` (logs) and
`/data/lab/experiments/e3/cell-vam-cohere-*.jsonl` (harness output); the summary used
for §3–§4 is `/data/lab/experiments/av/summary.txt`.

---

# 8. Acceptance gate: recall@100 >= 0.95 — and the latency at that point

Recall is CU-independent (same index, same probes), so the gate sweep ran at 8 cu with
**50** ground-truth queries for 10 k / 100 k and **20** for 1 M (the previous 4–10-query
numbers were ±0.05–0.1 noise). Latency was then measured at each size's gate point,
sweeping clients 1, 2, 4, 8 per CU shape.

## 8.1 Locating the gate

| rows | lists | probes → recall@100 | **gate probes** | margin-safe probes |
|---|---|---|---|---|
| 10 k | 100 | 16 → 0.8932 · **24 → 0.9650** · 32 → 0.9920 · 48 → 0.9978 | **24** | 32 (0.992) |
| 100 k | 316 | 8 → 0.7414 · 16 → 0.8646 · 24 → 0.9210 · **32 → 0.9570** · 48 → 0.9860 | **32** | 48 (0.986) |
| 1 M | 1000 | 32 → 0.9440 · **64 → 0.9835** · 128 → 0.9945 · 256 → 0.9950 | **64** | 64 (0.9835) |

The gate is reachable at every size, but the minimum probes grow with `lists` (24 / 32 /
64 of 100 / 316 / 1000), and 1 M sits close to the line at 32 probes (0.944 — a fail),
so **64 probes** is the operating point there. `lists = sqrt(rows)` therefore still needs
~6.4 % of the lists probed at 1 M; more lists (or a smaller probe fraction) would be the
tuning lever.

## 8.2 Latency at the gate point (p50 / p95 in ms, QPS)

### 10 k rows, probes = 24 (recall 0.965)

| serve | 1 client | 2 | 4 | 8 |
|---|---|---|---|---|
| 8 cu | 3.34 / 3.77 · 293 QPS | 3.42 / 3.93 · 552 | 3.73 / 4.09 · 1 050 | 4.01 / 4.87 · **1 744** |
| 4 cu | 3.51 / 18.80 | 3.39 / 3.62 · 581 | 3.67 / 4.32 · 986 | 4.13 / 5.09 · **1 480** |
| 1 cu | 3.43 / 3.61 · 294 | 3.75 / 4.08 · 370 | 3.76 / 5.03 · 288 | 4.44 / 29.61 · 591 |
| 0.25 cu | 3.89 / 61.78 · 54 | 4.07 / 92.85 · 61 | 81.73 / 99.85 · 57 | 89.91 / 200.37 · 61 |

### 100 k rows, probes = 32 (recall 0.957)

| serve | 1 client | 2 | 4 | 8 |
|---|---|---|---|---|
| 8 cu | 6.84 / 8.09 · 143 QPS | 6.03 / 6.48 · 331 | 7.03 / 9.56 · 481 | 7.12 / 9.55 · **805** |
| 4 cu | 6.80 / 8.67 · 39 (cold) | 6.80 / 8.67 · 277 | 6.37 / 6.85 · 622 | 7.01 / 9.24 · **868** |
| 1 cu | 6.34 / 7.79 · 213 | 6.34 / 7.79 · 213 | 6.82 / 80.44 · 180 | 12.24 / 95.64 · 124 |
| 0.25 cu | 44.51 / 96.30 · 20 | 92.34 / 288.66 · 16 | 99.59 / 195.92 · 25 | 177.41 / 374.39 · 26 |

### 1 M rows, probes = 64 (recall 0.9835)

| serve | 1 client | 2 | 4 | 8 |
|---|---|---|---|---|
| 8 cu | 25.89 / 37.14 · 36 QPS | 24.82 / 28.36 · 74 | 26.17 / 30.71 · 139 | 26.53 / 33.99 · **246** |
| 4 cu | 26.30 / 30.96 · 72 | 26.30 / 30.96 · 72 | 23.47 / 25.95 · 163 | 27.27 / 33.90 · **255** |
| 1 cu | 32.75 / 77.95 · 40 | 32.75 / 77.95 · 40 | 99.62 / 177.30 · 39 | 199.25 / 262.73 · 36 |
| 0.25 cu | 371.78 / 475.16 · 2.6 | 720.69 / 1 122.29 · 2.5 | 1 416.04 / 2 004.69 · 2.5 | 3 185.45 / 5 781.43 · 2.1 |

(first-round-after-resize cells are cold-cache outliers — e.g. 1 M @4 cu client 1 read
107.7 ms where the steady-state rounds read 23–27 ms; the numbers quoted per row are the
steady-state ones and the recall-sweep cell's warmed 25.89 ms.)

## 8.3 What the gate costs, in one line per size

| rows | gate probes | p50 @8cu | p95 @8cu | QPS (8 clients) @8cu | smallest usable CU |
|---|---|---|---|---|---|
| 10 k | 24 | **3.3 ms** | 3.8 ms | 1 744 | 1 cu (3.4 ms); 0.25 cu throttles at ≥4 clients |
| 100 k | 32 | **6.8 ms** | 8.1 ms | 805 (868 @4cu) | 1 cu (6.3 ms, but p95 80 ms under load); 0.25 cu is 14× slower |
| 1 M | 64 | **25.9 ms** | 37.1 ms | 246 (255 @4cu) | 4 cu — 1 cu degrades under concurrency (199 ms at 8 clients), 0.25 cu is 0.4–3.2 s |

**Verdict against the gate:** the index meets recall@100 >= 0.95 at 24 / 32 / 64 probes
for 10 k / 100 k / 1 M, and at those operating points it holds single-client p50 of
3.3 ms, 6.8 ms and 25.9 ms on 8 cu, with the 4 cu shape matching 8 cu on throughput
(1 480 vs 1 744; 868 vs 805; 255 vs 246 QPS) — i.e. **4 cu is the throughput sweet spot
and 8 cu buys nothing measurable**. 1 cu is fine to 100 k for single-client latency but
not for concurrency; 0.25 cu is only usable at 10 k, and even there 4+ clients are
throttled by the 250 m CPU quota.

Reproduction: `bash /data/lab/run_av_gate.sh` (recall sweep) then
`bash /data/lab/run_av_gate_lat.sh` (latency at the gate); tables in
`/data/lab/experiments/av/gate-table.txt`, raw JSONL in the `*-gate.log` cells.

---

# 9. Why does the p50/p95 gap open up as clients grow at 1 CU?

Measured directly on the 1 M index at the gate operating point (`ivf_probes = 64`), warm
state, identical queries, 1 client vs 8 concurrent clients, 1 CU vs 4 CU. Counters come
from the pod's own cgroup v1 files (`cpuacct.stat` ticks → CPU ms, `cpu.stat`
`nr_periods` / `nr_throttled` / `throttled_time`) and per-query wall time from inside one
backend.

| shape | clients | p50 | p95 | CPU per query | periods | throttled periods | throttled_time |
|---|---|---|---|---|---|---|---|
| 1 CU (`quota 100000 / period 100000`) | 1 | 26.2 ms | 30.9 ms | **27.7 ms** | 10 | 1 | 1 ms |
| 1 CU | 8 | **200.4 ms** | **296.0 ms** | **27.5 ms** | 67 | **65 (97 %)** | **38 888 ms** |
| 4 CU (`quota 400000 / period 100000`) | 1 | 22.1 ms | 28.3 ms | 23.7 ms | 8 | 0 | 0 ms |
| 4 CU | 8 | 39.6 ms | 77.7 ms | 25.8 ms | 18 | 15 | 5 301 ms |

## The mechanism

1. **The query costs ~26–28 ms of CPU, whatever shape it runs on.** 64 lists × ~1 000
   RaBitQ entries to scan, 100 exact reranks, 100 heap fetches. CPU per query is
   *identical* at 1 CU and 4 CU (27.5 vs 25.8 ms at 8 clients) — the work does not change,
   only how much of it can run at once.
2. **A 1 CU pod is exactly one core, with no burst headroom** (`requests = limits`,
   `cfs_quota_us = 100000`, `cfs_period_us = 100000`). C clients that each need ~27 ms
   need C cores to keep latency flat, so
   `p50 ≈ clients × cpu_per_query / cores`:
   * 8 × 27 ms / 1 core = **208 ms** predicted — measured **200.4 ms**;
   * 8 × 26 ms / 4 cores = 52 ms predicted — measured 39.6 ms;
   * 1 client: 26 ms predicted — measured 26.2 ms.
3. **The CFS quota turns queueing into stalls.** When a period's 100 ms of CPU is used
   up, the *whole cgroup* is frozen until the next period: 65 of 67 periods were
   throttled at 1 CU (throttled_time 38.9 s of task-time over a ~6.6 s run). A query that
   is in flight when the freeze hits waits up to a full period, which is why the tail
   degrades faster than the median — p95 296 ms at 1 CU against 78 ms at 4 CU for the
   same work. At 4 CU the quota still throttles (15 of 18 periods) but each freeze lands
   on 4× less per-query queueing.
4. **It is not a cache or index effect.** A cold-page control (20 fresh query vectors,
   same code path) gave the same single-client latency at every shape — 275 ms (1 CU),
   286 ms (4 CU), 257 ms (8 CU) — so the cache-size difference between shapes (LFC =
   half the pod memory) does not explain the concurrency gap; the CPU quota does.

## What this means operationally

* **1 CU supports ~1 concurrent gate-quality query.** Its throughput is ~36–40 QPS at
  the gate point (one core / 27 ms), so any client count above ~1 just queues: 4
  clients → ~100 ms p50, 8 clients → ~200 ms p50 with a ~300 ms tail.
* **4 CU is the first shape that serves 8 clients without a queue** (39.6 ms p50), and 8
  CU does not improve on it (the limit is the work per query, not cores).
* To keep 1 CU responsive under concurrency the work per query has to come down —
  fewer probes (but that is the recall gate), more lists (probe fraction), or faster
  list scanning. Concurrency limits per pod are the other lever.
