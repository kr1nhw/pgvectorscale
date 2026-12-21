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
