# Benchmark run book — agentvec v2 vs. the field (Cohere 768-d)

Companion to [`../.design/agentvec_vamana_write_path.md`](../.design/agentvec_vamana_write_path.md).
This is the experiment the v2 design has to win: index size and storage amplification,
latency, throughput, and peak memory, across pod shapes and dataset sizes, with and
without churn.

Hosts (fixed by the team):

| role | host | shape | what it is for |
|---|---|---|---|
| development / correctness | `root@116.204.102.142` (`pgvector-arm`) | 16 c, 60 GB | vanilla PostgreSQL 17.11 at `/data1/pg17`, cluster `/data1/pgdata` (port 5432, socket `/tmp`), built from `/data1/av-vamana`; `cargo pgrx test pg17` |
| benchmark | `root@119.3.235.35` (`bms-a9af`) | 48 c, 187 GB | datasets under `/data`, cgroup-based pod emulation, existing lab scripts under `/data/lab` |

## 1. Engines

| # | engine | build | notes |
|---|---|---|---|
| 1 | **pgvector `hnsw`** | `CREATE INDEX … USING hnsw (embedding vector_l2_ops) WITH (m=16, ef_construction=64)` | the reference ANN; `hnsw.ef_search` swept per recall point |
| 2 | **agentvec v1** | this branch's parent: `CREATE INDEX … USING agentvec` (hnswsq HOT + `ivfrq` + Vamana centroid router) | the current shipped behaviour; sealed HOT segments are converted by the maintenance worker |
| 3 | **agentvec v2** | vamana write path (this design) | not implemented yet — cells are placeholders until V1–V5 land |
| 4 | **Milvus** | `pymilvus` + Milvus standalone (docker compose); index `IVF_RQ` / `HNSW` equivalents | **not installed on the bench host** — provisioning is a prerequisite (§7) |
| 5 | **Lance / LanceDB** | `lancedb` python: `IVF_RQ` (1-bit) and `IVF_HNSW_RQ` | needs python ≥ 3.9 (`python3` on the host is 3.7.4) — provisioning prerequisite |

Recall is measured against exact ground truth at **top-100**, which is what the Cohere
release ships; every engine is reported at fixed recall targets (0.90 / 0.95) rather than
at a fixed `ef`, so latency comparisons are honest.

## 2. Data

Source on the bench host:

```
/data/datasets/cohere_large_10m/fbin/base.fbin      30 720 000 008 B = 8 + 10 000 000 × 768 × 4
/data/datasets/cohere_large_10m/fbin/queries.fbin    3 072 008 B    = 8 + 1 000 × 768 × 4
/data/datasets/cohere_large_10m/gt/gt_100.fbin         800 008 B    = 8 + 1 000 × 100 × 8  (int64 ids)
```

Sizes 10 k / 100 k / 1 M are **prefixes** of the 10 M base. A prefix's true 100-NN set is
*not* the 10 M ground truth, so ground truth must be recomputed per size:

* 10 k / 100 k: brute force in numpy (1000 × n × 768 flops is a second-scale job);
* 1 M: chunked matmul as in `.design/neon/bench/lance_bench_1m.py`;
* 10 M: reuse `gt_100.fbin` (verify a sample of 20 queries against exact search — this
  also validates the loader).

Queries: all 1000 (report the first 100 as "short" and all 1000 as "full"); latency
percentiles use all 1000.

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

Cgroup-enforced, reusing the host's existing lab mechanism
(`/data/lab/rss*.sh`, `memsweep*.sh`, cgroup path file `/data/lab/cgroup.path`):

| CU | vCPU | memory |
|---|---|---|
| 0.25 | 0.25 | 512 MiB |
| 1 | 1 | 2 GiB |
| 4 | 4 | 8 GiB |
| 8 | 8 | 16 GiB |

`shared_buffers` per shape: 128 MiB / 256 MiB / 1 GiB / 2 GiB (documented, fixed per
shape, and the v2 trigger budget is derived from it — that is the point of measuring
`0.25 → 8`). `max_connections` fixed at 20; query concurrency is 1, 4, 8, 16 threads.

Peak memory is read from the cgroup (`memory.peak`, `memory.current`) plus per-backend
`/proc/<pid>/smaps_rollup` (`Anonymous`, which is what actually OOMs) — record both,
because they answer different questions (pod vs. backend).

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

## 6. Run order (cheapest information first)

1. **Correctness gate** (dev host): `cargo pgrx test pg17` on the branch, plus the
   design's crash-injection tests (V4/V6).
2. **Sanity slice**: 10 k and 100 k, `static` + `churn-75`, at 1 CU, all five engines.
   This catches loader/index-parameter mistakes before any long run.
3. **Size sweep** at 1 CU: 10 k → 100 k → 1 M → 10 M, `static`, pgvector and agentvec v1
   (v2 when it lands). This is where build times are measured, and it sets the schedule.
4. **Pod sweep** at 1 M: 0.25 / 1 / 4 / 8 CU, `static` + `churn-75`.
5. **Churn sweep** at 1 M, 4 CU: `churn-50/75/90`.
6. **Corner runs**: 10 M × {0.25, 1, 4, 8} CU × {static, churn-75} for the engines that
   survive step 3. Failures (OOM at 0.25 CU) are results: record the OOM, the phase it
   happened in, and the peak memory reached.
7. **Repetition**: 3 runs for every cell that feeds a headline number (best-of-3 for
   latency, median for throughput).

## 7. Prerequisites / gaps

| item | state | action |
|---|---|---|
| Cohere 10M + queries + gt on the bench host | present | verify loader against the gt sample |
| prefix subsets + per-size ground truth | absent | generate once, store under `/data/datasets/cohere_subsets/` |
| PostgreSQL with `vectorscale` (v1 and v2) on the bench host | source trees exist under `/data`, builds must be made per branch | build both, keep separate `pkglibdir` installs or swap per run |
| pgvector `hnsw` | present (extension in the cluster) | — |
| Milvus | **absent** | docker compose standalone; record version |
| Lance / LanceDB | **absent** (python 3.7.4 too old) | install python ≥ 3.10 env (uv/conda) with `lancedb`, `pyarrow`, `numpy` |
| cgroup emulation | present (`/data/lab`) | reuse; pin the exact limit files in the run book |
| harness code | `bench/agentvec-insert/` (pg insert), `.design/neon/bench/lance_bench_1m.py`, `.design/neon/bench/build_indexes.sh` | extend into one driver that emits the JSON line of §5 |

Estimated cost (to be refined once step 3 measures real build times): the 10 M × 4 pod
shapes × 2 workloads corner dominates; everything at ≤ 1 M is hours, 10 M is a day-scale
job, and the full matrix including Milvus/Lance is **2–3 machine-days** on the bench host
plus repeated runs. The run book is ordered so that steps 2–5 already answer the design
question ("does v2 beat v1 and pgvector, and at which pod shape does v1 fall over")
without waiting for the 10 M corner.
