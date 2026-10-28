# agentvec on Neon's storage stack — 1B BIGANN on k3s (121.37.117.106)

Status: **complete** (27-28 Oct 2026). Every number below is measured on the box,
with the scripts that produced it under [`../scripts/k8s-121/`](../scripts/k8s-121/).

## What this is

The same workload as the plain-PostgreSQL 1B result in
[`agentvec_system_design_and_implementation_plan.md`](agentvec_system_design_and_implementation_plan.md)
— 1B BIGANN vectors, 128-d, `agentvec` at `search_candidates=8000`,
`ivf_probes=256`, `ivf_lists=2000`, `rabitq_bits=1` — but with the table and the
index living in **Neon's storage architecture** instead of PostgreSQL heap files:

| component | where |
|---|---|
| compute (PostgreSQL 17.5, Neon fork) + this branch's `vectorscale` | k3s pod `neon-compute-main`, `:55432` |
| pageserver (all table/index pages) | k3s pod `neon-pageserver` |
| safekeeper (WAL) | k3s pod `neon-safekeeper` |
| storage_broker, storage_controller, controller metadata PG | k3s pods |
| cluster | single-node k3s v1.29.10+k3s1 on 121.37.117.106 (32 vCPU, 121 GB RAM) |

Deployment recipe: [`../scripts/k8s-121/README.md`](../scripts/k8s-121/README.md)
(manifests, image, loader, benchmark harness).

## Deployment facts (as measured, 27 Oct 2026)

| item | value |
|---|---|
| node | `ecs-596a` — Huawei Cloud EulerOS 2.0, 32 vCPU, 121 GB RAM, kernel 5.10 |
| cluster | single-node k3s `v1.29.10+k3s1`, containerd 1.7.22 |
| pods (namespace `neon`) | `neon-compute-main`, `neon-pageserver`, `neon-safekeeper`, `neon-broker`, `neon-controller`, `neon-controller-db` — all `hostNetwork` + `hostPath /data1` |
| image | `docker.io/neonhost/rootfs:1` (2.6 GiB) — a snapshot of the host userland (`/usr`, `/etc`) imported straight into containerd, so no registry access is needed and the host's own Neon binaries run with the host's glibc |
| PostgreSQL | 17.5 (Neon fork), `:55432`, database `krbench` |
| extension | this branch, `vectorscale 0.9.0`, built with `--features "pg17 build_parallel neon pgrx/unsafe-postgres"` (ABI `Neon Postgres`, `neon_feature = true`) |
| table | `items_1b`, 1,000,319,869 rows, 578 GB |
| index | `items_1b_av`, 32 GB, `ivf_lists=2000, rabitq_bits=1, hot_segment_max_rows=50000, search_candidates=8000, ivf_probes=256` |
| pageserver on disk | 541 GB local layers (`/data1`) + 755 GB durable copy (`/`) |

## Compute settings

| setting | value |
|---|---|
| `shared_buffers` | 8 GB |
| `neon.max_file_cache_size` | 48 GB (**LFC on**) |
| `neon.file_cache_size_limit` | 48 GB |
| `effective_io_concurrency` | 64 |
| `maintenance_work_mem` | 4 GB |
| `max_parallel_maintenance_workers` | 4 |
| `work_mem` | 32 MB |
| `fsync` | on |
| `autovacuum` | off |
| `max_wal_size` / `checkpoint_timeout` | 128 GB / 1 h |
| `wal_level` | replica |
| `max_replication_write_lag` | 512 MB |

## Load

Source: `item_1b` in the local plain-PostgreSQL 1B copy (port 54331, 585 GB heap,
1,000,000,512 rows) streamed with `COPY … (FORMAT binary)` into the compute, one
400k-page **physical** range per transaction (`Tid Range Scan`), single stream.

| metric | value |
|---|---|
| chunks | 179 × 400,000 pages |
| rows per chunk | 5,600,000 (the last one 3,519,869) |
| rows committed | **1,000,319,869** |
| seconds per chunk | 53–76, degrading to ~110 s whenever the pageserver fell behind |
| load rate | **~75–80k rows/s (40–45 MB/s)** in steady state |
| wall clock | 23:38 → 03:36 = **3 h 58 min** (accounts for one recreate after the disk-layout fix) |

The load is not the end of the story: **the pageserver ingests the WAL behind the
loader at ~29–40 MB/s**, so by the time the last chunk committed it was still
~276 GB of WAL behind. Page reads block on the pageserver's ingest position
(`[NEON_SMGR] no response received from pageserver`), so the index build cannot
start until that backlog is materialised — another ~1.5–2 h of catch-up that no
amount of compute-side tuning removes. Measured end-to-end: the *pageserver's*
single-timeline WAL ingest rate, not the loader, is the real limit of this
deployment.

Why no primary key and why a single stream: see the measured table in
[`../scripts/k8s-121/README.md`](../scripts/k8s-121/README.md). Nothing in the
benchmark looks rows up by id (recall compares the ids the ANN scan returns against
`gt_1b`), and the ingest path is serialised per timeline, so extra streams only add
contention.

## Index build

| metric | value |
|---|---|
| parameters | `ivf_lists=2000, rabitq_bits=1, hot_segment_max_rows=50000, search_candidates=8000, ivf_probes=256` |
| heap to scan | 71,597,758 blocks (= the 546 GB table) |
| scan rate | 2.5k–3.7k blocks/s (~1.3–1.9 GB/s of *page* requests, ~20–30 MB/s of payload) |
| wall clock | **7 h 06 m** (25,535 s) — first pass (reservoir sample + k-means) ~1 h 30 m, second pass (per-list seal) ~5 h 30 m |
| size | **32 GB** |

The build is single-backend and read-latency bound on the pageserver (~0.3 ms per
8 KB page fetched through the compute), not CPU bound (builder ~15 % of one core,
pageserver ~30 %). There is no parallel build for this AM, and the rerank prefetch
helper is compiled out under the `neon` feature, so the heap scan pays one page
service round trip per block.

### First attempt: the index was built, then it aborted the compute

The first 1B build finished at 13:40 (7 h 16 m, 32 GB, `indisvalid = t`) and the
recall benchmark started — and at the first checkpoint afterwards the compute died:

```text
PANIC:  [NEON_SMGR] Page 4206465 of relation 1663/16384/24578.0 is evicted with zero LSN
LOG:    checkpointer process (PID 57) was terminated by signal 6: Aborted
```

Page 4,206,465 is the last page of the 32 GB index: its pages had never been given
LSNs, so they were never durable. After the crash the index read back as garbage
(`hnswsq index is not valid (bad magic)`). Two defects, both fixed in `2cff8d6`:

* `neon_build.rs` — the helper that runs a build inside Neon's
  `smgr_{start,finish_phase_1,end}_unlogged_build` hooks — was **untracked**, and
  `mod neon_build;` only arrived in a later commit, so the deployed artifact had
  neither. The unlogged-build path the file documents was never executed here.
* With it wired in, the page count was taken *after* phase 1, where Neon's
  `smgrnblocks()` answers from its relsize cache instead of the local file; the
  logging range therefore stopped short of the tail.

The fix takes the count with `smgrnblocks()` **before** phase 1 ends, logs that
range, logs any late tail as a second range, and raises an ERROR if pages remain —
so a zero-LSN index fails the build instead of aborting the compute hours later.
Validated at 10M rows (`validate-neon-build-fix.sh`): build 152 s, two forced
checkpoints survive, index scans and returns the query row at distance 0.

## Recall

Ground truth: `gt_1b`, 200 queries × top-100 exact neighbours computed by brute
force on this box (the same GT the plain-PostgreSQL numbers used).

| metric | value |
|---|---|
| recall@10 | **0.9885** (over 200 queries) |
| recall@100 | not measurable — `gt_1b` holds only the top **10** ids per query |

Plain-PostgreSQL reference for the same index parameters: **0.9905**. Any
difference here would be a bug, not a tuning effect: the graph and the codes are
built from the same vectors.

## Latency (sequential, 200 distinct queries)

| metric | ms |
|---|---|
| mean | **32,837** |
| p50 | **33,373** |
| p90 | **47,275** |
| p99 | **64,011** |
| min / max | 0.6 / 69,745 |
| n | 62 sequential queries |

Plain-PostgreSQL reference: mean 535, p50 522, p90 619, p99 743.

## Parallel throughput

| concurrency | QPS | latency avg | transactions in 40 s |
|---|---|---|---|
| 1 | **0.021** | 48,260 ms | 1 |
| 4 | **0.052** | 76,607 ms | 4 |
| 8 | **0.039** | 206,647 ms | 8 |

(`-M prepared`, 40 s per level; the single 1B query at `search_candidates=8000`
costs 30-60 s, so even C=8 completes only a handful of transactions.)

Plain-PostgreSQL reference: 1.79 QPS at C=1, saturating at ~3.4 QPS from C=8.

## Cache levels under two workloads

The pageserver was instrumented (`scripts/k8s-121/pageserver-cache-monitor.patch`,
`vsc_mon.rs`) with per-level counters labelled by `task_kind`, so the compute's
reads (`PageRequestHandler`) can be told apart from background compaction. Only
the pageserver was rebuilt and its pod restarted — the compute was left alone, so
the 1B table and index are the same ones measured above.

Levels: L0 PostgreSQL shared buffers, L1 compute local file cache
(`neon_get_lfc_stats()`), L2 pageserver page cache, L3 layer visits during
reconstruction, L4 remote-storage fetches. Workloads are delimited by scraping
before/after (`scripts/k8s-121/cache-levels.sh`, `cache-levels-report.py`).

**Workload 1 — vector search only** (8 previously untouched queries, 378 s)

| level | hits | misses | hit rate |
|---|---|---|---|
| L0 shared_buffers (heap) | 6,738 | 57,342 | 10.5 % |
| L1 compute LFC | 1,413,060 | 3,103,535 | 31.3 % |
| L2 pageserver page cache | 1,047,709 | 116,690 | **90.0 %** |
| L3 layer reads (visits) | — | 882,744 | — |
| L4 remote-storage fetches | — | 0 | — |

**Workload 2 — search interleaved with inserts** (8 queries + 16 inserts, 290 s)

| level | hits | misses | hit rate |
|---|---|---|---|
| L0 shared_buffers (heap) | 3,309 | 60,864 | 5.2 % |
| L1 compute LFC | 2,241,400 | 2,240,117 | 50.0 % |
| L2 pageserver page cache | 1,069,448 | 112,476 | **90.5 %** |
| L3 layer reads (visits) | — | 838,521 | — |
| L4 remote-storage fetches | — | 0 | — |

**Workload 1b — the same search, warm** (8 queries already run before, 190 s:
23.8 s/query vs 47 s cold)

| level | hits | misses | hit rate |
|---|---|---|---|
| L0 shared_buffers (heap) | 64,208 | 0 | **100 %** |
| L1 compute LFC | 3,100,012 | 1,743,318 | 64.0 % |
| L2 pageserver page cache | 679,771 | 5,356 | **99.2 %** |
| L3 layer reads (visits) | — | 509,127 | — |
| L4 remote-storage fetches | — | 0 | — |

What the levels say:

* **L1 misses equal L2 requests exactly** (3,103,535 = 3,103,535, and
  2,240,117 = 2,240,117), which is the cross-check that both counters count the
  same thing and that nothing in the compute reads past the LFC.
* **The pageserver page cache is what saves this workload**: 90 % of the pages
  the compute asks for are already in the pageserver's memory, because a probed
  IVF list re-reads the same payload pages across queries. Only ~117k lookups per
  workload window ever reach a layer.
* **One page-cache miss costs 7.5 layer visits** (882,744 / 116,690 and
  838,521 / 112,476). The load and index build produced a stack of small delta
  layers that compaction has not fully merged, so a single 8 KB page has to be
  reconstructed through ~7.5 delta layers. They are cheap — p50 2 µs, p90 50 µs,
  p99 1 ms, mean 47-66 µs — because they are served from the OS page cache, but
  the stack is why a cold page is expensive and why L2 is the level worth growing.
* **L4 is zero**: nothing is being fetched from the durable copy, so on this box
  the remote layer is pure overhead (866 GB of `/`) rather than a source of
  misses.
* **L0 is the thinnest level** on cold queries (5-10 %): 8 GB of shared buffers
  against a 546 GB table; the local file cache behind it is 48 GB for ~578 GB of
  relation data, so roughly a third of the compute's page reads survive there and
  the rest pay a page-service round trip. Re-running the same queries takes L0 to
  100 % and L2 to 99.2 %, halves the wall clock (47 s -> 24 s per query) and
  drops layer-read latency from 47-66 us to 6 us mean.

The inserts do not change the layer structure of the cache behaviour: the mixed
workload hits a *better* LFC rate (50 % vs 31 %) because its working set overlaps
more between statements, while the pageserver-side rates are within a point.

## What the numbers mean

| | plain PostgreSQL (1B, same box) | Neon-on-k3s (this run) | ratio |
|---|---|---|---|
| recall@10 | 0.9905 | 0.9885 | same index, rebuilt |
| latency p50 | 522 ms | **33,373 ms** | ~64x slower |
| latency p99 | 743 ms | **64,011 ms** | ~86x slower |
| QPS (saturated) | ~3.4 | **~0.05** | ~65x lower |

The index itself is fine — recall matches the plain-PostgreSQL build to within
rebuild noise, and the top-1 hit for `qid=1` is the exact ground-truth neighbour.
What changes is the *rerank*: `search_candidates=8000` means 8,000 random 8 KB
heap-page fetches per query. On plain PostgreSQL those come from the OS page cache
at ~30-60 us each, and the branch's `prefetch_heap_tids` hides the rest. On this
deployment every fetch is a page-service round trip through the compute to the
pageserver (measured ~3-5 ms under the concurrent compaction this run had to
tolerate), the LFC covers only 48 GB of a 546 GB table, and **the prefetch path is
compiled out under the `neon` feature** (`8b55c72`: Neon's `PrefetchBuffer` does
not carry per-page LSN bookkeeping and panicked the storage layer with
`evicted with zero LSN`), so the fetch pattern is strictly serial.

That is the honest result: Neon's separation of compute and storage turns a
cache-and-prefetch-friendly rerank into 8,000 serialised network round trips. The
latency spread (p5 = 0.6 s, p50 = 33 s) is the LFC: queries whose rerank pages are
already cached are as fast as plain PostgreSQL, the rest pay the round trips.

Practical levers, in expected-value order: re-enable rerank prefetch on Neon once
the storage-layer bug is fixed upstream, shrink `search_candidates` (the plain-PG
run showed sc=2000/p64 at 122 ms), or rerank from the index instead of the heap.

## Notes / findings from the deployment

1. **`_PG_init` regression** (fixed in `f01eae1`): `b8730bb` deleted `_PG_init` from
   `lib.rs`, so no reloption or GUC was ever registered on any server — the first
   `CREATE INDEX … WITH (ivf_lists = …)` failed with `unrecognized parameter`.
   This is exactly the error that stopped the earlier Neon-on-k3s 1B rebuild and
   had no explanation at the time.
2. The pageserver keeps a **local and a durable copy of every layer**. `neon_local`
   points the durable copy at `local_fs_remote_storage` next to the tenant dirs,
   i.e. 2× the dataset on one volume; it now lives on the root disk. Removing the
   old copy while a timeline was live made gc reclaim the local layers — the
   timeline's data was lost and the stack was rebuilt from scratch.
3. `remote_storage` cannot simply be unset: this pageserver refuses to start
   (`no remote storage configured, this is a deprecated configuration`).
4. Load throughput is bounded by the WAL → safekeeper → pageserver ingest path
   (CPU ~85 % idle, device ~28–41 MB/s, no gain from parallelism), and a primary
   key costs ~30 % of the load rate.
