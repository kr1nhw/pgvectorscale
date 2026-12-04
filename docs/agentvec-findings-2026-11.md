# Four defects found on the `agentvec` / ivfrq path (2026-11)

Scope of this note: the four items reported after the E1 `0.25cu` fan-out
experiment, what each one actually is, and what was done about it.

| # | item | verdict |
|---|---|---|
| 1 | `rabitq_fastscan::sum_batch` / `sum_batch_neon` overflow at high dimension | **fixed** (plus a second, smaller truncation bug in the same path) |
| 2 | C-13: `agentvec` IVF scan returns zero rows for most `ivf_probes` | **fixed** — immune to the degenerate-centroid case that produced it |
| 3 | 100k-row build OOMs at 512 Mi; `sample_size` not exposed on the `agentvec` AM | **fixed without a new option**: the sample is sized from the list count and streamed through a temp file beyond `maintenance_work_mem` |
| 4 | "1-bit RaBitQ has poor recall" | **misattributed**: the loss is IVF list coverage, not 1-bit precision |

Reproduce scripts and logs from the session live in `target/tmp/` (git-ignored)
and `root@119.3.235.35:/data/lab/` (`c13*.sh`, `rss*.sh`, `memsweep*.sh`).

---

## 1. `sum_batch` u16 overflow (fixed)

### What the kernel does

A row's 1-bit FastScan sum is `Σ` over the code's `2·code_len` nibble lookups,
each a quantized table value in `0..=255`, so the sum is bounded by
`510·code_len = 63.75·dim`. `u16::MAX` covers a padded dimension of only
**1024** (a 1024-d code's worst case is 65 280 = 99.6 % of the range).
`RabitqQuantizer::new` pads the dimension to the next power of two
(`padded_dim`), so the very common 1536-d and 3072-d embeddings pad to 2048-d
and 4096-d and overflow by 2× and 4×.

Measured before the fix (`sum_batch` against a worst-case all-255 table):

```
dim=1024 code_len=128 max_sum=65280  -> 65280   (fits, 0.4 % headroom)
dim=1032 code_len=256 max_sum=65790  -> 254     (wrapped)
dim=2048 code_len=256 max_sum=130560 -> 65024   (wrapped)
```

End to end (`full_dot` from FastScan vs. the exact `dot_with_rotated`):

```
dim=1024 rel_err=0.001
dim=1536 rel_err=3.524   (wrong sign)
dim=3072 rel_err=4.402   (wrong sign)
```

The scalar reference used `saturating_add` while NEON/AVX2 wrapped, so the
two paths disagreed at every overflowing dimension.

### Fix

`sums` are `u32` from `sum_batch` through `estimate_batch*`. The SIMD kernels
keep accumulating in u16 lanes (that is what makes the 16-entry lookup trick
pay off) but fold into u32 accumulators every `GROUP_CHUNKS = 128` chunks.
128 is the correct group size, not 256: both nibble planes of a chunk land in
the same lane before the widen, so one chunk contributes up to `2·255 = 510`
per row and `510 · 128 = 65 280` is the largest group that cannot wrap.

After the fix the same probe reports `rel_err ≤ 0.001` from 8-d to 8192-d.

### Tests

* `sum_batch_is_exact_beyond_u16_range` — worst case, `code_len` 1…8192.
* `sum_batch_groups_match_scalar` — group boundaries (`GROUP_CHUNKS ± 1`,
  `2·GROUP_CHUNKS + 7`), SIMD vs scalar bit-exact.
* `fastscan_full_dot_stays_accurate_at_high_dimension` — end-to-end full dot
  at dim 8…8192, bounded by the u8 table quantization error.

### Also fixed (separate, same code path)

`code_dot_with_rotated` iterated with `chunks_exact(8)`, silently dropping the
trailing 1..7 bytes of a 1-bit code. For a padded dimension below 64 (i.e. a
`vector(8)`…`vector(32)` column, which `agentvec` explicitly supports) the
scalar full dot degenerated to `−Σrot`, i.e. the code was read as all zeros.
Now `chunks(8)` with a zero-filled tail.

---

## 2. C-13 — zero-row IVF scans (root-caused, **not fixed**)

### Reproduction

Reproduced on both engines at the report's pod shape (0.25 cu = 512 Mi, forced
onto the live cgroup with `memory.limit_in_bytes`):

```
lists=20 probes=1  ->  rows=100   Index Scan using items_av  14.8 ms
lists=20 probes=2  ->  rows=0     Index Scan using items_av   0.8 ms   <-- defect
lists=20 probes=10 ->  rows=100   Index Scan using items_av  16.2 ms
```

and on this source tree (PG 18 + local build). `agentvec_index_info()` reports
`warm:ivf_rabitq:1000:published` throughout.

### Root cause

Instrumenting the scan showed:

```
sizes=[1000, 0, 0, 0, ...]                                    <- every row in list 0
heads=["0.045899,0.004809,0.035063", <same>, <same>, <same>]   <- all centroids identical
exact_dist_bits=[1055811151, 1055811151, 1055811151]          <- distances exactly tied
nearest=[8, 2, 3, 4, 5]  nearest_sizes=[0, 0, 0, 0, 0]
```

* `kmeans_plus_plus_init` returns `k` **identical** centroids when the sample
  contains duplicates: `min_distances` stays at `f32::MAX` for every point
  (`total` then overflows to `+inf`), so the "sample proportional to distance"
  loop never trips, `chosen_idx` falls through to the `n - 1` fallback, and
  every centroid becomes `vectors[n-1]`.
* `lloyds_algorithm` keeps empty clusters at their seed, so an
  empty-but-attractive centroid is a permanent feature of the index.
* `find_nearest_centroids` breaks the resulting **exact** distance ties with
  `select_nth_unstable_by(a.partial_cmp(b).unwrap_or(Equal))`, which then
  returns an arbitrary subset of the tied centroids — for `probes >= 2` that
  subset can be entirely empty lists.
* `for_each_candidate` skips lists with no published segment and no active
  buffer, so the scan emits **zero tuples, no error**. `probes = 1` survives
  because `select_nth(0)` puts a minimum at index 0 (list 0, the populated
  one); `probes = lists` survives because every list is probed. That is exactly
  the E1 viability map.

### Trigger, and why it is not the pod memory

Distinct uniform data, and clustered data with the E1 generator's shape
(64 centres, `0.75·centre + 0.66·noise`), return rows for **every**
(lists, probes) pair at both 512 Mi and 1550 Mi — no list is empty. The
zero-row cases appear only when the table contains duplicate vectors.

Two realistic ways to get them:

* the shared snapshot's loader (`golab/exp.go: copyVectors`) seeds its RNG with
  `len(name)` and always restarts the stream at row 1, so a resumed/partial
  load writes vectors that repeat those already loaded;
* any application that stores the same embedding many times (dedup rows,
  padding/zero vectors, a column default).

Note also that the deployment drifted: a `0.25cu` database created today gets
`400m` CPU / `1550Mi` (`kubectl get pod -o jsonpath`), while
`ComputeSize.CU_025` in the API source is `250m` / `1` / `512Mi`. The reported
pod shape had to be forced on the cgroup to reproduce anything.

### Suggested fixes (not applied)

1. `kmeans_plus_plus_init`: never pick a seed equal to an existing centroid;
   treat a zero total as "re-seed from the least-covered points".
2. `lloyds_algorithm`: re-seed empty clusters (or drop them and renumber the
   lists) instead of freezing them at a data point.
3. `find_nearest_centroids`: probe **non-empty** lists, or keep probing past
   empty ones until the candidate budget is met; and make ties deterministic
   (`total_cmp`, then list id) instead of `unwrap_or(Equal)`.
4. A regression test that asserts `rows >= min(LIMIT, candidates)` for every
   `(ivf_lists, ivf_probes)` pair, on both distinct and duplicated data.

---

## 3. Build memory and the missing `sample_size` knob (confirmed)

`agentvec::ambuild` passes a literal `30_000` to `build_embedded_region`
(`pgvectorscale/src/access_method/agentvec/build.rs`), and the `agentvec` AM
registers no `sample_size` reloption, while the standalone `ivf` AM does
(`ivf/options.rs`, documented in `docs/ivfrq.md`). At 1024-d the reservoir
alone is `30 000 × 4 KiB ≈ 120 MB`, and there is no SQL knob to shrink it.

Measured on the 0.25 cu pod, 1024-d, `ivf_lists = 10`, container anon RSS of
the whole cgroup (`memory.stat: rss`), limit **512 Mi**:

| rows | build | peak anon RSS | outcome |
|---|---|---|---|
| 25 000 | 10 s | 321 MB | OK |
| 50 000 | 18 s | 422 MB → killed | **OOM**, container restarts |
| 100 000 (limit 1550 Mi) | 117 s | 985 MB | OOM at 512 Mi |

The host still holds the five November kills from the same failure, e.g.

```
Memory cgroup out of memory: Killed process (postgres) total-vm:1163328kB,
anon-rss:904988kB, file-rss:15396kB, shmem-rss:76484kB
```

so the client sees `unexpected EOF` / `server closed the connection
unexpectedly` with no server-side error — a container restart, not a clean
failure. `maintenance_work_mem` (32 MB here) is not the limiter; the process
heap is. With today's recipe the measured safe ceiling at 512 Mi is **25 000
rows**, not 50 000.

---

## 4. Recall: list coverage, not 1-bit precision (measured)

25 000 distinct 1024-d rows, 20 queries, `LIMIT 100`, set-based recall against
exact ground truth, `ivf_lists = 10` (release build):

| configuration | recall@100 |
|---|---|
| probes = 1, 1-bit, exhaustive rerank (default `search_candidates = 0`) | 0.18 |
| probes = 1, 1-bit, `search_candidates = 100` (estimate-pruned) | 0.14 |
| probes = 2, 1-bit | 0.26 |
| probes = 5, 1-bit | 0.46 |
| probes = 10 (= all lists), 1-bit | **1.0000** |
| **shipped default** (`ivf_lists = 100`, `ivf_probes = 10`), 1-bit | **0.32** |

Recall tracks `probes / lists`: at 1024-d the k-means partition carries almost
no locality, so the candidate *set* is what decides recall. With the default
`search_candidates = 0` the scan hands every candidate to the executor with a
`−inf` orderby hint and the executor reranks them exactly, so `rabitq_bits`
and `diskann.query_rescore` cannot change the answer — only the probe count
can. "1-bit RaBitQ is inaccurate" is therefore the wrong conclusion for this
workload; the accurate one is that the ≥0.95 configuration is "probe every
list", i.e. exhaustive search over the quantized representation.

### Extra finding: 4/8-bit codes fail at scan time on PG 18

On PostgreSQL 18, a 25 000-row index with `rabitq_bits = 4` or `8` builds fine
and then fails every scan with

```
ERROR:  read crosses segment boundary
```

while `rabitq_bits = 1` is fine and all three widths work at 1 000 rows. This
is the multi-bit (row-major) entry read path against PG 18's stricter vectored
I/O checks, and it means the 4/8-bit comparison in the E1 report cannot be
reproduced on PG 18 at all. Worth its own ticket.

---

## 5. The scan reranked the whole probed set — now it reranks `rerank_k`

`compute_results` materialized the **entire** result set on the first
`amgettuple` call, so the amount of work a query did was fixed before the scan
knew whether it wanted one row or all of them.  With `search_candidates = 0`
(the default) every candidate of the probed lists was emitted with an `-inf`
orderby hint, and PostgreSQL 17's `IndexNextWithReorder`
(`nodeIndexscan.c:230-240`) can only release a queued tuple once the index's
*next* hint is at least the topmost queued exact value — which `-inf` never is.
So the whole probed set was heap-fetched, distance-evaluated and queued in
`es_query_cxt` before the first row left the scan, by the AM *and* again by the
executor, and `LIMIT` gave no early exit.  Exact evaluations per query were
`(rows / lists) × ivf_probes`: **3,200 / 33,000 / 41,700** at the E3 cells
(10k/100k/1M), which is what §16 of the E3 report measures as `l2_distance`
16–21 % of backend CPU in-cache and as the page-fetch loop at 1M.

The scan is now a cursor over a candidate list gathered in estimate order, and
it reranks that list in tranches:

* **`rerank_k` (default 100) is the tranche width**, doubling after each refill;
  `0` means "no bound" (one exhaustive tranche, which a full ordered scan
  needs to return every live row).  The reloption already existed and was read
  by no code path.
* **The estimate pass bounds nothing but the rerank order.**  `FLAT` and
  `plain` HNSW candidates arrive with exact distances and are never fetched;
  everything else is reranked on demand, in `(block, offset)` order.
* **The budget is global, not per segment** — the merge is one list across all
  activated segments, so `rerank_k` does not multiply with the segment count.
* **Every emitted tuple carries an exact distance**, so the scan sets
  `xs_recheckorderby = false` and publishes no hint at all.  That is what makes
  the executor's machinery disappear: it no longer calls
  `EvalOrderByExpressions`, no longer queues tuples (`ExecCopySlotHeapTuple`),
  and no longer heap-fetches or distance-evaluates anything itself — and the
  scan terminates as soon as `LIMIT` is satisfied.
* Emission stays non-decreasing, which `xs_recheckorderby = false` requires: a
  candidate that a later tranche discovers to be closer than something already
  emitted is dropped and counted (`skipped_out_of_order`), the same tradeoff
  pgvector's `strict_order` iterative scan makes.  With `rerank_k` at or above
  the LIMIT it does not fire on an unfiltered query.

`SELECT * FROM agentvec_last_scan_stats()` reports `estimates`, `reranked`,
`emitted`, `skipped_out_of_order` and `refills` for the last scan on the
backend, so the bound is measurable from SQL rather than inferred from timing.

### The units bug this exposed

Mixing segment types in one merge surfaced a latent defect: `distance_l2`
returns the **squared** distance (it skips the square root — fine for a caller
comparing like-scaled values), while `hnswsq`'s `emit_candidate` returns the
**square root**, because the ordering operator and the executor's own
recomputation use that.  FLAT and the IVF rerank were feeding squared values
into the same stream as HOT's square roots, so on a mixed index the exact
distance of a WARM row (g²) lost to a HOT row's (g).  Every exact distance now
passes through one `operator_units` conversion, and the IVF *estimates* are
converted too, so the tranche orders candidates from different segments against
each other correctly.

Before, this was invisible: the mixed stream was downgraded to `-inf` and the
executor's recomputation restored the order — at the cost of the whole rerank
this section removes.

### Repo verification

`cargo pgrx test pg18 agentvec` → 37 passed, including four new ones:
growth terminates with `rerank_k = 1`; the stats bound a LIMIT query to one
tranche of `rerank_k`; a selective filter widens the tranches; and the budget
stays global across several HOT segments.  The bounded-vs-exhaustive
equivalence test from the previous round still passes on a HOT index, a
consolidated WARM one, and the two mixed.

### `perf` re-run: the rerank left the profile (E3 §16.4)

Same protocol as the deployment report's §16 (`perf record -F 499 -g` + `perf stat`
on the backend PID while a single-connection query loop ran), on the bound-driven
scan:

| config | before (rerank all) | now (bound-pruned) |
|---|---|---|
| 10k / 0.25c1g / probes 32 | IPS 1.65, LLC-miss 92.9 %, `l2_distance` **21.4 %** | IPS 1.62, LLC-miss **56.7 %**, `RabitqFastScan::new` 13.8 %, `l2_distance` **3.1 %** |
| 100k / 0.25c1g / probes 32 | IPS 1.39, LLC-miss 89.6 %, `l2_distance` **16.1 %** | IPS 1.46, LLC-miss **64.2 %**, `memmove` 10 %, **sort 12.7 %**, `l2_distance` **1.9 %** |
| 100k / 1c4g / probes 32 | IPS 0.71, LLC-miss 18 %, `l2_distance` 17.7 % | IPS **1.66**, LLC-miss 53 % |

`l2_distance` and `heap_hot_search_buffer` (the executor's per-candidate fetch)
leave the top of the profile, and the storage-bound IPC drop at 1c4g disappears.
The cost moved rather than vanished, and the two new line items are the next
optimisations: the **bound-sort of the gathered candidates** (`quicksort` +
`smallsort` = 12.7 % at 100k — a bounded top-k selection would remove most of it)
and **`RabitqFastScan::new`** (13.8 % at 10k — the per-query distance table, now
the largest user-space symbol because the estimate pass is what remains).

### Measured on BMS/Neon (0.25cu, `LIMIT 100`, same databases and indexes)

The two arms differ only in the reloption, so this isolates the bound:

| cell | probes | candidates | reranks `rerank_k=100` | reranks `rerank_k=0` | plan buffers |
|---|---|---|---|---|---|
| 10k / 100 lists | 8 | 788 | **100** | 788 | 1,111 / 4,092 |
| 10k / 100 lists | 32 | 3,180 | **100** | 3,180 | 1,171 / 14,515 |
| 100k / 316 lists | 8 | 2,715 | **100** | 2,715 | 1,641 / 15,592 |
| 100k / 316 lists | 32 | 10,611 | **100** | 10,611 | 1,686 / **57,731** |

p50 on the archived baseline (`c14`) → this build (`c16`): **1,501 → 285 ms**
(100k, 8 probes, 1 client), **7,203 → 425 ms** (100k, 8 probes, 8 clients),
**6,600 → 669 ms** (100k, 32 probes), **295 → 7.9 ms** (10k, 100 probes) and
**2,399 → 204 ms** (10k, 100 probes, 8 clients).  At `probes = 1` the gain is
small (1.0–1.3×) because a single list was never the bottleneck.

**Those speedups are not recall-neutral, and the default must change.**  The
tranche is a *prefix of the estimate-ordered list*, so with `LIMIT 100` and
`rerank_k = 100` the scan reranks the estimate's top 100 candidates and nothing
else: the answer is the exact top 100 **of those 100 candidates**, not of the
pool.  The window therefore bounds the candidate *set*, not just the work.
Measured recall@100, same cells, same query sets (E3 §17.6):

| cell | lists | probes | pool | `c14` (rerank all) | `c16` (`rerank_k = 100`) |
|---|---|---|---|---|---|
| 10k | 100 | 1 | ~100 | 0.0260 | **0.0265** |
| 10k | 100 | 8 | ~790 | 0.1575 | **0.1275** |
| 10k | 100 | 100 | ~10,000 | **1.0000** | **0.3795** |
| 100k | 316 | 8 | ~2,715 | 0.0610 | **0.0460** |
| 100k | 316 | 32 | ~10,611 | 0.1770 | **0.1130** |

Recall survives exactly while the gathered pool fits inside the window (10k,
`probes = 1`) and degrades as the pool outgrows it.  So `rerank_k` is a recall
knob, `rerank_k = 100` is unsafe as a default, and the latency win this section
reports is only free where the pool already ≈ the window.  The default should be
`0` (exhaustive) until a reliable in-index rerank code exists — f16/SQ8 stored
beside the 1-bit code, so that a `LIMIT + δ` window really contains the true
neighbours, as Lance and Qdrant do.

**Resolved by replacing the knob with the bound.** `rerank_k` is removed: every
candidate already carries a lower bound (`est − margin_factor·‖q‖` for RaBitQ,
the per-element error bound for quantized HNSW, the exact distance for FLAT and
`plain`), so the scan orders by that bound and emits a tuple only when nothing
un-reranked can beat it, reranking another batch otherwise. The width is then
whatever the bound requires to certify the rows the executor pulls — no
parameter, no dropped candidates, no recall cliff, and a scan without `LIMIT`
still resolves everything. With 1-bit codes the bound is loose, so on
uniform-random data it certifies late; a tighter bound needs an f16/SQ8 rerank
code stored beside the 1-bit code, which is the follow-up this sets up.

**Measured pruning (Cohere, 8cu, `LIMIT 100`, exact per-subset ground truth).**
"gathered" is the candidate set the scan reads — what the previous version
reranked in full; "resolved" is what the bound makes it rerank before it can
certify the rows it emits:

| rows | lists | probes | recall@100 | p50 ms | gathered | resolved | pruned |
|---|---|---|---|---|---|---|---|
| 100k | 316 | 1 | 0.2832 | 10.3 | 609 | 158 | **74.0 %** |
| 100k | 316 | 8 | 0.7337 | 12.0 | 4,803 | 203 | **95.8 %** |
| 100k | 316 | 32 | 0.9495 | 17.3 | 18,864 | 234 | **98.8 %** |
| 400k | 632 | 4 | 0.5820 | 13.8 | 7,128 | 213 | **97.0 %** |
| 400k | 632 | 32 | 0.9370 | 23.6 | 54,036 | 256 | **99.5 %** |

The resolved count is ~2× the LIMIT and *flat* in probes and in table size, so
latency stops scaling with the probe count (10.3 → 17.3 ms across a 31× growth
in candidates): what grows is the 1-bit estimate pass, not the 4 KiB-per-candidate
rerank. At 400k/probes 32 that is 211× less exact work than reranking the pool.

The 10M arm is blocked on the lab, not on this code, and the blocker turned out
to be an experiment daemon rather than anything in the build:
`/data/e4/e4-reaper.sh` (running for 1d 10h on the box) deletes **every pod in
`lakeon-compute` older than 120 s** every 45 s. Every build longer than two
minutes was killed mid-statement — which surfaces to the client as
`server closed the connection unexpectedly`, leaves no core dump (SIGKILL), and
shows `failcnt = 0` / `oom_kill = 0` with flat RSS, so it reads exactly like an
OOM that is not one.

With the reaper's own escape hatch (`touch /data/e4/busy/<id>`) the same build on
the same 8cu compute completes: **1,780,000 rows × 768-d, `ivf_lists = 1334` →
`CREATE INDEX` in 842 s, 289 MB index.** So the >1M case works, and the earlier
readings — "OOM" (it was not), "Neon's build path" (it was not; vanilla PG also
never showed it because vanilla has no reaper) — are withdrawn. For future runs
on this box, mark the pod busy or stop the reaper before any build expected to
run longer than two minutes, or the measurement is silently truncated.
`E3 §17.8-§17.12` has the tables and the root cause.

---

## Verification of the fix

* `cargo test --features pg18 --lib quantization::` — 24 tests, including the
  three new/extended ones above (run on aarch64, so the NEON kernel is the one
  exercised). `cargo build --features pg18` and `--release` are clean, and
  `cargo fmt --check` passes.
* The AVX2 kernel was rewritten to keep the file's existing intrinsic shapes
  (plain-argument `pshufb`/`paddw`/`permute2f128`/`blend`); the only newly used
  intrinsics are `_mm256_add_epi32` and `_mm256_castsi256_si128`. That path
  cannot be compiled on the aarch64 development host, so it is verified by
  review here and compiled by CI's x86_64 runners — please make sure that job
  is green before shipping.
* End-to-end effect (same probe, before → after): the FastScan `full_dot`
  relative error against the exact dot at dim 1536 / 3072 / 4096 goes from
  3.5 / 4.4 / 4.2 (wrong sign) to ≤ 0.001.

---

## Implementation status (this round)

All of the above landed as code, with the tests listed at the end of each item.

### #1 — FastScan sum width (fixed)

`sums` are `u32` from `sum_batch` through `estimate_batch*`; the SIMD kernels
keep u16 lanes and widen every `GROUP_CHUNKS = 128` chunks (both nibble planes
of a chunk land in one lane before the widen, so 128 — not 256 — is the largest
group that cannot wrap).  `code_dot_with_rotated` also stopped dropping the
trailing partial word (`chunks_exact(8)` → `chunks(8)`), which had made every
code shorter than 8 bytes read as all zeros.

Tests: `sum_batch_is_exact_beyond_u16_range`,
`sum_batch_groups_match_scalar`, `fastscan_full_dot_stays_accurate_at_high_dimension`
(8…8192 dimensions, error bounded by the table-quantization error).

### #2 — C-13 (fixed, no REINDEX needed)

Two independent changes; either alone removes the zero-row outcome, both are in:

* **Training cannot degenerate.** `kmeans_plus_plus_init` draws each centroid
  with a single-pass weighted reservoir (Efraimidis–Spirakis) instead of a
  `cumulative >= threshold` scan whose `+inf` total fell through to the
  `n-1` fallback, and it rejects duplicate seeds — so a table of identical
  vectors yields **one** centroid and a `NOTICE`, never `k` copies of one point.
  `lloyds_algorithm` re-seeds empty clusters from the largest-residual points
  instead of freezing them at their seed, converges on relative movement (it
  used to always burn all 100 iterations), and the *effective* list count is
  what gets written to the meta page, the directory, the centroid page and the
  router.
* **Probe selection cannot be all-empty.** New `find_probe_lists` ranks
  `(populated, distance, list_id)` and fills the remainder with the nearest
  empty lists, using an O(lists) occupancy mask that falls back to a header
  check for a list with `num_tuples == 0` (the standalone `ivf` AM appends to
  the active buffer without bumping it).  `find_nearest_centroids` keeps pure
  nearest-k semantics but now uses a **total** order (`total_cmp` then id), so
  exact ties resolve deterministically instead of via
  `partial_cmp(..).unwrap_or(Equal)`.

Verified on PG 17 (deployed 0.9.0 shape) and PG 18 (this tree): on a 1000-row
table of **identical** vectors — the case that returned zero rows for
`lists >= 20, 1 < probes < lists` — every `(ivf_lists, ivf_probes)` cell now
returns `LIMIT` rows, and the same holds on distinct data.  Existing indexes
with degenerate centroids become usable as soon as the new library loads,
because the fix is on the read path.

Tests: `test_kmeans_plus_plus_init_duplicate_vectors_collapse_to_one`,
`test_kmeans_plus_plus_init_ignores_duplicate_mass`,
`test_lloyds_algorithm_leaves_no_empty_cluster`,
`test_lloyds_algorithm_populates_clusters_with_duplicates`,
`test_find_probe_lists_prefers_populated_lists_under_ties`,
`test_find_probe_lists_is_deterministic_under_ties`,
`test_agentvec_duplicate_vectors_never_return_zero_rows`,
`test_agentvec_every_probe_count_returns_limit_rows`.

### #3 — build memory, no new SQL option

* **The sample is sized from the list count**: `256` points per centroid,
  floored at 1 024 and capped at 30 000, never more than the table holds
  (`ivf::centroid::training_sample_size`).  That is the rule the consolidation
  path already used and the faiss default; it takes a 1024-d, 10-list build from
  a fixed 30 000-vector (~120 MB) sample to 2 560 (~10 MB).
* **Placement is governed by `maintenance_work_mem`**: the reservoir starts in
  memory with as many rows as `maintenance_work_mem / 2` can hold and
  **migrates to a PostgreSQL temp file** (`BufFile`) the first time it would
  exceed that, so a large sample costs disk rather than heap.  A `NOTICE`
  reports the sample size and where it lives.
* **k-means runs over the stream.** `VectorSource` gives the algorithms one
  implementation for both placements: k-means++ costs one sequential sweep per
  centroid (bounded to `max(1 024, 2 GFlop ÷ (k·dim))` seed rows), Lloyd's two
  sweeps per iteration, and neither holds the sample.
* **The assignment buffers follow the same budget**: the seal threshold is now
  `clamp(budget ÷ (lists × entry_bytes), 1 000, 10 000)` instead of a fixed
  10 000 entries per list (~190 MB at 1 000 lists regardless of the GUC).
* **Consolidation streams too**: the HOT region is walked twice
  (`for_each_element`) instead of being collected into
  `Vec<(tid, Vec<f32>)>`, so the maintenance worker no longer materialises up to
  `hot_segment_max_rows` vectors (~200 MB at 50 000 rows / 1024-d).
* **Builds are cancellable**: the training loops and the region walks call
  `check_for_interrupts!()`, and the maintenance worker sleeps in one-second
  slices so a shutdown does not wait out a full `maintenance_interval`.  A
  `pg_cancel_backend` during a 100-list training run now stops it in 261 ms; a
  build previously ignored termination for 57 minutes.

Measured on the 0.25 cu pod (PG 17, 1024-d, `ivf_lists = 10`) **before**: peak
container anon RSS 321 MB at 25k rows, OOM-killed at 50k under the 512 Mi limit,
940 MB at 100k.  The row-proportional term in that profile was the fixed sample
plus the unsized buffers; both are now fixed-size or disk-backed, and the
per-build sample is reported as `2 560 vector(s) … 10.0 MB` for any table size
(`25 600 … 100.0 MB streamed through a temp file` at `ivf_lists = 100`).

Tests: `reservoir_keeps_capacity_rows_from_the_input`,
`reservoir_keeps_every_small_row`, `slice_source_reads_rows_in_chunks`,
`test_consolidation_sample_is_bounded_and_faithful`,
`test_consolidation_sample_replaces`,
`test_training_sample_size_scales_with_lists`.

### Two bugs found while validating

* A scan that mixes exact and approximate candidates (a HOT segment next to a
  WARM one) republished the AM's own distance as the executor's orderby hint.
  That value is not bit-identical to what the operator computes, so on exact
  ties it can be an ulp larger and the executor raises
  `index returned tuples in wrong order`.  The downgraded stream now publishes
  `-inf`, the one value that is always a safe bound.
* After a crash during a build, a later scan of that index can fail with
  `hnswsq index is not valid (bad magic)`: the embedded router region is created
  once per index and is not rebuilt.  Pre-existing and unrelated to these
  changes; recorded here so it gets its own ticket.

---

## Deployed verification (BMS, `lakeon-compute-v17:c13c`)

The patched tree was built against the Neon PG17 fork (`neon` feature, ABI
asserted), baked into a new compute image and rolled out to the control plane:

```
lakeon-compute-v17:c13c   (lakeon-api-config LAKEON_COMPUTE_IMAGE)
compute pod limits 250m / 512Mi          # the E1 0.25cu shape
```

Measured inside that pod (real Neon compute, PG 17.5, `maintenance_work_mem`
32 MB):

| check | result |
|---|---|
| extension version | `0.9.0` (this build) |
| C-13 matrix, 1000 **identical** vectors, `lists ∈ {10,20,50,100}` | **2000/2000 rows in every cell** (was 0 for `1 < probes < lists`) |
| NOTICE at build | `k-means training sample: 1000 vector(s) for up to 100 list(s), 3.9 MB in memory` + `only 1 distinct direction(s); using 1 list(s) instead of 100` |
| 100 000 × 1024-d load | 20 MB anon RSS |
| 100 000 × 1024-d `CREATE INDEX` | **56 s, peak anon RSS 21 MB, no OOM** (was OOM-killed at 50 000 rows) |
| segment after build | `warm:ivf_rabitq:100000 hot:hnsw:0`, `LIMIT 100` returns 100 rows |

### One deployment-pipeline finding

`/data/remote-scripts/patch-vectorscale-samplescan.py` (a block-range
`IndexBuildHeapScanSample` helper layered on `table_beginscan_strat` +
`index_build_range_scan`) is **not safe to enable**: an image built with it
(`c13b`) crashes the first agentvec build inside a Neon compute — the backend
dies and the compute is left in recovery (`Consistent recovery state has not
been yet reached`). The patch also needed a hand fix to compile (`pg_sys`
exposes `SnapshotAnyData`, not the `SnapshotAny` macro). Images c13c+ are built
without it, and the sample pass reads the whole heap again — which is fine now
that the reservoir only needs `lists × 256` rows.

Two smaller pipeline notes: the compute resource shape now comes from
`LAKEON_COMPUTE_CPU` / `LAKEON_COMPUTE_MEMORY` on the API deployment
(`250m` / `512Mi` for the E1 shape, i.e. the `ComputeSize.CU_025` values the
code declares), and the API validates `suspendTimeout` as `^\\d+m$`.

