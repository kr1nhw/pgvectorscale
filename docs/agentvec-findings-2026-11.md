# Four defects found on the `agentvec` / ivfrq path (2026-11)

Scope of this note: the four items reported after the E1 `0.25cu` fan-out
experiment, what each one actually is, and what was done about it.

| # | item | verdict |
|---|---|---|
| 1 | `rabitq_fastscan::sum_batch` / `sum_batch_neon` overflow at high dimension | **real, fixed here** (plus a second, smaller truncation bug in the same path) |
| 2 | C-13: `agentvec` IVF scan returns zero rows for most `ivf_probes` | **real, root-caused, not fixed** (data-dependent: degenerate k-means + arbitrary tie-breaking) |
| 3 | 100k-row build OOMs at 512 Mi; `sample_size` not exposed on the `agentvec` AM | **confirmed, measured** |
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
