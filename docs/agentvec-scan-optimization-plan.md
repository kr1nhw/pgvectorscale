# agentvec scan optimisation — plan and measurement protocol

Branch `agentvec-perf`, cut from `agentvec` @ `b35bdb2` (the bound-driven rerank).
Everything here is measured against that branch, with `perf`, on the same
Cohere cells, before and after each step.

## 0. Baseline (already measured, `agentvec` @ `b35bdb2`)

`perf record -F 499 -g` + `perf stat` on the backend PID while a
single-connection query loop ran (`LIMIT 100`, Cohere 768-d):

| cell | tier | probes | IPS | LLC-load miss | top self symbols |
|---|---|---|---|---|---|
| `items_10k` | 0.25c1g | 32 | 1.62 | 56.7 % | `RabitqFastScan::new` 13.8 %, `memmove` 5.9 %, `hash_search` 5.0 %, `_bt_compare` 4.6 %, `residual` 3.7 %, `l2_distance` 3.1 % |
| `items_100k` | 0.25c1g | 32 | 1.46 | 64.2 % | `memmove` 10.0 %, **sort 12.7 %** (`quicksort` 8.0 + `smallsort` 4.7), `copy_user` 7.8 %, `RabitqFastScan::new` 7.6 %, `_bt_compare` 4.6 %, `l2_distance` 1.9 % |
| `items_100k` | 1c4g | 32 | 1.66 | 53.0 % | (symbols unresolved on the resize pod; counters only) |

Also on record: `l2_distance` **21.4 % → 3.1 %** (10k) and **16.1 % → 1.9 %**
(100k) versus the rerank-everything code, and IPC **0.71 → 1.66** at 1c4g
(E3 §16.4).

## Step 0 — attribute the LLC misses before deciding anything

Run before touching code:

```
perf_miss.sh items_10k items_10k_av 32 20     # counts + miss-only sampling
perf_miss.sh items_100k items_100k_av 32 20
```

It records `perf stat` for `LLC-loads/LLC-load-misses/LLC-stores/...`, then
`perf record -e LLC-load-misses -c 500 -g` (sample **only the misses**), then
`perf mem record -t load` for the data side. The question the output answers:
are the misses on the **reranked vectors** (one 3 KB page per candidate, 150-250
per query), on the **code batches** (sequential, hardware-prefetched), or on the
**buffer/metadata** path (`hash_search`, `_bt_compare`)?

Decision rule:

- mostly rerank vectors → prefetch the *next* candidate's page in the rerank
  loop (software `_mm_prefetch` with a distance of ~2), then re-measure;
- mostly code batches → nothing to do, that is compulsory traffic;
- mostly metadata → the win is batching the heap fetches, not prefetching.

No code changes in this step; it only sizes the later ones.

## Step 0 results — the misses are data movement, not compute

Measurements (`perf record -e LLC-load-misses -c 500 -g`, i.e. sampling *only*
the misses, on the 0.25c1g tier at probes 32, single-connection loop):

| symbol | 10k | 100k | what it is |
|---|---|---|---|
| `__memmove_avx_unaligned_erms` | **42.6 %** | **27.7 %** | our 3 KB vector copy per reranked candidate + Postgres tuple copies |
| kernel `copy_user_enhanced_fast_string` | **29.3 %** | **47.2 %** | the page read path copying 8 KB pages into userspace (Neon LFC / pageserver) |
| `avx2` (distance kernels) | 3.5 % | 3.4 % | the actual arithmetic |
| `_bt_compare`, `btoidcmp` | 1.8 % / 1.1 % | 3.1 % / 1.1 % | the pkey lookup behind each heap fetch |
| `hash_search_with_hash_value` | 2.5 % | 2.8 % | the tid → tuple map |
| `PinBuffer`, `LWLockAttemptLock`, `HeapTupleSatisfiesVisibility` | 1.6 / 1.3 / 1.2 % | 1.6 % | buffer management for the fetched rows |

So **75-77 % of LLC misses are bytes being moved**, and only ~3.5 % is the
distance arithmetic. Neither `sort` nor the FastScan table appears at all in the
miss profile — those are *CPU* costs, already known from the cycles profile
(12.7 % and 13.8 %). This reorders the work: the copy is the first target, the
sort and the FastScan scratch are CPU-side cleanups that follow, and prefetching
is a last resort for whatever data movement remains.

Revised order:

1. **Zero-copy rerank** (§ Step 2 below): removes the `memmove` line *and* its
   destination-side misses — we currently write 3 KB into a scratch only to read
   it back immediately in the distance function.
2. **Page-copy traffic**: `copy_user` is the kernel copying pages out of the LFC;
   the rerank already fetches in `(block, offset)` order, so the remaining knob is
   how many pages the *estimate* pass reads (probes × rows-per-list) — nothing to
   fix in the scan, but worth confirming that the rerank is not re-faulting pages
   the estimate pass just touched.
3. **Select instead of sort** (§ Step 1): 12.7 % CPU at 100k, 0 % of the misses.
4. **Per-list FastScan scratch** (§ Step 3): 13.8 % CPU at 10k, 0 % of the misses.
5. **Prefetch** only for what is left after (1)-(2); the decision rule below
   still applies, but on this evidence there is little left for it to do.

## Implementation result: zero-copy rerank (the revised order's step 1)

Image `lakeon-compute-v17:p1`, same cells, 0.25c1g, probes 32, single connection:

| cell | IPS | LLC-load miss | `memmove` (cycles) | `copy_user` (cycles) | misses in `memmove` |
|---|---|---|---|---|---|
| 10k | 1.62 → **1.66** | 56.7 → 58.9 % | 5.9 → **5.6 %** | 2.8 → 2.9 % | 42.6 → **40.6 %** |
| 100k | 1.46 → **1.51** | 64.2 → **62.9 %** | 10.0 → **8.1 %** | 7.8 → 6.8 % | not re-measured |

Gates: `cargo pgrx test pg18 agentvec` 38 passed; counters keep their shape —
`estimates/reranked/emitted/batches` = 4,254/160/100/5 (10k) and 16,829/192/100/6
(100k), i.e. still ~2 × LIMIT resolved and 100 emitted.

**The copy was not the main `memmove`.** It bought ~2 points at 100k and ~0.3 at
10k, so by the decision table above (`__memmove` still > 15 % of misses → the
residual is not the rerank) the next target is whoever else moves bytes. Two
candidates were checked in the code and one survives:

* **`IvfEntryReader::for_each_slice` → `read_burst` is the memmove.** It reads the
  segment's pages with `smgrreadv` into page-sized slots, then *compacts* them with
  a per-page `std::ptr::copy(item, base + dst, len)` so the SoA stream parses as
  one contiguous range. At probes 32 on 10k that is ~313 KB of payload moved per
  query — comparable to the ~450 KB of vector copies this step removed, which is
  why the profile barely noticed.
* Postgres-side copying (`vector.so`, tuple copies) accounts for the rest and is
  not ours to remove.

**Next target: the burst compaction** (options in order of plausibility):

1. **Parse with a page stride** instead of compacting — `IvfEntrySlice` takes
   `(scratch, nblocks, payload_len)` and indexes each SoA array through the page
   headers; zero memmove, at the cost of a strided accessor on the hot path.
2. Read only the bytes the estimate needs (codes + `sum_of_x2` + `scale` +
   `margin_factor` ≈ 108 of 114 B) — not worth it.
3. If (1) costs more in accessors than it saves, keep the compaction and stop: it
   is then bandwidth the design accepts.

Decision rule after that attempt: `memmove` < 5 % of misses **and** < 3 % of cycles
⇒ copy work finished, and the queue returns to select-instead-of-sort (12.7 % of
cycles at 100k).

### Re-run of the miss profile: the compaction was the wrong suspect

Scaling the probe count on the same cell separates fixed from proportional cost
(miss-sampled, 100k and 10k, 0.25c1g):

| cell | probes | posting payload/query | `memmove` | kernel `copy_user` |
|---|---|---|---|---|
| 100k | 1 | ~35 KB | **50.7 %** | 5.2 % |
| 100k | 8 | ~281 KB | 40.7 % | 23.4 % |
| 100k | 32 | ~1,125 KB | 27.5 % | **47.6 %** |
| 10k | 1 | ~11 KB | **63.3 %** | 3.8 % |
| 10k | 32 | ~365 KB | 40.5 % | 29.8 % |

`memmove` is *largest* when the posting payload is *smallest*, and `copy_user`
grows with the payload. So `read_burst`'s per-page compaction is **not** the
dominant memmove — it is a **fixed, per-query** cost:

`begin_scan` → `IvfCentroidPage::load` (once per query per WARM segment):

```rust
for item in tape.read(pointer) { buf.extend_from_slice(item.get_data_slice()); }  // memmove of the whole page
rkyv::from_bytes::<IvfCentroidPage>(&buf)                                          // deserialise into Vec<Vec<f32>>
```

At 100k the centroid page is 316 × 768 × 4 B ≈ **970 KB per query** (10k: 100 ×
768 × 4 ≈ 307 KB), and rkyv then materialises it as 316 separately allocated
`Vec<f32>` — a second copy plus 316 allocations, every query, whatever the probe
count. The directory is parsed the same way (much smaller).

**Corrected next target: stop re-reading and re-parsing the centroid page per
query.** The IVF payload of a WARM segment is immutable by design (that is why
consolidation rewrites it whole), so a backend-local cache keyed by
`(segment_id, header.block_number, directory pointer)` is safe and would remove
~1 MB of memmove and ~316 allocations from *every* query — the fixed cost that
hurts the interactive, low-probe case most. Fallbacks in order: read the centroids
in place (no `Vec<Vec<f32>>`) so only the page bytes move, then consider the
compaction.

Decision rule after that: if `memmove` < 5 % of misses at probes 1 **and** 32, the
copy work is finished; otherwise take the next item from that ordering.

## Step 1 — the sort should not be a sort (`scan.rs`, `begin_scan`)

Today: `estimates.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist).then_with(|| a.tid.cmp(&b.tid)))`
over every gathered candidate — 10,611 records × 24 B at 100k/probes 32. That is
the 12.7 % line.

What the certificate actually consumes is a **prefix**: `frontier()` reads
`candidates[next].dist` only, and `next` only advances over candidates that were
reranked (≈ `LIMIT` + slack, 200-300 at `LIMIT 100`).

Plan, smallest change first:

1. **Select, then sort the prefix.** `select_nth_unstable_by(k)` partitions the
   list so the `k` smallest bounds come first (O(n)), then `sort_unstable_by`
   only those `k` (O(k log k)). With `k` ≈ 512 the comparison count falls from
   ~140k to ~22k. Grow `k` (256 → 1024 → …) only when the cursor exhausts the
   selected prefix, so a wide query still terminates correctly.
2. **If the prefix sort still shows**, replace it with a **4-pass LSD radix** on
   the `f32` bit pattern. Distances are non-negative, so IEEE-754 bit order is
   numeric order; the sort becomes branch-free and SIMD-friendly. Tie-break on
   the packed `(block, offset)` as a second radix pass, or keep the stable
   tid order by construction.
3. Do **not** touch the emission order semantics: the resulting prefix must be
   byte-identical to today's full sort, including the tid tie-break.

Correctness gates: `test_agentvec_certified_prefix_matches_brute_force` (repo),
identical `ids` ordering on the E3 cells, and identical
`estimates/reranked/emitted` counters before/after (proves the width did not
change).

Expected: removes most of the 12.7 % at 100k; near-zero effect at 10k (2.5k
candidates).

## Step 2 — `memmove`: one copy too many (`insert.rs`, `HeapVectorReader`)

Today `fetch_into(tid, &mut out)` does:

```
extract_vector_into(datum, dim, out)   // out.clear(); out.extend_from_slice(slice) → 3 KB memcpy
preprocess_cosine(out)                 // cosine only, in place
ExecClearTuple(slot)                   // releases the pin
```

For an inline vector — the case here, `pg_column_size(embedding) = 3076` at
768-d, so no TOAST — `pg_detoast_datum` returns the page pointer unchanged and
the 3 KB copy exists only because the API hands back an owned `Vec`.

Plan:

1. Add `fetch_with(tid, |&[f32]| -> R) -> Option<R>`: compute the distance inside
   the callback while the buffer is still pinned, and release the pin after it
   returns. Zero copy for inline vectors.
2. Keep the owned path only for datums that were actually detoasted
   (external/compressed): there the copy is unavoidable, but compute from *that*
   copy rather than copying a second time.
3. Cosine: `preprocess_cosine` mutates in place, so

   - either normalize the **query** once per scan and use the un-normalized dot
     with the ‖r‖ division (`1 − ⟨q,r⟩/(‖q‖‖r‖)`), which needs no per-candidate
     mutation, or
   - fall back to the copying path for cosine indexes only.

Correctness gates: same `ids` ordering on the E3 cells,
`test_agentvec_rerank_agrees_with_exhaustive_scan` and
`test_agentvec_certified_prefix_matches_brute_force` green, and — for cosine —
`test_agentvec_cosine_and_inner_product_ops` green with distances unchanged to
the last bit where possible.

Expected: removes the 5.9 % (10k) / 10.0 % (100k) `memmove` share minus the
Postgres-side copies it cannot touch; the residual should be Postgres's own
tuple/row copies.

## Step 3 — per-list FastScan table cost (`ivf/scan.rs:133-135`)

`RabitqFastScan::new` is called **once per probed list** (each list has its own
centroid, so the query residual and therefore the table differ). Per call:
`build_table` allocates `dim/4 × 16` f32 (12 KB at 768-d) and `quantize_table`
allocates 3 KB `Vec<u8>`, plus `rotate_query_residual` allocates two 3 KB
vectors — ~128 allocations and ~400k ops per query at `probes = 32`.

Plan: a scan-state scratch so the four buffers are reused across lists (no
per-list malloc), fuse `build_table` + `quantize_table` into one pass (compute
min/max while filling), and hoist the rotation scratch. Expected: most of the
13.8 % (10k) / 7.6 % (100k).

## Measurement protocol (every step)

For each step, on the same cells:

1. `cargo pgrx test pg18 agentvec` — all 38+ tests green.
2. Build the image (`build2.sh`), bake to a new tag, roll it out.
3. `perf_cell.sh items_10k items_10k_av 32 25` and `items_100k items_100k_av 32 25`
   → IPS, LLC misses, top symbols.
4. `cohere_sweep2.sh` for recall@100 + p50/p95 + stage counters, to prove the
   answer did not change.
5. Compare against the §0 baseline row by row; keep a table per step.

Environment notes for this box: mark the compute pod busy in `/data/e4/busy/<id>`
before any run longer than two minutes (the E4 reaper deletes older pods — E3
§17.12), and note that a `compute-resize-*` pod does not resolve `perf` symbols
from the host, so profile after the resize settles on a `compute-db-*` pod.
