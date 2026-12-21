# AgentVec Issue Audit (2026-12)

- **Branch**: `agentvec-vamana-only`
- **HEAD**: `745c245` (`docs(agentvec): correct the benchmark run book against the real bench host`)
- **Date**: 2026-12-20
- **Scope**: `agentvec` access method, shared `ivf`/`rabitq` scan & build paths, recent commits (`14e4aaf` through `745c245`), and the v2 Vamana write-path design (`.design/agentvec_vamana_write_path.md`, `014aaee`).

## Summary

| ID | Severity | Category | Location | Summary |
| :--- | :--- | :--- | :--- | :--- |
| AV-01 | **P0** | Correctness | `agentvec/scan.rs`, `quantization/rabitq*.rs` | Bound-driven early termination (`e0472fb`) treats RaBitQ's 1-sigma heuristic margin as a strict lower bound with `xs_recheckorderby = false` |
| AV-02 | **P0** | Correctness | `ivf/scan.rs`, `ivf/build.rs`, `agentvec/scan.rs` | Cosine (`<=>`) and Inner Product (`<#>`) are broken on `IvfRaBitQ` WARM segments |
| AV-03 | **P0** | Correctness | `agentvec/consolidate.rs:116-128` | Consolidation Pass 1 fetches `exact_vector` for calibrated layouts but pushes clamped inline `vector` into the reservoir |
| AV-04 | **P0** | Concurrency | `agentvec/insert.rs:555-618` | Insert vs. seal/consolidate TOCTOU race can silently lose committed rows into an already-retired segment |
| AV-05 | **P0** | Concurrency | `agentvec/consolidate.rs:58-77` | Concurrent consolidation claims the same `Retiring` segment and publishes duplicate WARM segments |
| AV-06 | **P1** | Concurrency | `agentvec/scan.rs:334-367`, `agentvec/router.rs:137-155` | Missing `scan_lock_page` `ShareLock` during HNSW and router scans races with `ambulkdelete` -> `vacuum_region` |
| AV-07 | **P1** | MVCC | `agentvec/insert.rs:856`, `agentvec/consolidate.rs:119-121` | `HeapVectorReader::fetch_with` uses `GetActiveSnapshot()` instead of `xs_snapshot`; immediate segment retirement drops rows for older snapshots |
| AV-08 | **P1** | Storage / PG18 | `ivf/entry.rs:475-507` | `smgrreadv` in `read_burst` chunks by `max_burst` without splitting at `RELSEG_SIZE` (1 GB), failing on PG 18 |
| AV-09 | **P1** | Vacuum / Space | `agentvec/vacuum.rs:136-143`, `agentvec/directory.rs` | No dead-tuple tombstoning or live-count updates on `IvfRaBitQ` segments; no space reclamation for retired segments or old directories |
| AV-10 | **P1** | PG AM Contract | `agentvec/build.rs:246-259` | `ambuildempty` writes to `MAIN_FORKNUM` instead of `INIT_FORKNUM` (breaks `UNLOGGED` tables after crash recovery) |
| AV-11 | **P2** | Limits | `agentvec/router.rs:80-117` | Synthetic router TID `(segment_id, list_id + 1)` breaks at `segment_id == u32::MAX` or `list_id + 1 > MaxOffsetNumber` (2048) / `u16::MAX` |
| AV-12 | **P2** | Performance | `agentvec/scan.rs:509-577` | `pending.remove(0)`, full `pending.sort_unstable_by` per batch, and `HeapVectorReader::new` (`table_open`/`table_close`) every 32 rows |
| AV-13 | **P2** | Performance | `agentvec/scan.rs:384-456` | Per-query centroid page reload (~1 MB memmove), unbounded `estimates` Vec + full sort at `search_candidates = 0`, 256 KiB `Visited` per segment |
| AV-14 | **P2** | Scaling | `agentvec/router.rs:41, 145` | Fixed `ROUTER_EF_SEARCH = 64` degrades routing recall as WARM segment and centroid counts grow |
| AV-15 | **P2** | Memory / I/O | `agentvec/consolidate.rs:163-295` | Consolidation Pass 2 holds all `per_list` entries in RAM (ignoring `maintenance_work_mem`) and calls `FlushRelationBuffers` on the whole index |
| AV-16 | **Design** | v2 Write Path | `.design/agentvec_vamana_write_path.md` (`014aaee`) | Four architectural tensions: `ieeefp8` clamping vs. `-INFINITY` bound rerank, $O(N_{\text{total}})$ router rebuilds, per-batch $\sqrt{n_{\text{live}}}$ fragmentation, fixed `router_top_m` |

---

## 1. Critical Correctness & Mathematical Soundness Bugs

### AV-01: Bound-driven early termination (`e0472fb`) relies on a non-guaranteed lower bound
- **Locations**:
  - `pgvectorscale/src/access_method/agentvec/scan.rs` (`ScanCursor`, `frontier`, `amgettuple`, `emit`, lines 77–104, 416–439, 555–613)
  - `pgvectorscale/src/access_method/quantization/rabitq.rs` (`estimate_l2_fields`)
  - `pgvectorscale/src/access_method/quantization/rabitq_fastscan.rs` (`estimate_batch_raw`, `estimate_batch_2bit`, `estimate_from_full_dot`)
- **Root Cause**:
  Commit `e0472fb` removed `rerank_k` and made `amgettuple` emit `head` whenever `head.dist <= frontier`, setting `xs_recheckorderby = false` and `xs_orderbyvals = NULL`. This asserts to the PostgreSQL executor that emitted rows are strictly non-decreasing in exact distance.
  However, RaBitQ's subtracted margin `margin_factor * ||rq||` (`2 * ||ro|| * ||rq|| / sqrt(D)`) is only an $O(1/\sqrt{D})$ probabilistic scale term (~1-sigma), not a deterministic lower bound. In addition, 1-bit and 2-bit FastScan quantize the distance LUT to `u8`, introducing unmodeled quantization error. (`scan.rs:416` even retains an older comment noting *"The RaBitQ estimate is not a guaranteed lower bound."*)
- **Failure Mode**:
  Whenever a true nearest neighbor's RaBitQ "lower bound" overshoots its exact distance, it stays behind `frontier`. `amgettuple` emits worse rows ahead of it, violating PostgreSQL's `xs_recheckorderby = false` contract and silently losing top-$k$ recall under `LIMIT`.
- **Chosen Resolution (2026-12-21 — Option A; see `docs/agentvec-fix-plan-2026-12.md`)**:
  Adopt a calibrated $z$-sigma probabilistic lower bound plus sub-Gaussian `u8` LUT quantization slack, while keeping `xs_recheckorderby = false` and `xs_orderbyvals = NULL`:
  - Scale `rq_margin` by a tunable GUC `agentvec.bound_sigma` ($z$, default `1.5`–`2.0` after empirical calibration) inside `RabitqFastScan::new`.
  - Fold the sub-Gaussian LUT quantization slack ($\varepsilon_{\text{LUT}} = z\sqrt{M/3}\,\Delta$ for 1-bit; $z\sqrt{5M/12}\,\Delta$ for 2-bit, where $M = D/4$ and $\Delta = \text{range\_scale}$) directly into `b_full` / `b_2bit` (valid because `scale = -2 * ||r_o||^2 / l1 <= 0` for all entries).
  - **Complexity**: $+0$ on-disk bytes, $O(1)$ per-list RAM, $0$ extra SIMD FLOPs/candidate in FastScan; all additional cost is strictly the widened rerank width $O((R(z) - R(1)) \cdot (C_{\text{heap}} + D))$.
  - Explicitly document `ScanCursor` / `frontier` as a high-confidence probabilistic ANN bound rather than a deterministic proof.

### AV-02: Cosine (`<=>`) and Inner Product (`<#>`) are broken on `IvfRaBitQ` WARM segments
- **Locations**:
  - `pgvectorscale/src/access_method/ivf/scan.rs:107-240` (`for_each_candidate`)
  - `pgvectorscale/src/access_method/ivf/build.rs:348-415` (`sample_callback`, `assign_callback`, `build_embedded_region`)
  - `pgvectorscale/src/access_method/agentvec/scan.rs:238-243, 416-439` (`operator_units`, `begin_scan`)
- **Root Cause**:
  `ivf::scan::for_each_candidate` unconditionally computes an **L2 squared** RaBitQ distance estimate (clamped at `>= 0.0`), ignoring `meta.get_distance_type()`. `scan.rs::operator_units` takes `sqrt` only for `DistanceType::L2` and passes `dist as f64` unchanged for `Cosine` and `InnerProduct`.
  - **Inner Product (`<#>`)**: Exact distances are negative (`-dot`), while RaBitQ produces values `>= 0.0`. After the very first 32-row batch, `head.dist <= frontier` (`negative <= non-negative`) holds immediately, short-circuiting reranking and returning rows ranked by L2 instead of IP.
  - **Cosine (`<=>`)**: `ivf/build.rs` (`sample_callback` and `assign_callback`) never calls `preprocess_cosine` on heap vectors, whereas `scan.rs::extract_query_vector` and `HeapVectorReader::fetch_into` normalize to unit vectors. Even with unit vectors, $\|o - q\|^2 = 2(1 - \cos(o, q)) = 2 \cdot d_{\cos}$, so the L2 estimate is $2\times$ the exact cosine distance and breaks the `frontier` bound.
- **Why Tests Missed It**:
  `test_agentvec_cosine_and_inner_product_ops` uses `vector(2)` (`dim < 8`), which hits the HNSW fallback in `agentvec/build.rs:133` and never exercises `IvfRaBitQ`.
- **Direction to Fix**:
  Normalize vectors in `ivf/build.rs` when `distance_type == DistanceType::Cosine`; convert unit-vector L2 squared estimates to cosine via `0.5 * est` (and scale margin accordingly); implement a dedicated inner-product estimator/bound in RaBitQ (or disallow `IvfRaBitQ` for IP until supported). Add `dim >= 8` regression tests for `<=>` and `<#>`.

### AV-03: Consolidation Pass 1 trains centroids on clamped inline vectors instead of fetched exact vectors
- **Location**: `pgvectorscale/src/access_method/agentvec/consolidate.rs:116-128`
- **Root Cause**:
  When `needs_calibration` is true, Pass 1 fetches the exact heap vector into `exact_vector` via `reader.fetch_into(tid, &mut exact_vector)`, then mistakenly pushes the clamped inline HNSW `vector` into `reservoir`:
  ```rust
  if let Some(reader) = reader.as_ref() {
      if !reader.fetch_into(tid, &mut exact_vector) {
          return true;
      }
  }
  reservoir.push(vector); // BUG: ignores exact_vector
  ```
- **Failure Mode**:
  Pass 2 uses `&exact_vector` for assignment and RaBitQ residual quantization. Centroids trained on clamped vectors are misaligned with exact vectors, inflating residual norms and degrading both routing and RaBitQ accuracy.
- **Direction to Fix**:
  Push `&exact_vector` when `reader.is_some()`, matching Pass 2 (`consolidate.rs:173-181`).

---

## 2. Concurrency, MVCC & Crash-Safety Races

### AV-04: Insert vs. seal/consolidate TOCTOU race can silently lose committed rows
- **Locations**: `pgvectorscale/src/access_method/agentvec/insert.rs:555-618` (`insert_entry`), `insert.rs:437-505` (`seal_hot_and_open_new`)
- **Root Cause**:
  `insert_entry` resolves `hot` from `HOT_POOL`, checks `header.num_entries >= max_rows` without holding `update_lock_page(base)`, and then calls `insert_tuple_on_disk` (which takes `ShareLock` on `update_lock_page(base)`).
- **Failure Mode**:
  Between resolving `hot` and acquiring `ShareLock`, another backend can acquire `ExclusiveLock` in `seal_hot_and_open_new`, seal the segment, release the barrier, and consolidate/retire it. The stalled inserter then acquires `ShareLock` and appends into the already-sealed/retired HNSW region. The row is permanently missing from the consolidated WARM segment and invisible once the source is retired.
- **Direction to Fix**:
  Acquire `ShareLock` on `update_lock_page(base)` *before* verifying that the segment is still `Published` / appendable (re-checking state or header sealed flag under the lock), and retry on seal.

### AV-05: Concurrent consolidation publishes duplicate WARM segments
- **Location**: `pgvectorscale/src/access_method/agentvec/consolidate.rs:58-77`
- **Root Cause**:
  `consolidate_inner` claims the first HNSW segment in `QueuedForMigration | Retiring` without acquiring any per-segment or index-level consolidation lock (such as a non-blocking session/transaction advisory lock).
- **Failure Mode**:
  Two concurrent `agentvec_consolidate()` calls (or a manual call racing the background maintenance worker) both claim the same `Retiring` segment, build two identical WARM segments, register both sets of centroids in the router, and publish both. Every scan then emits duplicate TIDs for all rows in that segment.
- **Direction to Fix**:
  Serialize consolidation per index (or per segment) with a try-advisory lock (`pg_try_advisory_xact_lock` / `LockPage` on a dedicated consolidation lock page) before claiming a `QueuedForMigration | Retiring` segment.

### AV-06: Missing `scan_lock_page` during HNSW and router scans
- **Locations**: `pgvectorscale/src/access_method/agentvec/scan.rs:334-367`, `pgvectorscale/src/access_method/agentvec/router.rs:137-155`
- **Root Cause**:
  Unlike `hnswsq/scan.rs`, neither `agentvec/scan.rs` nor `agentvec/router.rs` takes `LockPage(index, scan_lock_page(base), ShareLock)` around `region_candidates`.
- **Failure Mode**:
  Concurrent `ambulkdelete` -> `vacuum_region` can modify or zero elements and neighbor lists while a scan or router search is traversing the embedded HNSW region.
- **Direction to Fix**:
  Acquire `ShareLock` on `scan_lock_page(base)` (matching `hnswsq/scan.rs`) around every `region_candidates` call and element read in both `scan.rs` and `router.rs`.

### AV-07: Snapshot mismatch in `HeapVectorReader` and MVCC loss on segment retirement
- **Locations**: `pgvectorscale/src/access_method/agentvec/insert.rs:856` (`HeapVectorReader::fetch_with`), `pgvectorscale/src/access_method/agentvec/consolidate.rs:119-121, 176, 207-212`
- **Root Cause**:
  1. `HeapVectorReader::fetch_with` passes `pg_sys::GetActiveSnapshot()` to `heap_fetch` instead of the index scan's `(*scan).xs_snapshot`. In cursors, portals, or subplans, `xs_snapshot` can differ from the active snapshot; in background maintenance workers without a pushed active snapshot, `GetActiveSnapshot()` can fail.
  2. Consolidation filters rows using its own snapshot and immediately transitions the source HOT segment to `Retired` (unsearchable).
- **Failure Mode**:
  Scans may check heap visibility against the wrong snapshot, and concurrent `REPEATABLE READ` / `SERIALIZABLE` transactions holding an older snapshot lose visibility of rows deleted after their snapshot began.
- **Direction to Fix**:
  Pass `(*scan).xs_snapshot` into `HeapVectorReader` on the scan path. For consolidation, either preserve rows visible to `OldestXmin` (using `SnapshotAny` + `HeapTupleSatisfiesVacuum` / `GetOldestNonRemovableTransactionId`) or keep `Retiring` segments searchable until all older snapshots have finished.

---

## 3. PostgreSQL Access Method Contract & Storage Defects

### AV-08: `smgrreadv` crosses 1 GB relation segment boundaries on PG 18
- **Location**: `pgvectorscale/src/access_method/ivf/entry.rs:475-507` (`IvfEntryReader::read_burst`)
- **Root Cause**:
  `read_burst` chunks `smgrreadv` by `max_burst` (1024 on vanilla PG, 32 on Neon) without capping each chunk at PostgreSQL's 1 GB relation segment boundary (`RELSEG_SIZE = 131072` blocks).
- **Failure Mode**:
  On PostgreSQL 18, any `smgrreadv` spanning block `k * 131072 - 1` to `k * 131072` fails with `ERROR: read crosses segment boundary` (already observed in `docs/agentvec-findings-2026-11.md` §4 for 4/8-bit codes and guaranteed for any index > 1 GB).
- **Direction to Fix**:
  Cap each chunk to `min(n - off, max_burst, RELSEG_SIZE - ((start_page + off) % RELSEG_SIZE))`.

### AV-09: Broken vacuum accounting, no WARM tombstoning, and zero space reclamation
- **Locations**: `pgvectorscale/src/access_method/agentvec/vacuum.rs:136-143`, `pgvectorscale/src/access_method/agentvec/directory.rs`
- **Root Cause**:
  - `ambulkdelete` skips `IvfRaBitQ` segments without checking `callback`, unconditionally adding `header.live_entries()` to `total_live`.
  - Retired segments, superseded directory items, and orphaned pages from crashed consolidations are never reclaimed or registered in the FSM.
- **Failure Mode**:
  `num_index_tuples` inflates monotonically, dead rows in WARM segments are scanned and reranked indefinitely until `heap_fetch` rejects them, and index size grows without bound under steady writes/consolidations.
- **Direction to Fix**:
  Track dead ratios or per-segment tombstones/compaction triggers for `IvfRaBitQ` segments, and implement epoch-gated reclamation for retired segments and old directory chains.

### AV-10: `ambuildempty` writes to `MAIN_FORKNUM` instead of `INIT_FORKNUM`
- **Location**: `pgvectorscale/src/access_method/agentvec/build.rs:246-259`
- **Root Cause**:
  `ambuildempty` calls `write_empty_index`, which writes pages to `MAIN_FORKNUM` rather than `INIT_FORKNUM`.
- **Failure Mode**:
  `UNLOGGED` tables with `agentvec` indexes will be corrupt or uninitialized after crash recovery (when PostgreSQL copies `INIT_FORKNUM` over `MAIN_FORKNUM`).
- **Direction to Fix**:
  Add fork-aware page writing to `write_empty_index` and log `INIT_FORKNUM` pages via `log_newpage_buffer` / `GenericXLog`.

### AV-11: Router TID encoding limits
- **Location**: `pgvectorscale/src/access_method/agentvec/router.rs:80-117`
- **Root Cause**:
  Router centroid nodes pack `(segment_id, list_id + 1)` into `ItemPointerData` (`BlockNumber`, `OffsetNumber`).
- **Failure Mode**:
  `segment_id == u32::MAX` collides with `InvalidBlockNumber`, and `list_id + 1` overflows `MaxOffsetNumber` (2048 on 8 KB pages) or `u16::MAX` if `ivf_lists` is configured large.
- **Direction to Fix**:
  Enforce `ivf_lists <= MaxOffsetNumber - 1` (or store `(segment_id, list_id)` in a dedicated payload instead of abusing `ItemPointerData`) and guard `segment_id < InvalidBlockNumber`.

---

## 4. Performance & Algorithmic Scaling Issues

### AV-12: `amgettuple` / `rerank_batch` hot-path regressions (`e0472fb`, `cbdab44`, `18cf55e`)
- **Location**: `pgvectorscale/src/access_method/agentvec/scan.rs:509-577`
- **Root Cause**:
  1. `state.pending.remove(0)` (`scan.rs:577`) performs an $O(k)$ shift on every emitted tuple, and `rerank_batch` re-sorts all of `state.pending` (`scan.rs:549`) on every 32-row batch.
  2. `rerank_batch` calls `HeapVectorReader::new` (`table_open`, `MakeSingleTupleTableSlot`, `ExecDropSingleTupleTableSlot`, `table_close`) on every 32-candidate batch (`scan.rs:509`) to avoid per-tuple memory context lifetime issues.
- **Direction to Fix**:
  Replace `state.pending: Vec<DistTid>` with `BinaryHeap<Reverse<DistTid>>`. Reuse `(*scan).heapRelation` and allocate a single `TupleTableSlot` in a scan-lifetime memory context created in `ambeginscan` and destroyed in `amendscan`.

### AV-13: Per-query centroid reload, full candidate sort, and per-segment `Visited` allocations
- **Location**: `pgvectorscale/src/access_method/agentvec/scan.rs:334-456`
- **Root Cause**:
  1. `IvfCentroidPage::load` reloads and deserializes ~1 MB of centroids per query per activated WARM segment (identified in `41546e4` as the dominant remaining `memmove`).
  2. At default `search_candidates = 0`, `estimates` collects every candidate across all probed lists and runs a full `estimates.sort_unstable_by` (`scan.rs:456`), even when `LIMIT 10` only needs the smallest bounds.
  3. Every HOT HNSW segment and router search allocates `Visited::new(1000 * m * 2)` (~256 KiB) per scan.
- **Direction to Fix**:
  Cache parsed `IvfCentroidPage`s per backend keyed by `(relid, centroid_pointer)`; use a min-heap or incremental selection instead of sorting the full `estimates` tail; reuse a single `Visited` bitset across segments/scans.

### AV-14: Fixed `ROUTER_EF_SEARCH = 64` degrades routing recall as segments accumulate
- **Location**: `pgvectorscale/src/access_method/agentvec/router.rs:41, 145`
- **Root Cause**:
  `ROUTER_EF_SEARCH` is hardcoded to `64` regardless of how many WARM segments or centroids exist in the router Vamana graph.
- **Failure Mode**:
  As WARM segments accumulate, 64 visited centroids can easily belong to a small subset of segments, failing to discover the true top `router_top_m` segments and degrading recall.
- **Direction to Fix**:
  Scale router `ef_search` with `router_top_m` and the number of published WARM segments (or expose it as a tunable parameter with a floor like `max(64, router_top_m * k)`).

### AV-15: Consolidation memory blowup and full-index buffer flush
- **Location**: `pgvectorscale/src/access_method/agentvec/consolidate.rs:163-295`
- **Root Cause**:
  Pass 2 materializes all `per_list: Vec<Vec<IvfEntry>>` in RAM before sealing any list (ignoring `maintenance_work_mem`), and `build_ivf_segment` calls `FlushRelationBuffers(index)` on the entire index relation (`consolidate.rs:294`).
- **Failure Mode**:
  Large HOT segments can spike backend memory during consolidation, and flushing the entire index relation stalls concurrent HOT inserts and scans.
- **Direction to Fix**:
  Reuse the bounded per-list batching from `ivf/build.rs` (`entries_per_segment`), and flush only the newly written segment's block range (or avoid bypassing shared buffers for newly created segments until flushed incrementally).

---

## 5. Architectural Risks in the v2 Vamana Write-Path Design (`014aaee`)

Reviewing `.design/agentvec_vamana_write_path.md` against the current scan engine highlights four design tensions to resolve before implementation:

1. **`ieeefp8` clamping collides with bound-driven rerank**: `hnswsq/scan.rs::emit_candidate` returns `-f64::INFINITY` for any clamped element so it is never pruned. Because `ieeefp8` clamps values outside its dynamic range, every clamped vector sorts to `-INFINITY` at the front of `ScanCursor`, forcing `amgettuple` to rerank all clamped candidates before certifying the first tuple.
2. **Full router rebuild $O(N_{\text{total}})$ on every rewrite**: Re-inserting centroids for *all* published segments into a fresh router `R'` on every background rewrite scales maintenance cost with total index size rather than batch size.
3. **Per-batch $k = \lceil\sqrt{n_{\text{live}}}\rceil$ fragments clustering**: Sizing `lists` from each rewrite batch's `n_live` produces many small-$k$ segments over time (each with its own centroid page and router entries) instead of merging small segments into fewer, better-clustered WARM/COLD segments.
4. **Fixed `router_top_m` across heterogeneous list sizes**: When segments have widely different `n_live` (and average list size $\approx \sqrt{n_{\text{live}}}$), routing a fixed number of lists `router_top_m` scans an unpredictable number of candidates per query, making latency and recall sensitive to segment age distribution.
