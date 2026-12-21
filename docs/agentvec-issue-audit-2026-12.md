# AgentVec Issue Audit (2026-12)

- **Branch**: `agentvec-audit-fixes` (branched from `agentvec-vamana-only` `745c245`)
- **Status**: **All 30 audit findings (`AV-01`..`AV-30`) fixed and verified on BMS PostgreSQL 17.5** (144/144 pure-Rust unit tests + full live `tests/agentvec_audit_gates.sh` acceptance & adversarial OOM/memory-leak attack suite `ATK-01`..`ATK-07`, zero relcache/buffer leaks)
- **Date**: 2026-12-21
- **Scope**:
  - Initial audit (`AV-01`..`AV-16`): `agentvec` access method, shared `ivf`/`rabitq` scan & build paths, commits `14e4aaf`..`745c245`, and `.design/agentvec_vamana_write_path.md` (`014aaee`).
  - Production-readiness & MVCC deep dive (`AV-07`, `AV-17`..`AV-26`): full codebase review across `agentvec/*`, `ivf/*`, `hnswsq/*`, `quantization/*`, and `util/*`.
  - Build-stage & Query-stage OOM audit (`AV-27`..`AV-30`): quantitative memory accounting across PostgreSQL memory contexts (`palloc`), Rust heap (`malloc`), thread-locals, DSM, and `shared_buffers` RSS.

## Summary

| ID | Severity | Status | Category | Location | Summary |
| :--- | :--- | :--- | :--- | :--- | :--- |
| AV-01 | **P0** | Fixed & Verified | Correctness | `agentvec/scan.rs`, `quantization/rabitq*.rs` | Bound-driven early termination (`e0472fb`) treated RaBitQ's 1-sigma heuristic margin as a strict lower bound with `xs_recheckorderby = false` (resolved via Option A calibrated $z$-sigma + sub-Gaussian LUT slack) |
| AV-02 | **P0** | Fixed & Verified | Correctness | `ivf/scan.rs`, `ivf/build.rs`, `agentvec/scan.rs` | Cosine (`<=>`) and Inner Product (`<#>`) were broken on `IvfRaBitQ` WARM segments |
| AV-03 | **P0** | Fixed & Verified | Correctness | `agentvec/consolidate.rs` | Consolidation Pass 1 fetched `exact_vector` for calibrated layouts but pushed clamped inline `vector` into the reservoir |
| AV-04 | **P0** | Fixed & Verified | Concurrency | `agentvec/insert.rs`, `hnswsq/insert.rs` | Insert vs. seal/consolidate TOCTOU race could silently lose committed rows into an already-retired segment |
| AV-05 | **P0** | Fixed & Verified | Concurrency | `agentvec/consolidate.rs` | Concurrent consolidation claimed the same `Retiring` segment and published duplicate WARM segments |
| AV-06 | **P1** | Fixed & Verified | Concurrency | `agentvec/scan.rs`, `agentvec/router.rs` | Missing `scan_lock_page` `ShareLock` during HNSW and router scans raced with `ambulkdelete` -> `vacuum_region` |
| AV-07 | **P0** | **Fixed & Verified (Phase 7)** | MVCC / HOT | `agentvec/insert.rs`, `agentvec/consolidate.rs` | Replaced raw `heap_fetch` with Table AM `index_fetch_tuple` bound to `xs_snapshot` (scan) and `OldestXmin` + `HeapTupleSatisfiesVacuum` HOT-chain walk (consolidation) |
| AV-08 | **P1** | Fixed & Verified | Storage / PG18 | `ivf/entry.rs` | `smgrreadv` in `read_burst` split at `RELSEG_SIZE` (1 GB) boundaries for PG 18 compatibility |
| AV-09 | **P1** | Fixed & Verified | Vacuum / Space | `agentvec/vacuum.rs`, `agentvec/directory.rs` | Step 1 (`IvfRaBitQ` dead-count accounting) + Step 2 (physical block reclamation via `AV-19`) both complete |
| AV-10 | **P1** | Fixed & Verified | PG AM Contract | `agentvec/build.rs`, `util/page.rs` | `ambuildempty` writes to `INIT_FORKNUM`; verified UNLOGGED crash recovery on PG 17.5 |
| AV-11 | **P2** | Fixed & Verified | Limits | `agentvec/router.rs`, `agentvec/options.rs` | Synthetic router TID `(segment_id, list_id + 1)` enforces `ivf_lists <= 2047` and `segment_id < InvalidBlockNumber` |
| AV-12 | **P2** | Fixed & Verified | Performance | `agentvec/scan.rs`, `agentvec/insert.rs` | `BinaryHeap` candidate ordering and scan-lifetime `HeapVectorReader` |
| AV-13 | **P2** | Fixed & Verified | Performance | `agentvec/scan.rs`, `agentvec/router.rs` | Per-backend centroid cache (byte-bounded via `AV-28c`), $O(n)$ Floyd heapify, and thread-local scratch reuse |
| AV-14 | **P2** | Fixed & Verified | Scaling | `agentvec/router.rs`, `agentvec/options.rs` | Router `ef_search` scales with `router_top_m` (`max(64, router_top_m * 8)`) + `agentvec.router_ef_search` GUC |
| AV-15 | **P2** | Fixed & Verified | Memory / I/O | `agentvec/consolidate.rs` | Byte-budgeted Pass-2 per-list buffering (`AV-27a`) and targeted range flushes (`AV-29c`) |
| AV-16 | **Design** | Fixed & Verified | v2 Write Path | `.design/agentvec_vamana_write_path.md` | Resolved v2 spec tensions in Section 11 (`fp16` HOT default, incremental router + lazy rebuild, size-tiered WARM merge, candidate-budgeted routing) |
| AV-17 | **P0** | **Fixed & Verified (Phase 7)** | Crash / Corrupt | `agentvec/build.rs`, `agentvec/insert.rs`, `hnswsq/*`, `ivf/*`, `pg_vector.rs` | Typmod `[1, MAX_DIM]` validation, expression index guard, and `NaN`/`Inf` rejection across build, insert, and scan |
| AV-18 | **P0** | **Fixed & Verified (Phase 7)** | Clustering Math | `ivf/centroid.rs` | Spherical k-means (`1 - cos` seeding + unit-norm Lloyd's means) for Cosine & Inner Product; fixed negative-distance re-seeding & convergence |
| AV-19 | **P1** | **Fixed & Verified (Phase 8)** | Storage Bloat | `agentvec/directory.rs`, `agentvec/vacuum.rs`, `agentvec/meta_page.rs`, `util/page.rs` | Advisory-lock-synchronized retired segment harvesting, extent free-list + FSM recycling in `amvacuumcleanup` |
| AV-20 | **P1** | **Fixed & Verified (Phase 7)** | Crash / UB | `agentvec/scan.rs`, `ivf/scan.rs`, `hnswsq/scan.rs` | `SK_ISNULL` checks across all 3 AMs, `std::ptr::write` in `ivf/scan.rs`, preallocated `orderbyvals`, and `-inf` reorder bound in standalone `ivf` |
| AV-21 | **P1** | **Fixed & Verified (Phase 7)** | Correctness | `agentvec/scan.rs` | Added `emitted_tids: HashSet<ItemPointer>` scan-side deduplication across segments |
| AV-22 | **P1** | **Fixed & Verified (Phase 8)** | Router Decay | `agentvec/router.rs`, `agentvec/vacuum.rs` | Stale router centroid GC and atomic router rebuild when retired centroids exceed 30% |
| AV-23 | **P1** | **Fixed & Verified (Phase 8)** | Planner / Stats | `agentvec/mod.rs`, `agentvec/scan.rs` | Sublinear routed ANN `agentvec_amcostestimate` (selects Index Scan with `enable_seqscan = on`) + `pgstat_count_index_scan` |
| AV-24 | **P2** | **Fixed & Verified (Phase 8)** | Fragmentation | `agentvec/consolidate.rs`, `agentvec/maintenance.rs` | WARM-to-WARM size-tiered / dead-ratio compaction (`agentvec_compact_warm`) using `warm_segment_target_rows` |
| AV-25 | **P2** | **Fixed & Verified (Phase 8)** | Perf / Tuning | `ivf/entry.rs`, `quantization/rabitq.rs` | Calibrated `margin_bit_scale(num_bits)` lower-bound scaling for 2/4/8-bit RaBitQ |
| AV-26 | **P2** | **Fixed & Verified (Phase 8)** | Ops / Lifecycle | `agentvec/maintenance.rs`, `agentvec/insert.rs` | SPI-free advisory-locked worker auto-launch (`maybe_launch_worker_nonblocking`) on live HOT seals after restarts |
| AV-27 | **P0** | **Fixed & Verified (Phase 6)** | **Build OOM** | `ivf/build.rs`, `agentvec/router.rs`, `ivf/entry.rs` | Global byte-budgeted `Pass2Accumulator` (no `lists * 1000` floor), streaming 32-row SoA transpose `<= 4 MiB`, and per-centroid resettable `MemoryContext` in router build |
| AV-28 | **P0** | **Fixed & Verified (Phase 6)** | **Query OOM** | `hnswsq/utils.rs`, `agentvec/scan.rs`, `hnswsq/scan.rs`, `ivf/centroid_page.rs` | `ByteArena` + resettable `tmp_ctx` (0 kB LATERAL leak), `work_mem`/`agentvec.max_scan_candidates` bounded heaps, and byte-bounded `agentvec.centroid_cache_mb` LRU keyed by `(Oid, RelFileNumber, segment_id, ItemPointer)` |
| AV-29 | **P1** | **Fixed & Verified (Phase 6)** | **Build OOM** | `ivf/centroid.rs`, `hnswsq/build.rs`, `util/page.rs` | `reservoir_ram_budget` centroid deductions, `BAS_BULKWRITE`/`BAS_VACUUM` ring buffers, and targeted `flush_block_range` |
| AV-30 | **P1** | **Fixed & Verified (Phase 6)** | **Query OOM** | `ivf/entry.rs`, `agentvec/router.rs`, `hnswsq/insert.rs`, `agentvec/flat.rs` | `<= 4 MiB` `IvfSegment` cap bounding `IvfEntryReader.scratch`, post-query thread-local scratch shrink-back, and `BAS_BULKREAD` on FLAT sweeps |

---

## 1. Critical Correctness & Mathematical Soundness Bugs (Phase 1 — Fixed in `4a13176`)

### AV-01: Bound-driven early termination (`e0472fb`) relies on a non-guaranteed lower bound
- **Status**: **Fixed in `4a13176` (Option A)**
- **Locations**:
  - `pgvectorscale/src/access_method/agentvec/scan.rs` (`ScanCursor`, `frontier`, `amgettuple`, `emit`)
  - `pgvectorscale/src/access_method/quantization/rabitq.rs` (`estimate_l2_fields`, `RabitqFastScan::new`)
  - `pgvectorscale/src/access_method/quantization/rabitq_fastscan.rs` (`estimate_batch_raw`, `estimate_batch_2bit`, `estimate_from_full_dot`)
- **Root Cause**:
  Commit `e0472fb` removed `rerank_k` and made `amgettuple` emit `head` whenever `head.dist <= frontier`, setting `xs_recheckorderby = false` and `xs_orderbyvals = NULL`. However, RaBitQ's subtracted margin `margin_factor * ||rq||` (`2 * ||ro|| * ||rq|| / sqrt(D)`) is a ~1-sigma probabilistic scale term, and 1-bit/2-bit FastScan quantize the distance LUT to `u8` with unmodeled rounding error.
- **Resolution**:
  Adopted calibrated $z$-sigma margin (`agentvec.bound_sigma`, default `2.0`) plus sub-Gaussian LUT quantization slack ($\varepsilon_{\text{LUT}} = z\sqrt{M/3}\,\Delta$ for 1-bit; $z\sqrt{5M/12}\,\Delta$ for 2-bit, $M = D/4$) folded into `b_full` / `b_2bit` with $+0$ on-disk bytes and $0$ extra SIMD instructions.

### AV-02: Cosine (`<=>`) and Inner Product (`<#>`) are broken on `IvfRaBitQ` WARM segments
- **Status**: **Fixed in `4a13176`**
- **Locations**: `ivf/scan.rs`, `ivf/build.rs`, `agentvec/scan.rs`, `quantization/rabitq*.rs`
- **Resolution**:
  Normalized Cosine vectors in `ivf/build.rs`, scaled unit-vector L2² lower bounds by `0.5` for Cosine, and added metric-aware Inner Product estimation (`-c·q + <r_o, r_q> - z * ||r_o|| * ||r_q|| * 2/sqrt(D)`) without clamping negative distances to `0.0`.

### AV-03: Consolidation Pass 1 trains centroids on clamped inline vectors instead of fetched exact vectors
- **Status**: **Fixed in `4a13176`**
- **Location**: `pgvectorscale/src/access_method/agentvec/consolidate.rs`
- **Resolution**:
  Pass 1 now pushes `&exact_vector` into `reservoir` whenever `needs_calibration` fetches from `HeapVectorReader`.

---

## 2. Concurrency, MVCC & Crash-Safety Races

### AV-04: Insert vs. seal/consolidate TOCTOU race can silently lose committed rows
- **Status**: **Fixed in `4a13176`**
- **Locations**: `agentvec/insert.rs`, `hnswsq/insert.rs`, `agentvec/directory.rs`
- **Resolution**:
  Persisted `header.state = QueuedForMigration` under `RegionUpdateBarrierGuard` and added `insert_tuple_on_disk_checked` callback verification after `ShareLock` acquisition and `ExclusiveLock` upgrade.

### AV-05: Concurrent consolidation publishes duplicate WARM segments
- **Status**: **Fixed in `4a13176`**
- **Location**: `agentvec/consolidate.rs`
- **Resolution**:
  Added non-blocking per-index `ConditionalLockPage(index, CONSOLIDATE_LOCK_PAGE, ExclusiveLock)` guard (`ConsolidateLockGuard`).

### AV-06: Missing `scan_lock_page` during HNSW and router scans
- **Status**: **Fixed in `4a13176`**
- **Locations**: `agentvec/scan.rs`, `agentvec/router.rs`
- **Resolution**:
  Added RAII `RegionScanLockGuard` acquiring `ShareLock` on `scan_lock_page(base)` around all HNSW and router searches.

### AV-07: Raw `heap_fetch` drops PG HOT chains, ignores `xs_snapshot`, and loses MVCC rows on consolidation
- **Status**: **Open — Upgraded to P0 for Production Readiness (Phase 7)**
- **Locations**:
  - `pgvectorscale/src/access_method/agentvec/insert.rs:880-905` (`HeapVectorReader::fetch_with`)
  - `pgvectorscale/src/access_method/agentvec/scan.rs:483-536` (`rerank_batch`)
  - `pgvectorscale/src/access_method/agentvec/consolidate.rs:133-295` (`consolidate_inner`)
- **Root Causes & Practical Production Impact**:
  1. **Silent data loss on routine non-vector `UPDATE`s (PostgreSQL HOT chains)**:
     In PostgreSQL, any `UPDATE` that does not modify an indexed column and fits on the same heap page (e.g., `UPDATE items SET updated_at = now(), click_count = click_count + 1`) creates a **Heap-Only Tuple (HOT)** chain: the index retains only the **root line pointer** `(blk, root_off)`, which becomes an `LP_REDIRECT` pointing to the new tuple offset on the page.
     `HeapVectorReader::fetch_with` calls raw `pg_sys::heap_fetch(self.heap_rel, pg_sys::GetActiveSnapshot(), &mut htup, &mut buffer, true)`. Unlike `heap_hot_search_buffer` / `table_index_fetch_tuple`, raw `heap_fetch` looks up the single offset `htup.t_self` and returns `false` on `LP_REDIRECT` or when the root version's `xmax` committed! Consequently, **every HOT-updated row silently disappears** from WARM/quantized-HOT reranking and from calibrated (`sq8`/`f8`) segment consolidation.
  2. **Cursor / Portal / Worker snapshot mismatch**:
     `GetActiveSnapshot()` is not guaranteed to match `(*scan).xs_snapshot` (e.g., `DECLARE c CURSOR WITH HOLD`, scrollable portals, SPI/PLpgSQL sub-contexts) and can be `NULL` in background contexts where no active snapshot was pushed (`PG_TRY` / SIGSEGV risk).
  3. **MVCC visibility violation & two-pass drift during consolidation**:
     `consolidate_inner` walks the source segment twice (Pass 1 reservoir, Pass 2 assignment) fetching calibrated vectors under the consolidator's active snapshot, then immediately flips the source segment from `Retiring` to `Retired` (unsearchable). Any row deleted shortly before consolidation is omitted from the new WARM segment, so concurrent `REPEATABLE READ` / `SERIALIZABLE` transactions (or long analytical queries) whose snapshot predates that `DELETE` silently lose visible rows mid-transaction.
- **Sound Two-Part Fix**:
  - **Part A (Scan path)**: Replace raw `heap_fetch` in `HeapVectorReader` with PostgreSQL's Table AM index-fetch protocol (`index_fetch_begin` / `table_index_fetch_tuple` looping while `call_again` is true / `index_fetch_end`) parameterized by explicit `(*scan).xs_snapshot` (asserting MVCC snapshot validity).
  - **Part B (Calibrated consolidation path)**: Use `GetOldestNonRemovableTransactionId(heap_rel)` + HOT-chain traversal checking `HeapTupleSatisfiesVacuum(htup, OldestXmin, buffer) != HEAPTUPLE_DEAD`. Because modifying the indexed vector column itself is never a PG HOT update, every version in a single HOT chain carries the **exact same vector**; keeping one entry per root TID whenever *any* tuple in its HOT chain is non-`HEAPTUPLE_DEAD` preserves full MVCC visibility for all active snapshots while keeping immediate atomic segment retirement (`Retiring -> Retired`) and zero duplicate TIDs.

---

## 3. PostgreSQL Access Method Contract & Storage Defects (Phase 4 — Fixed/Partial in `4a13176`)

### AV-08: `smgrreadv` crosses 1 GB relation segment boundaries on PG 18
- **Status**: **Fixed in `4a13176`** (`next_burst_chunk` in `ivf/entry.rs:483-491`)

### AV-09: Broken vacuum accounting and space reclamation
- **Status**: **Step 1 Fixed in `4a13176`; Step 2 Tracked as `AV-19`**
- **Note**: `ambulkdelete` now scans `IvfRaBitQ` TIDs against `callback` to maintain accurate `dead_entries` and `num_index_tuples`. Physical block reclamation is detailed in `AV-19`.

### AV-10: `ambuildempty` writes to `MAIN_FORKNUM` instead of `INIT_FORKNUM`
- **Status**: **Fixed in `4a13176`** (`WritablePage::new_in_fork` + `log_newpage_buffer` on `INIT_FORKNUM`)

### AV-11: Router TID encoding limits
- **Status**: **Fixed in `4a13176`** (`MAX_IVF_LISTS = 2047`, `segment_id < InvalidBlockNumber`)

---

## 4. Performance & Algorithmic Scaling Issues (Phase 3 — Fixed in `4a13176`)

### AV-12: `amgettuple` / `rerank_batch` hot-path regressions
- **Status**: **Fixed in `4a13176`** (`BinaryHeap<Reverse<DistTid>>` + scan-lifetime `HeapVectorReader`)

### AV-13: Per-query centroid reload, full candidate sort, and per-segment `Visited` allocations
- **Status**: **Fixed in `4a13176`** (Centroid LRU cache, `BinaryHeap::from` Floyd heapify, `REGION_SEARCH_SCRATCH`; cache byte-cap defect tracked in `AV-28c`)

### AV-14: Fixed `ROUTER_EF_SEARCH = 64` degrades routing recall as segments accumulate
- **Status**: **Fixed in `4a13176`** (`ef_search = max(64, router_top_m * 8)` + `agentvec.router_ef_search` GUC)

### AV-15: Consolidation memory blowup and full-index buffer flush
- **Status**: **Fixed in `4a13176`** (Bounded Pass-2 flushing in `consolidate.rs`; remaining floor and `FlushRelationBuffers` overhead tracked in `AV-27a` / `AV-29c`)

---

## 5. Architectural Risks in the v2 Vamana Write-Path Design (`014aaee`)

- **Status**: **Documented in `.design/agentvec_vamana_write_path.md` Section 11 (`4a13176`)**
  1. Default HOT layout changed from `ieeefp8` to `fp16` (`ieeefp16`) so clamped `-INFINITY` bounds do not defeat early termination.
  2. Router updates stay incremental with lazy rebuild at `>30%` dead centroids instead of $O(N_{\text{total}})$ rebuilds per batch.
  3. Size-tiered WARM compaction merges small segments and sizes $k = \lceil\sqrt{n_{\text{merged}}}\rceil$.
  4. Routing stop condition budgeted by expected candidate count rather than fixed list count across heterogeneous segments.

---

## 6. Remaining Production-Readiness Defects (`AV-17`..`AV-26`)

### AV-17 (P0): Unguarded expression indexes, untyped `vector` columns, and `NaN`/`Inf` inputs
- **Locations**:
  - `agentvec/insert.rs:835` (`attnum = *(*rd_index).indkey.values.as_ptr() as i32`)
  - `agentvec/build.rs:94-103`, `ivf/build.rs:154-162`, `hnswsq/build.rs` (`attr.atttypmod as usize`)
  - `agentvec/insert.rs:647`, `agentvec/scan.rs:212`, `ivf/build.rs:479, 513`
- **Root Causes**:
  1. **Expression index crash (`CREATE INDEX ON t USING agentvec ((v::vector(128)) ...)`)**: PostgreSQL stores `indkey.values[0] == 0` for expression indexes. `HeapVectorReader` passes `attnum = 0` directly to `pg_sys::slot_getattr(self.slot, 0, ...)`, reading before `tts_values[0]` (UB / SIGSEGV).
  2. **Untyped `vector` column (`CREATE TABLE t (v vector)` without dimension typmod)**: `attr.atttypmod` is `-1`; casting `-1i32 as usize` wraps to `18446744073709551615` (`usize::MAX`), causing immediate capacity-overflow panic in `Vec::with_capacity(dim)`.
  3. **`NaN` / `Inf` vector elements**: Unlike `pgvector`, neither `aminsert`, `ambuild`, nor `amrescan` rejects `NaN` or `Inf` coordinates. A single `NaN` coordinate poisons HNSW greedy descent, k-means centroid means, and RaBitQ `sum_of_x2` / `l1_of_rotated` norms permanently.
- **Fix**:
  - Validate `atttypmod >= 1 && atttypmod <= MAX_DIM` with a clean `ereport!(ERROR, ERRCODE_INVALID_PARAMETER_VALUE, "column does not have dimensions")` in `ambuild`, `ambuildempty`, and `amvalidate`.
  - Either reject expression indexes (`indkey.values[0] == 0`) cleanly at `ambuild` time with `ERRCODE_FEATURE_NOT_SUPPORTED`, or evaluate `RelationGetIndexExpressions(index)` via an `ExprContext` in `HeapVectorReader`.
  - Reject `NaN`/`Inf` coordinates on `ambuild` / `aminsert` (error or skip per pgvector convention) and return 0 rows (or error on `Inf`/`NaN`) in `amrescan`.

### AV-18 (P0): Broken Cosine and Inner Product k-means clustering (`lloyds_algorithm_from`)
- **Location**: `pgvectorscale/src/access_method/ivf/centroid.rs:265-340`
- **Root Causes**:
  1. **Cosine centroids are not re-normalized**: After computing arithmetic cluster means `new_centroids[c][j] /= count` (`centroid.rs:326`), `lloyds_algorithm_from` never normalizes `centroids[c]` back to unit length! Yet `distance_cosine` (`distance/mod.rs`) assumes **both** inputs are unit vectors (`1.0 - dot(a, b)` with `debug_assert!` on unit norm). Sub-unit centroid norms (`||c|| < 1`) distort `1 - c·x` during subsequent Lloyd's iterations, Pass-2 assignment, and WARM probe selection, biasing large diffuse clusters toward larger distances (`1 - ||c|| cos θ > 1 - cos θ`) and triggering `debug_assert!` panics in debug builds.
  2. **Inner Product (`<#>`) Lloyd's collapse, re-seed skip, and non-convergence**:
     - Minimizing `-dot(x, c)` with unconstrained Euclidean means (`mean(C_k)`) causes the cluster with the largest mean norm `||c_k||` to capture almost all points aligned in its half-space (spherical k-means / normalized directions are required for IP IVF partitioning so centroids partition angularly rather than collapsing to one high-norm vector).
     - Empty-cluster re-seeding (`centroid.rs:314`) checks `if !residual.is_finite() || residual <= 0.0 { continue; }`. For Inner Product, `best_dist = -dot(x, c)` is **negative** for every positively aligned vector, so empty clusters are **never re-seeded**!
     - Convergence (`centroid.rs:335`) checks `max_movement <= CONVERGENCE_EPSILON * mean_residual.max(f64::MIN_POSITIVE)`. Because `mean_residual < 0` for IP, `.max(f64::MIN_POSITIVE)` sets the threshold to `2.2e-308`, forcing all 100 Lloyd's iterations every build.
- **Fix**:
  - Normalize `centroids[c]` via `preprocess_cosine` at the end of every Lloyd's iteration (and initial seeding) for both `DistanceType::Cosine` and `DistanceType::InnerProduct` (spherical k-means for angular IVF partitioning, while RaBitQ still encodes true unnormalized residuals `x - c` for IP).
  - Fix empty-cluster re-seeding to reject only `!residual.is_finite()` (and exact zero-distance duplicates relative to cluster scale), and use `mean_residual.abs()` in the convergence threshold.

### AV-19 (P1): Zero physical block reclamation for retired segments and old directory chains
- **Locations**: `agentvec/directory.rs`, `agentvec/meta_page.rs`, `agentvec/vacuum.rs`, `agentvec/consolidate.rs`
- **Root Cause**:
  Every HOT seal + consolidation allocates new blocks via `RelationGetNumberOfBlocksInFork` / `WritablePage::new` and flips the old HOT segment to `SegmentState::Retired`. Similarly, every `directory.store(index)` appends a brand-new `ChainTape` at EOF (`meta.directory_blocks` is stored and never freed). Neither PostgreSQL's Free Space Map (`RecordFreeIndexPage`) nor an internal extent allocator ever recycles retired HNSW blocks, retired WARM blocks, or superseded directory pages.
- **Failure Mode**:
  Continuous ingestion + consolidation grows the index file monotonically on disk forever (100% write amplification of every consolidated HOT segment remains permanently allocated until `REINDEX`).
- **Fix**:
  Record `[start_block, num_blocks)` extents on `AgentVecSegmentMeta` (and retired directory chains), gate reclamation on `OldestXmin` / active-scan epoch quiescence in `amvacuumcleanup`, and recycle reclaimed pages via PostgreSQL's FSM (`RecordFreeIndexPage` + `GetFreeIndexPage` for single-page items and an index-level free-extent list for contiguous `smgrreadv` SoA segments).

### AV-20 (P1): `ORDER BY v <-> NULL` SIGSEGV and uninitialized assignment UB in `ivf/scan.rs`
- **Locations**: `agentvec/scan.rs:248-257`, `ivf/scan.rs:291-295, 314-325`, `hnswsq/scan.rs:787`
- **Root Causes**:
  1. In PostgreSQL's index AM protocol, `ORDER BY v <-> NULL` (common in parameterized prepared statements or `LATERAL` joins when a row's embedding is `NULL`) passes a `ScanKeyData` with `(orderby.sk_flags & pg_sys::SK_ISNULL as i32) != 0` and `sk_argument == Datum(0)`. Checking `!orderby.sk_argument.is_null()` catches literal `0`, **except** if `SK_ISNULL` is set with non-zero datum garbage, or if `norderbys > 0` with `SK_ISNULL` leaves `state.query` empty/stale. Explicitly checking `(orderby.sk_flags & pg_sys::SK_ISNULL as i32) != 0` is mandatory in PG AMs.
  2. In `ivf/scan.rs:294`, `ambeginscan` allocates `scan_state_ptr` with `palloc0` and executes `*scan_state_ptr = scan_state;`, which runs `Drop` on an all-zero `IvfScanState` (`Vec<f32>`, `Vec<DistTid>`, `Option<...>`) — undefined behavior if any non-zero-niche field is added — instead of `std::ptr::write(scan_state_ptr, scan_state)`.

### AV-21 (P1): Missing scan-side emitted-TID deduplication across segments
- **Location**: `pgvectorscale/src/access_method/agentvec/scan.rs:584-608`
- **Root Cause**:
  `AgentVecScanState` merges candidates from multiple segments (active HOT pool + retiring HOT + WARM segments) without tracking emitted `ItemPointer`s in a `HashSet<ItemPointer>`. While normal single-insert flow places each TID in one segment, any crash/retry boundary or future segment merge window where a TID appears in two segments during transition causes the index scan to return duplicate heap rows for a single query.
- **Fix**:
  Add `emitted_tids: HashSet<ItemPointer>` to `AgentVecScanState` (cleared on `reset()`) and skip any candidate whose `tid` was already emitted in the current scan.

### AV-22 (P1): Router Vamana graph never prunes retired segments' centroids
- **Location**: `pgvectorscale/src/access_method/agentvec/router.rs:150-248`
- **Root Cause**:
  `add_segment_centroids` appends up to `2,047` nodes per WARM segment into the embedded `hnswsq` router region, and `route` merely skips nodes whose `segment_id` is no longer `Published` (`directory.get(segment_id)` / `is_searchable()`). When WARM segments are later compacted or retired (`AV-19`/`AV-24`), dead centroid nodes remain wired into the router graph forever, consuming `ef_search` hops and starving live segments.
- **Fix**:
  Mark retired segments' router nodes deleted via `vacuum_region` (when dead ratio < 30%) and atomically rebuild the router region into a fresh `router_base'` when dead centroids exceed 30% of router graph size.

### AV-23 (P1): Broken planner cost estimate (`amcostestimate`) and missing `pg_stat_user_indexes` counters
- **Locations**: `pgvectorscale/src/access_method/agentvec/mod.rs:362-395`, `agentvec/scan.rs`
- **Root Causes**:
  1. `agentvec_amcostestimate` leaves `costs.numIndexTuples = indexinfo_ref.tuples` (100% of the table!) before calling `genericcostestimate`. For `SELECT ... ORDER BY v <-> q LIMIT 10` on a 10M-row table without `SET enable_seqscan = off`, PostgreSQL's planner frequently estimates the `agentvec` index scan as costing **more than a parallel `SeqScan` + Top-N heapsort**, silently bypassing the index in production!
  2. `agentvec/scan.rs` never calls `pgstat_count_index_scan(index)` (or `pgstat_count_index_tuples`), so `pg_stat_user_indexes.idx_scan` and `idx_tup_read` remain `0` forever, breaking production observability and unused-index monitors.
- **Fix**:
  Estimate `costs.numIndexTuples` from `HOT live entries + router_top_m * (ivf_probes / ivf_lists) * avg_warm_entries` (matching pgvector/diskann cost modeling), and call `pgstat_count_index_scan` in `amgettuple` on initial cursor construction.

### AV-24 (P2): No WARM-to-WARM compaction (`warm_segment_target_rows` unused)
- **Locations**: `agentvec/options.rs`, `agentvec/consolidate.rs`, `agentvec/maintenance.rs`
- **Root Cause**:
  `warm_segment_target_rows` (default `1,000,000`) is parsed in `TSVAgentVecOptions` and never read anywhere. Sealing `hot_segment_max_rows = 100,000` segments produces 1,000 separate WARM segments at 100M rows (each with its own metadata, centroid page, and router nodes).
- **Fix**:
  Add background WARM size-tiered merge in `maintenance.rs`: when $\ge 4$ small WARM segments (or high-dead-ratio WARM segments) exist below `warm_segment_target_rows`, merge their live rows (re-fetching heap vectors via `AV-07` `OldestXmin` reader) into one `warm_segment_target_rows` WARM segment and retire the sources.

### AV-25 (P2): Over-conservative 2/4/8-bit `margin_factor` and scalar-only IP FastScan
- **Locations**: `ivf/entry.rs:124`, `quantization/rabitq_fastscan.rs:514-568`
- **Root Causes**:
  1. `serialize_entries` computes `margin_factor = 2.0 * sqrt(sum_of_x2) / sqrt(dim)` regardless of `num_bits`. For 2-bit, 4-bit, and 8-bit RaBitQ, quantization error shrinks as $\approx 1 / (2^b - 1)$, so applying the 1-bit error radius forces `amgettuple` to rerank almost as many heap tuples on 4/8-bit as on 1-bit, wasting the storage cost of higher bit-widths.
  2. `estimate_batch_ip_1bit` and `estimate_batch_ip_2bit` only implement scalar loops rather than dispatching to AVX2 / AVX-512 / NEON `pshufb`/`tbl` kernels (unlike L2 `estimate_batch_raw` / `estimate_batch_2bit`, which share the exact same packed-code dot-product core!).

### AV-26 (P2): Background maintenance worker does not survive PostgreSQL restarts
- **Locations**: `agentvec/maintenance.rs`, `lib.rs` (`_PG_init`)
- **Root Cause**:
  `ensure_maintenance_worker_running` is only invoked from `agentvec::build::ambuild` and registers a dynamic worker with `bgw_restart_time = BGW_NEVER_RESTART` (`None`). After any `pg_ctl restart`, container reschedule, or HA failover, **no maintenance worker is running** until someone executes a new `CREATE INDEX USING agentvec`! Inserts into existing indexes accumulate sealed HOT segments indefinitely, degrading every query into scanning dozens of HNSW segments.
- **Fix**:
  Trigger `ensure_maintenance_worker_running()` lazily from `seal_hot_and_open_new` whenever a HOT segment seals (cheap shared-memory latch/PID check) and optionally register a static launcher in `_PG_init` when `pgvectorscale` is in `shared_preload_libraries`.

---

## 7. Build-Stage & Query-Stage Out-Of-Memory (OOM) Audit (`AV-27`..`AV-30`)

Production PostgreSQL deployments (especially Kubernetes / cloud pods with cgroup memory limits, `maintenance_work_mem = 64MB`, `work_mem = 4MB`, and 20–100 concurrent backends) face **severe OOM hazards** in both the build/consolidation path and the query path. Below are the exact root causes and memory formulas verified directly in the code.

### AV-27 (P0 — Build & Consolidation OOM): Pass-2 `MIN_SEGMENT_ENTRIES = 1_000` floor (`1.3–8.7 GB` peak) & Router `palloc` leak

#### AV-27a: `entries_per_segment` `MIN_SEGMENT_ENTRIES = 1_000` ignores `maintenance_work_mem`
- **Locations**:
  - `pgvectorscale/src/access_method/ivf/build.rs:34, 42-48, 250, 396` (`MIN_SEGMENT_ENTRIES`, `entries_per_segment`)
  - `pgvectorscale/src/access_method/ivf/entry.rs:345-391` (`IvfEntryWriter::finish`, `seal_entries`)
  - `pgvectorscale/src/access_method/agentvec/consolidate.rs:205-208` (`max_total_buffered`)
- **Exact Code & Math**:
  ```rust
  const MIN_SEGMENT_ENTRIES: usize = 1_000;
  fn entries_per_segment(num_lists: usize, num_bits: u8, dim: usize) -> usize {
      let code_bytes = dim.saturating_mul(num_bits as usize) / 8;
      let entry_bytes = 56 + code_bytes;
      let budget = crate::access_method::build::training_budget_bytes();
      (budget / (num_lists.max(1).saturating_mul(entry_bytes).max(1)))
          .clamp(MIN_SEGMENT_ENTRIES, MAX_SEGMENT_ENTRIES)
  }
  ```
  Three compounding memory bugs exist here:
  1. **Unconditional `1_000` per-list floor**: Even if `maintenance_work_mem = 64MB` (`training_budget_bytes() = 16MB`), `.clamp(1_000, 10_000)` forces **every one of the `num_lists` buffers** in `assign_state.list_buffers` to hold up to `1,000` `IvfEntry` items simultaneously before sealing!
  2. **`dim` vs. `padded_dim` + `Vec` capacity doubling undercount**: `RabitqQuantizer` pads `dim` to the next power of two (`padded_dim(1536) = 2048`), so `packed_code` is `padded_dim * num_bits / 8` bytes on the Rust heap (plus allocator bucket rounding), while `Vec<IvfEntry>` doubles capacity (`512 -> 1024` slots = `1024 * 56 B`).
  3. **Peak memory numbers (`agentvec` bulk build, `ivf_lists = 2047, dim = 1536`, `padded_dim = 2048`)**:
     $$\text{Peak}_{\text{Pass2}} \approx L \times \left(1024 \cdot \text{sizeof}(\text{IvfEntry}) + 999 \cdot \left(\frac{D_{\text{pad}} \cdot b}{8} + 16\right)\right)$$
     - **`rabitq_bits = 1`** (`code = 256 B`): $2047 \times (57.3\text{ KB} + 271.7\text{ KB}) \approx \mathbf{674\text{ MB}}$ minimum (`>1.1–1.3 GB` with jemalloc/glibc fragmentation + `segments` Vecs) — **10–20x larger than `maintenance_work_mem = 64MB`**!
     - **`rabitq_bits = 4`** (`code = 1024 B`): $2047 \times (57.3\text{ KB} + 1.04\text{ MB}) \approx \mathbf{2.25\text{ GB}}$!
     - **`rabitq_bits = 8`** (`code = 2048 B`): $2047 \times (57.3\text{ KB} + 2.06\text{ MB}) \approx \mathbf{4.34\text{ GB}}$ (and up to **8+ GB** if standalone `ivf` uses `lists = 4096..32768`; at `lists = 32768, 1-bit`, `32768 * 329 KB ≈ 10.8 GB`!).
  4. **`seal_entries` double-buffering spike (`ivf/entry.rs:348, 384`)**: `seal_entries(index, entries)` moves `entries` one-by-one into a fresh `writer.entries` Vec and calls `serialize_entries(&self.entries)` (which allocates `buf` + `row_major` + `transposed` = **$3\times$ code bytes** simultaneously while `self.entries` is still alive!).
- **Fix**:
  - Replace the unconditional per-list `MIN_SEGMENT_ENTRIES = 1_000` floor with a **global entry budget** (`max_total_entries = budget / actual_padded_entry_bytes`), evicting/sealing the largest list buffer (`max_by_key(|v| v.len())`, with a small safety minimum like `32` entries = 1 SIMD FastScan batch) whenever total buffered bytes reach `maintenance_work_mem * 0.5`.
  - Pass `entries` directly into `IvfEntryWriter` without re-pushing, stream transpose 32 rows at a time in `serialize_entries` (eliminating `row_major` + `sign_plane`/`ex_plane` full-segment copies), and free `entries` before allocating page buffers.

#### AV-27b: `router::add_segment_centroids` leaks `palloc`s in caller's transaction memory context
- **Locations**:
  - `pgvectorscale/src/access_method/agentvec/router.rs:146-198` (`add_segment_centroids`)
  - `pgvectorscale/src/access_method/hnswsq/insert.rs:887-917` (`insert_tuple_on_disk_checked` -> `Allocator::Palloc`)
  - `pgvectorscale/src/access_method/agentvec/build.rs:256`, `consolidate.rs:285`, `maintenance.rs:287`
- **Root Cause**:
  `hnswsq::insert::insert_tuple_on_disk_checked` allocates `Element`, `neighbor_list`, per-layer `NeighborArray`s, and `value_ptr` via `Allocator::Palloc` (`pg_sys::palloc` in `CurrentMemoryContext`), plus every visited neighbor during `find_element_neighbors` (`inserting = true`) allocates `pg_sys::palloc(vec_bytes)` inside `load_element_from_tuple` (`hnswsq/utils.rs:804`)!
  In `agentvec::insert::insert_entry` (`insert.rs:781`), each row is wrapped in `PgMemoryContexts::new("agentvec hnsw insert temporary context")` and dropped immediately. **`router::add_segment_centroids` has NO temporary memory context!**
- **Peak Memory Impact**:
  Inserting `2,047` centroids at `dim = 1536` (`vec_bytes = 6,144 B`, `ROUTER_EF_CONSTRUCTION = 100`) visits ~200–400 admitted neighbors per centroid insert:
  $$2047 \times 300 \times 6{,}144\text{ B} \approx \mathbf{3.77\text{ GB}}$$
  leaked directly into `CurrentMemoryContext` (`TopTransactionContext` / build context) during a single `CREATE INDEX` or `agentvec_consolidate()`, and multiplied across all segments converted in one `agentvec_run_maintenance` call!
- **Fix**:
  Wrap each centroid insertion inside `router::add_segment_centroids` (or `insert_tuple_on_disk_checked` itself!) in a resettable `PgMemoryContexts::new("agentvec router insert temporary context")` that resets on every iteration.

---

### AV-28 (P0 — Query-Stage OOM): Quantized HNSW `palloc` leak in `ExecutorState`, Unbounded `estimates` Vec, and `808 MB` `CENTROID_CACHE`

#### AV-28a: `load_element_from_tuple` `palloc` leak into `ExecutorState` on quantized HOT scans & Nested-Loop rescans
- **Locations**:
  - `pgvectorscale/src/access_method/hnswsq/utils.rs:796-810` (`load_element_from_tuple`)
  - `pgvectorscale/src/access_method/hnswsq/scan.rs:64-66, 152, 703, 781, 829` (`scan_load_vec`, `region_candidates`, `tmp_ctx`)
  - `pgvectorscale/src/access_method/agentvec/scan.rs:365-425` (`SegmentAlgorithm::Hnsw` branch in `begin_scan`)
- **Exact Root Cause**:
  1. Whenever `hot_precision != Plain` (i.e., `fp16` / `ieeefp16`, `ieeefp8`, `f8`, `sq8`, `sq16` — **including the recommended v2 `fp16` default!**), `scan_load_vec(support.precision)` returns `true`.
  2. During `region_candidates` -> `search_layer`, every admitted candidate calls `load_element_from_tuple(..., load_vec = true, vec_bytes)`, which executes:
     ```rust
     let p = pg_sys::palloc(vec_bytes).cast::<u8>();
     ```
     in **`pg_sys::CurrentMemoryContext`**!
  3. At `amgettuple` time, `CurrentMemoryContext` is PostgreSQL's **query-lifetime `ExecutorState`**, which is **NOT reset across `amrescan` calls**!
  4. **Fatal Nested-Loop / Lateral Join OOM**: Consider a standard batch retrieval or RAG join query:
     ```sql
     SELECT q.id, d.id
     FROM batch_queries q
     CROSS JOIN LATERAL (
         SELECT id FROM docs ORDER BY embedding <-> q.embedding LIMIT 10
     ) d;
     ```
     With `10,000` outer rows, `dim = 1536` (`fp16` -> `vec_bytes = 3,072 B`), `2` HOT segments, and `~300` admitted candidates per HNSW search:
     $$10{,}000 \text{ rescans} \times 2 \text{ HOT segs} \times 300 \text{ candidates} \times 3{,}072\text{ B} \approx \mathbf{18.4\text{ GB}}$$
     allocated in `ExecutorState` before the statement finishes -> **guaranteed OOM kill**!
  5. *(Bonus finding in standalone `hnswsq/scan.rs`)*: `hnswsq::scan::ambeginscan` (`line 703`) creates `tmp_ctx = PgMemoryContexts::new("hnswsq scan temporary context")` and `amrescan` (`line 781`) resets `state.tmp_ctx`, **but `get_scan_items` and `resume_scan_items` never switch `CurrentMemoryContext` into `state.tmp_ctx`**, so standalone `hnswsq` has the exact same multi-GB `ExecutorState` OOM leak!
- **Fix**:
  - Add a dedicated child `tmp_ctx: PgMemoryContexts` owned by `AgentVecScanState` (reset in `amrescan` and after each HNSW segment's `emit_candidate` loop in `begin_scan`, and dropped in `amendscan`), switching into `tmp_ctx` around `region_candidates` (or better yet, store encoded vector bytes inside `SearchScratch`'s arena / byte slab instead of `pg_sys::palloc`, eliminating `palloc` from `load_element_from_tuple` on scans altogether!).
  - Switch into `state.tmp_ctx` around `get_scan_items` and `resume_scan_items` in `hnswsq/scan.rs` as well.

#### AV-28b: Unbounded `estimates: Vec<Reverse<DistTid>>` at default `search_candidates = 0`
- **Locations**: `pgvectorscale/src/access_method/agentvec/scan.rs:304, 344-475`, `agentvec/options.rs`
- **Exact Root Cause & Math**:
  `search_candidates` defaults to `0` (`None` — "unbounded"). In `begin_scan`, `agentvec` pushes **every candidate** from every probed list of every routed WARM segment (plus all `External` segments, which bypass router filtering, and all `FLAT` / `HNSW` segments) into `estimates: Vec<Reverse<DistTid>>` before popping even 1 tuple!
  - `sizeof(Reverse<DistTid>) == 24` bytes (`f64` dist + 6-byte `ItemPointer` + `bool` + alignment).
  - On a 50M-row index (50 WARM segments of 1M rows, `ivf_lists = 100`, `ivf_probes = 20`, `router_top_m = 8`): each scan pushes $8 \times 200{,}000 = 1{,}600{,}000$ entries = **`38.4 MB`** (`Vec` doubling peak **`~64 MB`**) *per concurrent query* even for `LIMIT 10` (`32` concurrent queries = **`2.0 GB`**).
  - Worse: when `router_base == 0`, or segments are `External`, or `ivf_probes / ivf_lists` is high on a single bulk-built 50M-row segment (`ambuild` creates **one** huge WARM segment of 50M rows! With `ivf_lists = 1000, ivf_probes = 100`, probing 10% of 50M rows pushes **5,000,000** `DistTid` structs = **`120 MB`**, `Vec` capacity doubling **`~200 MB` per query**; at `probes = 200` on 100M rows -> **`480–960 MB` per query**!).
- **Fix**:
  1. Enforce a memory-bounded candidate cap derived from `work_mem` when `search_candidates == 0` (e.g., `max_candidates = (work_mem_bytes / sizeof(Reverse<DistTid>)).max(65_536)`), or maintain a bounded max-heap / two-tier top-$W$ buffer + spill/streaming fallback when total probed rows exceed `work_mem`.
  2. When `bound.is_some()` (`search_candidates = k`), maintain a bounded max-heap of size `k` inside `for_each_candidate` instead of pushing 5M candidates into `segment_candidates` and sorting/truncating afterward (`scan.rs:462-467`).

#### AV-28c: Per-backend `CENTROID_CACHE` bounded by entry count (`64`), NOT bytes (`up to 808 MB / backend`), and `2x` load spike
- **Locations**:
  - `pgvectorscale/src/access_method/agentvec/scan.rs:42-83` (`CENTROID_CACHE_CAPACITY = 64`)
  - `pgvectorscale/src/access_method/ivf/centroid_page.rs:58-75` (`IvfCentroidPage::load`)
- **Exact Math**:
  - At `ivf_lists = 2047, dim = 1536`, one `IvfCentroidPage` (`centroids: Vec<Vec<f32>>`) occupies:
    $$2047 \times (24\text{ B Vec header} + 1536 \times 4\text{ B}) \approx \mathbf{12.63\text{ MB}}$$
  - Caching `64` entries in a thread-local (`CENTROID_CACHE`) retains **$64 \times 12.63\text{ MB} \approx \mathbf{808\text{ MB}}$ permanently per PostgreSQL backend**! Across `50` active connections in a pool, that is **`40.4 GB` of unfreeable Rust heap**, never released on `DROP INDEX` or segment retirement.
  - Furthermore, `IvfCentroidPage` stores `Vec<Vec<f32>>` (2,047 separate heap allocations per page instead of one flat `Vec<f32>` of `k * dim`), and `IvfCentroidPage::load` holds the full serialized `ChainTape` `Vec<u8>` (`12.6 MB`) while rkyv-deserializing into `Vec<Vec<f32>>` (`12.6 MB`), causing a **`25.2 MB`** spike on cache miss.
- **Fix**:
  - Flatten `IvfCentroidPage` in memory to contiguous `data: Vec<f32>` (`num_centroids * dim`), eliminating 2,047 sub-allocations and rkyv nested-`Vec` overhead.
  - Cap `CENTROID_CACHE` by **total bytes** (e.g., `agentvec.centroid_cache_mb`, default `32 MB` per backend) rather than entry count `64`, and evict entries belonging to relations closed/dropped via a relcache invalidation callback (or bounded byte LRU).

---

### AV-29 (P1 — Build & Consolidation Secondary OOMs): K-Means Arrays, HNSW Fallback & `shared_buffers` Cgroup RSS

1. **`AV-29a` — Unbudgeted `lloyds_algorithm_from` arrays (`ivf/centroid.rs:277-281`)**:
   - Allocates `centroids` + `new_centroids` (`2 * k * dim * 4` bytes = `25.1 MB` at `k = 2047, dim = 1536`; `402 MB` in standalone `ivf` at `k = 32768`), plus `assignments` (`4n`), `residuals` (`16n`), and `4 MB` `buf`. Under small `maintenance_work_mem` (e.g., `16–32 MB`), `Reservoir` budgets the sample against `training_budget_bytes()` without subtracting centroid working memory.
   - *Fix*: Flatten `centroids` and `new_centroids` to contiguous `Vec<f32>`, compute centroids in place using one accumulator buffer, and subtract `2 * k * dim * 4` from `Reservoir`'s in-memory threshold so `Sample` spills to `BufFile` earlier when `maintenance_work_mem` is tight.
2. **`AV-29b` — `hnswsq::build_region` unbudgeted 30k `SampleState` & `build_ivf_index_serial` full collect (`hnswsq/build.rs:902-960`, `ivf/build.rs:583`)**:
   - `hnswsq` Pass-0 calibration sampling (`SampleState`) allocates up to `30,000` `Vec<f32>` in RAM (`184 MB` at `dim = 1536`) ignoring `maintenance_work_mem`, and parallel workers allocate private `Visited` + `SearchScratch` on top of the full `maintenance_work_mem` DSM graph. Also `build_ivf_index_serial` (`ivf/build.rs:583`, public helper) collects `assigned: Vec<(u16, RabitqVector)>` for the entire input slice in RAM.
   - *Fix*: Bound `hnswsq` calibration reservoir by `training_budget_bytes()`, deduct worker-private scratch from DSM `memory_total`, and deprecate/remove or batch `build_ivf_index_serial`.
3. **`AV-29c` — Missing `BAS_BULKWRITE` BufferAccessStrategy & whole-index `FlushRelationBuffers` (`util/page.rs:150`, `ivf/build.rs:297, 444`, `consolidate.rs:384`)**:
   - Extending thousands of `IvfEntry` blocks via `ReadBufferExtended(..., RBM_NORMAL, NULL)` dirties the entire `shared_buffers` pool; in Kubernetes/Docker pods where cgroup `memory.max` counts `Shared_Dirty` tmpfs/shm pages toward pod RSS, dirtying a multi-GB `shared_buffers` during `CREATE INDEX` or consolidation triggers the Linux cgroup OOM killer.
   - *Fix*: Thread a `GetAccessStrategy(BAS_BULKWRITE)` (16 MB ring buffer) through `ambuild` and `consolidate_inner` bulk page writes, and flush only `[segment_start_block, segment_end_block)` rather than calling `FlushRelationBuffers` on the entire index.

---

### AV-30 (P1 — Query Secondary OOMs): `IvfEntryReader.scratch`, Unbounded Thread-Local Scratch, and `BAS_BULKREAD`

1. **`AV-30a` — Sticky `IvfEntryReader.scratch: Vec<u8>` sized to entire `IvfSegment` (`ivf/entry.rs:495, 534-536`)**:
   - `read_burst` resizes `self.scratch` to `num_blocks * 8192` (`10,000` entries at `dim = 1536, 8-bit` = `21.3 MB`; unbatched segments from `build_ivf_index_serial` can be hundreds of MB).
   - *Fix*: Cap `MAX_SEGMENT_ENTRIES` so a single `IvfSegment`'s serialized byte size never exceeds e.g. `4 MB` (`min(10_000, 4_194_304 / entry_bytes)`), bounding `IvfEntryReader.scratch` to `<= 4 MB` across all dimensions and bit-widths.
2. **`AV-30b` — Never-shrinking thread-local `REGION_SEARCH_SCRATCH` & `INSERT_SCRATCH` + missing `BAS_BULKREAD` (`router.rs:112-144`, `hnswsq/insert.rs:800-845`, `flat.rs`)**:
   - If one session sets `SET hnswsq.ef_search = 2000` (or traverses a dense region), thread-local `Visited` and `ElementArena` grow to multi-MB capacities and never shrink for the lifetime of the backend.
   - `flat::for_each_entry` and large rerank sweeps read heap/flat pages without `BAS_BULKREAD`, polluting `shared_buffers`.
   - *Fix*: Cap retained capacity in `REGION_SEARCH_SCRATCH` / `INSERT_SCRATCH` (shrinking back to baseline `256 KiB` after oversized calls) and use `BAS_BULKREAD` when scanning `FLAT` chains.
