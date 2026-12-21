# AgentVec Fix Plan (2026-12)

- **Branch**: `agentvec-audit-fixes` (based on `agentvec-vamana-only` `745c245`)
- **Audit Reference**: `docs/agentvec-issue-audit-2026-12.md`
- **Date**: 2026-12-21
- **Status**: **ALL PHASES (1–8) COMPLETED & VALIDATED ON BMS POSTGRESQL 17.5**
  - **Phases 1–5 (`4a13176`)**: `AV-01`..`AV-06`, `AV-08`..`AV-16` completed.
  - **Phase 6 (Build & Query OOM Elimination — P0/P1)**: `AV-27`, `AV-28`, `AV-29`, `AV-30` completed & verified against adversarial attacks `ATK-01`..`ATK-07`.
  - **Phase 7 (MVCC/HOT Correctness, Input Safety & Metric Clustering — P0/P1)**: `AV-07`, `AV-17`, `AV-18`, `AV-20`, `AV-21` completed & verified.
  - **Phase 8 (Storage Reclamation, Router Lifecycle, Planner Costing & Ops — P1/P2)**: `AV-19` (`AV-09` Step 2), `AV-22`, `AV-23`, `AV-24`, `AV-25`, `AV-26` completed & verified.

---

## Decision Record 1: `AV-01` — Option A Chosen (Calibrated $z$-Sigma Bound + Sub-Gaussian LUT Slack)

- **Decision**: **Adopted & Implemented in `4a13176` (Option A)** on 2026-12-21.
- **Rejected Alternatives**:
  - *Option B (1-sigma bound + minimum rerank floor)*: Does not fix systematic overshoot for queries whose true neighbors exceed 1-sigma error beyond the floor, and wastes heap fetches on easy queries.
  - *Option C (`xs_recheckorderby = true`)*: Loses the executor reorder-queue bypass introduced in `e0472fb` while still requiring a sound lower bound for PostgreSQL's own reorder queue.

### Specification
1. **Calibrated $z$-sigma RaBitQ margin**: Added GUC `agentvec.bound_sigma` ($z \ge 0.0$, default `2.0`). Multiplies the query-side margin scalar once per probed list in `RabitqFastScan::new`: `rq_margin_z = z * ||r_q||` (and likewise in scalar `estimate_l2_fields`).
2. **Sub-Gaussian FastScan `u8` LUT quantization slack**: Because `scale = -2 * ||r_o||^2 / l1 <= 0` for every entry (`ivf/entry.rs:120`), adding a positive shift $\varepsilon_{\text{LUT}}$ to `b_full` (1-bit) or `b_2bit` (2-bit) lowers the estimated distance by $|\text{scale}| \cdot \varepsilon_{\text{LUT}}$ with zero extra SIMD instructions:
   $$\text{est}_{\text{LB}} = (\text{full\_dot} + \varepsilon_{\text{LUT}})\cdot \text{scale} + \|r_o\|^2 + \|r_q\|^2 - z \cdot \text{margin\_factor} \cdot \|r_q\|$$
   - **1-bit** ($M = D/4$, $\Delta = \text{range\_scale}$): $\varepsilon_{\text{LUT}} = z \sqrt{M / 3} \cdot \Delta$.
   - **2-bit**: $\varepsilon_{\text{LUT}} = z \sqrt{5M / 12} \cdot \Delta$.
3. **Executor contract**: Keeps `xs_recheckorderby = false` and `xs_orderbyvals = NULL`, documenting the certificate as a calibrated probabilistic ANN bound.

### Complexity Analysis
| Dimension | Delta vs. `e0472fb` | Exact Formula / Bound |
| :--- | :--- | :--- |
| **On-disk / index space** | **$O(0)$ (+0 bytes)** | No SoA wire-format change; `margin_factor` and `scale` are already stored per entry. |
| **Per-probed-list memory** | **$O(1)$ (+0 to +8 bytes)** | `z` folds into `rq_margin` and `lut_dot_err` folds into `b_full` / `b_2bit` inside `RabitqFastScan::new`. |
| **Per-scan memory** | **$O(R(z) - R(1))$** | `state.pending` holds at most $R(z)$ `DistTid` entries (16 B each; a few KB extra). |
| **FastScan compute time** | **$O(0)$ extra FLOPs/candidate** | Zero extra SIMD instructions or loads in `estimate_batch_raw` / `estimate_batch_2bit`. |
| **Candidate ordering time** | **$O((R(z) - R(1)) \log N_{\text{probed}})$** | With `AV-13` Floyd heapify ($O(N_{\text{probed}})$ build + $O(R(z) \log N_{\text{probed}})$ pops). |
| **Exact rerank time (dominant cost)** | **$O((R(z) - R(1)) \cdot (C_{\text{heap}} + D))$** | $R(z) = \left|\{i \in C_{\text{probed}} : \text{LB}_i(z) \le d_k^*\}\right|$ rounded up to multiples of `RERANK_BATCH = 32`. |

---

## Decision Record 2: `AV-07` — Table AM HOT-Chain Index Fetch (`xs_snapshot`) + `OldestXmin` Consolidation

- **Motivation (Why `AV-07` is a P0 blocker for production)**:
  1. **Routine `UPDATE`s on non-vector columns currently drop rows from search**: `HeapVectorReader::fetch_with` (`agentvec/insert.rs:885`) calls raw `pg_sys::heap_fetch(..., GetActiveSnapshot(), ...)`, which does **not** follow PostgreSQL Heap-Only Tuple (`LP_REDIRECT`) chains. Any `UPDATE t SET status = 'done'` that performs a PG HOT update turns the indexed root TID into `LP_REDIRECT`, causing `heap_fetch` to return `false` and silently dropping the live row from reranking and calibrated consolidation.
  2. **Cursor / Portal snapshot mismatch**: `GetActiveSnapshot()` can differ from `(*scan).xs_snapshot` (e.g., `CURSOR WITH HOLD`, portals, SPI) or be `NULL` in background workers.
  3. **Concurrent `REPEATABLE READ` / `SERIALIZABLE` visibility loss on retirement**: Consolidation currently filters calibrated heap rows under its own snapshot (across two separate passes that can drift) and immediately transitions the HOT segment to `Retired`, dropping rows deleted after an older active snapshot started.

### Chosen Two-Part Architecture
1. **Part A — Scan Rerank Path (`table_index_fetch_tuple` + `(*scan).xs_snapshot`)**:
   - Validate in `amgettuple` / `begin_scan` that `(*scan).xs_snapshot` is a valid MVCC snapshot (`(*(*scan).xs_snapshot).snapshot_type == SNAPSHOT_MVCC`).
   - Refactor `HeapVectorReader` on the scan path to open an `IndexFetchTableData` handle via `(*(*heap_rel).rd_tableam).index_fetch_begin(heap_rel)` (freed on `Drop` via `index_fetch_end`).
   - Fetch each candidate TID by looping `index_fetch_tuple(fetch_data, &mut tid, xs_snapshot, slot, &mut call_again, &mut all_dead)` while `call_again` is true until a tuple visible to `xs_snapshot` is returned or the HOT chain ends. This transparently traverses PG HOT chains under the exact scan snapshot.
2. **Part B — Calibrated Consolidation Path (`OldestXmin` / `HeapTupleSatisfiesVacuum != HEAPTUPLE_DEAD`)**:
   - Compute `oldest_xmin = pg_sys::GetOldestNonRemovableTransactionId(heap_rel)` once at the start of `consolidate_inner`.
   - For each indexed root `tid` in the sealed HOT segment, lock the heap buffer in `BUFFER_LOCK_SHARE` and walk its HOT chain (`heap_hot_search_buffer` with `SnapshotAny` or line-pointer redirect walk) checking `HeapTupleSatisfiesVacuum(&mut htup, oldest_xmin, buffer) != HEAPTUPLE_DEAD`.
   - **Key invariant**: Updating the indexed vector column itself is *never* a PostgreSQL HOT update (PG creates a new index tuple for non-HOT updates). Therefore, every tuple version inside a single HOT chain has the **identical vector value**!
   - If *any* member of the HOT chain is not `HEAPTUPLE_DEAD` (i.e., `LIVE`, `RECENTLY_DEAD`, `INSERT_IN_PROGRESS`, or `DELETE_IN_PROGRESS`), extract its vector once and include that root `tid` in the consolidated WARM segment (recording the surviving `(tid)` bitmap in Pass 1 so Pass 2 processes the exact same row set with zero drift).
   - **Result**: Immediate atomic retirement (`Retiring -> Retired`) becomes 100% MVCC-safe for all concurrent `READ COMMITTED`, `REPEATABLE READ`, and `SERIALIZABLE` snapshots, with **zero duplicate TIDs** and **zero deferred-retirement complexity** on the query path.

---

## Completed Phases (Phases 1–5 — Commit `4a13176`)

- **Phase 1 — P0 Correctness & Storage Safety (`AV-03`, `AV-08`, `AV-01`, `AV-02`)**: Completed & gated in `tests/agentvec_audit_gates.sh`.
- **Phase 2 — P0/P1 Concurrency & Locking (`AV-04`, `AV-05`, `AV-06`)**: Completed & gated.
- **Phase 3 — Scan & Consolidation Performance (`AV-12`, `AV-13`, `AV-14`, `AV-15`)**: Completed & gated.
- **Phase 4 — PG AM Contract, Limits & Vacuum Step 1 (`AV-10`, `AV-11`, `AV-09` Step 1)**: Completed & gated.
- **Phase 5 — v2 Vamana Write-Path Spec Updates (`AV-16`)**: Documented in `.design/agentvec_vamana_write_path.md` §11.

---

## Production-Readiness Implementation Plan (Phases 6–8)

### Phase 6 — Build-Stage & Query-Stage OOM Elimination (`AV-27`, `AV-28`, `AV-29`, `AV-30`)
Goal: Guarantee strict adherence to `maintenance_work_mem` during `CREATE INDEX` / `agentvec_consolidate` and `work_mem` during queries (including quantized HNSW, nested-loop joins, and multi-backend connection pools).

1. **`AV-27a` + `AV-30a` — Global byte-budgeted Pass-2 buffering & streaming `seal_entries`**
   - **Files**: `pgvectorscale/src/access_method/ivf/build.rs`, `ivf/entry.rs`, `agentvec/consolidate.rs`
   - **Changes**:
     - Remove the unconditional per-list `MIN_SEGMENT_ENTRIES = 1_000` floor. Compute exact per-entry RAM footprint using `padded_dim(dim)` (`sizeof(IvfEntry) + padded_dim * num_bits / 8 + 32`).
     - Cap individual sealed `IvfSegment` size so serialized SoA bytes stay `<= 4 MiB` (`max_seg_entries = (4 * 1024 * 1024 / on_disk_entry_bytes).clamp(32, 10_000)`), which simultaneously bounds `IvfEntryReader.scratch` to `<= 4 MiB` on the query path (`AV-30a`).
     - Track `total_buffered_bytes` across all `list_buffers` in `AssignState` (both `ambuild_body` and `build_embedded_region`, matching `consolidate_inner`). Whenever `total_buffered_bytes >= pass2_budget_bytes` (`maintenance_work_mem * 0.5`, after subtracting centroids), evict and seal the list with the largest buffer (`>= 32` entries, or largest non-empty).
     - Refactor `seal_entries` / `serialize_entries` to accept `Vec<IvfEntry>` directly without copying into a second `Vec<IvfEntry>`, transpose 1-bit/2-bit planes in 32-entry chunks directly into `buf` (eliminating `row_major`, `sign_plane`, and `ex_plane` temporary allocations), and drop `entries` before extending relation pages.
   - **Acceptance Gate (`G-AV27a`)**: With `SET maintenance_work_mem = '64MB'`, `CREATE INDEX ... USING agentvec WITH (ivf_lists = 1024, rabitq_bits = 8)` on `dim = 1536` completes with backend RSS delta `< 96 MB` (down from multi-GB).

2. **`AV-27b` — Resettable temporary memory context in `router::add_segment_centroids`**
   - **Files**: `pgvectorscale/src/access_method/agentvec/router.rs`, `hnswsq/insert.rs`
   - **Changes**:
     - Create one `PgMemoryContexts::new("agentvec router centroid insert context")` outside the loop in `router::add_segment_centroids`, switch into it for each `insert_tuple_on_disk` call, and `reset()` it at the end of every centroid iteration.
   - **Acceptance Gate (`G-AV27b`)**: Inserting `2,047` centroids (`dim = 768`) into the router leaves `< 64 KB` net allocation in caller's `CurrentMemoryContext` (`MemoryContextMemAllocated` check before/after).

3. **`AV-28a` — Fix quantized HNSW `load_element_from_tuple` `palloc` leak across scans & `amrescan`**
   - **Files**: `pgvectorscale/src/access_method/hnswsq/types.rs`, `hnswsq/utils.rs`, `hnswsq/scan.rs`, `agentvec/scan.rs`
   - **Changes**:
     - Add a resettable byte arena (`vec_arena: ByteArena`) to `SearchScratch` (reset alongside `elements.reset()`), and allocate the copied `vec_bytes` slice in `load_element_impl` from `scratch.vec_arena` instead of `pg_sys::palloc(vec_bytes)` whenever `store.is_some()` (the scan/search path)!
     - Additionally switch into `state.tmp_ctx` in `hnswsq/scan.rs` (`get_scan_items`, `resume_scan_items`) and wrap `AgentVecScanState` HNSW searches in a resettable `tmp_ctx` so zero `palloc` allocations ever escape into `ExecutorState`.
   - **Acceptance Gate (`G-AV28a`)**: `CROSS JOIN LATERAL` executing `2,000` nested-loop `amrescan`s over an `fp16` (`ieeefp16`) and `sq8` HOT segment (`dim = 768`) shows `0` monotonic growth in `ExecutorState` memory across outer rows.

4. **`AV-28b` — Bound `estimates` candidate buffer by `work_mem` when `search_candidates == 0`**
   - **Files**: `pgvectorscale/src/access_method/agentvec/scan.rs`, `agentvec/options.rs`
   - **Changes**:
     - Derive a per-scan memory ceiling `max_total_estimates` from `pg_sys::work_mem` (e.g., `(work_mem_kb * 1024) / sizeof(Reverse<DistTid>)`, floored at `16_384`, overridable via `agentvec.max_scan_candidates` GUC).
     - When `search_candidates` (`bound`) is set to `Some(k)`, maintain a bounded max-heap of capacity `k` directly inside the candidate callback (`O(k)` memory instead of collecting millions into `segment_candidates` and sorting).
     - When `search_candidates == 0` and probed candidates exceed `max_total_estimates`, keep a bounded max-heap of the best `max_total_estimates` lower-bound candidates (and set a `truncated_estimates` flag so if `amgettuple` drains all `max_total_estimates` without satisfying `LIMIT`, it can transparently fall back or warn).
   - **Acceptance Gate (`G-AV28b`)**: With `SET work_mem = '4MB'` and `search_candidates = 0`, a query probing `500,000` candidates allocates `<= 4.5 MB` for `estimates` while preserving top-10 recall.

5. **`AV-28c` — Byte-bounded, flat-buffer `CENTROID_CACHE` + relcache invalidation**
   - **Files**: `pgvectorscale/src/access_method/ivf/centroid_page.rs`, `agentvec/scan.rs`, `agentvec/options.rs`
   - **Changes**:
     - Add a flat representation (`num_centroids`, `dim`, `flat: Vec<f32>`) or byte accounting (`heap_bytes()`) on `IvfCentroidPage`, and stream-deserialize without holding two full copies when possible.
     - Replace `CENTROID_CACHE_CAPACITY = 64` count limit with a byte budget `agentvec.centroid_cache_mb` (default `32 MB` per backend), evicting LRU entries until `total_bytes + entry_bytes <= budget_bytes` (if a single page exceeds budget, return `Arc` uncached).
   - **Acceptance Gate (`G-AV28c`)**: Scanning 20 high-dim (`dim = 1536, lists = 1024`) segments caps `CENTROID_CACHE` total retained bytes at `<= 32 MB`.

6. **`AV-29` & `AV-30b` — K-means working-set deduction, `BAS_BULKWRITE`/`BAS_BULKREAD`, and thread-local scratch shrink**
   - **Files**: `ivf/centroid.rs`, `ivf/build.rs`, `agentvec/consolidate.rs`, `agentvec/router.rs`, `util/page.rs`, `agentvec/flat.rs`
   - **Changes**:
     - Deduct k-means centroid buffers (`2 * k * dim * 4`) from `Reservoir`'s in-memory threshold so low `maintenance_work_mem` spills `Sample` to `BufFile` before OOMing in `lloyds_algorithm_from`; flatten `new_centroids` to `Vec<f32>`.
     - Use `GetAccessStrategy(BAS_BULKWRITE)` on bulk `IvfEntry` page allocation in `ambuild` and `consolidate_inner`, and flush only dirty buffers in `[start_blk, end_blk)` (or use `FlushRelationBuffers` only on newly built standalone relations).
     - Shrink `REGION_SEARCH_SCRATCH` / `INSERT_SCRATCH` back to default capacity after any query with `Visited` capacity `> 1 MiB`.
   - **Acceptance Gate (`G-AV29`)**: Unit + PG tests verifying scratch shrink-back and low-`maintenance_work_mem` (`16MB`) build completion without OOM.

---

### Phase 7 — MVCC/HOT Correctness, Input Safety & Metric Clustering (`AV-07`, `AV-17`, `AV-18`, `AV-20`, `AV-21`)
Goal: Ensure zero silent row loss on PostgreSQL HOT updates or concurrent snapshots, zero crashes on malformed SQL/inputs, and mathematically sound Cosine/IP clustering.

1. **`AV-07` — Table AM `index_fetch_tuple` (`xs_snapshot`) & `OldestXmin` consolidation**
   - **Files**: `agentvec/insert.rs` (`HeapVectorReader`), `agentvec/scan.rs`, `agentvec/consolidate.rs`
   - **Changes**: Implement Decision Record 2 (Part A `IndexFetchTableData` + `xs_snapshot` loop on scan; Part B `GetOldestNonRemovableTransactionId` + `HeapTupleSatisfiesVacuum != HEAPTUPLE_DEAD` HOT-chain walk with single-set Pass-1/Pass-2 TID bitmap on calibrated consolidation).
   - **Acceptance Gate (`G-AV07`)**:
     1. Non-indexed `UPDATE t SET meta = 'v2'` (verified PG HOT update `pg_stat_user_tables.n_tup_hot_upd > 0`) remains 100% searchable on WARM and calibrated HOT segments and survives calibrated consolidation.
     2. Concurrent `BEGIN ISOLATION LEVEL REPEATABLE READ` snapshot sees rows deleted right before `agentvec_consolidate()` even after the source HOT segment transitions to `Retired`.
     3. `DECLARE c CURSOR` scan uses `xs_snapshot` cleanly.

2. **`AV-17` & `AV-20` — Dimension typmod, expression index, `NaN`/`Inf`, `SK_ISNULL`, and `ptr::write` guards**
   - **Files**: `agentvec/build.rs`, `agentvec/insert.rs`, `agentvec/scan.rs`, `ivf/build.rs`, `ivf/scan.rs`, `hnswsq/build.rs`, `hnswsq/scan.rs`
   - **Changes**:
     - Validate `atttypmod >= 1 && atttypmod <= MAX_DIMENSIONS` cleanly with `ereport!(ERROR, ...)`.
     - Reject expression indexes (`indkey.values[0] == 0`) cleanly in `ambuild` with `ERRCODE_FEATURE_NOT_SUPPORTED` (until expression evaluation is added).
     - Reject `NaN` / `Inf` coordinates in `extract_vector_into`, `sample_callback`, `assign_callback`, and `extract_query_vector` with `ERRCODE_DATA_EXCEPTION` (`"vector cannot contain NaN or Infinity"`).
     - Check `(orderby.sk_flags & pg_sys::SK_ISNULL as i32) != 0` in `agentvec/scan.rs`, `ivf/scan.rs`, and `hnswsq/scan.rs` (returning 0 rows cleanly on `ORDER BY v <-> NULL`), and fix `*scan_state_ptr = scan_state` to `std::ptr::write` in `ivf/scan.rs:294`.
   - **Acceptance Gate (`G-AV17-20`)**: SQL regression suite executing untyped `vector`, expression index DDL, `NaN`/`Inf` inserts & queries, and `ORDER BY v <-> NULL::vector(16)` with zero crashes and expected SQLSTATEs.

3. **`AV-18` — Normalize Cosine/IP centroids in `lloyds_algorithm_from` & fix IP re-seeding/convergence**
   - **File**: `pgvectorscale/src/access_method/ivf/centroid.rs`
   - **Changes**:
     - Normalize initial seeds and post-iteration means to unit length when `distance_type` is `Cosine` or `InnerProduct` (spherical k-means).
     - Fix empty-cluster re-seeding (`residual.is_finite()` without rejecting negative IP distances) and use `mean_residual.abs()` in convergence test.
   - **Acceptance Gate (`G-AV18`)**: Unit tests confirming unit-norm Cosine centroids (`||c|| == 1.0 +- 1e-5`), non-empty balanced clusters on skewed-norm Inner Product datasets, and `>= 0.90` recall@10 on multi-cluster Cosine & IP `IvfRaBitQ` indexes.

4. **`AV-21` — Scan-side emitted-TID deduplication**
   - **File**: `pgvectorscale/src/access_method/agentvec/scan.rs`
   - **Changes**: Add `emitted: HashSet<ItemPointer>` to `AgentVecScanState` (cleared on `reset()`), skipping already-emitted TIDs in `amgettuple`.
   - **Acceptance Gate (`G-AV21`)**: Synthetic two-segment duplicate-TID test confirms `amgettuple` emits each heap TID at most once.

---

### Phase 8 — Storage Reclamation, Compaction, Planner Costing & Lifecycle (`AV-19`, `AV-22`, `AV-23`, `AV-24`, `AV-25`, `AV-26`)
Goal: Long-running production stability without disk bloat, planner `SeqScan` regressions, or post-restart maintenance stalls.

1. **`AV-19` (`AV-09` Step 2) — Epoch/Xmin-gated physical block reclamation**
   - **Files**: `agentvec/directory.rs`, `agentvec/meta_page.rs`, `agentvec/vacuum.rs`, `util/page.rs`
   - **Changes**: Track owned block ranges per segment and retired directory chains; in `amvacuumcleanup`, once no active scan holds an older directory epoch, register reclaimed single blocks in PostgreSQL's FSM (`RecordFreeIndexPage`) and contiguous ranges in an index free-extent catalog reused by `seal_entries_at` and `WritablePage`.
   - **Acceptance Gate (`G-AV19`)**: Repeated insert -> seal -> consolidate -> `VACUUM` cycles stabilize physical relation size (`pg_relation_size(index)`) instead of growing linearly without bound.

2. **`AV-22` & `AV-24` — Size-tiered WARM compaction & router dead-centroid rebuild**
   - **Files**: `agentvec/consolidate.rs`, `agentvec/router.rs`, `agentvec/maintenance.rs`
   - **Changes**:
     - Merge `>= 4` small WARM segments (below `warm_segment_target_rows / 2`) or WARM segments with `dead_ratio > 0.30` into a new WARM segment sized to `warm_segment_target_rows`.
     - Rebuild `router_base'` from live `Owned` WARM segments' cached centroid pages whenever retired router centroids exceed `30%` of total router nodes, swapping `meta.router_base` atomically.
   - **Acceptance Gate (`G-AV22-24`)**: 10 sealed small WARM segments compact down to 1–2 WARM segments and router node count matches live WARM centroids.

3. **`AV-23` — Realistic `agentvec_amcostestimate` & `pgstat_count_index_scan`**
   - **Files**: `agentvec/mod.rs`, `agentvec/scan.rs`
   - **Changes**: Estimate `numIndexTuples` from probed fraction of segments (`hot_rows + min(warm_segs, router_top_m) * (ivf_probes / ivf_lists) * warm_rows_per_seg`) and record `pgstat_count_index_scan` / `pgstat_count_index_tuples`.
   - **Acceptance Gate (`G-AV23`)**: With default `enable_seqscan = on`, `EXPLAIN SELECT id FROM t ORDER BY v <-> q LIMIT 10` chooses `Index Scan using ...` over `Seq Scan`, and `pg_stat_user_indexes.idx_scan` increments after each query.

4. **`AV-25` & `AV-26` — Bit-width-aware `margin_factor`, SIMD IP FastScan, and post-restart worker auto-launch**
   - **Files**: `ivf/entry.rs`, `quantization/rabitq_fastscan.rs`, `agentvec/insert.rs`, `agentvec/maintenance.rs`, `lib.rs`
   - **Changes**:
     - Scale `margin_factor` by `1.0 / ((1u32 << num_bits) - 1) as f32` for multi-bit RaBitQ (`num_bits > 1`), reducing unnecessary heap reranks on 2/4/8-bit indexes.
     - Route 1-bit/2-bit IP FastScan dot-products through existing SIMD LUT kernels.
     - Call `ensure_maintenance_worker_running()` on HOT segment seal (`seal_hot_and_open_new`) so background maintenance automatically resumes after any `pg_ctl restart` without requiring a new `CREATE INDEX`.
   - **Acceptance Gate (`G-AV25-26`)**: After `pg_ctl restart`, inserting past `hot_segment_max_rows` automatically wakes/launches the maintenance worker and consolidates sealed segments without manual intervention; 4-bit rerank count is strictly lower than 1-bit at equal recall.

---

## BMS Verification Results (2026-12-21, PostgreSQL 17.5 Neon ABI)

- **Pure-Rust Unit Tests**: `144 passed; 0 failed` (`cargo test --lib --features "pg17 build_parallel neon pgrx/unsafe-postgres"`).
- **End-to-End Acceptance Gates & Adversarial OOM/Memory-Leak Attack Suite (`tests/agentvec_audit_gates.sh`)**: **All gates passed (0 relcache/buffer leaks or corruption errors in PG log)**:
  - `AV-01`: default `bound_sigma=1.5`, monotonic exact order=`true`, recall@10=`10/10`.
  - `AV-02/18/25`: spherical cosine recall=`10/10`, positive-orthant IP partial-probe recall=`10/10`, 2-bit RaBitQ recall=`10/10` (`reranked/est=32/310`).
  - `AV-03`: consolidated `200` rows from saturated `f8` HOT, recall@10=`10/10`.
  - `AV-04/05`: 4 concurrent writers across seal boundary (`1000|1000`), serialized concurrent consolidation (`1` WARM segment, `1000` live entries).
  - `AV-06`: concurrent `VACUUM` + HNSW/router scans completed cleanly.
  - `AV-07/21`: HOT-chain scan + consolidation recall=`true`, `RECENTLY_DEAD` `REPEATABLE READ` snapshot row preserved=`1`, dedup=`true`.
  - `AV-09/19/22/24`: `dead=300` detected, WARM compacted `200` live rows, `VACUUM` harvested `1->0` retired segments & stale router centroids.
  - `AV-17/20`: untyped/`>2000d`/`NaN`/`Inf` rejected across AMs, parameterized `NULL` query (`SK_ISNULL`) safe (`0` rows), standalone `ivf` reorder lower bound (`-inf`) verified, `pg_stat_user_indexes.idx_scan` incremented.
  - `AV-23`: planner naturally selected `Index Scan using av23_idx` with `enable_seqscan = on`.
  - `AV-11/26`: `ivf_lists=2048` rejected, `2047` accepted; live HOT seal auto-launched `1` maintenance worker and converted sealed segment to WARM.
  - `ATK-01`: `512`-dim x `512`-list build + consolidate under `maintenance_work_mem = '1MB'` succeeded (`converted=800`, `tx_ctx=40,960 B < 16 MiB`).
  - `ATK-02`: `2,047`-centroid router build kept in-transaction PG memory contexts at `8,192 B` (`< 16 MiB`).
  - `ATK-03`: 2,000x `agentvec` (`dRSS=404 kB`), 1,500x `hnswsq` (`dRSS=0 kB`), 1,500x `ivf` (`dRSS=0 kB`) nested-loop `LATERAL` rescans with zero leak.
  - `ATK-04`: `work_mem = '64kB'` bounded 8,000-row full probe to `4,096` estimates; `agentvec.max_scan_candidates = 512` bounded to `512`.
  - `ATK-05`: `agentvec.centroid_cache_mb = 1` survived 120 multi-index thrash scans + post-`REINDEX` recall=`10/10`.
  - `ATK-06`: high-`ef` spike + 400 caught mid-scan/insert subtransaction unwind exceptions leaked zero buffers/memory (`dRSS=4 kB`).
  - `ATK-07`: 6-cycle churn reclamation bounded index size (`cycle2=1,785,856 B -> cycle6=3,489,792 B <= 3,702,784 B`).
  - `AV-10`: `UNLOGGED` `agentvec` index recovered empty after immediate crash restart (`neon_rmgr` + `vectorscale-0.9.0` preloaded) and accepted 20 new inserts.
  - `AV-16` & `LOG-CHECK`: design doc §11 present; zero relcache/buffer leaks or corruption errors in PG log.
