# AgentVec Fix Plan (2026-12)

- **Branch**: `agentvec-vamana-only` (based on `745c245`)
- **Audit Reference**: `docs/agentvec-issue-audit-2026-12.md`
- **Date**: 2026-12-21
- **Status**:
  - **Decided**: `AV-01` (Option A), `AV-02`, `AV-03`, `AV-04`, `AV-05`, `AV-06`, `AV-08`, `AV-09`, `AV-10`, `AV-11`, `AV-12`, `AV-13`, `AV-14`, `AV-15`, `AV-16`
  - **Pending Decision**: `AV-07` (deferred; scan-snapshot vs. consolidation MVCC strategy still open)

---

## Decision Record: `AV-01` — Option A Chosen (Calibrated $z$-Sigma Bound + Sub-Gaussian LUT Slack)

- **Decision**: **Adopted (Option A)** on 2026-12-21.
- **Rejected Alternatives**:
  - *Option B (1-sigma bound + minimum rerank floor)*: Does not fix systematic overshoot for queries whose true neighbors exceed 1-sigma error beyond the floor, and wastes heap fetches on easy queries.
  - *Option C (`xs_recheckorderby = true`)*: Loses the executor reorder-queue bypass introduced in `e0472fb` while still requiring a sound lower bound for PostgreSQL's own reorder queue.

### Specification
1. **Calibrated $z$-sigma RaBitQ margin**: Add GUC `agentvec.bound_sigma` ($z \ge 0.0$, default `1.5`–`2.0` pending recall@10 vs. rerank-count sweep). Multiply the query-side margin scalar once per probed list in `RabitqFastScan::new`: `rq_margin_z = z * ||r_q||` (and likewise in scalar `estimate_l2_fields` for active buffers).
2. **Sub-Gaussian FastScan `u8` LUT quantization slack**: Because `scale = -2 * ||r_o||^2 / l1 <= 0` for every entry (`ivf/entry.rs:120`), adding a positive shift $\varepsilon_{\text{LUT}}$ to `b_full` (1-bit) or `b_2bit` (2-bit) lowers the estimated distance by $|\text{scale}| \cdot \varepsilon_{\text{LUT}}$ with zero extra SIMD instructions:
   $$\text{est}_{\text{LB}} = (\text{full\_dot} + \varepsilon_{\text{LUT}})\cdot \text{scale} + \|r_o\|^2 + \|r_q\|^2 - z \cdot \text{margin\_factor} \cdot \|r_q\|$$
   - Each of the $M = D/4$ table lookups has uniform rounding error in $[-0.5\,\Delta, +0.5\,\Delta]$ ($\Delta = \text{range\_scale}$, variance $\Delta^2 / 12$).
   - **1-bit** (`full_dot = 2 * sum_set - sum_rot`): $\text{Var}(\text{full\_dot}) = M \Delta^2 / 3 \implies \varepsilon_{\text{LUT}} = z \sqrt{M / 3} \cdot \Delta$.
   - **2-bit** (`full_dot = (2 * sum0 + sum1) * a2 + b2`): $\text{Var}(\text{full\_dot}) = \frac{5}{12} M \Delta^2 \implies \varepsilon_{\text{LUT}} = z \sqrt{5M / 12} \cdot \Delta$.
   - *Rationale vs. deterministic worst-case slack*: Worst-case $\varepsilon_{\text{LUT,max}} = M \Delta$ scales as $O(\sqrt{D \ln D} / 255)\|r_o\|\|r_q\|$ ($\approx 0.58\sigma$ at $D = 1024$ and growing at $D = 4096$). The sub-Gaussian form stays $O(1/\sqrt{D})$ in distance units, matching RaBitQ's scaling.
3. **Executor contract**: Keep `xs_recheckorderby = false` and `xs_orderbyvals = NULL`, and update comments in `agentvec/scan.rs` to state clearly that the certificate is a calibrated probabilistic ANN bound rather than a deterministic proof.

### Complexity Analysis
| Dimension | Delta vs. Current (`e0472fb`) | Exact Formula / Bound |
| :--- | :--- | :--- |
| **On-disk / index space** | **$O(0)$ (+0 bytes)** | No SoA wire-format change; `margin_factor` and `scale` are already stored per entry. |
| **Per-probed-list memory** | **$O(1)$ (+0 to +8 bytes)** | `z` folds into `rq_margin` and `lut_dot_err` folds into `b_full` / `b_2bit` inside `RabitqFastScan::new`. |
| **Per-scan memory** | **$O(R(z) - R(1))$** | `state.pending` holds at most $R(z)$ `DistTid` entries (16 B each; a few KB extra). |
| **FastScan compute time** | **$O(0)$ extra FLOPs/candidate** | Zero extra SIMD instructions or loads in `estimate_batch_raw` / `estimate_batch_2bit`. |
| **Candidate ordering time** | **$O((R(z) - R(1)) \log N_{\text{probed}})$** | With `AV-13` Floyd heapify ($O(N_{\text{probed}})$ build + $O(R(z) \log N_{\text{probed}})$ pops). |
| **Exact rerank time (dominant cost)** | **$O((R(z) - R(1)) \cdot (C_{\text{heap}} + D))$** | $R(z) = \left|\{i \in C_{\text{probed}} : \text{LB}_i(z) \le d_k^*\}\right|$ rounded up to multiples of `RERANK_BATCH = 32`. Each extra candidate costs 1 heap fetch + 1 $O(D)$ exact distance. |

**Practical takeaway**: FastScan cost is unchanged; all extra work is proportional to the widened uncertainty shell $R(z) - R(1)$. Benchmark $z \in \{1.0, 1.5, 2.0, 2.5\}$ on 1-bit and 2-bit to pick the default where recall@10 plateaus without excessive heap fetches. (Note: `margin_factor` currently uses the 1-bit constant `2 / sqrt(D)` for 2/4/8-bit codes too; scaling `margin_factor` by bit-width is a clean follow-up if 2/4-bit over-reranks.)

---

## Implementation Plan (Ordered by Priority & Dependencies)

### Phase 1 — P0 Correctness & Storage Safety (`AV-03`, `AV-01`, `AV-02`, `AV-08`)
Goal: Eliminate silent wrong answers, recall collapse on Cosine/IP, and PG 18 > 1 GB crashes.

1. **`AV-03` — Consolidation Pass-1 reservoir fix**
   - **File**: `pgvectorscale/src/access_method/agentvec/consolidate.rs` (~line 125)
   - **Change**: Pass `if reader.is_some() { &exact_vector } else { vector }` to `reservoir.push(...)`.
   - **Test**: Unit/pg_test consolidating a calibrated (`sq8`/`ieeefp8`) HOT segment with out-of-range values and verifying centroids match exact vectors.

2. **`AV-08` — `smgrreadv` `RELSEG_SIZE` boundary split**
   - **File**: `pgvectorscale/src/access_method/ivf/entry.rs` (`IvfEntryReader::read_burst`, lines 475–507)
   - **Change**: Compute `seg_rem = RELSEG_SIZE - ((start_page as usize + off) % RELSEG_SIZE)` and set `chunk = (n - off).min(max_burst).min(seg_rem)`.
   - **Test**: Unit test for chunk-splitting helper across `RELSEG_SIZE` boundary; verify no `ERROR: read crosses segment boundary` on > 1 GB PG 18 index.

3. **`AV-01` — Calibrated $z$-sigma bound + LUT slack (Option A)**
   - **Files**:
     - `pgvectorscale/src/access_method/agentvec/options.rs` (add `agentvec.bound_sigma` GUC, default `1.5` or `2.0` after benchmark)
     - `pgvectorscale/src/access_method/quantization/rabitq.rs` (`RabitqFastScan::new`, `estimate_l2_fields`)
     - `pgvectorscale/src/access_method/ivf/scan.rs` (`for_each_candidate` accepts `bound_sigma: f32`)
     - `pgvectorscale/src/access_method/agentvec/scan.rs` (pass GUC value; update stale comment at line 416)
   - **Change**: Fold `bound_sigma` into `rq_margin` and sub-Gaussian `lut_dot_err` into `b_full` / `b_2bit`.
   - **Test**: Recall@10 and rerank-count regression test comparing $z = 1.0$ vs $z = 1.5, 2.0$ against exact sequential scan on `dim = 128` and `dim = 768`.

4. **`AV-02` — Cosine (`<=>`) and Inner Product (`<#>`) on `IvfRaBitQ`**
   - **Files**:
     - `pgvectorscale/src/access_method/ivf/build.rs` (`sample_callback`, `assign_callback`, `SampleState` carrying `distance_type`)
     - `pgvectorscale/src/access_method/quantization/rabitq.rs` (`RabitqFastScan::new_for_metric` / `InnerProduct` mode using `rot_q = P q`)
     - `pgvectorscale/src/access_method/quantization/rabitq_fastscan.rs` (allow unclamped IP estimate with `sx2` weight 0, `scale` weight `0.5`)
     - `pgvectorscale/src/access_method/ivf/scan.rs` (dispatch on `meta.get_distance_type()`)
     - `pgvectorscale/src/access_method/agentvec/scan.rs` (`operator_units` scales Cosine L2² estimate by `0.5` or receives metric-native bound from `ivf/scan.rs`)
   - **Test**: Add `pg_test` for `<=>` and `<#>` with `vector(32)` and `vector(128)` (forcing `IvfRaBitQ` bulk build + consolidated WARM segments), checking top-10 recall against exact seqscan.

---

### Phase 2 — P0/P1 Concurrency & Locking (`AV-04`, `AV-05`, `AV-06`)
Goal: Eliminate data loss, duplicate WARM segments, and vacuum-vs-scan races. *(Note: `AV-07` remains pending and is excluded from this phase.)*

1. **`AV-04` — Insert vs. Seal/Consolidate barrier**
   - **Files**:
     - `pgvectorscale/src/access_method/agentvec/directory.rs` (add `sealed: bool` to `AgentVecSegmentHeader`, default `false` for backward compatibility)
     - `pgvectorscale/src/access_method/agentvec/insert.rs` (`insert_entry`, `seal_hot_and_open_new`)
     - `pgvectorscale/src/access_method/hnswsq/insert.rs` (`insert_tuple_on_disk` — accept optional pre-acquired lock / post-upgrade `is_still_open` check)
   - **Change**:
     - `seal_hot_and_open_new` sets `header.sealed = true` under `RegionUpdateBarrierGuard` (`ExclusiveLock` on `update_lock_page(base)`).
     - `insert_entry` acquires `ShareLock` on `update_lock_page(base)` before checking `!header.sealed && header.num_entries < max_rows`; if sealed, unlocks, invalidates `HOT_POOL`, and retries.
     - On `ShareLock -> ExclusiveLock` upgrade in `insert_tuple_on_disk`, re-check `!header.sealed` and bail out to retry if sealed during the upgrade window.
   - **Test**: Concurrent stress test (multiple inserter backends + concurrent seal/consolidate loop) verifying zero lost rows.

2. **`AV-05` — Serialize consolidation per index**
   - **File**: `pgvectorscale/src/access_method/agentvec/consolidate.rs` (`consolidate_inner`)
   - **Change**: Acquire non-blocking `ConditionalLockPage(index, CONSOLIDATION_LOCK_PAGE, ExclusiveLock)` (or `pg_try_advisory_xact_lock`) before claiming `QueuedForMigration | Retiring`. Return `0` immediately if already held.
   - **Test**: Two concurrent `agentvec_consolidate()` calls on a single sealed segment produce exactly one WARM segment and zero duplicate TIDs.

3. **`AV-06` — `scan_lock_page` around HNSW & router scans**
   - **Files**:
     - `pgvectorscale/src/access_method/agentvec/scan.rs` (~lines 334–367)
     - `pgvectorscale/src/access_method/agentvec/router.rs` (~lines 137–155)
   - **Change**: Introduce an RAII `RegionScanLockGuard` acquiring `LockPage(index, scan_lock_page(base), ShareLock)` around `region_candidates` and subsequent `Element` reads.
   - **Test**: Concurrent `VACUUM` + index scans on HOT and router regions.

---

### Phase 3 — Scan & Consolidation Performance (`AV-12`, `AV-13`, `AV-14`, `AV-15`)
Goal: Eliminate the primary CPU/memmove/lock bottlenecks identified in `41546e4` and the audit.

1. **`AV-12` — `amgettuple` min-heap & scan-lifetime `HeapVectorReader`**
   - **Files**: `pgvectorscale/src/access_method/agentvec/scan.rs`, `insert.rs`
   - **Change**:
     - Replace `state.pending: Vec<DistTid>` with `BinaryHeap<Reverse<DistTid>>`.
     - Create `scan_ctx = PgMemoryContexts::new("agentvec scan context")` in `ambeginscan` (reset on `amrescan`, dropped on `amendscan`).
     - Construct `HeapVectorReader::from_heap_rel((*scan).heapRelation, ...)` once per scan inside `scan_ctx` (no `table_open`/`table_close` per 32-row batch).

2. **`AV-13` — Centroid cache, Floyd heapify, and `Visited` reuse**
   - **Files**: `pgvectorscale/src/access_method/agentvec/scan.rs`, new small cache helper (e.g., `ivf/centroid_cache.rs` or in `agentvec/scan.rs`)
   - **Change**:
     - Add backend-local bounded LRU cache (`relid`, `centroid_pointer`) -> `Arc<IvfCentroidPage>` (default 64 MB cap).
     - Replace `estimates.sort_unstable_by(...)` with `BinaryHeap<Reverse<DistTid>>` built via `BinaryHeap::from(estimates)` ($O(n)$ Floyd heapify) and pop `RERANK_BATCH` per batch.
     - Reuse a single `Visited` buffer across HOT segments and router scans in `AgentVecScanState`.

3. **`AV-14` — Adaptive `ROUTER_EF_SEARCH`**
   - **Files**: `pgvectorscale/src/access_method/agentvec/router.rs`, `options.rs`
   - **Change**: Scale `ef_search = (router_top_m * 8).max(64)` (overridable via `agentvec.router_ef_search` GUC).

4. **`AV-15` — Bounded consolidation Pass 2 & targeted flush**
   - **Files**: `pgvectorscale/src/access_method/agentvec/consolidate.rs`, `ivf/entry.rs`
   - **Change**:
     - Reuse `ivf/build.rs::entries_per_segment` in `consolidate_inner` Pass 2 so per-list buffers flush incrementally within `maintenance_work_mem`.
     - Replace whole-index `FlushRelationBuffers(index)` with either direct `smgrextend` + `log_newpage` for sealed SoA blocks or per-buffer flushing of newly written blocks only.

---

### Phase 4 — PG AM Contract, Limits & Vacuum (`AV-10`, `AV-11`, `AV-09`)

1. **`AV-10` — `ambuildempty` on `INIT_FORKNUM`**
   - **Files**: `agentvec/build.rs`, `agentvec/meta_page.rs`, `util/page.rs`
   - **Change**: Pass `ForkNumber` to `WritablePage` / `write_empty_index` so `ambuildempty` initializes and WAL-logs `INIT_FORKNUM`.

2. **`AV-11` — Router TID limits**
   - **Files**: `agentvec/options.rs`, `agentvec/router.rs`
   - **Change**: Cap `ivf_lists <= 2047` (`MaxOffsetNumber - 1`) and assert `segment_id < InvalidBlockNumber` (or migrate router synthetic TID to an explicit payload if >2047 lists is required).

3. **`AV-09` — Vacuum dead-tuple accounting & space reclamation**
   - **Files**: `agentvec/vacuum.rs`, `agentvec/directory.rs`, `agentvec/maintenance.rs`
   - **Change**:
     - Step 1: In `ambulkdelete`, scan `IvfRaBitQ` TIDs against `callback` to maintain accurate `header.dead_entries` and `num_index_tuples`.
     - Step 2: Track retired segment block extents and reclaim them in `amvacuumcleanup` / maintenance worker once no active scans hold the read advisory lock.

---

### Phase 5 — v2 Vamana Write-Path Spec Updates (`AV-16`)
Before implementing `.design/agentvec_vamana_write_path.md`, update the spec to address:
1. Replace `ieeefp8` on HOT with `bf16`/`fp16` (or add a clamped-vector fallback) so `-INFINITY` bounds do not trigger rerank blowups.
2. Switch router maintenance from full $O(N_{\text{total}})$ rebuilds to incremental inserts + lazy rebuild at 30–50% dead centroids.
3. Add size-tiered WARM segment compaction ($k = \lceil\sqrt{n_{\text{merged}}}\rceil$) to bound total segment count to $O(\log N)$.
4. Replace fixed `router_top_m` list count with a candidate-budgeted routing stop condition.

---

## Pending / Deferred Items

- **`AV-07` (Snapshot mismatch in `HeapVectorReader` & MVCC on consolidation retirement)**:
  - **Status**: Pending decision.
  - **Open question**: Whether to fix consolidation MVCC via `SnapshotAny` + `HeapTupleSatisfiesVacuum` (simpler, immediate retirement) or epoch-gated deferred retirement (aligns with `AV-09` physical reclamation). *(The scan-side `(*scan).xs_snapshot` fix can be folded in whenever `AV-07` is unblocked.)*
