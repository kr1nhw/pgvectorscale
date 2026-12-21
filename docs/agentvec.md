# agentvec — the multi-level segmented vector index access method

`agentvec` is this repository's LSM-style, multi-level (**HOT / WARM / COLD**)
segmented vector index over pgvector `vector` columns. It combines fast,
mutable **HNSW** write caches (`hnswsq`) with compact, immutable **IVF + RaBitQ**
segments (`ivf`) and an embedded **HNSW centroid router**, giving online
ingestion, bounded memory on both builds and queries, and sublinear routed ANN
search inside PostgreSQL.

```text
block 0 : AgentVecMetaPage        single-item metapage (atomic RMW, extent free list)
block 1 : SegmentDirectory        copy-on-write segment catalog (epoch-versioned)
router  : embedded hnswsq region  centroid graph routing queries to top-M WARM/COLD segments
HOT     : embedded hnswsq region  mutable write cache(s), sealed at hot_segment_max_rows
WARM    : embedded IVF-RaBitQ     immutable quantized segments (~100K–5M rows)
COLD    : embedded IVF-RaBitQ     large compacted quantized segments (>= cold_segment_target_rows)
```

The core invariant is **stable logical identity with versioned physical state**:

- Each segment has a stable `segment_id` in the directory (`Published`,
  `QueuedForMigration`, `Retiring`, `Retired`).
- Readers capture an immutable directory snapshot and only walk published
  segments; writes publish atomically through single-page updates.
- Sealed HOT segments are converted asynchronously into immutable IVF-RaBitQ
  WARM/COLD segments by a background maintenance worker (or on demand via SQL),
  and `VACUUM` reclaims retired segment extents for reuse.

Companion documentation:
- [`docs/hnswsq.md`](hnswsq.md) — embedded HNSW layouts (`plain`, `ieeefp16`, `ieeefp8`, `f8`, `sq8`, `sq16`).
- [`docs/ivfrq.md`](ivfrq.md) — embedded IVF + RaBitQ FastScan format and math.
- [`docs/agentvec-issue-audit-2026-12.md`](agentvec-issue-audit-2026-12.md) & [`docs/agentvec-fix-plan-2026-12.md`](agentvec-fix-plan-2026-12.md) — production & OOM audit record.

---

## 1. Setup

```sql
CREATE EXTENSION IF NOT EXISTS vector;      -- pgvector provides the vector type
CREATE EXTENSION IF NOT EXISTS vectorscale; -- registers the agentvec access method
```

For production deployments (and Neon-patched PostgreSQL clusters), include
`vectorscale` in `shared_preload_libraries` (alongside `neon_rmgr` on Neon) so
background workers and WAL recovery are always available across restarts:

```ini
shared_preload_libraries = 'vectorscale-0.9.0'
```

---

## 2. Creating an index

```sql
CREATE INDEX items_idx ON items
  USING agentvec (embedding vector_l2_ops)
  WITH (
    hot_segment_max_rows = 50000,
    hot_storage_layout   = 'plain',
    ivf_lists            = 100,
    ivf_probes           = 10,
    rabitq_bits          = 1
  );
```

Notes:

- **Operator classes**: `vector_l2_ops` (**default**, `<->`),
  `vector_cosine_ops` (`<=>`), and `vector_ip_ops` (`<#>`). Cosine and Inner
  Product WARM/COLD segments use spherical k-means (`1 - cos` seeding and
  unit-normalized Lloyd's updates) for balanced angular partitioning, while
  preserving exact inner-product residuals in RaBitQ.
- **Column & input validation**:
  - The indexed column must declare a fixed dimension `vector(D)` with
    `1 <= D <= 2000` (untyped `vector` columns are rejected).
  - Expression indexes are not currently supported and are rejected at
    `CREATE INDEX` time.
  - `NaN` and `Infinity` coordinates are rejected on build, insert, and query.
- **Bulk vs. incremental builds**:
  - `CREATE INDEX` on a populated table builds an immutable WARM/COLD IVF-RaBitQ
    segment directly (streaming two-pass k-means + RaBitQ encoding within
    `maintenance_work_mem`), indexes its centroids in the router, and opens a
    fresh HOT segment for subsequent inserts.
  - `CREATE INDEX` on an empty table creates the initial HOT segment and
    absorbs live `INSERT`s immediately.

### Index options (`WITH` clause)

All options are per-index reloptions stored in `pg_class.reloptions`:

| Option | Range / Values | Default | Meaning |
| :--- | :--- | :--- | :--- |
| `hot_storage_layout` | `plain`, `ieeefp16`, `ieeefp8`, `f8`, `sq8`, `sq16` | `plain` | Node-vector storage layout for HOT HNSW segments (`plain` avoids per-insert quantization overhead and heap re-fetch during consolidation; `ieeefp16` halves HOT footprint). |
| `hot_m` | 2 – 100 | 16 | HNSW `m` (neighbors per upper layer; layer 0 uses `2 * hot_m`) for HOT segments. |
| `hot_ef_construction` | 4 – 1000 | 64 | HNSW `ef_construction` for HOT segments. |
| `hot_segment_max_rows` | 1 – 2,000,000,000 | 50,000 | Live rows a HOT segment absorbs before foreground `INSERT` seals it and opens a fresh HOT segment. |
| `hot_segment_count` | 0 – 16 | 1 | Concurrently appendable HOT segments (`1` = single HOT graph; `0` = adaptive; `>1` lets sibling HOT segments absorb writes while one seals). |
| `warm_segment_target_rows` | 1 – 2,000,000,000 | 1,000,000 | Target row count for WARM size-tiered compaction (`agentvec_compact_warm` merges `>= 4` small WARM segments below half this target). |
| `cold_segment_target_rows` | 1 – 2,000,000,000 | 10,000,000 | Row threshold at which a newly consolidated or compacted segment is promoted to `COLD`. |
| `rabitq_bits` | 1 – 8 | 1 | RaBitQ bits per dimension for WARM/COLD segments (`1`, `2`, `4`, or `8` recommended; multi-bit applies calibrated `margin_bit_scale` to cut reranks). |
| `ivf_lists` | 1 – 2047 | 100 | IVF centroids per WARM/COLD segment. Hard-capped at `2047` by the router's 11-bit `(segment_id, list_id + 1)` encoding. |
| `ivf_probes` | 1 – 32768 | 10 | Default IVF lists probed per activated WARM/COLD segment (overridable at query time via `agentvec.ivf_probes`). |
| `router_top_m` | 1 – 32768 | 8 | Maximum WARM/COLD segments the centroid router activates per query. |
| `router_group_top_m` | 1 – 32768 | 2 | Reserved: maximum segments activated per logical group. |
| `migration_batch_rows` | 1 – 2,000,000,000 | 5,000 | Row budget per background maintenance pass. |
| `maintenance_interval` | 0 – 2,000,000,000 | 60,000 | Minimum milliseconds between background maintenance passes for the index. |
| `maintenance_max_bytes` | 0 – 2,000,000,000 | 67,108,864 | Upper bound (bytes) on writes per maintenance pass. |
| `search_candidates` | 0 – 2,000,000,000 | 0 | Per-segment candidate cap (`0` = unbounded per segment, bounded globally by `work_mem` / `agentvec.max_scan_candidates`). |

---

## 3. Querying

`agentvec` answers `ORDER BY embedding <op> query LIMIT k` plans. Its planner
cost model (`agentvec_amcostestimate`) models sublinear routed ANN work
(`hot_ef + router_ef + routed_warm_tuples * (ivf_probes / ivf_lists)`), so
PostgreSQL naturally chooses `Index Scan` with `enable_seqscan = on` on
non-trivial tables, while refusing queries without `ORDER BY` (e.g., `count(*)`)
so they never undercount. Scan counts are reported to `pg_stat_user_indexes`.

```sql
SELECT id, embedding <-> '[0.1, 0.2, ...]'::vector AS dist
FROM items
ORDER BY embedding <-> '[0.1, 0.2, ...]'::vector
LIMIT 10;

-- Inspect work done by the last agentvec scan in this session:
SELECT * FROM agentvec_last_scan_stats();
```

### How a scan executes

1. **Candidate estimation**:
   - **HOT segments**: searched via embedded `hnswsq` using `hnswsq.ef_search`.
   - **WARM/COLD segments**: the HNSW centroid router selects up to
     `router_top_m` segments (using `agentvec.router_ef_search` or adaptive
     `max(router_top_m * 8, 64)`), then probes `ivf_probes` nearest lists per
     activated segment via SIMD RaBitQ FastScan (`smgrreadv`).
   - Each candidate carries a calibrated lower bound (`agentvec.bound_sigma`
     $z$-sigma margin + sub-Gaussian LUT quantization slack) in a `work_mem`-bounded
     candidate heap.
2. **Bound-driven exact reranking**:
   - Candidates are popped in lower-bound order in batches of 32 and exact-reranked
     against the heap using PostgreSQL's Table AM `index_fetch_tuple` bound to
     `(*scan).xs_snapshot` (preserving HOT chains and MVCC visibility).
   - Once the best exact candidate's distance is `<=` the remaining lower-bound
     frontier, it is emitted immediately with `xs_recheckorderby = false` and
     deduplicated by `ItemPointer` across segments. `LIMIT k` stops reranking as
     soon as `k` certified rows are emitted.
3. **NULL query handling**: parameterized `ORDER BY embedding <-> $1` with
   `$1 IS NULL` (`SK_ISNULL`) returns 0 rows cleanly without error.

### Session GUCs

All GUCs are `USERSET` (`SET`-able per session or transaction):

| GUC | Range | Default | Meaning |
| :--- | :--- | :--- | :--- |
| `agentvec.bound_sigma` | 0.0 – 10.0 | 1.5 | $z$-sigma multiplier on the RaBitQ probabilistic lower bound. Raising it widens the safety margin (higher recall, slightly more heap reranks); `0.0` uses the raw point estimate. |
| `agentvec.ivf_probes` | 0 – 32768 | 0 | Query-time override for IVF lists probed per activated WARM/COLD segment (`0` = use the index's `ivf_probes` reloption). |
| `agentvec.router_ef_search` | 0 – 4096 | 0 | Override for centroid router `ef_search`. `0` uses adaptive `max(router_top_m * 8, 64)`. |
| `agentvec.max_scan_candidates` | 0 – 2,000,000,000 | 0 | Hard cap on total candidates buffered across all segments per query. `0` derives the cap automatically from `work_mem`. |
| `agentvec.centroid_cache_mb` | 1 – 4096 | 32 | Per-backend LRU byte budget (MiB) for immutable `IvfCentroidPage`s, keyed by `(Oid, RelFileNumber, segment_id, ItemPointer)`. |
| `agentvec.maintenance_worker` | `on` / `off` | `on` | Enables automatic launching of the per-database `agentvec maintenance worker`. Set `off` in tests or when driving maintenance manually. |
| `hnswsq.ef_search` | 1 – 1000 | 40 | Layer-0 search width used when scanning HOT HNSW segments. |

---

## 4. Lifecycle, Maintenance & Vacuum

### Segment lifecycle

1. **Foreground `INSERT`**: appends into a `Published` HOT HNSW segment. When
   `live_entries >= hot_segment_max_rows`, the inserting backend seals the
   segment (`QueuedForMigration`), opens a fresh HOT segment atomically, and
   performs an O(1), SPI-free advisory-lock probe to launch the maintenance
   worker if it is not running (so background consolidation resumes
   automatically after `pg_ctl restart` or failover).
2. **Consolidation (`HOT -> WARM/COLD`)**: the maintenance worker (or manual
   `agentvec_consolidate`) claims the oldest sealed HOT segment under a
   non-blocking per-index `ConditionalLockPage` lock, trains IVF centroids
   (with horizon-safe `OldestXmin` heap fetches for calibrated layouts), streams
   RaBitQ-encoded SoA runs to disk, registers the new centroids in the router,
   publishes the new WARM/COLD segment, and marks the source HOT segment
   `Retired`.
3. **WARM compaction & router GC**: when maintenance budget remains (or via
   `agentvec_compact_warm`), `agentvec` compacts WARM segments that have
   accumulated `>= 30%` dead entries or fragmented into `>= 4` sub-target
   segments (`< warm_segment_target_rows / 2`). When retired router centroids
   exceed `30%` of the router graph, `maybe_rebuild_router` atomically rebuilds
   the router from live segments.
4. **`VACUUM` & physical block reclamation**:
   - `ambulkdelete` tombstones dead nodes in HOT HNSW segments and updates
     `dead_entries` on WARM/COLD `IvfRaBitQ` segments.
   - `amvacuumcleanup` acquires the per-index exclusive advisory lock (waiting
     for active scans to drain), harvests `Retired` segments and old directory
     chains, records single pages in PostgreSQL's FSM, and pushes contiguous
     extents onto `AgentVecMetaPage`'s free-extent list for reuse by subsequent
     consolidations and builds.

### Operational & diagnostic SQL functions

| Function | Returns | Purpose |
| :--- | :--- | :--- |
| `agentvec_index_info(index regclass)` | table (17 cols) | Inspects every segment in the directory: `segment_id`, `level`, `state`, `algorithm`, `ownership`, `is_hot`, `generation`, `epoch`, `num_entries`, `live_entries`, `dead_entries`, `sealed_runs`, `has_active_chain`, `header_block`, `payload_block`, `dimension`, `format_version`. |
| `agentvec_last_scan_stats()` | `(estimates, reranked, emitted, batches)` | Reports candidate estimates, exact heap reranks, emitted rows, and rerank batches for the most recent `agentvec` scan in the current backend. |
| `agentvec_consolidate(index regclass)` | `bigint` | Synchronously converts the oldest sealed HOT segment into a WARM/COLD IVF-RaBitQ segment; returns live rows converted (`0` if none sealed or another consolidator holds the lock). |
| `agentvec_compact_warm(index regclass)` | `bigint` | Synchronously compacts a high-dead-ratio (`>= 30%`) or fragmented (`>= 4` small) WARM segment set into a clean WARM/COLD segment; returns surviving rows rewritten. |
| `agentvec_run_maintenance(index regclass, budget_rows bigint DEFAULT -1)` | `bigint` | Runs one bounded maintenance cycle (HOT consolidation, WARM compaction, router GC) immediately regardless of `maintenance_interval`. |
| `agentvec_maybe_maintain(index regclass)` | `bigint` | Internal/worker entry point: runs maintenance only if `maintenance_interval` has elapsed. |

```sql
-- Inspect segment states and dead ratios
SELECT segment_id, level, state, algorithm, live_entries, dead_entries
FROM agentvec_index_info('items_idx');

-- Manually drive consolidation and WARM compaction
SELECT agentvec_consolidate('items_idx');
SELECT agentvec_compact_warm('items_idx');
VACUUM items;
```

---

## 5. Memory & OOM Controls

`agentvec` enforces explicit memory bounds across both PostgreSQL memory
contexts (`palloc`) and Rust heap allocations (`malloc`) to prevent cgroup OOM
kills in memory-constrained containers:

### Build & consolidation stage (`maintenance_work_mem`)
- **K-means reservoir**: `reservoir_ram_budget` deducts centroid working memory
  (`2 * lists * dim * 4`) before deciding whether to keep the training sample in
  RAM or stream it through a PostgreSQL `BufFile`.
- **Pass-2 assignment**: `Pass2Accumulator` tracks exact padded-dimension byte
  usage across all lists with no `lists * 32` floor, evicting the largest list
  whenever buffered bytes exceed `75%` of budget and freeing sparse `Vec`
  capacity on flush (`std::mem::take`).
- **Streaming SoA sealing**: `serialize_entries` transposes 32-row SIMD batches
  in place and caps each `IvfSegment` at `<= 4 MiB` (`max_entries_for_segment_cap`),
  bounding both build peak memory and query-time `IvfEntryReader.scratch`.
- **Router centroid inserts**: each centroid insert into the HNSW router runs
  inside a per-centroid resettable `MemoryContext`, preventing `palloc` buildup
  in `TopTransactionContext` (verified at `8 KiB` for 2,047 centroids).
- **Buffer pool hygiene**: bulk writes use `BAS_BULKWRITE` ring buffers and
  targeted `flush_block_range` instead of full-relation `FlushRelationBuffers`.

### Query stage (`work_mem` & backend caps)
- **Zero nested-loop `LATERAL` leaks**: quantized HNSW candidate vectors load
  into a resettable `ByteArena` inside `SearchScratch`, and scan execution runs
  in a per-scan resettable `MemoryContext` (`tmp_ctx`) so `amrescan` loops do
  not leak into `ExecutorState`.
- **Bounded candidate heap**: when `search_candidates = 0`, total retained
  candidates are capped from `work_mem` (or `agentvec.max_scan_candidates`),
  preventing candidate-explosion OOMs on full-probe scans.
- **Byte-bounded centroid cache**: `CENTROID_CACHE` enforces
  `agentvec.centroid_cache_mb` (default `32 MiB`/backend) with LRU eviction and
  `(Oid, RelFileNumber, segment_id, ItemPointer)` invalidation across `REINDEX`.
- **Scratch shrink-back & `BAS_BULKREAD`**: thread-local HNSW/router scratch
  structures shrink back to baseline capacity after oversized `ef_search`
  spikes, and `FLAT` sweeps use `BAS_BULKREAD`.

---

## 6. Concurrency, MVCC & Crash Safety

- **PostgreSQL HOT chains (`LP_REDIRECT`)**: scan reranking uses Table AM
  `index_fetch_begin` / `index_fetch_tuple` with `(*scan).xs_snapshot`, so
  non-indexed `UPDATE`s that create HOT chains remain 100% visible and
  searchable.
- **Snapshot-safe consolidation**: calibrated consolidation uses
  `GetOldestNonRemovableTransactionId` + `HeapTupleSatisfiesVacuum != HEAPTUPLE_DEAD`
  with buffer unlock before detoast, keeping `RECENTLY_DEAD` tuples visible to
  concurrent `REPEATABLE READ` / `SERIALIZABLE` transactions even after the
  source HOT segment retires.
- **Concurrent writers & maintenance**: inserts serialize across HOT seal
  boundaries via `RegionUpdateBarrierGuard` and `insert_tuple_on_disk_checked`;
  concurrent consolidations serialize via `ConditionalLockPage`; HNSW/router
  scans coordinate with `ambulkdelete` via `ShareLock` on `scan_lock_page`;
  retired-extent reclamation coordinates with active scans via per-index
  shared/exclusive advisory locks.
- **`UNLOGGED` tables**: `ambuildempty` initializes `INIT_FORKNUM` via
  `WritablePage::new_in_fork`, so `UNLOGGED` tables with `agentvec` indexes
  recover cleanly as empty indexes after immediate crash restarts.

---

## 7. Tuning & Limitations

### Tuning quick guide
- **Higher recall**: increase `ivf_probes` (main dial for WARM/COLD), raise
  `agentvec.bound_sigma` (e.g., `1.5 -> 2.0`), increase `hnswsq.ef_search` for
  HOT rows, or use `rabitq_bits = 2` / `4` for higher-precision estimates.
- **Lower latency / smaller memory**: keep `rabitq_bits = 1`, tune `ivf_lists`
  roughly to $\sqrt{N_{\text{segment}}}$ (capped at `2047`), keep
  `agentvec.centroid_cache_mb` sized to your active working set, and set
  `hot_storage_layout = 'ieeefp16'` if HOT footprint is tight.
- **Steady disk footprint under churn**: run regular `VACUUM` (or autovacuum)
  alongside the maintenance worker so retired segments are harvested and their
  blocks recycled into subsequent consolidations.

### Current limitations
- Single `vector(D)` column only (no multi-column, `INCLUDE`, or expression
  indexes; no `amgetbitmap`).
- Parallel index build (`amcanbuildparallel`) and parallel index scan
  (`amcanparallel`) are not yet implemented for `agentvec`.
- `ivf_lists` is capped at `2047` per WARM/COLD segment due to the router's
  synthetic TID encoding.

---

## 8. Testing

- **Pure-Rust unit tests** (bounds, spherical k-means, segment byte caps,
  RELSEG chunking, reservoir sampling):
  ```bash
  cargo test --lib -p vectorscale --features "pg17 build_parallel" --no-default-features
  ```
- **End-to-end PostgreSQL acceptance gates & adversarial OOM/memory-leak attack
  suite** (`AV-01`..`AV-30` and `ATK-01`..`ATK-07`):
  ```bash
  PSQL=/path/to/psql PG_CTL=/path/to/pg_ctl bash tests/agentvec_audit_gates.sh
  ```
