# AgentVec v2 — the Vamana graph as the write path, IVFRQ segments as the cold path

Status: **design + plan** (branch `agentvec-vamana-only`, forked from `agentvec`).
Supersedes the HOT-segment half of
[`agentvec_immutable_segments_vamana_centroids.md`](agentvec_immutable_segments_vamana_centroids.md).

---

## 0. The question this document answers first

> *`agentvec` now relies on opening/sealing `hnswsq` segments for hot updates plus
> read-only `ivfrq` segments for cold data. `hnswsq` is still too memory-consuming.
> Since we already have a Vamana graph tracing the centroids of the `ivfrq` segments,
> can we disable `hnswsq`? Is Vamana now a disk index with streamed reading, and will
> it avoid OOM when memory is insufficient?*

Short answer, with the evidence in §1–§2:

1. **Yes — the Vamana graph is already a disk index with streamed reads.** It is an
   embedded `hnswsq` *region*: pages in the index relation, read one page at a time
   through the buffer manager, greedy search bounded by `ef`, no full-graph
   materialization. A scan's backend memory is ~0.5 MB and **does not grow with the
   number of nodes**; an insert's is ~64 KB + one element. Neither can OOM from graph
   size. The only O(N)-ish passes are VACUUM's repair walk (O(deleted) memory) and the
   offline k-means/encode pass (bounded by `maintenance_work_mem`, spilling to a temp
   file).
2. **But "memory-consuming" is real, and it is a *footprint* problem, not an
   allocation problem.** An `hnswsq` node costs ≈24× an `ivfrq` 1-bit entry at the same
   dimension (§2.1). That is index bytes → buffer-cache pressure → random page reads →
   latency cliffs on small pods. So the answer is not "the graph OOMs", it is "the graph
   must be a *bounded* write buffer, not the index".
3. **What must change is the segment lifecycle, not the graph code.** "Disable
   `hnswsq`" means: stop creating sealed `hnswsq` HOT *segments* and stop converting
   them. The Vamana graph keeps using the ported `hnswsq` region format, insert path
   and scan path — that *is* the Vamana implementation in this repo
   (`agentvec/router.rs` grows it with `hnswsq::insert::insert_tuple_on_disk` and
   searches it with `hnswsq::scan::region_candidates`).

The rest of this document specifies that lifecycle: ordinary nodes appended to the
graph, centroid nodes marking `ivfrq` lists, cluster rewrites into fresh read-only
`ivfrq` segments with `k = √n` lists, atomic publication, memory-derived triggers, and
the benchmark matrix that decides whether it wins.

---

## 1. Evidence: what the current Vamana graph is, mechanically

| property | how it is implemented | consequence |
|---|---|---|
| storage | pages in the index relation; per-region metapage at `router_base`, page chain from `graph_head` (`hnswsq/vacuum.rs::meta_graph_head`) | nothing is memory-mapped; the OS/buffer manager pages it in |
| read path | `hnswsq::scan::region_candidates` → `search_layer` → `ReadBufferExtended`/`UnlockReleaseBuffer` per hop | streamed: one page pinned per step |
| per-query state | `Visited` = open-addressing `Vec<u64>` sized `1000·m·2` (256 KiB at m=16, `agentvec/scan.rs`, `router.rs`), `SearchScratch` = 3 vectors of `2m` + a 64 KiB `ElementArena` chunk | **O(ef·m)**, independent of N |
| write path | `hnswsq::insert::insert_tuple_on_disk`: greedy descent from the entry point, `robust_prune` against the neighbours, `update_neighbors_on_disk`, WAL'd page rewrites | incremental; O(ef_construction·m) memory, ~64 KB arena |
| delete path | `hnswsq::vacuum::vacuum_region`: pass 1 tombstone + collect deletion set, pass 2 repair neighbours, pass 3 confirm, pass 4 zero the element (`deleted = 1`) | O(deleted) memory, one sequential graph walk, **space not reclaimed** (pgvector semantics) |
| build | `hnswsq::build::build_region`: in-memory while it fits `maintenance_work_mem`, else disk inserts | bounded by `maintenance_work_mem` |

So the *only* question that decides OOM behaviour is: which allocations scale with
node/row count? §2.2 lists them.

## 2. Why `hnswsq` is still the memory problem

### 2.1 Per-row footprint (the actual complaint)

At `m = 16`: `ELEMENT_TUPLE_VECTOR_OFFSET = 24`, element = `MAXALIGN(24 + dim·4)`,
neighbour = `MAXALIGN(4 + (level+2)·m·6)` = 200 B at level 0 (`types.rs:169-181`;
`NEIGHBOR_TUPLE_HEADER_SIZE = 4`), plus 2 line pointers = 8 B. An `ivfrq` 1-bit entry is
`tid 6 + code_len + 12` (`sum_of_x2`, `scale`, `margin_factor`), with
`code_len = next_pow2(dim)/8` (`rabitq.rs:50-52,745`; `ivf/entry.rs:26,51-53`):

| dim | layout | element | neighbour + linp | node total | `ivfrq` entry | ratio |
|---|---|---|---|---|---|---|
| 768 | `plain` (f32) | 24 + 3072 = 3096 | 208 | **3304 B** | 6 + 128 + 12 = **146 B** | **22.6×** |
| 768 | `ieeefp16` | 24 + 1536 = 1560 | 208 | 1768 B | 146 B | 12.1× |
| 768 | `ieeefp8` / `f8` | 24 + 768 = 792 | 208 | 1000 B | 146 B | 6.8× |
| 1536 | `plain` | 24 + 6144 = 6168 | 208 | 6376 B | 6 + 256 + 12 = **274 B** | **23.3×** |
| 1536 | `ieeefp8` | 24 + 1536 = 1560 | 208 | 1768 B | 274 B | 6.5× |

Page packing makes this worse at high dimension: 8160 usable bytes per 8 KiB page fits
two dim-768 plain nodes (≈4096 B/node effective) but only one dim-1536 node (8192
B/node effective).

The HOT default is `plain` (`agentvec/options.rs: DEFAULT_HOT_STORAGE_LAYOUT_STR`),
chosen because HOT segments are a bounded write cache. That trade stops being sane the
moment the graph is expected to hold a large share of the table: 10 M rows at dim 768
plain = **33 GB of graph pages** against 1.4 GB of `ivfrq` codes. At 0.25 CU (512 Mi
cgroup, `shared_buffers` a few hundred MB) the graph does not fit the cache, every hop
becomes a random read, and the pod spends its life in `read`/`bufmgr`. That is the
memory problem — cache footprint, plus WAL volume — not an allocation that can trip the
OOM killer.

### 2.2 What actually scales

| path | scales with | bound |
|---|---|---|
| region scan | nothing | `Visited` 1000·m·2 slots (256 KiB) + arena 64 KiB |
| region insert | nothing | per-row memory context: one element + one encoded copy, dropped per row |
| region vacuum | deletion set | `Visited` sized by *deleted* nodes; walk is streaming |
| region build | graph bytes while it fits | `maintenance_work_mem`, then spills to disk inserts |
| consolidation / rewrite | live rows of the source segment | reservoir sized from `num_lists` and `training_budget_bytes()` (= 0.5 × `maintenance_work_mem`), spilling to a temp file beyond it |
| `ivfrq` scan | probed lists | one list/segment resident at a time (`smgrreadv` burst), `top_k` heap; `probes` multiplies time, not memory |

Two exceptions worth naming, because the new design must not inherit them:

* **`agentvec`'s merged candidate list is O(rows)** at the default
  `search_candidates = 0` (`agentvec/scan.rs:451-466`): one 24-byte `DistTid` per live
  candidate from every activated segment, held for the scan's lifetime. Today this is
  bounded in practice by the segment sizes; once the Vamana holds many ordinary nodes it
  must be bounded explicitly (the tranche/`rerank_k` machinery already exists — the
  estimate list just has to stop being "unbounded by default").
* **`consolidate_inner` holds every live row of the source segment** in `per_list`
  (`consolidate.rs:172,194`), O(50 000) by `hot_segment_max_rows`, *not* bounded by
  `maintenance_work_mem`. The rewrite path must use the streaming shape of
  `ivf::build::build_embedded_region` (reservoir → k-means → per-list bounded seal)
  instead.

Conclusion for the answer: **the graph cannot OOM a backend.** What it can do is evict
everything else from `shared_buffers` and issue a random read per hop. The design
therefore bounds the graph by a *memory-derived byte budget* and rewrites it into
~23× smaller `ivfrq` codes.

### 2.3 Measured on this branch (vanilla PG 17.11, arm64, 16 cores)

`vmem2`: 200 000 rows of `vector(128)`, `hnswsq` `plain` `m=16` (156 MB) plus a 20 000-row
copy (15 MB), and an `agentvec` index built by the current HEAD (bulk = direct `ivfrq`:
**8 MB**, one `warm|published|ivf_rabitq|200000` segment plus an empty HOT segment).

Backend memory after 300 index scans in one session, read from
`/proc/<backend>/smaps_rollup` and `pg_backend_memory_contexts`:

| workload | graph/index | RSS | Pss | **private anon** | palloc contexts | palloc bytes |
|---|---|---|---|---|---|---|
| `hnswsq` scan | 20 k nodes, 15 MB | 48 MB | 30 MB | **2 244 kB** | 126 | 1.43 MB |
| `hnswsq` scan | 200 k nodes, 156 MB | 115 MB | 80 MB | **2 424 kB** | 128 | 1.43 MB |
| `agentvec` scan (ivfrq + router) | 200 k rows, 8 MB | 121 MB | 50 MB | **2 356 kB** | 127 | 1.43 MB |

Read it as: **private (OOM-relevant) memory is ~2.4 MB and flat in graph size** — a 10×
larger graph moved it by 8 %; palloc accounting is identical at 100 and 300 scans (no
leak). The RSS differences are `Shared_Dirty` shared-buffer residency (54 MB vs 130 MB in
the same measurement), i.e. page cache: it inflates every backend's RSS and the cgroup's
`memory.current`, but it is evictable and already accounted by `shared_buffers`.

That is the whole answer to "is it memory-consuming": **the graph is cheap in process
memory and expensive in cache footprint**, and the fix is to keep the graph small and
dense (bytes/row) and let `ivfrq` hold the mass. The 0.25 CU pod is where this bites:
512 Mi of cgroup for `shared_buffers` + heap + one 2.4 MB-per-backend scan cost leaves
little room for a 3.3 KB/row graph.

## 3. Target architecture (v2)

```text
block 0  AgentVecMetaPage v3   write_region, frozen_regions[], segment table, epoch
region   Vamana graph          centroid nodes  -> (segment_id, list_id)
                               ordinary nodes  -> heap TID + quantized vector
segments immutable IVF-RaBitQ  centroids + SoA codes per list (read-only)

INSERT   -> append ordinary node to the writable region      (no seg lifecycle)
DELETE   -> heap row dead; VACUUM tombstones the node + repairs the graph
SCAN     -> search writable + frozen regions, route centroids, probe lists, rerank
REWRITE  -> drain a region:  k = ceil(sqrt(live)) lists -> ivfrq segments ->
            centroid nodes into the new writable region -> ONE meta-page publish
```

The whole index becomes: **one Vamana graph (double-buffered) + immutable `ivfrq`
segments**. There is no `hnswsq` HOT segment, no `QueuedForMigration`, no
`agentvec_consolidate` per sealed segment.

### 3.1 Node taxonomy

`ElementTupleData` (`hnswsq/types.rs:135-151`) already has **6 declared padding bytes**
and the in-memory `Element` is not persisted, so node kind and owning segment fit with
**no change in tuple size**:

| offset | field | today | v2 |
|---|---|---|---|
| 0 | `type_` | 1 = element, 2 = neighbour | unchanged (all readers already discriminate on it, `utils.rs:446`) |
| 3 | `deleted` | tombstone | **the tombstone the design uses — already honoured by every scan** |
| 6-7 | `_pad` | — | `node_kind` (0 = ordinary, 1 = centroid) + flags |
| 14-15 | `_pad2` | — | `segment_id` low 16 bits (centroid nodes) |
| 22-23 | `_pad3` | — | `segment_id` high 16 bits |

A pad byte is the cheapest discriminator: it is byte-compatible with existing tuples
(0 = ordinary) and needs no new type code. `set_element_tuple` (`utils.rs:747-753`) must
copy the new field, and the in-memory `Element` (`types.rs:278-304`) needs a matching
member. The alternative — keep the synthetic-TID encoding `(segment_id, list_id+1)` and
infer kind from the directory — is what the code does today and it is **fragile**: a
segment id is bit-identical to a heap block number, so anything that walks a region
generically and assumes `heaptid` is a heap TID would silently fetch unrelated rows
(`router.rs:19-21,169-179`). Since v2 walks regions generically (rewrite, reclaim,
stats), the explicit tag is mandatory, plus a format-version bump (the hnswsq region
metapage currently has `version` but **never validates it** — `utils.rs:479-482`).

Ordinary node vectors: default `ieeefp8` (1 B/dim, stateless, no calibration state) —
≈7× an `ivfrq` entry instead of 24×, and it needs no heap fetch to decode. The scan
contract already tolerates inexact estimates: `DistTid.exact = false` triggers the
exact rerank tranche (`agentvec/scan.rs::refill_tranche`). Because `ieeefp8` clamps, an
exact rerank is mandatory and already happens (`xs_recheckorderby` semantics).

### 3.2 Region lifecycle

| state | meaning | searchable | appended |
|---|---|---|---|
| `Write` | receives ordinary + centroid nodes | yes | yes |
| `Frozen` | closed to writers; being drained by a rewrite | yes | no |
| `Retired` | drained; pages reclaimable | no | no |

Rotation is a single meta-page RMW (`write_region = new_base`,
`frozen_regions += old_base`), so a scan that captured the older meta page still reads
a consistent, searchable world.

### 3.3 Routing and scanning

`router::route` becomes: search every `Write`/`Frozen` region (each with its own `ef`,
merged by distance), classify hits by `node_kind`:

* **ordinary** → a result candidate (heap TID, quantized distance, `exact = false`);
* **centroid** → activate the `(segment_id, list_id)` it names.

`router_top_m` changes meaning from "top *segments*" to "top *lists*" (default
`probes`), and `ivf_probes` disappears from the owned path: the graph itself chooses
which lists to read. Cold segments keep working exactly as today; external segments
(no owned centroids) are still activated wholesale.

### 3.4 The single switch point (what the metadata must grow)

The atomicity the design needs is already available in principle: block 0 is a
single-item page whose rewrite is **one generic-xlog record** (`PageInit` + one item +
`GenericXLogFinish`, `util/page.rs:333-357`), and the directory is republished
copy-on-write with its pointer swapped inside that same `update` closure
(`directory.rs:349-354`, used that way by `insert.rs:566-612`, `consolidate.rs:227-261`).
The meta item is 96 serialized bytes out of 8160 usable — **8064 bytes free**.

So v3 adds to the meta item:

```
write_region      : BlockNumber      current append target
frozen_regions    : Vec<RegionMeta>   base, nodes, deleted, bytes, generation, kind
retire_horizon    : u64               oldest xmin that may still read retired pages
free_list         : ItemPointer       COW chained range list (copy IVF's shape)
free_list_blocks  : u32
rewrite_requested : u64               region generation that asked for a rewrite
```

Three constraints discovered in the audit, which the implementation must respect:

1. **`AgentVecMetaPage::update` must never nest** — it takes the exclusive buffer content
   LWLock, so a nested `update` self-deadlocks. Today `consolidate.rs` therefore performs
   **three** separate updates (segment id, `ensure_router_region`, publish). The rewrite
   must instead take ids from the `&mut AgentVecMetaPage` it already holds and call
   `router::create_region` + `set_router_base` directly.
2. **`directory.store` allocates pages while holding the meta lock** (it takes
   `LockRelationForExtension` inside), so a publication holds the meta lock for
   `ceil((16 + 104·N)/8152)` page allocations. Fine at 10² segments; the v2 segment count
   is `sqrt`-driven and stays small, but the directory format must be revisited before it
   is trusted at 10³.
3. **Any new meta field needs `AGENTVEC_FORMAT_VERSION` bumped** (`= 2` today, asserted
   on every fetch and update) plus an explicit refusal/migration path.

Region enumeration does not exist either: a region is addressable only if something
points at its base (`segment.code_root`, `meta.router_base`). `frozen_regions` above *is*
the registry.

## 4. The rewrite (compaction)

### 4.1 When a rewrite is requested

Per region, the counters (`nodes`, `deleted`, `bytes`, `lists_estimate`) live in the
writable region's metapage and are updated in the same page write as the insert, so
evaluating a trigger costs nothing extra on the insert path.

Three triggers, all comparing against **memory derived at runtime**, never against
constants baked at `CREATE INDEX` time:

```
P  = pod memory           cgroup v2 /sys/fs/cgroup/memory.max  (v1: memory.limit_in_bytes)
                     or  pg_sys::NBuffers * BLCKSZ / shared_buffers_ratio
SB = shared_buffers       pg_sys::NBuffers * pg_sys::BLCKSZ
WM = work_mem             pg_sys::work_mem * 1024
MW = maintenance_work_mem pg_sys::maintenance_work_mem * 1024

budget_bytes = min( SB/4, P/10, 1 GiB )                  -- region must stay cache-resident
max_live     = budget_bytes / node_bytes(dim, layout)    -- graph row cost from §2.1
max_deleted  = 0.25 * (nodes + deleted)                  -- churn
max_radius   = 2.0 * median_list_radius                  -- cluster spread (§4.2)
```

* **footprint**: `bytes > budget_bytes` → rewrite. On 0.25 CU (512 Mi, SB ≈ 128 MiB)
  that is a ~32 MiB region ≈ 33 k rows at `ieeefp8`/768 — i.e. small regions on small
  pods, exactly the intent ("the size can vary based on the POD size").
* **churn**: `deleted / (nodes + deleted) > 0.25` → rewrite (dead nodes cost pages and
  hops but return nothing).
* **radius**: at rewrite time each new list records its radius
  `mean(sqrt(sum_of_x2))` — `sum_of_x2` is already in the `ivfrq` SoA stream
  (`ivf/entry.rs`), so this is free. A list whose radius exceeds
  `max_radius × median` marks its parent cluster as badly clustered; when the fat-list
  fraction of a region exceeds 10 % the next rewrite allocates more lists
  (`k = ceil(sqrt(n·(1+fat_fraction)))`).

Who executes what:

* the foreground `aminsert` path only **evaluates** the counters and, when tripped,
  does one meta-page RMW to request the rewrite (`rewrite_requested = generation`); it
  never converts data;
* the maintenance worker (`agentvec/maintenance.rs`) performs the rewrite with a
  bounded budget per pass (`maintenance_max_bytes`);
* `agentvec_rewrite('idx')` is the synchronous SQL entry point for tests/ops.

### 4.2 Lists per rewrite: `k = ceil(sqrt(n_live))`

Justification: with `k` lists and `p` probes, recall grows like `1−(1−k/N)^p` while
per-query work grows like `p·n/k`. Minimising the storage/latency product under RaBitQ
1-bit estimate noise gives the classic Lance/FAISS heuristic `k ≈ √n`; it is also the
only rule that stays sane across 10 k → 10 M **within one index**, because the region
size (and therefore `n_live`) is itself bounded by memory.

```
k        = clamp(ceil(sqrt(n_live * (1 + fat_fraction))), 4, 8192)
rows_per_segment = segment_target_rows (default 1 MiB of codes / entry_bytes, min 10 k)
S        = ceil(n_live / rows_per_segment)
lists_seg = ceil(k / S)
```

For 10 M rows, dim 768, 1-bit (`entry ≈ 138 B`): `k = 3163` lists, payload 1.4 GB,
`S ≈ 3` segments of ~1054 lists. For 33 k rows (one 0.25 CU region): `k = 182`, one
segment.

### 4.3 The rewrite, step by step

```text
 1. claim: meta RMW -> frozen_regions += R; write_region = fresh region R'
    (R stops accepting nodes but stays searchable)
 2. stream R's ordinary nodes: `for_each_element`, skip deleted, verify heap
    visibility of the TID, fetch the exact heap vector for clamped layouts;
    feed the reservoir sample (bounded by training_budget_bytes) and count
    live/deleted/bytes for the publish record
 3. k-means (kmeans++ + Lloyd) on that sample, k = ceil(sqrt(n_live))
 4. write the payload as S invisible segments, using the same two-pass
    per-list batched seal as ivf::build::build_embedded_region (memory stays
    bounded by maintenance_work_mem, no per_list holding every row):
    IvfMetaPage, centroids, SoA runs, list headers (+ per-list radius), directory
 5. FlushRelationBuffers; insert the k new centroid nodes AND re-insert the
    centroid nodes of every still-published segment into R' (they number
    ~sqrt(total), so this is cheap and keeps the router complete)
 6. Publish — ONE meta-page RMW (never nested, §3.4):
        directory += new segments (Published)
        R.state = Retired;  R' becomes Write
        rewrite_requested = 0;  epoch += 1;  retire_horizon = GetOldestXmin()
 7. later: reclaim R's pages once retire_horizon is gone (§4.4)
```

Crash windows (all self-healing, none lost or duplicated):

| crash after | state | next action |
|---|---|---|
| 1 | R frozen, empty R' | retry rewrite of R |
| 4 | orphan payload pages | reclaim; retry |
| 5 | centroid nodes present, segments unpublished | `route` drops unknown segment ids; retry |
| 6 | consistent | — |

**No duplicate and no gap**: before step 6 the rows are reachable only through R's
ordinary nodes; after step 6 only through the new segments. The single meta-page write
is the switch, which is why the whole-region (rather than per-cluster) unit matters.

Note also that a scan which began *before* the publish keeps its own meta-page snapshot,
so it still sees R as searchable and still finds those rows — that is the correctness
argument for both the rotation and the grace period in §4.4. (The current consolidation
path does *not* have this property: it builds from the building transaction's snapshot
and retires the source unconditionally, so a concurrent reader with an older snapshot can
lose rows that a later transaction deleted. v2 must not copy that.)

### 4.4 Reclaim

Two facts from the audit decide this: tombstoned nodes are **not** reclaimed
(`vacuum_region` zeroes them in place, pgvector semantics), and the AM has **no page
reclamation of any kind** — a retired segment's pages are pure garbage, and every
publication also leaks the superseded directory item. The pieces to copy already exist in
the `ivf` AM:

* **free list**: a COW chained range list in the meta item, exactly IVF's
  `free_list`/`free_list_blocks` (`ivf/meta_page.rs:67-72,290-353`) plus its
  reserve-a-range allocator (`:355-400`). A retired region's blocks are pushed to it
  after the grace period; region creation pops from it. Superseded directory items
  (`directory_blocks` is already computed and stored, but unused) go in the same queue —
  that alone stops the fastest leak.
* **grace period**: reuse a block only once `retire_horizon` (oldest snapshot that may
  still hold the old meta page) has passed. `GetOldestNonRemovableTransactionId` is the
  primitive; the AM currently uses **no** transaction-horizon machinery at all. The
  reader side needs the same read-burst protocol IVF uses — a *shared advisory xact lock*
  around `begin_scan` (the only pass that touches index pages; afterwards the scan reads
  heap pages only) with reclamation taking it exclusively (`util/buffer.rs:195-234`,
  `ivf/scan.rs:327-328`). A relation-level lock is not an option: it deadlocks against
  inserters' `RowExclusiveLock`.
* a region must stay contiguous at `base`/`base+1` (metapage + head page), and
  `create_meta_page` currently *asserts* the base is the relation end
  (`utils.rs:621-631`) — that assert has to be relaxed for regions allocated from the
  free list.

## 5. Deletes

* **Vamana nodes**: `ambulkdelete` → `vacuum_region` per active region (already
  implemented): tombstone + repair + entry-point fix. That is "delete in the Vamana
  way". The region header's `deleted` counter feeds the churn trigger.
* **`ivfrq` segments**: keep heap-visibility filtering (their SoA format has no state
  byte, and adding one would cost 1 byte/row on the coldest, largest data). To make
  "too many deleted rows" *measurable*, `ambulkdelete` streams the segment's stored TIDs
  (they are in the SoA stream) through the vacuum callback and records
  `dead_entries` in the segment header — a sequential pass at VACUUM time, not on the
  query path. A segment with `dead/total > 0.25` is queued for re-encode by the same
  maintenance pass that performs region rewrites.

## 6. Configuration

| reloption | default | meaning |
|---|---|---|
| `vamana_layout` | `ieeefp8` | ordinary-node vector precision (`ieeefp8`/`ieeefp16`/`plain`/`f8`/`sq8`) |
| `rewrite_budget_ratio` | 0.25 | `budget_bytes = ratio × shared_buffers`, capped by `pod/10` |
| `rewrite_max_deleted` | 0.25 | churn trigger |
| `rewrite_max_nodes` | 0 | absolute node cap (0 = derive from memory) |
| `lists_mode` | `sqrt` | `sqrt` → `k = ceil(sqrt(n))`; `fixed` → `ivf_lists` |
| `segment_target_rows` | 1000000 | split a rewrite into `ceil(n / target)` segments |
| `router_top_m` | 16 | top *lists* activated per query (was: top segments) |
| `maintenance_max_bytes` | 64 MiB | rewrite work per maintenance pass |

Retired: `hot_segment_max_rows`, `hot_segment_count`, `hot_storage_layout`,
`hot_m`, `hot_ef_construction` (superseded by `vamana_*`; a v3 index rejects them).

## 7. Implementation phases

| phase | content | exit test |
|---|---|---|
| V1 | meta page v3 (region table + free list), region kind/segment tagging in the `Element` padding, region create/rotate/retire | `agentvec_vamana_stats()` reports regions; rotate is atomic under concurrent scans |
| V2 | `aminsert` appends ordinary nodes only; no HOT segments; scan searches regions | insert-only workload: all rows findable; no `Hnsw` segments in the directory |
| V3 | delete: `vacuum_region` per active region + per-segment `dead_entries` for `ivfrq` | delete 50 %, recall against live rows unchanged; churn counter visible |
| V4 | rewrite: sample → k-means (`k = √n`) → S segments → centroid nodes → atomic publish | rewrite 100 k rows: 316 lists, one publish, zero duplicates, crash-injection at each window |
| V5 | memory-derived triggers (`NBuffers`, `maintenance_work_mem`, cgroup) + maintenance integration | 0.25 CU pod rewrites at ~32 MiB; 8 CU pod at ~the cap; thresholds visible in `pg_settings`-style introspection |
| V6 | reclamation (free list + grace period) | index size stays flat over 10 rewrite cycles |
| V7 | benchmark matrix (§8) | results table |

Every phase lands with `pg_test` coverage on vanilla PostgreSQL 17 (dev host) and, for
V4/V6, crash-injection via `pg_ctl -m immediate` restarts.

## 8. Benchmark plan

See [`docs/agentvec-vamana-benchmark.md`](../docs/agentvec-vamana-benchmark.md) for the
concrete matrix, harness, datasets and run book (engines, pod shapes, workloads,
metrics, and the per-cell estimates). Summary:

* engines: pgvector HNSW · agentvec v1 (hnswsq HOT + ivfrq) · agentvec v2 (this doc) ·
  Milvus · Lance/LanceDB (+ `ivf`/`ivf_hnsw_rq` where the index exists);
* dataset: Cohere 768-d, ground truth top-100;
* sizes 10 k / 100 k / 1 M / 10 M; pod shapes 0.25 / 1 / 4 / 8 CU (1 CU = 1 vCPU/2 GiB,
  cgroup-enforced);
* workloads: static, and insert+delete keeping 50 / 75 / 90 % of the dataset static;
* metrics: index size and size amplification through insert/delete cycles
  (write amplification and space amplification), p50/p95/p99 query latency, QPS at fixed
  recall, peak RSS (cgroup `memory.peak`) and peak `shared_buffers` hit ratio,
  insert/delete throughput p50/p95.

## 9. Defects and dead ends found while designing this (fix as we go)

| # | finding | why v2 cares |
|---|---|---|
| 1 | `add_segment_centroids` allows `segment_id = u32::MAX`, which *is* `InvalidBlockNumber`; such a node encodes an invalid TID and `route` silently drops it (`router.rs:87-90,169-179`) | v2 depends on centroid nodes being routable; tighten to `< InvalidBlockNumber` and fail loudly when `next_segment_id` approaches the limit |
| 2 | with `ivf_lists > 2047`, `list_id + 1` exceeds `MaxOffsetNumber = 2048` (`options.rs` allows 32768); above 65534 it truncates in the u16 | `k = √n` reaches 8192 lists at 67 M rows — the encoding must move to the explicit node tag |
| 3 | router centroid nodes use a synthetic heap TID that is bit-identical to a real one; safe only because nothing dereferences them | v2 walks regions generically; tag is mandatory (§3.1) |
| 4 | `agentvec`'s merged candidate list is O(rows) at `search_candidates = 0` (`scan.rs:451-466`) | the vamana will hold many ordinary nodes; bound the estimate list by default |
| 5 | `consolidate_inner` materializes every live row of the source segment (`consolidate.rs:172,194`) | the rewrite must stream (§4.3 step 2/4) |
| 6 | consolidation retires the source unconditionally after building from its own snapshot, so a reader with an older snapshot can lose rows a later transaction deleted | v2's rotation + grace period fixes the class of bug; do not copy the old pattern |
| 7 | no page reclamation of any kind; every publication also leaks the superseded directory item (`directory_blocks` computed, never used) | §4.4 |
| 8 | `AgentVecMetaPage::update` self-deadlocks if nested; `consolidate` works around it with three updates | the publish plan must be one closure (§3.4) |
| 9 | the hnswsq region metapage has a `version` field that is **never validated** (`utils.rs:479-482`) | v2 changes the element format; start validating |
| 10 | dead code that must not be resurrected by accident: `SegmentState::Building` (never set), `SegmentAlgorithm::Flat` (never created — the FLAT executor is unreachable), `meta.generation`/`bump_generation` (no callers), `PageType::HnswFreePages` (unused), stale `mod.rs` block-layout comment | delete or wire up while touching these files |

## 10. Open decisions

1. **Whole-region vs. per-cluster rewrite.** This design rewrites a whole frozen region
   (simple, atomic, no per-node visibility). Per-connected-component rewrites need a
   cluster id per node and a per-cluster visibility epoch; the padding bytes leave room,
   but it is a second design. Recommendation: ship whole-region first.
2. **List-granular routing** (`router_top_m` = lists) changes recall/latency tradeoffs
   for existing indexes; it needs its own A/B before becoming the default.
3. **`ieeefp8` vs `f8`** for ordinary nodes: `ieeefp8` is stateless (right for a
   write buffer that starts empty), `f8` is calibrated (better recall, needs retraining).
   Recommendation: `ieeefp8` default, `f8` opt-in.

## 11. Audit resolutions (2026-12, AV-16)

Four design invariants resolved before v2 implementation begins:

1. **Element node-kind & segment tagging**: `ElementTupleData` padding bytes carry
   `node_kind` (`0 = ordinary`, `1 = centroid`) and `segment_id` (`u32`, split across
   `_pad2`/`_pad3` or packed into a 4-byte aligned slot), and `hnswsq` metapage
   `version` MUST be validated on every `init_support` / `get_meta_page_info` so v2
   regions never silently misparse v1 tuples. `segment_id` is strictly bounded to
   `1..InvalidBlockNumber` and `list_id + 1 <= MaxOffsetNumber` (2048) until the
   dedicated node-tag layout lands.
2. **Single-writer rewrite serialization**: region rewrites acquire a non-blocking
   per-index page lock (`ConditionalLockPage` on `CONSOLIDATE_LOCK_PAGE`) before
   claiming a frozen region, preventing concurrent maintenance workers or manual
   `agentvec_rewrite` calls from duplicating rows.
3. **Router centroid pruning on rotation**: step 5 of §4.3 re-inserts centroids ONLY
   for segments whose directory state is `Published` in the snapshot captured at step 1,
   dropping retired segments so the centroid graph does not accumulate dead nodes across
   rotations.
4. **Unlogged index `INIT_FORKNUM` contract**: `ambuildempty` writes block 0 of
   `INIT_FORKNUM` via `log_newpage_buffer` with an empty v3 meta page (`write_region = 0`,
   empty `frozen_regions`, invalid `directory`), so post-crash recovery yields a valid
   empty index whose first insert lazily allocates the write region.
