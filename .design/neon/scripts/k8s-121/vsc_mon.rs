//! Cache-level monitors for the vectorscale 1B vector-search benchmark.
//!
//! A page-service read walks a stack of caches.  Neon already exports part of it
//! (page cache hits/accesses per task kind, relsize caches, remote downloads), but
//! not the layer-visit work and its per-block cost, which is what a random-access
//! vector rerank actually pays for.  Every counter here is labelled by
//! `task_kind`, so a workload's reads (`task_kind="PageRequest"`) can be told
//! apart from background compaction.
//!
//! Workloads are delimited by scraping these counters before and after a run; see
//! `.design/neon/scripts/k8s-121/cache-levels.sh`.
use metrics::{HistogramVec, IntCounterVec, register_histogram_vec, register_int_counter_vec};
use once_cell::sync::Lazy;

/// Page-cache lookups answered from memory (no layer read).
pub static PAGE_CACHE_HITS: Lazy<IntCounterVec> = Lazy::new(|| {
    register_int_counter_vec!(
        "vsc_page_cache_hits_total",
        "pageserver page-cache lookups answered from memory",
        &["task_kind"]
    )
    .expect("vsc metric")
});

/// Page-cache lookups that required page reconstruction.
pub static PAGE_CACHE_MISSES: Lazy<IntCounterVec> = Lazy::new(|| {
    register_int_counter_vec!(
        "vsc_page_cache_misses_total",
        "pageserver page-cache lookups that required page reconstruction",
        &["task_kind"]
    )
    .expect("vsc metric")
});

/// Pages requested by computes through the page service.
pub static PAGES_REQUESTED: Lazy<IntCounterVec> = Lazy::new(|| {
    register_int_counter_vec!(
        "vsc_pagestream_pages_requested_total",
        "pages requested through the page service",
        &["task_kind"]
    )
    .expect("vsc metric")
});

/// Layers consulted while reconstructing requested keys.
pub static LAYER_VISITS: Lazy<IntCounterVec> = Lazy::new(|| {
    register_int_counter_vec!(
        "vsc_layer_visits_total",
        "layers consulted while reconstructing requested keys",
        &["task_kind"]
    )
    .expect("vsc metric")
});

/// Layer files that had to be fetched from remote storage (the durable copy).
pub static LAYER_REMOTE_FETCHES: Lazy<IntCounterVec> = Lazy::new(|| {
    register_int_counter_vec!(
        "vsc_layer_remote_fetches_total",
        "layer files fetched from remote storage while serving reads",
        &["task_kind"]
    )
    .expect("vsc metric")
});

/// Wall time of one layer visit.
pub static LAYER_READ_SECONDS: Lazy<HistogramVec> = Lazy::new(|| {
    register_histogram_vec!(
        "vsc_layer_read_seconds",
        "time spent in one layer visit while serving a read",
        &["task_kind"],
        vec![
            0.000_002, 0.000_005, 0.000_01, 0.000_05, 0.000_1, 0.000_5, 0.001, 0.005, 0.01,
            0.05, 0.1, 0.5, 1.0
        ]
    )
    .expect("vsc metric")
});

#[inline]
pub fn pc_hit(task_kind: &'static str) {
    PAGE_CACHE_HITS.with_label_values(&[task_kind]).inc();
}
#[inline]
pub fn pc_miss(task_kind: &'static str) {
    PAGE_CACHE_MISSES.with_label_values(&[task_kind]).inc();
}
#[inline]
pub fn page_requested(task_kind: &'static str, n: u64) {
    PAGES_REQUESTED.with_label_values(&[task_kind]).inc_by(n);
}
#[inline]
pub fn layer_visit(task_kind: &'static str, remote_fetch: bool, secs: f64) {
    LAYER_VISITS.with_label_values(&[task_kind]).inc();
    if remote_fetch {
        LAYER_REMOTE_FETCHES.with_label_values(&[task_kind]).inc();
    }
    LAYER_READ_SECONDS
        .with_label_values(&[task_kind])
        .observe(secs);
}
