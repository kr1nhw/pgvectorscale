//! IVF centroid computation and management.
//!
//! Implements K-means++ initialization and Lloyd's algorithm for computing
//! centroids used by IVF indexes.
//!
//! Two properties matter more than the exact clustering quality, because the
//! scan's correctness depends on them:
//!
//! * **No degenerate centroids.**  A sample that contains duplicate (or
//!   near-duplicate) vectors must not produce duplicate centroids.  When it
//!   does — and it did, via an integer/f32 fallback in the sampling loop —
//!   every query sees identical distances to every centroid, and the probe
//!   selection then picks arbitrary (empty) lists and the scan returns zero
//!   rows with no error.  Seeding therefore rejects candidates that are not
//!   meaningfully farther than an existing centroid and stops early with fewer
//!   centroids when the sample has no more distinct directions to offer.
//! * **No empty clusters.**  An empty cluster keeps its seed, which is a real
//!   data point and therefore an *attractive* centroid that holds no entries.
//!   Lloyd's algorithm re-seeds empty clusters from the points with the
//!   largest residual instead of freezing them.

use crate::access_method::distance::DistanceType;
use crate::access_method::ivf::sample::{SliceSource, VectorSource};
use rand::prelude::*;
use rand::rngs::SmallRng;

/// Seeding reads at most this many rows: k-means++ costs one sweep over the
/// seed set per centroid, so the work is `k × seed_rows × dim`.  Keeping it
/// bounded (≈2 G multiply-adds per build) means a 1 000-list build seeds in a
/// couple of seconds instead of minutes.
const SEED_WORK_BUDGET: f64 = 2.0e9;

/// Seeding must see at least this many rows to place centroids sensibly.
const MIN_SEED_ROWS: usize = 1_024;

/// ...and never more than this, however small `k` is.
const MAX_SEED_ROWS: usize = 8_192;

/// Rows of the sample used to place the initial centroids.
fn seed_rows(k: usize, dim: usize) -> usize {
    let by_work = (SEED_WORK_BUDGET / (k.max(1) as f64 * dim.max(1) as f64)) as usize;
    by_work.clamp(MIN_SEED_ROWS, MAX_SEED_ROWS)
}

/// Rows read per chunk while streaming a training sample.
///
/// The scratch buffer this implies is a few MB regardless of sample size:
/// training sweeps the sample many times and never needs all of it at once.
fn chunk_rows(dim: usize) -> usize {
    const CHUNK_BYTES: usize = 4 * 1024 * 1024;
    (CHUNK_BYTES / (dim.max(1) * std::mem::size_of::<f32>())).max(1)
}

/// Maximum iterations for Lloyd's algorithm.
pub const MAX_KMEANS_ITERATIONS: usize = 100;

/// Relative movement below which Lloyd's algorithm has converged.
///
/// The previous convergence test compared centroid bit patterns, which is
/// practically never satisfied, so every build ran all 100 iterations.
const CONVERGENCE_EPSILON: f64 = 1e-4;

/// A candidate whose distance to the nearest chosen centroid is at most this
/// fraction of the sample's mean distance counts as a duplicate and is never
/// seeded.
const SEED_DUPLICATE_EPSILON: f64 = 1e-6;

/// Return the squared distance between `a` and `b` as a finite f64.
///
/// The distance functions return `f32` squared L2 (or a metric equivalent), so
/// the caller's accumulation is exact enough in f64; `NaN` is mapped to `+inf`
/// so it can never win a comparison (`f32::total_cmp` would order it *above*
/// `+inf`, which silently poisons selection).
#[inline]
fn finite_distance(d: f32) -> f64 {
    if d.is_nan() {
        f64::INFINITY
    } else {
        d as f64
    }
}

/// K-means++ initialization: select up to `k` initial centroids from the data.
///
/// Returns **at most** `k` centroids: fewer when the sample does not contain
/// that many distinct directions, which is the case that used to collapse the
/// index into one populated list plus `k - 1` empty ones.  Callers must use the
/// returned length as the index's list count.
///
/// Each centroid is drawn with probability proportional to `D(x)²` where
/// `D(x)` is the distance to the nearest centroid chosen so far.  The draw is
/// performed in a single pass per centroid with a weighted reservoir
/// (Efraimidis–Spirakis: keep the item with the largest `u^(1/w)`), which needs
/// no running total — the previous `cumulative >= threshold` scan needed one and
/// turned a `+inf` total into "always pick the last point".
pub fn kmeans_plus_plus_init(
    vectors: &[Vec<f32>],
    k: usize,
    distance_type: DistanceType,
) -> Vec<Vec<f32>> {
    let mut source = SliceSource::new(vectors);
    kmeans_plus_plus_init_from(&mut source, k, distance_type)
}

/// [`kmeans_plus_plus_init`] over a streamed [`VectorSource`].
///
/// Each centroid costs one sweep over the source: the same pass updates the
/// distance to the nearest chosen centroid and draws the next one with a
/// weighted reservoir, so a sample that lives in a temp file is read `k` times
/// sequentially and never has to be resident.
pub fn kmeans_plus_plus_init_from<S: VectorSource>(
    source: &mut S,
    k: usize,
    distance_type: DistanceType,
) -> Vec<Vec<f32>> {
    let n = source.len();
    let dim = source.dim();
    if n == 0 || k == 0 || dim == 0 {
        return Vec::new();
    }

    // Seeding runs over a bounded prefix of the sample (`seed_rows`): the
    // reservoir's slots are exchangeable, so any subset is a uniform sample, and
    // this bounds seeding to `k × seed_rows × dim` work.
    let seed_n = seed_rows(k, dim).min(n);
    let k = k.min(seed_n); // Can't have more centroids than data points
    let dist_fn = distance_type.get_distance_function();
    let rows_per_chunk = chunk_rows(dim);

    let mut rng = SmallRng::from_entropy();
    let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(k);
    let mut buf: Vec<f32> = Vec::new();

    // Step 1: choose the first centroid uniformly at random.
    let first = rng.gen_range(0..seed_n);
    source.read_chunk(first, 1, &mut buf);
    centroids.push(buf[..dim].to_vec());

    // Distances to the chosen set, and the sample's distance scale (the mean
    // distance to the first centroid), which the duplicate test is relative to.
    let mut min_distances = vec![0.0f64; seed_n];
    let mut distance_sum = 0.0f64;
    let mut start = 0usize;
    while start < seed_n {
        let rows = source.read_chunk(start, rows_per_chunk.min(seed_n - start), &mut buf);
        if rows == 0 {
            break;
        }
        source.check_interrupts();
        for r in 0..rows {
            let row = &buf[r * dim..(r + 1) * dim];
            let d = finite_distance(dist_fn(row, &centroids[0]));
            min_distances[start + r] = d;
            if d.is_finite() {
                distance_sum += d;
            }
        }
        start += rows;
    }
    let scale = distance_sum / seed_n as f64;
    if !(scale > 0.0) || !scale.is_finite() {
        // Every point coincides with the first centroid: there is no second
        // distinct direction to seed from.
        return centroids;
    }
    let duplicate_threshold = SEED_DUPLICATE_EPSILON * scale;

    // Steps 2..k: draw the next centroid with weight `D(x)²`, one sweep each.
    for _ in 1..k {
        let last_centroid = centroids.last().unwrap().clone();
        let mut chosen: Option<usize> = None;
        let mut best_key = 0.0f64;
        let mut start = 0usize;
        while start < seed_n {
            let rows = source.read_chunk(start, rows_per_chunk.min(seed_n - start), &mut buf);
            if rows == 0 {
                break;
            }
            source.check_interrupts();
            for r in 0..rows {
                let i = start + r;
                let row = &buf[r * dim..(r + 1) * dim];
                let d = finite_distance(dist_fn(row, &last_centroid));
                if d < min_distances[i] {
                    min_distances[i] = d;
                }
                // `abs()` keeps the weight meaningful for inner-product
                // "distance", which is signed; a no-op for non-negative metrics.
                let w = min_distances[i].abs();
                if !(w > duplicate_threshold) || !w.is_finite() {
                    continue;
                }
                // Weighted reservoir sampling: `u^(1/w)` is the Efraimidis–Spirakis
                // key, and keeping its maximum over the stream samples
                // proportional to the weight without needing the running total
                // the old `cumulative >= threshold` scan required (whose `+inf`
                // total made every draw fall through to the last point).
                let u: f64 = rng.gen_range(f64::MIN_POSITIVE..1.0);
                let key = u.powf(1.0 / w);
                if chosen.is_none() || key > best_key {
                    best_key = key;
                    chosen = Some(i);
                }
            }
            start += rows;
        }

        let Some(idx) = chosen else {
            // No point is meaningfully farther from the chosen set than an
            // existing centroid is: the sample has `centroids.len()` distinct
            // directions, and inventing more would only create empty lists.
            return centroids;
        };
        source.read_chunk(idx, 1, &mut buf);
        centroids.push(buf[..dim].to_vec());
    }

    centroids
}

/// Lloyd's algorithm: iteratively refine centroids by assignment and update.
///
/// Empty clusters are re-seeded from the points with the largest residual
/// (instead of keeping their seed, which leaves an attractive centroid with no
/// entries behind — see the module docs), and convergence is measured as
/// centroid movement relative to the mean intra-cluster distance instead of
/// comparing bit patterns, so the usual build converges in a handful of
/// iterations rather than always running the maximum.
pub fn lloyds_algorithm(
    vectors: &[Vec<f32>],
    centroids: &mut [Vec<f32>],
    max_iterations: usize,
    distance_type: DistanceType,
) -> Vec<Vec<f32>> {
    let mut source = SliceSource::new(vectors);
    lloyds_algorithm_from(&mut source, centroids, max_iterations, distance_type)
}

/// [`lloyds_algorithm`] over a streamed [`VectorSource`].
///
/// Two sweeps per iteration (assign, then accumulate) and no allocation that
/// grows with the sample other than three per-point arrays — the sample itself
/// can live in a temp file.
pub fn lloyds_algorithm_from<S: VectorSource>(
    source: &mut S,
    centroids: &mut [Vec<f32>],
    max_iterations: usize,
    distance_type: DistanceType,
) -> Vec<Vec<f32>> {
    let n = source.len();
    let dim = source.dim();
    if n == 0 || centroids.is_empty() || dim == 0 {
        return centroids.to_vec();
    }

    let dist_fn = distance_type.get_distance_function();
    let k = centroids.len();
    let rows_per_chunk = chunk_rows(dim);
    let mut buf: Vec<f32> = Vec::new();

    // Per-point state: cluster, residual (for empty-cluster re-seeding).  Small
    // and fixed, unlike the sample itself.
    let mut assignments = vec![0u32; n];
    let mut residuals = vec![(0.0f64, 0u32); n];
    let mut new_centroids = vec![vec![0.0f32; dim]; k];
    let mut counts = vec![0usize; k];

    for _iter in 0..max_iterations {
        // Sweep 1: assign each row to its nearest centroid, remembering the
        // residual so empty clusters can be re-seeded from the worst points.
        let mut residual_sum = 0.0f64;
        let mut start = 0usize;
        while start < n {
            let rows = source.read_chunk(start, rows_per_chunk, &mut buf);
            if rows == 0 {
                break;
            }
            source.check_interrupts();
            for r in 0..rows {
                let row = &buf[r * dim..(r + 1) * dim];
                let mut best_cluster = 0u32;
                let mut best_dist = finite_distance(dist_fn(row, &centroids[0]));
                for (c, centroid) in centroids.iter().enumerate().skip(1) {
                    let d = finite_distance(dist_fn(row, centroid));
                    if d < best_dist {
                        best_dist = d;
                        best_cluster = c as u32;
                    }
                }
                assignments[start + r] = best_cluster;
                residuals[start + r] = (best_dist, (start + r) as u32);
                if best_dist.is_finite() {
                    residual_sum += best_dist;
                }
            }
            start += rows;
        }
        let mean_residual = residual_sum / n as f64;

        // Re-seed empty clusters from the worst-fit points of populated ones,
        // so no cluster stays empty while the sample has `k` distinct points.
        counts.fill(0);
        for &c in &assignments {
            counts[c as usize] += 1;
        }
        let empty: Vec<usize> = (0..k).filter(|&c| counts[c] == 0).collect();
        if !empty.is_empty() {
            residuals.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut cursor = 0usize;
            for c in empty {
                while cursor < residuals.len() {
                    let (residual, point) = residuals[cursor];
                    cursor += 1;
                    if !residual.is_finite() || residual <= 0.0 {
                        continue;
                    }
                    let from = assignments[point as usize] as usize;
                    // Never drain a cluster below one member: that only moves the
                    // emptiness around.
                    if counts[from] <= 1 {
                        continue;
                    }
                    counts[from] -= 1;
                    counts[c] += 1;
                    assignments[point as usize] = c as u32;
                    break;
                }
            }
        }

        // Sweep 2: accumulate the per-cluster sums from the final assignments.
        for row in &mut new_centroids {
            row.fill(0.0);
        }
        let mut start = 0usize;
        while start < n {
            let rows = source.read_chunk(start, rows_per_chunk, &mut buf);
            if rows == 0 {
                break;
            }
            source.check_interrupts();
            for r in 0..rows {
                let c = assignments[start + r] as usize;
                let row = &buf[r * dim..(r + 1) * dim];
                let target = &mut new_centroids[c];
                for (j, &val) in row.iter().enumerate() {
                    target[j] += val;
                }
            }
            start += rows;
        }

        // Turn the sums into means and measure convergence.
        let mut max_movement = 0.0f64;
        let mut changed = false;
        for c in 0..k {
            if counts[c] == 0 {
                continue;
            }
            let count = counts[c] as f32;
            let mut movement = 0.0f64;
            for j in 0..dim {
                new_centroids[c][j] /= count;
                let delta = (new_centroids[c][j] - centroids[c][j]) as f64;
                movement = movement.max(delta.abs());
                centroids[c][j] = new_centroids[c][j];
            }
            max_movement = max_movement.max(movement);
            changed |= movement > 0.0;
        }

        if !changed {
            break;
        }
        if max_movement <= CONVERGENCE_EPSILON * mean_residual.max(f64::MIN_POSITIVE) {
            break;
        }
    }

    centroids.to_vec()
}

/// The number of training vectors worth keeping for `lists` centroids.
///
/// Fixed points per centroid (the rule this codebase already used for the
/// consolidation path, and the faiss default) rather than a fixed total: a
/// 10-list index does not need the 30 000-vector sample that a 1 000-list one
/// does, and at 1024-d that sample is ~120 MB of heap.  `None` means "the
/// caller has a cap of its own" — this only answers the quality question.
pub const POINTS_PER_CENTROID: usize = 256;

/// Smallest useful training sample.
pub const MIN_SAMPLE_SIZE: usize = 1_024;

/// Largest training sample (centroid quality plateaus well before this; it also
/// bounds the temp space a streamed sample occupies).
pub const MAX_SAMPLE_SIZE: usize = 30_000;

/// Training sample size implied by the requested list count.
///
/// `vectors` caps it at the number of available rows.  See
/// [`POINTS_PER_CENTROID`] for why the rule is size-per-centroid.
pub fn training_sample_size(lists: usize, vectors: usize) -> usize {
    let per_centroid = lists.saturating_mul(POINTS_PER_CENTROID);
    per_centroid
        .clamp(MIN_SAMPLE_SIZE, MAX_SAMPLE_SIZE)
        .min(vectors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::access_method::distance::DistanceType;

    fn distinct_centroids(centroids: &[Vec<f32>]) -> usize {
        let mut keys: Vec<Vec<u32>> = centroids
            .iter()
            .map(|c| c.iter().map(|x| x.to_bits()).collect())
            .collect();
        keys.sort();
        keys.dedup();
        keys.len()
    }

    #[test]
    fn test_kmeans_plus_plus_init_basic() {
        // 4 well-separated 2D clusters
        let vectors: Vec<Vec<f32>> = vec![
            vec![0.0, 0.0],
            vec![0.1, 0.1],
            vec![10.0, 10.0],
            vec![10.1, 10.1],
            vec![20.0, 0.0],
            vec![20.1, 0.1],
            vec![0.0, 20.0],
            vec![0.1, 20.1],
        ];

        let centroids = kmeans_plus_plus_init(&vectors, 4, DistanceType::L2);
        assert_eq!(centroids.len(), 4);
        // Each centroid should be one of the input vectors
        for c in &centroids {
            assert!(vectors.contains(c));
        }
        assert_eq!(distinct_centroids(&centroids), 4);
    }

    #[test]
    fn test_kmeans_plus_plus_init_k_equals_1() {
        let vectors: Vec<Vec<f32>> = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
        let centroids = kmeans_plus_plus_init(&vectors, 1, DistanceType::L2);
        assert_eq!(centroids.len(), 1);
        assert!(vectors.contains(&centroids[0]));
    }

    #[test]
    fn test_kmeans_plus_plus_init_k_greater_than_n() {
        let vectors: Vec<Vec<f32>> = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let centroids = kmeans_plus_plus_init(&vectors, 10, DistanceType::L2);
        // Should cap at n
        assert_eq!(centroids.len(), 2);
    }

    #[test]
    fn test_kmeans_plus_plus_init_empty() {
        let vectors: Vec<Vec<f32>> = vec![];
        let centroids = kmeans_plus_plus_init(&vectors, 3, DistanceType::L2);
        assert!(centroids.is_empty());
    }

    #[test]
    fn test_kmeans_plus_plus_init_k_zero() {
        let vectors: Vec<Vec<f32>> = vec![vec![1.0, 2.0]];
        let centroids = kmeans_plus_plus_init(&vectors, 0, DistanceType::L2);
        assert!(centroids.is_empty());
    }

    /// The C-13 trigger: a sample of identical vectors must collapse to a
    /// single centroid instead of `k` copies of one point.
    ///
    /// With `k` identical centroids every list but one is empty *and* every
    /// centroid distance is exactly equal, so probe selection is free to pick
    /// nothing but empty lists — the zero-row scan.
    #[test]
    fn test_kmeans_plus_plus_init_duplicate_vectors_collapse_to_one() {
        let vectors: Vec<Vec<f32>> = vec![vec![0.25f32, -0.5, 0.75]; 1_000];
        let centroids = kmeans_plus_plus_init(&vectors, 20, DistanceType::L2);
        assert_eq!(centroids.len(), 1, "all-identical input has one direction");
        assert_eq!(distinct_centroids(&centroids), 1);

        let mut centroids = centroids;
        let refined = lloyds_algorithm(&vectors, &mut centroids, 25, DistanceType::L2);
        assert_eq!(refined.len(), 1);
    }

    /// Duplicates mixed into otherwise distinct data must not produce
    /// duplicate centroids either: seeding rejects the duplicates.
    #[test]
    fn test_kmeans_plus_plus_init_ignores_duplicate_mass() {
        let mut vectors: Vec<Vec<f32>> = (0..200).map(|i| vec![i as f32, 0.0]).collect();
        // A large block of exact duplicates must not win the seeding draws.
        vectors.extend(std::iter::repeat(vec![0.0f32, 0.0]).take(800));

        let centroids = kmeans_plus_plus_init(&vectors, 20, DistanceType::L2);
        assert_eq!(
            distinct_centroids(&centroids),
            centroids.len(),
            "no centroid may be a duplicate of another"
        );
        assert!(centroids.len() >= 10, "got {} centroids", centroids.len());
    }

    /// Lloyd's algorithm must leave no cluster empty when the sample has at
    /// least `k` distinct points — an empty cluster is an attractive centroid
    /// with no entries behind it.
    #[test]
    fn test_lloyds_algorithm_leaves_no_empty_cluster() {
        // 100 distinct points on a line, 10 centroids: the initial seeding is
        // deliberately poor (two seeds land on the same point) so the empty
        // cluster re-seeding has work to do.
        let vectors: Vec<Vec<f32>> = (0..100).map(|i| vec![i as f32, 0.0]).collect();
        let mut centroids: Vec<Vec<f32>> = vec![
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![10.0, 0.0],
            vec![20.0, 0.0],
            vec![30.0, 0.0],
            vec![40.0, 0.0],
            vec![50.0, 0.0],
            vec![60.0, 0.0],
            vec![70.0, 0.0],
            vec![80.0, 0.0],
        ];
        let centroids = lloyds_algorithm(&vectors, &mut centroids, 100, DistanceType::L2);

        let dist_fn = DistanceType::L2.get_distance_function();
        let mut counts = vec![0usize; centroids.len()];
        for v in &vectors {
            let mut best = 0usize;
            let mut best_dist = f32::INFINITY;
            for (c, centroid) in centroids.iter().enumerate() {
                let d = dist_fn(v, centroid);
                if d < best_dist {
                    best_dist = d;
                    best = c;
                }
            }
            counts[best] += 1;
        }
        assert!(
            counts.iter().all(|c| *c > 0),
            "every cluster must be populated, got {counts:?}"
        );
    }

    /// Duplicate-heavy input must not leave empty clusters either, once the
    /// seeding has produced the right number of centroids.
    #[test]
    fn test_lloyds_algorithm_populates_clusters_with_duplicates() {
        let mut vectors: Vec<Vec<f32>> = (0..50).map(|i| vec![(i * 2) as f32, 0.0]).collect();
        vectors.extend(std::iter::repeat(vec![0.0f32, 0.0]).take(450));
        let mut centroids = kmeans_plus_plus_init(&vectors, 10, DistanceType::L2);
        let refined = lloyds_algorithm(&vectors, &mut centroids, 50, DistanceType::L2);

        let dist_fn = DistanceType::L2.get_distance_function();
        let mut counts = vec![0usize; refined.len()];
        for v in &vectors {
            let mut best = 0usize;
            let mut best_dist = f32::INFINITY;
            for (c, centroid) in refined.iter().enumerate() {
                let d = dist_fn(v, centroid);
                if d < best_dist {
                    best_dist = d;
                    best = c;
                }
            }
            counts[best] += 1;
        }
        assert!(
            counts.iter().all(|c| *c > 0),
            "every cluster must be populated, got {counts:?}"
        );
    }

    #[test]
    fn test_kmeans_plus_plus_init_cosine() {
        let vectors: Vec<Vec<f32>> = vec![
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![-1.0, 0.0],
            vec![0.0, -1.0],
        ];
        let centroids = kmeans_plus_plus_init(&vectors, 2, DistanceType::Cosine);
        assert_eq!(centroids.len(), 2);
    }

    #[test]
    fn test_lloyds_algorithm_converges() {
        // Two clear clusters
        let vectors: Vec<Vec<f32>> = vec![
            vec![0.0, 0.0],
            vec![0.1, 0.1],
            vec![0.2, 0.0],
            vec![10.0, 10.0],
            vec![10.1, 10.1],
            vec![10.2, 10.0],
        ];

        // Start with poor initial centroids
        let mut centroids = vec![vec![0.0, 0.0], vec![10.0, 10.0]];
        let result = lloyds_algorithm(&vectors, &mut centroids, 100, DistanceType::L2);

        assert_eq!(result.len(), 2);

        // After convergence, centroids should be near the cluster means
        // Cluster 1 mean: (0.1, 0.0333...), Cluster 2 mean: (10.1, 10.0333...)
        let c0 = &result[0];
        let c1 = &result[1];

        // One centroid should be near (0.1, 0.033) and other near (10.1, 10.033)
        let near_origin = |c: &[f32]| c[0] < 5.0 && c[1] < 5.0;
        let near_ten = |c: &[f32]| c[0] > 5.0 && c[1] > 5.0;

        assert!(
            (near_origin(c0) && near_ten(c1)) || (near_ten(c0) && near_origin(c1)),
            "Centroids should converge to cluster centers: {:?}",
            result
        );

        // Check actual values are close to expected means
        let expected_c1 = vec![0.1, 0.033333334];
        let expected_c2 = vec![10.1, 10.033333];

        let (actual_c1, actual_c2) = if near_origin(c0) { (c0, c1) } else { (c1, c0) };

        for (a, e) in actual_c1.iter().zip(expected_c1.iter()) {
            assert!(
                (a - e).abs() < 1e-4,
                "Expected ~{:?}, got {:?}",
                expected_c1,
                actual_c1
            );
        }
        for (a, e) in actual_c2.iter().zip(expected_c2.iter()) {
            assert!(
                (a - e).abs() < 1e-4,
                "Expected ~{:?}, got {:?}",
                expected_c2,
                actual_c2
            );
        }
    }

    #[test]
    fn test_lloyds_algorithm_k_equals_1() {
        let vectors: Vec<Vec<f32>> = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
        let mut centroids = vec![vec![0.0, 0.0]];
        let result = lloyds_algorithm(&vectors, &mut centroids, 100, DistanceType::L2);

        assert_eq!(result.len(), 1);
        // Mean of all vectors: (3.0, 4.0)
        assert!((result[0][0] - 3.0).abs() < 1e-5);
        assert!((result[0][1] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn test_lloyds_algorithm_empty_vectors() {
        let vectors: Vec<Vec<f32>> = vec![];
        let mut centroids = vec![vec![1.0, 2.0]];
        let result = lloyds_algorithm(&vectors, &mut centroids, 100, DistanceType::L2);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0], vec![1.0, 2.0]);
    }

    #[test]
    fn test_lloyds_algorithm_empty_centroids() {
        let vectors: Vec<Vec<f32>> = vec![vec![1.0, 2.0]];
        let mut centroids: Vec<Vec<f32>> = vec![];
        let result = lloyds_algorithm(&vectors, &mut centroids, 100, DistanceType::L2);
        assert!(result.is_empty());
    }

    #[test]
    fn test_lloyds_algorithm_max_iterations() {
        // Should terminate even with max_iterations = 1
        let vectors: Vec<Vec<f32>> = vec![vec![0.0, 0.0], vec![10.0, 10.0]];
        let mut centroids = vec![vec![0.0, 0.0], vec![10.0, 10.0]];
        let result = lloyds_algorithm(&vectors, &mut centroids, 1, DistanceType::L2);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_lloyds_algorithm_cosine() {
        // Vectors pointing in different directions
        let vectors: Vec<Vec<f32>> = vec![
            vec![1.0, 0.0],
            vec![0.99, 0.01],
            vec![0.0, 1.0],
            vec![0.01, 0.99],
        ];
        let mut centroids = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let result = lloyds_algorithm(&vectors, &mut centroids, 100, DistanceType::Cosine);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_lloyds_algorithm_inner_product() {
        let vectors: Vec<Vec<f32>> = vec![
            vec![1.0, 0.0],
            vec![0.9, 0.1],
            vec![-1.0, 0.0],
            vec![-0.9, -0.1],
        ];
        let mut centroids = vec![vec![1.0, 0.0], vec![-1.0, 0.0]];
        let result = lloyds_algorithm(&vectors, &mut centroids, 100, DistanceType::InnerProduct);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_full_pipeline_init_then_lloyds() {
        // Test the full pipeline: init + refinement
        let vectors: Vec<Vec<f32>> = vec![
            vec![0.0, 0.0],
            vec![0.1, 0.0],
            vec![0.0, 0.1],
            vec![100.0, 100.0],
            vec![100.1, 100.0],
            vec![100.0, 100.1],
        ];

        let mut centroids = kmeans_plus_plus_init(&vectors, 2, DistanceType::L2);
        assert_eq!(centroids.len(), 2);

        let result = lloyds_algorithm(&vectors, &mut centroids, 100, DistanceType::L2);
        assert_eq!(result.len(), 2);

        // Verify centroids converged to cluster means
        let mean1 = vec![0.033333334, 0.033333334];
        let mean2 = vec![100.03333, 100.03333];

        let matches = |c: &[f32], expected: &[f32]| {
            c.iter()
                .zip(expected.iter())
                .all(|(a, e)| (a - e).abs() < 0.1)
        };

        assert!(
            (matches(&result[0], &mean1) && matches(&result[1], &mean2))
                || (matches(&result[0], &mean2) && matches(&result[1], &mean1)),
            "Pipeline result should converge to cluster means: {:?}",
            result
        );
    }

    #[test]
    fn test_training_sample_size_scales_with_lists() {
        // 256 points per centroid, floored at MIN and capped at MAX.
        assert_eq!(training_sample_size(10, 1_000_000), 2_560);
        assert_eq!(training_sample_size(100, 1_000_000), 25_600);
        assert_eq!(training_sample_size(1, 1_000_000), MIN_SAMPLE_SIZE);
        assert_eq!(training_sample_size(1_000, 1_000_000), MAX_SAMPLE_SIZE);
        // Never more than the data available.
        assert_eq!(training_sample_size(100, 1_000), 1_000);
        assert_eq!(training_sample_size(0, 1_000), MIN_SAMPLE_SIZE.min(1_000));
    }
}
