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

use crate::access_method::distance::{preprocess_cosine, DistanceType};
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

/// Deduct the working memory of `kmeans_plus_plus_init_from` +
/// `lloyds_algorithm_from` (`centroids` + flat `new_centroids` + chunk buffer
/// + per-point assignment/residual arrays) from `training_budget` so an
/// in-memory reservoir plus k-means state never overshoots
/// `0.5 * maintenance_work_mem` (`AV-29a`).
pub fn reservoir_ram_budget(
    training_budget: usize,
    lists: usize,
    dim: usize,
    sample_cap: usize,
) -> usize {
    let centroid_bytes = 2usize
        .saturating_mul(lists)
        .saturating_mul(dim)
        .saturating_mul(std::mem::size_of::<f32>());
    let per_point_bytes = sample_cap.saturating_mul(20); // u32 assignment + (f64, u32) residual
    let chunk_bytes = 4 * 1024 * 1024;
    training_budget.saturating_sub(
        centroid_bytes
            .saturating_add(per_point_bytes)
            .saturating_add(chunk_bytes),
    )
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

/// Whether centroids live on the unit sphere (`AV-18`: spherical k-means for
/// both `Cosine` and `InnerProduct`).
///
/// * `Cosine`: `distance_cosine(a, b) = 1 - <a, b>` requires both operands to
///   have unit L2 norm; unnormalized Euclidean cluster means have `||c|| < 1`,
///   distorting Voronoi cell boundaries and panicking debug norm assertions.
/// * `InnerProduct`: `argmin_c (-<x, c>)` collapses into a single dominant
///   high-norm cluster if centroids have unequal norms.  Keeping `||c|| = 1`
///   partitions data and queries into exact angular cones (spherical k-means)
///   while preserving the algebraic residual identity `<o, q> = <c, q> + <o - c, q>`.
#[inline]
fn uses_unit_centroids(distance_type: DistanceType) -> bool {
    matches!(
        distance_type,
        DistanceType::Cosine | DistanceType::InnerProduct
    )
}

/// Non-negative seeding dissimilarity in `[0, +inf)` for k-means++ (`AV-18`).
///
/// `distance_inner_product(x, c) = -<x, c>` is signed and negative for aligned
/// vectors (and maximally negative at `x == c`!), which caused positive-orthant
/// datasets to compute `scale < 0` and abort seeding after 1 centroid, or give
/// maximum weight to exact duplicates.  For spherical metrics (`Cosine` and
/// `InnerProduct`, where `c` is unit-normalized), angular dissimilarity
/// `1 - cos(x, c) in [0, 2]` is 0 iff `x` is collinear with `c` (or zero) and
/// strictly positive for distinct directions.
#[inline]
fn seeding_dissimilarity(row: &[f32], centroid: &[f32], distance_type: DistanceType) -> f64 {
    match distance_type {
        DistanceType::L2 => {
            let d = distance_type.get_distance_function()(row, centroid);
            if d.is_nan() {
                f64::INFINITY
            } else {
                (d as f64).max(0.0)
            }
        }
        DistanceType::Cosine | DistanceType::InnerProduct => {
            let mut dot = 0.0f64;
            let mut row_norm2 = 0.0f64;
            let mut cent_norm2 = 0.0f64;
            for (&x, &c) in row.iter().zip(centroid.iter()) {
                let xf = x as f64;
                let cf = c as f64;
                dot += xf * cf;
                row_norm2 += xf * xf;
                cent_norm2 += cf * cf;
            }
            if !dot.is_finite() || !row_norm2.is_finite() || !cent_norm2.is_finite() {
                return f64::INFINITY;
            }
            let denom = (row_norm2 * cent_norm2).sqrt();
            if denom <= f64::EPSILON {
                // Zero vector carries no direction; treat as coinciding if centroid is also zero.
                if row_norm2 <= f64::EPSILON && cent_norm2 <= f64::EPSILON {
                    0.0
                } else {
                    1.0
                }
            } else {
                (1.0 - (dot / denom).clamp(-1.0, 1.0)).max(0.0)
            }
        }
    }
}

/// Return the distance between `a` and `b` as a finite f64 (`NaN` -> `+inf`).
#[inline]
fn finite_distance(d: f32) -> f64 {
    if d.is_nan() {
        f64::INFINITY
    } else {
        d as f64
    }
}

/// Non-negative cluster fit residual used to rank worst-fit points when
/// re-seeding empty clusters and scaling Lloyd's convergence tolerance (`AV-18`).
#[inline]
fn point_residual(row: &[f32], best_dist: f64, distance_type: DistanceType) -> f64 {
    if !best_dist.is_finite() {
        return f64::INFINITY;
    }
    match distance_type {
        DistanceType::InnerProduct => {
            // `best_dist = -<row, c>` with `||c|| == 1`, so `||row|| + best_dist = ||row|| - <row, c> >= 0`
            // measures how much inner-product gain `row` leaves on the table.
            let norm = row
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt();
            (norm + best_dist).max(0.0)
        }
        DistanceType::L2 | DistanceType::Cosine => best_dist.max(0.0),
    }
}

/// K-means++ initialization: select up to `k` initial centroids from the data.
pub fn kmeans_plus_plus_init(
    vectors: &[Vec<f32>],
    k: usize,
    distance_type: DistanceType,
) -> Vec<Vec<f32>> {
    let mut source = SliceSource::new(vectors);
    kmeans_plus_plus_init_from(&mut source, k, distance_type)
}

/// [`kmeans_plus_plus_init`] over a streamed [`VectorSource`].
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

    let seed_n = seed_rows(k, dim).min(n);
    let k = k.min(seed_n);
    let rows_per_chunk = chunk_rows(dim);
    let unit_norm = uses_unit_centroids(distance_type);

    let mut rng = SmallRng::from_entropy();
    let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(k);
    let mut buf: Vec<f32> = Vec::new();

    // Step 1: choose the first centroid uniformly at random (preferring a
    // non-zero vector for spherical metrics if the first draw happens to be zero).
    let mut first = rng.gen_range(0..seed_n);
    source.read_chunk(first, 1, &mut buf);
    let mut c0 = buf[..dim].to_vec();
    if unit_norm {
        preprocess_cosine(&mut c0);
        if c0.iter().all(|&v| v == 0.0) {
            for probe in 0..seed_n.min(32) {
                let candidate_idx = (first + probe + 1) % seed_n;
                source.read_chunk(candidate_idx, 1, &mut buf);
                let mut cand = buf[..dim].to_vec();
                preprocess_cosine(&mut cand);
                if cand.iter().any(|&v| v != 0.0) {
                    first = candidate_idx;
                    c0 = cand;
                    break;
                }
            }
        }
    }
    let _ = first;
    centroids.push(c0);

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
            let d = seeding_dissimilarity(row, &centroids[0], distance_type);
            min_distances[start + r] = d;
            if d.is_finite() {
                distance_sum += d;
            }
        }
        start += rows;
    }
    let scale = distance_sum / seed_n as f64;
    if !(scale > 0.0) || !scale.is_finite() {
        return centroids;
    }
    let duplicate_threshold = SEED_DUPLICATE_EPSILON * scale;

    // Steps 2..k: draw the next centroid with weight proportional to dissimilarity.
    for _ in 1..k {
        let last_idx = centroids.len() - 1;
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
                let d = seeding_dissimilarity(row, &centroids[last_idx], distance_type);
                if d < min_distances[i] {
                    min_distances[i] = d;
                }
                let w = min_distances[i];
                if !(w > duplicate_threshold) || !w.is_finite() {
                    continue;
                }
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
            return centroids;
        };
        source.read_chunk(idx, 1, &mut buf);
        let mut next_c = buf[..dim].to_vec();
        if unit_norm {
            preprocess_cosine(&mut next_c);
        }
        centroids.push(next_c);
    }

    centroids
}

/// Lloyd's algorithm: iteratively refine centroids by assignment and update.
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

    let unit_norm = uses_unit_centroids(distance_type);
    if unit_norm {
        for c in centroids.iter_mut() {
            preprocess_cosine(c);
        }
    }

    let dist_fn = distance_type.get_distance_function();
    let k = centroids.len();
    let rows_per_chunk = chunk_rows(dim);
    let mut buf: Vec<f32> = Vec::new();

    // Per-point state + flat `k * dim` accumulator (`AV-29a`: eliminates `k`
    // separate heap Vec headers and improves cache locality).
    let mut assignments = vec![0u32; n];
    let mut residuals = vec![(0.0f64, 0u32); n];
    let mut new_centroids = vec![0.0f32; k * dim];
    let mut counts = vec![0usize; k];

    for _iter in 0..max_iterations {
        // Sweep 1: assign each row to its nearest centroid.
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
                let res = point_residual(row, best_dist, distance_type);
                assignments[start + r] = best_cluster;
                residuals[start + r] = (res, (start + r) as u32);
                if res.is_finite() {
                    residual_sum += res;
                }
            }
            start += rows;
        }
        let mean_residual = (residual_sum / n as f64).abs();

        // Re-seed empty clusters from the worst-fit points of populated ones.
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
        new_centroids.fill(0.0);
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
                let target = &mut new_centroids[c * dim..(c + 1) * dim];
                for (j, &val) in row.iter().enumerate() {
                    target[j] += val;
                }
            }
            start += rows;
        }

        // Turn the sums into means (unit-normalized for Cosine / InnerProduct)
        // and measure convergence.
        let mut max_movement = 0.0f64;
        let mut changed = false;
        for c in 0..k {
            if counts[c] == 0 {
                continue;
            }
            let count = counts[c] as f32;
            let target = &mut new_centroids[c * dim..(c + 1) * dim];
            for val in target.iter_mut() {
                *val /= count;
            }
            if unit_norm {
                preprocess_cosine(target);
            }
            let mut movement = 0.0f64;
            for j in 0..dim {
                let delta = (target[j] - centroids[c][j]) as f64;
                movement = movement.max(delta.abs());
                centroids[c][j] = target[j];
            }
            max_movement = max_movement.max(movement);
            changed |= movement > 0.0;
        }

        if !changed {
            break;
        }
        if max_movement <= CONVERGENCE_EPSILON * mean_residual.max(1e-6) {
            break;
        }
    }

    centroids.to_vec()
}

/// Fixed points per centroid for training sample sizing.
pub const POINTS_PER_CENTROID: usize = 256;

/// Smallest useful training sample.
pub const MIN_SAMPLE_SIZE: usize = 1_024;

/// Largest training sample.
pub const MAX_SAMPLE_SIZE: usize = 30_000;

/// Training sample size implied by the requested list count.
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

    #[test]
    fn test_kmeans_plus_plus_init_ignores_duplicate_mass() {
        let mut vectors: Vec<Vec<f32>> = (0..200).map(|i| vec![i as f32, 0.0]).collect();
        vectors.extend(std::iter::repeat(vec![0.0f32, 0.0]).take(800));

        let centroids = kmeans_plus_plus_init(&vectors, 20, DistanceType::L2);
        assert_eq!(
            distinct_centroids(&centroids),
            centroids.len(),
            "no centroid may be a duplicate of another"
        );
        assert!(centroids.len() >= 10, "got {} centroids", centroids.len());
    }

    #[test]
    fn test_lloyds_algorithm_leaves_no_empty_cluster() {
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
        let vectors: Vec<Vec<f32>> = vec![
            vec![0.0, 0.0],
            vec![0.1, 0.1],
            vec![0.2, 0.0],
            vec![10.0, 10.0],
            vec![10.1, 10.1],
            vec![10.2, 10.0],
        ];

        let mut centroids = vec![vec![0.0, 0.0], vec![10.0, 10.0]];
        let result = lloyds_algorithm(&vectors, &mut centroids, 100, DistanceType::L2);

        assert_eq!(result.len(), 2);

        let c0 = &result[0];
        let c1 = &result[1];
        let near_origin = |c: &[f32]| c[0] < 5.0 && c[1] < 5.0;
        let near_ten = |c: &[f32]| c[0] > 5.0 && c[1] > 5.0;

        assert!(
            (near_origin(c0) && near_ten(c1)) || (near_ten(c0) && near_origin(c1)),
            "Centroids should converge to cluster centers: {:?}",
            result
        );

        let expected_c1 = vec![0.1, 0.033333334];
        let expected_c2 = vec![10.1, 10.033333];
        let (actual_c1, actual_c2) = if near_origin(c0) { (c0, c1) } else { (c1, c0) };

        for (a, e) in actual_c1.iter().zip(expected_c1.iter()) {
            assert!((a - e).abs() < 1e-4);
        }
        for (a, e) in actual_c2.iter().zip(expected_c2.iter()) {
            assert!((a - e).abs() < 1e-4);
        }
    }

    #[test]
    fn test_lloyds_algorithm_k_equals_1() {
        let vectors: Vec<Vec<f32>> = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
        let mut centroids = vec![vec![0.0, 0.0]];
        let result = lloyds_algorithm(&vectors, &mut centroids, 100, DistanceType::L2);

        assert_eq!(result.len(), 1);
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
        let vectors: Vec<Vec<f32>> = vec![vec![0.0, 0.0], vec![10.0, 10.0]];
        let mut centroids = vec![vec![0.0, 0.0], vec![10.0, 10.0]];
        let result = lloyds_algorithm(&vectors, &mut centroids, 1, DistanceType::L2);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_lloyds_algorithm_cosine() {
        let mut vectors: Vec<Vec<f32>> = vec![
            vec![1.0, 0.0],
            vec![0.99, 0.01],
            vec![0.0, 1.0],
            vec![0.01, 0.99],
        ];
        for v in &mut vectors {
            preprocess_cosine(v);
        }
        let mut centroids = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let result = lloyds_algorithm(&vectors, &mut centroids, 100, DistanceType::Cosine);
        assert_eq!(result.len(), 2);
        for c in &result {
            let norm: f32 = c.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "cosine centroid must stay unit norm: {norm}");
        }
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

    /// AV-18 acceptance gate: positive-orthant multi-scale InnerProduct data
    /// and Cosine data must seed `k` distinct unit-norm centroids (no single-
    /// centroid collapse from negative `<x, c>` scale, and no norm-runaway
    /// cluster swallowing in Lloyd's).
    #[test]
    fn av18_positive_orthant_ip_and_cosine_spherical_kmeans() {
        // 4 cones in the strictly positive orthant with wildly different norms (1x..20x).
        let mut ip_vecs: Vec<Vec<f32>> = Vec::new();
        let bases = [
            [10.0f32, 0.2, 0.2, 0.2],
            [0.2, 5.0, 0.2, 0.2],
            [0.2, 0.2, 1.0, 0.2],
            [0.2, 0.2, 0.2, 20.0],
        ];
        for (ci, b) in bases.iter().enumerate() {
            for j in 0..20 {
                let jitter = (j as f32) * 0.005;
                let mut v = b.to_vec();
                v[(ci + 1) % 4] += jitter;
                ip_vecs.push(v);
            }
        }

        let mut ip_centroids = kmeans_plus_plus_init(&ip_vecs, 4, DistanceType::InnerProduct);
        assert_eq!(
            ip_centroids.len(),
            4,
            "positive-orthant IP must seed all 4 cones instead of collapsing to 1"
        );
        let refined_ip =
            lloyds_algorithm(&ip_vecs, &mut ip_centroids, 50, DistanceType::InnerProduct);
        assert_eq!(distinct_centroids(&refined_ip), 4);
        let dist_fn = DistanceType::InnerProduct.get_distance_function();
        let mut counts = [0usize; 4];
        for c in &refined_ip {
            let norm = c.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "IP centroid norm {norm}");
        }
        for v in &ip_vecs {
            let best = (0..4)
                .min_by(|&a, &b| dist_fn(v, &refined_ip[a]).total_cmp(&dist_fn(v, &refined_ip[b])))
                .unwrap();
            counts[best] += 1;
        }
        assert!(
            counts.iter().all(|&c| c == 20),
            "multi-scale cones must stay balanced without norm-runaway collapse, got {counts:?}"
        );
    }

    #[test]
    fn test_full_pipeline_init_then_lloyds() {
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
        assert_eq!(training_sample_size(10, 1_000_000), 2_560);
        assert_eq!(training_sample_size(100, 1_000_000), 25_600);
        assert_eq!(training_sample_size(1, 1_000_000), MIN_SAMPLE_SIZE);
        assert_eq!(training_sample_size(1_000, 1_000_000), MAX_SAMPLE_SIZE);
        assert_eq!(training_sample_size(100, 1_000), 1_000);
        assert_eq!(training_sample_size(0, 1_000), MIN_SAMPLE_SIZE.min(1_000));
    }
}
