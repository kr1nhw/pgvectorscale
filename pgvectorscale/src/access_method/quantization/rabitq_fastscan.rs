//! Lance-style FastScan for 1-bit RaBitQ codes.
//!
//! The 1-bit binary inner product is `Σ_d sign(code_d)·rot_d`.  Instead of
//! walking set bits per candidate, we precompute a `d/4 × 16` distance table
//! (each 4-bit nibble → the partial sum over that chunk's 4 rotated-query
//! components) and reduce each candidate to `d/4` table lookups.
//!
//! To make those lookups SIMD (NEON `vqtbl`/AVX2 `pshufb`), the 1-bit codes are
//! stored *transposed*: batched by 32 rows, chunk-major, two rows per byte.
//! One 16-entry table lookup then serves 16 rows at once.  The f32 table is
//! quantized to u8 and the per-row sums dequantized affinely.
//!
//! # Sum width
//!
//! A row's sum is `Σ 2·code_len` table lookups of values in `0..=255`, i.e. up
//! to `510·code_len` = `63.75·dim` — which exceeds `u16::MAX` once the padded
//! dimension passes 1024 (1024-d lands on 65 280, 99.6 % of the u16 range, and
//! 1536-d/3072-d embeddings pad to 2048/4096 and overflow outright).  The sums
//! are therefore `u32`.  The SIMD kernels still accumulate in u16 lanes
//! (which is what makes the 16-entry lookup trick pay off) but widen and reset
//! them every [`GROUP_CHUNKS`] chunks, so a lane never wraps.  A 1024-d 1-bit
//! code is 128 chunks (one group), a 3072-d one is 512 chunks (four).

/// Rows processed per transposed batch.
pub const BATCH_SIZE: usize = 32;

/// Chunks a SIMD kernel accumulates into u16 lanes before widening into the
/// u32 sums.
pub const GROUP_CHUNKS: usize = 128;

/// Maps a byte position (0..16) in a transposed chunk to the row index whose
/// code occupies that byte's low nibble (the +16 row is in the high nibble).
pub const PERM0: [usize; 16] = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15];

/// Quantize a flat `d/4 × 16` f32 distance table to u8.
///
/// Returns `(quantized, qmin, range_scale)` so that a per-row u16 sum of
/// `num_chunks` lookups dequantizes as `sum·range_scale + num_chunks·qmin`.
pub fn quantize_table(table: &[f32]) -> (Vec<u8>, f32, f32) {
    let qmin = table.iter().copied().fold(f32::INFINITY, f32::min);
    let qmax = table.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let range = qmax - qmin;
    let factor = if range > 0.0 { 255.0 / range } else { 0.0 };
    let q = table
        .iter()
        .map(|&v| ((v - qmin) * factor).round() as u8)
        .collect();
    (q, qmin, range / 255.0)
}

/// Stream-transpose a single 32-row batch (`0..BATCH_SIZE`) directly onto the
/// end of `out` with zero intermediate heap allocations (AV-27a).
#[inline]
pub fn transpose_1bit_batch_into<F>(code_len: usize, out: &mut Vec<u8>, mut get_byte: F)
where
    F: FnMut(usize, usize) -> u8,
{
    let start = out.len();
    out.resize(start + BATCH_SIZE * code_len, 0);
    let dst = &mut out[start..start + BATCH_SIZE * code_len];
    for c in 0..code_len {
        let out_base = c * BATCH_SIZE;
        for j in 0..16 {
            let lo_byte = get_byte(PERM0[j], c);
            let hi_byte = get_byte(PERM0[j] + 16, c);
            dst[out_base + j] = (lo_byte & 0x0F) | ((hi_byte & 0x0F) << 4);
            dst[out_base + 16 + j] = (lo_byte >> 4) | ((hi_byte >> 4) << 4);
        }
    }
}

/// Transpose row-major 1-bit codes (`n_rows × code_len` bytes) into the
/// batched/transposed layout, zero-padding the final partial batch.
#[allow(dead_code)] // batch helper exercised by tests only
pub fn transpose_1bit(codes: &[u8], n_rows: usize, code_len: usize) -> Vec<u8> {
    let n_batches = n_rows.div_ceil(BATCH_SIZE);
    let mut out = Vec::with_capacity(n_batches * BATCH_SIZE * code_len);
    for batch in 0..n_batches {
        let row_base = batch * BATCH_SIZE;
        transpose_1bit_batch_into(code_len, &mut out, |r, c| {
            let row = row_base + r;
            if row < n_rows {
                codes[row * code_len + c]
            } else {
                0
            }
        });
    }
    out
}

/// Inverse of [`transpose_1bit`]: recover row-major codes from the transposed
/// layout (used by the insert/vacuum rewrite path).
pub fn untranspose_1bit(transposed: &[u8], n_rows: usize, code_len: usize) -> Vec<u8> {
    let n_batches = n_rows.div_ceil(BATCH_SIZE);
    let mut out = vec![0u8; n_rows * code_len];
    for batch in 0..n_batches {
        let row_base = batch * BATCH_SIZE;
        for c in 0..code_len {
            let in_base = (batch * code_len + c) * BATCH_SIZE;
            for j in 0..16 {
                let current = transposed[in_base + j]; // chunk 2c
                let next = transposed[in_base + 16 + j]; // chunk 2c+1
                let lo_row = row_base + PERM0[j];
                let hi_row = row_base + PERM0[j] + 16;
                let lo_byte = (current & 0x0F) | ((next & 0x0F) << 4);
                let hi_byte = (current >> 4) | ((next >> 4) << 4);
                if lo_row < n_rows {
                    out[lo_row * code_len + c] = lo_byte;
                }
                if hi_row < n_rows {
                    out[hi_row * code_len + c] = hi_byte;
                }
            }
        }
    }
    out
}

/// Fused L2 estimate for a batch of rows, from the precomputed FastScan sums.
#[inline]
#[allow(dead_code)]
pub fn estimate_batch(
    sums: &[u32],
    scales: &[f32],
    sx2: &[f32],
    mf: &[f32],
    a_full: f32,
    b_full: f32,
    rq_sum: f32,
    rq_margin: f32,
    out: &mut [f32],
    n: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                estimate_batch_avx2(
                    sums, scales, sx2, mf, a_full, b_full, rq_sum, rq_margin, out, n,
                );
                return;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            estimate_batch_neon(
                sums, scales, sx2, mf, a_full, b_full, rq_sum, rq_margin, out, n,
            );
            return;
        }
    }
    estimate_batch_scalar(
        sums, scales, sx2, mf, a_full, b_full, rq_sum, rq_margin, out, n,
    );
}

#[inline]
#[allow(dead_code)]
fn estimate_batch_scalar(
    sums: &[u32],
    scales: &[f32],
    sx2: &[f32],
    mf: &[f32],
    a_full: f32,
    b_full: f32,
    rq_sum: f32,
    rq_margin: f32,
    out: &mut [f32],
    n: usize,
) {
    for i in 0..n {
        let sum = sums[i] as f32;
        let scale = scales[i];
        let d =
            (a_full * scale * sum + b_full * scale + rq_sum + sx2[i] - mf[i] * rq_margin).max(0.0);
        out[i] = d;
    }
}

/// Fused estimate for a batch whose per-entry f32 metadata (`scales`, `sx2`,
/// `mf`) is read in place from the tightly packed SoA byte stream.
///
/// # Safety
/// Each metadata pointer must address `n` initialized little-endian `f32`
/// values; `sums` and `out` must hold at least `n` elements.
#[allow(clippy::too_many_arguments)]
pub unsafe fn estimate_batch_raw(
    sums: &[u32],
    scales: *const u8,
    sx2: *const u8,
    mf: *const u8,
    a_full: f32,
    b_full: f32,
    rq_sum: f32,
    rq_margin: f32,
    out: &mut [f32],
    n: usize,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return estimate_batch_raw_avx2(
                sums, scales, sx2, mf, a_full, b_full, rq_sum, rq_margin, out, n,
            );
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return estimate_batch_raw_neon(
            sums, scales, sx2, mf, a_full, b_full, rq_sum, rq_margin, out, n,
        );
    }
    #[allow(unreachable_code)]
    estimate_batch_raw_scalar(
        sums, scales, sx2, mf, a_full, b_full, rq_sum, rq_margin, out, n,
    )
}

#[inline]
unsafe fn f32_at(ptr: *const u8, i: usize) -> f32 {
    f32::from_le_bytes(std::ptr::read_unaligned(ptr.add(i * 4) as *const [u8; 4]))
}

/// Scalar reference for [`estimate_batch_raw`].
#[allow(clippy::too_many_arguments)]
unsafe fn estimate_batch_raw_scalar(
    sums: &[u32],
    scales: *const u8,
    sx2: *const u8,
    mf: *const u8,
    a_full: f32,
    b_full: f32,
    rq_sum: f32,
    rq_margin: f32,
    out: &mut [f32],
    n: usize,
) -> f32 {
    let mut min = f32::INFINITY;
    for i in 0..n {
        let scale = f32_at(scales, i);
        let d = (a_full * scale * sums[i] as f32 + b_full * scale + rq_sum + f32_at(sx2, i)
            - f32_at(mf, i) * rq_margin)
            .max(0.0);
        out[i] = d;
        if d < min {
            min = d;
        }
    }
    min
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn estimate_batch_raw_avx2(
    sums: &[u32],
    scales: *const u8,
    sx2: *const u8,
    mf: *const u8,
    a_full: f32,
    b_full: f32,
    rq_sum: f32,
    rq_margin: f32,
    out: &mut [f32],
    n: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let rq_sum_v = _mm256_set1_ps(rq_sum);
    let rq_margin_v = _mm256_set1_ps(rq_margin);
    let a_v = _mm256_set1_ps(a_full);
    let b_v = _mm256_set1_ps(b_full);
    let zero = _mm256_setzero_ps();
    let mut min_v = _mm256_set1_ps(f32::INFINITY);
    let mut i = 0;
    while i + 8 <= n {
        let sums_v = _mm256_cvtepi32_ps(_mm256_loadu_si256(sums.as_ptr().add(i) as *const __m256i));
        let scale_v = _mm256_loadu_ps(scales.add(i * 4) as *const f32);
        let sx2_v = _mm256_loadu_ps(sx2.add(i * 4) as *const f32);
        let mf_v = _mm256_loadu_ps(mf.add(i * 4) as *const f32);
        let mut acc = _mm256_fmadd_ps(scale_v, b_v, rq_sum_v);
        acc = _mm256_add_ps(acc, sx2_v);
        acc = _mm256_fnmadd_ps(mf_v, rq_margin_v, acc);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(sums_v, scale_v), a_v, acc);
        let d = _mm256_max_ps(acc, zero);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), d);
        min_v = _mm256_min_ps(min_v, d);
        i += 8;
    }
    let mut lanes = [0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), min_v);
    let mut min = lanes.iter().copied().fold(f32::INFINITY, f32::min);
    if i < n {
        let tail = estimate_batch_raw_scalar(
            &sums[i..],
            scales.add(i * 4),
            sx2.add(i * 4),
            mf.add(i * 4),
            a_full,
            b_full,
            rq_sum,
            rq_margin,
            &mut out[i..],
            n - i,
        );
        if tail < min {
            min = tail;
        }
    }
    min
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn estimate_batch_raw_neon(
    sums: &[u32],
    scales: *const u8,
    sx2: *const u8,
    mf: *const u8,
    a_full: f32,
    b_full: f32,
    rq_sum: f32,
    rq_margin: f32,
    out: &mut [f32],
    n: usize,
) -> f32 {
    use std::arch::aarch64::*;
    let rq_sum_v = vdupq_n_f32(rq_sum);
    let a_v = vdupq_n_f32(a_full);
    let zero = vdupq_n_f32(0.0);
    let mut min_v = vdupq_n_f32(f32::INFINITY);
    let mut i = 0;
    while i + 4 <= n {
        let sums_v = vcvtq_f32_u32(vld1q_u32(sums.as_ptr().add(i)));
        let scale_v = vld1q_f32(scales.add(i * 4) as *const f32);
        let sx2_v = vld1q_f32(sx2.add(i * 4) as *const f32);
        let mf_v = vld1q_f32(mf.add(i * 4) as *const f32);
        let mut acc = vmlaq_n_f32(rq_sum_v, scale_v, b_full);
        acc = vaddq_f32(acc, sx2_v);
        acc = vmlsq_n_f32(acc, mf_v, rq_margin);
        acc = vmlaq_f32(acc, vmulq_f32(sums_v, scale_v), a_v);
        let d = vmaxq_f32(acc, zero);
        vst1q_f32(out.as_mut_ptr().add(i), d);
        min_v = vminq_f32(min_v, d);
        i += 4;
    }
    let mut min = vminvq_f32(min_v);
    if i < n {
        let tail = estimate_batch_raw_scalar(
            &sums[i..],
            scales.add(i * 4),
            sx2.add(i * 4),
            mf.add(i * 4),
            a_full,
            b_full,
            rq_sum,
            rq_margin,
            &mut out[i..],
            n - i,
        );
        if tail < min {
            min = tail;
        }
    }
    min
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn estimate_batch_neon(
    sums: &[u32],
    scales: &[f32],
    sx2: &[f32],
    mf: &[f32],
    a_full: f32,
    b_full: f32,
    rq_sum: f32,
    rq_margin: f32,
    out: &mut [f32],
    n: usize,
) {
    use std::arch::aarch64::*;
    let rq_sum_v = vdupq_n_f32(rq_sum);
    let a_v = vdupq_n_f32(a_full);
    let zero = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 4 <= n {
        let sums_v = vcvtq_f32_u32(vld1q_u32(sums.as_ptr().add(i)));
        let scale_v = vld1q_f32(scales.as_ptr().add(i));
        let sx2_v = vld1q_f32(sx2.as_ptr().add(i));
        let mf_v = vld1q_f32(mf.as_ptr().add(i));
        let mut acc = vmlaq_n_f32(rq_sum_v, scale_v, b_full);
        acc = vaddq_f32(acc, sx2_v);
        acc = vmlsq_n_f32(acc, mf_v, rq_margin);
        acc = vmlaq_f32(acc, vmulq_f32(sums_v, scale_v), a_v);
        vst1q_f32(out.as_mut_ptr().add(i), vmaxq_f32(acc, zero));
        i += 4;
    }
    estimate_batch_scalar(
        &sums[i..],
        &scales[i..],
        &sx2[i..],
        &mf[i..],
        a_full,
        b_full,
        rq_sum,
        rq_margin,
        &mut out[i..],
        n - i,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(dead_code)]
unsafe fn estimate_batch_avx2(
    sums: &[u32],
    scales: &[f32],
    sx2: &[f32],
    mf: &[f32],
    a_full: f32,
    b_full: f32,
    rq_sum: f32,
    rq_margin: f32,
    out: &mut [f32],
    n: usize,
) {
    use std::arch::x86_64::*;
    let rq_sum_v = _mm256_set1_ps(rq_sum);
    let rq_margin_v = _mm256_set1_ps(rq_margin);
    let a_v = _mm256_set1_ps(a_full);
    let b_v = _mm256_set1_ps(b_full);
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let sums_v = _mm256_cvtepi32_ps(_mm256_loadu_si256(sums.as_ptr().add(i) as *const __m256i));
        let scale_v = _mm256_loadu_ps(scales.as_ptr().add(i));
        let sx2_v = _mm256_loadu_ps(sx2.as_ptr().add(i));
        let mf_v = _mm256_loadu_ps(mf.as_ptr().add(i));
        let mut acc = _mm256_fmadd_ps(scale_v, b_v, rq_sum_v);
        acc = _mm256_add_ps(acc, sx2_v);
        acc = _mm256_fnmadd_ps(mf_v, rq_margin_v, acc);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(sums_v, scale_v), a_v, acc);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_max_ps(acc, zero));
        i += 8;
    }
    estimate_batch_scalar(
        &sums[i..],
        &scales[i..],
        &sx2[i..],
        &mf[i..],
        a_full,
        b_full,
        rq_sum,
        rq_margin,
        &mut out[i..],
        n - i,
    );
}

/// Fused L2 estimate for 2-bit rows from the two bit-plane sums.
#[inline]
pub fn estimate_batch_2bit(
    sums0: &[u32],
    sums1: &[u32],
    scales: &[f32],
    sx2: &[f32],
    mf: &[f32],
    a2: f32,
    b2: f32,
    rq_sum: f32,
    rq_margin: f32,
    out: &mut [f32],
    n: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                estimate_batch_2bit_avx2(
                    sums0, sums1, scales, sx2, mf, a2, b2, rq_sum, rq_margin, out, n,
                );
                return;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            estimate_batch_2bit_neon(
                sums0, sums1, scales, sx2, mf, a2, b2, rq_sum, rq_margin, out, n,
            );
            return;
        }
    }
    estimate_batch_2bit_scalar(
        sums0, sums1, scales, sx2, mf, a2, b2, rq_sum, rq_margin, out, n,
    );
}

#[inline]
fn estimate_batch_2bit_scalar(
    sums0: &[u32],
    sums1: &[u32],
    scales: &[f32],
    sx2: &[f32],
    mf: &[f32],
    a2: f32,
    b2: f32,
    rq_sum: f32,
    rq_margin: f32,
    out: &mut [f32],
    n: usize,
) {
    for i in 0..n {
        let s = (2 * sums0[i] + sums1[i]) as f32;
        let dot = s * a2 + b2;
        out[i] = (dot * scales[i] + rq_sum + sx2[i] - mf[i] * rq_margin).max(0.0);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn estimate_batch_2bit_neon(
    sums0: &[u32],
    sums1: &[u32],
    scales: &[f32],
    sx2: &[f32],
    mf: &[f32],
    a2: f32,
    b2: f32,
    rq_sum: f32,
    rq_margin: f32,
    out: &mut [f32],
    n: usize,
) {
    use std::arch::aarch64::*;
    let rq_sum_v = vdupq_n_f32(rq_sum);
    let b2_v = vdupq_n_f32(b2);
    let zero = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 4 <= n {
        let s0_32 = vld1q_u32(sums0.as_ptr().add(i));
        let s1_32 = vld1q_u32(sums1.as_ptr().add(i));
        let s_32 = vmlaq_n_u32(s1_32, s0_32, 2);
        let s_f = vcvtq_f32_u32(s_32);
        let dot = vmlaq_n_f32(b2_v, s_f, a2);
        let scale_v = vld1q_f32(scales.as_ptr().add(i));
        let sx2_v = vld1q_f32(sx2.as_ptr().add(i));
        let mf_v = vld1q_f32(mf.as_ptr().add(i));
        let mut acc = vaddq_f32(rq_sum_v, sx2_v);
        acc = vmlaq_f32(acc, dot, scale_v);
        acc = vmlsq_n_f32(acc, mf_v, rq_margin);
        vst1q_f32(out.as_mut_ptr().add(i), vmaxq_f32(acc, zero));
        i += 4;
    }
    estimate_batch_2bit_scalar(
        &sums0[i..],
        &sums1[i..],
        &scales[i..],
        &sx2[i..],
        &mf[i..],
        a2,
        b2,
        rq_sum,
        rq_margin,
        &mut out[i..],
        n - i,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn estimate_batch_2bit_avx2(
    sums0: &[u32],
    sums1: &[u32],
    scales: &[f32],
    sx2: &[f32],
    mf: &[f32],
    a2: f32,
    b2: f32,
    rq_sum: f32,
    rq_margin: f32,
    out: &mut [f32],
    n: usize,
) {
    use std::arch::x86_64::*;
    let rq_sum_v = _mm256_set1_ps(rq_sum);
    let rq_margin_v = _mm256_set1_ps(rq_margin);
    let a2_v = _mm256_set1_ps(a2);
    let b2_v = _mm256_set1_ps(b2);
    let two = _mm256_set1_ps(2.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let s0 = _mm256_cvtepi32_ps(_mm256_loadu_si256(sums0.as_ptr().add(i) as *const __m256i));
        let s1 = _mm256_cvtepi32_ps(_mm256_loadu_si256(sums1.as_ptr().add(i) as *const __m256i));
        let s = _mm256_fmadd_ps(s0, two, s1);
        let dot = _mm256_fmadd_ps(s, a2_v, b2_v);
        let scale_v = _mm256_loadu_ps(scales.as_ptr().add(i));
        let sx2_v = _mm256_loadu_ps(sx2.as_ptr().add(i));
        let mf_v = _mm256_loadu_ps(mf.as_ptr().add(i));
        let mut acc = _mm256_add_ps(rq_sum_v, sx2_v);
        acc = _mm256_fmadd_ps(dot, scale_v, acc);
        acc = _mm256_fnmadd_ps(mf_v, rq_margin_v, acc);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_max_ps(acc, zero));
        i += 8;
    }
    estimate_batch_2bit_scalar(
        &sums0[i..],
        &sums1[i..],
        &scales[i..],
        &sx2[i..],
        &mf[i..],
        a2,
        b2,
        rq_sum,
        rq_margin,
        &mut out[i..],
        n - i,
    );
}

/// Fused InnerProduct (`-<o, q>`) lower-bound estimate for a batch of 1-bit
/// rows read in place from the packed SoA byte stream, returning the batch
/// minimum (SIMD-dispatched across AVX2/FMA and NEON, AV-25).
///
/// # Safety
/// `scales` and `mf` must each address `n` initialized little-endian `f32`
/// values; `sums` and `out` must hold at least `n` elements.
#[allow(clippy::too_many_arguments)]
pub unsafe fn estimate_batch_ip_raw(
    sums: &[u32],
    scales: *const u8,
    mf: *const u8,
    a_ip: f32,
    b_ip: f32,
    neg_cq: f32,
    rq_margin_ip: f32,
    out: &mut [f32],
    n: usize,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return estimate_batch_ip_raw_avx2(
                sums,
                scales,
                mf,
                a_ip,
                b_ip,
                neg_cq,
                rq_margin_ip,
                out,
                n,
            );
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return estimate_batch_ip_raw_neon(
            sums,
            scales,
            mf,
            a_ip,
            b_ip,
            neg_cq,
            rq_margin_ip,
            out,
            n,
        );
    }
    #[allow(unreachable_code)]
    estimate_batch_ip_raw_scalar(sums, scales, mf, a_ip, b_ip, neg_cq, rq_margin_ip, out, n)
}

#[allow(clippy::too_many_arguments)]
unsafe fn estimate_batch_ip_raw_scalar(
    sums: &[u32],
    scales: *const u8,
    mf: *const u8,
    a_ip: f32,
    b_ip: f32,
    neg_cq: f32,
    rq_margin_ip: f32,
    out: &mut [f32],
    n: usize,
) -> f32 {
    let mut min = f32::INFINITY;
    for i in 0..n {
        let scale = f32_at(scales, i);
        let d = a_ip * scale * sums[i] as f32 + b_ip * scale + neg_cq
            - f32_at(mf, i) * rq_margin_ip;
        out[i] = d;
        if d < min {
            min = d;
        }
    }
    min
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn estimate_batch_ip_raw_avx2(
    sums: &[u32],
    scales: *const u8,
    mf: *const u8,
    a_ip: f32,
    b_ip: f32,
    neg_cq: f32,
    rq_margin_ip: f32,
    out: &mut [f32],
    n: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let neg_cq_v = _mm256_set1_ps(neg_cq);
    let rq_margin_v = _mm256_set1_ps(rq_margin_ip);
    let a_v = _mm256_set1_ps(a_ip);
    let b_v = _mm256_set1_ps(b_ip);
    let mut min_v = _mm256_set1_ps(f32::INFINITY);
    let mut i = 0;
    while i + 8 <= n {
        let sums_v = _mm256_cvtepi32_ps(_mm256_loadu_si256(sums.as_ptr().add(i) as *const __m256i));
        let scale_v = _mm256_loadu_ps(scales.add(i * 4) as *const f32);
        let mf_v = _mm256_loadu_ps(mf.add(i * 4) as *const f32);
        let mut acc = _mm256_fmadd_ps(scale_v, b_v, neg_cq_v);
        acc = _mm256_fnmadd_ps(mf_v, rq_margin_v, acc);
        let d = _mm256_fmadd_ps(_mm256_mul_ps(sums_v, scale_v), a_v, acc);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), d);
        min_v = _mm256_min_ps(min_v, d);
        i += 8;
    }
    let mut lanes = [0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), min_v);
    let mut min = lanes.iter().copied().fold(f32::INFINITY, f32::min);
    if i < n {
        let tail = estimate_batch_ip_raw_scalar(
            &sums[i..],
            scales.add(i * 4),
            mf.add(i * 4),
            a_ip,
            b_ip,
            neg_cq,
            rq_margin_ip,
            &mut out[i..],
            n - i,
        );
        if tail < min {
            min = tail;
        }
    }
    min
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn estimate_batch_ip_raw_neon(
    sums: &[u32],
    scales: *const u8,
    mf: *const u8,
    a_ip: f32,
    b_ip: f32,
    neg_cq: f32,
    rq_margin_ip: f32,
    out: &mut [f32],
    n: usize,
) -> f32 {
    use std::arch::aarch64::*;
    let neg_cq_v = vdupq_n_f32(neg_cq);
    let a_v = vdupq_n_f32(a_ip);
    let mut min_v = vdupq_n_f32(f32::INFINITY);
    let mut i = 0;
    while i + 4 <= n {
        let sums_v = vcvtq_f32_u32(vld1q_u32(sums.as_ptr().add(i)));
        let scale_v = vld1q_f32(scales.add(i * 4) as *const f32);
        let mf_v = vld1q_f32(mf.add(i * 4) as *const f32);
        let mut acc = vmlaq_n_f32(neg_cq_v, scale_v, b_ip);
        acc = vmlsq_n_f32(acc, mf_v, rq_margin_ip);
        let d = vmlaq_f32(acc, vmulq_f32(sums_v, scale_v), a_v);
        vst1q_f32(out.as_mut_ptr().add(i), d);
        min_v = vminq_f32(min_v, d);
        i += 4;
    }
    let mut min = vminvq_f32(min_v);
    if i < n {
        let tail = estimate_batch_ip_raw_scalar(
            &sums[i..],
            scales.add(i * 4),
            mf.add(i * 4),
            a_ip,
            b_ip,
            neg_cq,
            rq_margin_ip,
            &mut out[i..],
            n - i,
        );
        if tail < min {
            min = tail;
        }
    }
    min
}

/// Fused InnerProduct (`-<o, q>`) lower-bound estimate for 2-bit rows from the
/// two bit-plane sums (SIMD-dispatched across AVX2/FMA and NEON, AV-25).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn estimate_batch_ip_2bit(
    sums0: &[u32],
    sums1: &[u32],
    scales: &[f32],
    mf: &[f32],
    a2_ip: f32,
    b2_ip: f32,
    neg_cq: f32,
    rq_margin_ip: f32,
    out: &mut [f32],
    n: usize,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe {
                estimate_batch_ip_2bit_avx2(
                    sums0,
                    sums1,
                    scales,
                    mf,
                    a2_ip,
                    b2_ip,
                    neg_cq,
                    rq_margin_ip,
                    out,
                    n,
                )
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe {
            estimate_batch_ip_2bit_neon(
                sums0,
                sums1,
                scales,
                mf,
                a2_ip,
                b2_ip,
                neg_cq,
                rq_margin_ip,
                out,
                n,
            )
        };
    }
    #[allow(unreachable_code)]
    estimate_batch_ip_2bit_scalar(
        sums0,
        sums1,
        scales,
        mf,
        a2_ip,
        b2_ip,
        neg_cq,
        rq_margin_ip,
        out,
        n,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn estimate_batch_ip_2bit_scalar(
    sums0: &[u32],
    sums1: &[u32],
    scales: &[f32],
    mf: &[f32],
    a2_ip: f32,
    b2_ip: f32,
    neg_cq: f32,
    rq_margin_ip: f32,
    out: &mut [f32],
    n: usize,
) -> f32 {
    let mut min = f32::INFINITY;
    for i in 0..n {
        let s = (2 * sums0[i] + sums1[i]) as f32;
        let dot = s * a2_ip + b2_ip;
        let d = dot * scales[i] + neg_cq - mf[i] * rq_margin_ip;
        out[i] = d;
        if d < min {
            min = d;
        }
    }
    min
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn estimate_batch_ip_2bit_avx2(
    sums0: &[u32],
    sums1: &[u32],
    scales: &[f32],
    mf: &[f32],
    a2_ip: f32,
    b2_ip: f32,
    neg_cq: f32,
    rq_margin_ip: f32,
    out: &mut [f32],
    n: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let neg_cq_v = _mm256_set1_ps(neg_cq);
    let rq_margin_v = _mm256_set1_ps(rq_margin_ip);
    let a2_v = _mm256_set1_ps(a2_ip);
    let b2_v = _mm256_set1_ps(b2_ip);
    let two = _mm256_set1_ps(2.0);
    let mut min_v = _mm256_set1_ps(f32::INFINITY);
    let mut i = 0;
    while i + 8 <= n {
        let s0 = _mm256_cvtepi32_ps(_mm256_loadu_si256(sums0.as_ptr().add(i) as *const __m256i));
        let s1 = _mm256_cvtepi32_ps(_mm256_loadu_si256(sums1.as_ptr().add(i) as *const __m256i));
        let s = _mm256_fmadd_ps(s0, two, s1);
        let dot = _mm256_fmadd_ps(s, a2_v, b2_v);
        let scale_v = _mm256_loadu_ps(scales.as_ptr().add(i));
        let mf_v = _mm256_loadu_ps(mf.as_ptr().add(i));
        let acc = _mm256_fmadd_ps(dot, scale_v, neg_cq_v);
        let d = _mm256_fnmadd_ps(mf_v, rq_margin_v, acc);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), d);
        min_v = _mm256_min_ps(min_v, d);
        i += 8;
    }
    let mut lanes = [0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), min_v);
    let mut min = lanes.iter().copied().fold(f32::INFINITY, f32::min);
    if i < n {
        let tail = estimate_batch_ip_2bit_scalar(
            &sums0[i..],
            &sums1[i..],
            &scales[i..],
            &mf[i..],
            a2_ip,
            b2_ip,
            neg_cq,
            rq_margin_ip,
            &mut out[i..],
            n - i,
        );
        if tail < min {
            min = tail;
        }
    }
    min
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn estimate_batch_ip_2bit_neon(
    sums0: &[u32],
    sums1: &[u32],
    scales: &[f32],
    mf: &[f32],
    a2_ip: f32,
    b2_ip: f32,
    neg_cq: f32,
    rq_margin_ip: f32,
    out: &mut [f32],
    n: usize,
) -> f32 {
    use std::arch::aarch64::*;
    let neg_cq_v = vdupq_n_f32(neg_cq);
    let b2_v = vdupq_n_f32(b2_ip);
    let mut min_v = vdupq_n_f32(f32::INFINITY);
    let mut i = 0;
    while i + 4 <= n {
        let s0_32 = vld1q_u32(sums0.as_ptr().add(i));
        let s1_32 = vld1q_u32(sums1.as_ptr().add(i));
        let s_32 = vmlaq_n_u32(s1_32, s0_32, 2);
        let s_f = vcvtq_f32_u32(s_32);
        let dot = vmlaq_n_f32(b2_v, s_f, a2_ip);
        let scale_v = vld1q_f32(scales.as_ptr().add(i));
        let mf_v = vld1q_f32(mf.as_ptr().add(i));
        let acc = vmlaq_f32(neg_cq_v, dot, scale_v);
        let d = vmlsq_n_f32(acc, mf_v, rq_margin_ip);
        vst1q_f32(out.as_mut_ptr().add(i), d);
        min_v = vminq_f32(min_v, d);
        i += 4;
    }
    let mut min = vminvq_f32(min_v);
    if i < n {
        let tail = estimate_batch_ip_2bit_scalar(
            &sums0[i..],
            &sums1[i..],
            &scales[i..],
            &mf[i..],
            a2_ip,
            b2_ip,
            neg_cq,
            rq_margin_ip,
            &mut out[i..],
            n - i,
        );
        if tail < min {
            min = tail;
        }
    }
    min
}

/// Sum the quantized table for one 32-row transposed batch.
#[inline]
pub fn sum_batch(codes: &[u8], code_len: usize, table: &[u8], out: &mut [u32]) -> usize {
    debug_assert_eq!(codes.len(), code_len * BATCH_SIZE);
    debug_assert_eq!(table.len(), code_len * BATCH_SIZE);
    debug_assert!(out.len() >= BATCH_SIZE);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                sum_batch_avx2(codes, code_len, table, out);
                return BATCH_SIZE;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            sum_batch_neon(codes, code_len, table, out);
            return BATCH_SIZE;
        }
    }
    sum_batch_scalar(codes, code_len, table, out);
    BATCH_SIZE
}

#[inline]
pub fn sum_batch_scalar(codes: &[u8], code_len: usize, table: &[u8], out: &mut [u32]) {
    out[..BATCH_SIZE].fill(0);
    for c in 0..code_len {
        let block = &codes[c * BATCH_SIZE..(c + 1) * BATCH_SIZE];
        let current = &table[c * BATCH_SIZE..c * BATCH_SIZE + 16];
        let next = &table[c * BATCH_SIZE + 16..(c + 1) * BATCH_SIZE];
        for j in 0..16 {
            let low_cur = (block[j] & 0x0F) as usize;
            let high_cur = (block[j] >> 4) as usize;
            let low_next = (block[j + 16] & 0x0F) as usize;
            let high_next = (block[j + 16] >> 4) as usize;
            let lo = PERM0[j];
            let hi = PERM0[j] + 16;
            out[lo] += current[low_cur] as u32 + next[low_next] as u32;
            out[hi] += current[high_cur] as u32 + next[high_next] as u32;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_batch_neon(codes: &[u8], code_len: usize, table: &[u8], out: &mut [u32]) {
    use std::arch::aarch64::*;

    let low_mask = vdupq_n_u8(0x0f);
    let mut sums = [vdupq_n_u32(0); 8];

    let mut c = 0usize;
    while c < code_len {
        let group_end = (c + GROUP_CHUNKS).min(code_len);
        let mut acc0_lo = vdupq_n_u16(0);
        let mut acc1_lo = vdupq_n_u16(0);
        let mut acc2_lo = vdupq_n_u16(0);
        let mut acc3_lo = vdupq_n_u16(0);
        let mut acc0_hi = vdupq_n_u16(0);
        let mut acc1_hi = vdupq_n_u16(0);
        let mut acc2_hi = vdupq_n_u16(0);
        let mut acc3_hi = vdupq_n_u16(0);

        while c < group_end {
            let codes = codes.as_ptr().add(c * BATCH_SIZE);
            let dt = table.as_ptr().add(c * BATCH_SIZE);

            let c_lo = vld1q_u8(codes);
            let lut_lo = vld1q_u8(dt);
            let lo_lo = vandq_u8(c_lo, low_mask);
            let hi_lo = vshrq_n_u8::<4>(c_lo);
            let res_lo_lo = vqtbl1q_u8(lut_lo, lo_lo);
            let res_hi_lo = vqtbl1q_u8(lut_lo, hi_lo);
            acc0_lo = vaddq_u16(acc0_lo, vreinterpretq_u16_u8(res_lo_lo));
            acc1_lo = vaddq_u16(acc1_lo, vshrq_n_u16::<8>(vreinterpretq_u16_u8(res_lo_lo)));
            acc2_lo = vaddq_u16(acc2_lo, vreinterpretq_u16_u8(res_hi_lo));
            acc3_lo = vaddq_u16(acc3_lo, vshrq_n_u16::<8>(vreinterpretq_u16_u8(res_hi_lo)));

            let c_hi = vld1q_u8(codes.add(16));
            let lut_hi = vld1q_u8(dt.add(16));
            let lo_hi = vandq_u8(c_hi, low_mask);
            let hi_hi = vshrq_n_u8::<4>(c_hi);
            let res_lo_hi = vqtbl1q_u8(lut_hi, lo_hi);
            let res_hi_hi = vqtbl1q_u8(lut_hi, hi_hi);
            acc0_hi = vaddq_u16(acc0_hi, vreinterpretq_u16_u8(res_lo_hi));
            acc1_hi = vaddq_u16(acc1_hi, vshrq_n_u16::<8>(vreinterpretq_u16_u8(res_lo_hi)));
            acc2_hi = vaddq_u16(acc2_hi, vreinterpretq_u16_u8(res_hi_hi));
            acc3_hi = vaddq_u16(acc3_hi, vshrq_n_u16::<8>(vreinterpretq_u16_u8(res_hi_hi)));
            c += 1;
        }

        let dis0_even = vaddq_u16(
            vsubq_u16(acc0_lo, vshlq_n_u16::<8>(acc1_lo)),
            vsubq_u16(acc0_hi, vshlq_n_u16::<8>(acc1_hi)),
        );
        let dis0_odd = vaddq_u16(acc1_lo, acc1_hi);
        let dis1_even = vaddq_u16(
            vsubq_u16(acc2_lo, vshlq_n_u16::<8>(acc3_lo)),
            vsubq_u16(acc2_hi, vshlq_n_u16::<8>(acc3_hi)),
        );
        let dis1_odd = vaddq_u16(acc3_lo, acc3_hi);

        sums[0] = vaddw_u16(sums[0], vget_low_u16(dis0_even));
        sums[1] = vaddw_u16(sums[1], vget_high_u16(dis0_even));
        sums[2] = vaddw_u16(sums[2], vget_low_u16(dis0_odd));
        sums[3] = vaddw_u16(sums[3], vget_high_u16(dis0_odd));
        sums[4] = vaddw_u16(sums[4], vget_low_u16(dis1_even));
        sums[5] = vaddw_u16(sums[5], vget_high_u16(dis1_even));
        sums[6] = vaddw_u16(sums[6], vget_low_u16(dis1_odd));
        sums[7] = vaddw_u16(sums[7], vget_high_u16(dis1_odd));
    }

    for (i, s) in sums.iter().enumerate() {
        vst1q_u32(out.as_mut_ptr().add(i * 4), *s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_batch_avx2(codes: &[u8], code_len: usize, table: &[u8], out: &mut [u32]) {
    use std::arch::x86_64::*;

    let low_mask = _mm256_set1_epi8(0x0f);
    let mut sums = [_mm256_setzero_si256(); 4];

    let mut c = 0usize;
    while c < code_len {
        let group_end = (c + GROUP_CHUNKS).min(code_len);
        let mut accu0 = _mm256_setzero_si256();
        let mut accu1 = _mm256_setzero_si256();
        let mut accu2 = _mm256_setzero_si256();
        let mut accu3 = _mm256_setzero_si256();

        while c < group_end {
            let codes = codes.as_ptr().add(c * BATCH_SIZE);
            let dt = table.as_ptr().add(c * BATCH_SIZE);

            let c_lo = _mm256_loadu_si256(codes as *const __m256i);
            let lut_lo = _mm256_loadu_si256(dt as *const __m256i);
            let lo = _mm256_and_si256(c_lo, low_mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16(c_lo, 4), low_mask);
            let res_lo = _mm256_shuffle_epi8(lut_lo, lo);
            let res_hi = _mm256_shuffle_epi8(lut_lo, hi);
            accu0 = _mm256_add_epi16(accu0, res_lo);
            accu1 = _mm256_add_epi16(accu1, _mm256_srli_epi16(res_lo, 8));
            accu2 = _mm256_add_epi16(accu2, res_hi);
            accu3 = _mm256_add_epi16(accu3, _mm256_srli_epi16(res_hi, 8));
            c += 1;
        }

        accu0 = _mm256_sub_epi16(accu0, _mm256_slli_epi16(accu1, 8));
        let dis0 = _mm256_add_epi16(
            _mm256_permute2f128_si256(accu0, accu1, 0x21),
            _mm256_blend_epi32(accu0, accu1, 0xF0),
        );
        accu2 = _mm256_sub_epi16(accu2, _mm256_slli_epi16(accu3, 8));
        let dis1 = _mm256_add_epi16(
            _mm256_permute2f128_si256(accu2, accu3, 0x21),
            _mm256_blend_epi32(accu2, accu3, 0xF0),
        );

        sums[0] = _mm256_add_epi32(sums[0], _mm256_cvtepu16_epi32(_mm256_castsi256_si128(dis0)));
        sums[1] = _mm256_add_epi32(
            sums[1],
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(_mm256_permute2f128_si256(
                dis0, dis0, 0x01,
            ))),
        );
        sums[2] = _mm256_add_epi32(sums[2], _mm256_cvtepu16_epi32(_mm256_castsi256_si128(dis1)));
        sums[3] = _mm256_add_epi32(
            sums[3],
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(_mm256_permute2f128_si256(
                dis1, dis1, 0x01,
            ))),
        );
    }

    for (i, s) in sums.iter().enumerate() {
        _mm256_storeu_si256(out.as_mut_ptr().add(i * 8) as *mut __m256i, *s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_estimate_batch_raw_matches_staged() {
        use rand::rngs::SmallRng;
        use rand::{Rng, SeedableRng};
        let mut rng = SmallRng::seed_from_u64(7);
        for n in [1usize, 7, 8, 31, 32, 40] {
            for offset in [0usize, 1, 2, 3] {
                let sums: Vec<u32> = (0..n).map(|_| rng.gen_range(0..300_000u32)).collect();
                let scales: Vec<f32> = (0..n).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
                let sx2: Vec<f32> = (0..n).map(|_| rng.gen_range(0.0f32..4.0)).collect();
                let mf: Vec<f32> = (0..n).map(|_| rng.gen_range(0.0f32..2.0)).collect();
                let pad = |v: &[f32]| -> Vec<u8> {
                    let mut b = vec![0u8; offset];
                    for x in v {
                        b.extend_from_slice(&x.to_le_bytes());
                    }
                    b
                };
                let (ps, px, pm) = (pad(&scales), pad(&sx2), pad(&mf));
                let a_full = 1.234f32;
                let b_full = -0.5f32;
                let rq_sum = 0.75f32;
                let rq_margin = 0.25f32;

                let mut staged = vec![0f32; n];
                estimate_batch(
                    &sums,
                    &scales,
                    &sx2,
                    &mf,
                    a_full,
                    b_full,
                    rq_sum,
                    rq_margin,
                    &mut staged,
                    n,
                );
                let mut raw = vec![0f32; n];
                let min = unsafe {
                    estimate_batch_raw(
                        &sums,
                        ps.as_ptr().add(offset),
                        px.as_ptr().add(offset),
                        pm.as_ptr().add(offset),
                        a_full,
                        b_full,
                        rq_sum,
                        rq_margin,
                        &mut raw,
                        n,
                    )
                };
                for i in 0..n {
                    let a = raw[i];
                    let b = staged[i];
                    let tol = 1e-4 * b.abs().max(1.0);
                    assert!(
                        (a - b).abs() <= tol,
                        "n={n} offset={offset} i={i}: raw={a} staged={b}"
                    );
                }
                let expect_min = staged[..n].iter().copied().fold(f32::INFINITY, f32::min);
                assert!(
                    (min - expect_min).abs() <= 1e-4 * expect_min.abs().max(1.0),
                    "min n={n} offset={offset}: {min} vs {expect_min}"
                );
            }
        }
    }

    /// AV-25 gate: SIMD InnerProduct 1-bit and 2-bit batch kernels must match
    /// scalar reference within FMA rounding across aligned and unaligned SoA streams.
    #[test]
    fn av25_estimate_batch_ip_simd_matches_scalar() {
        use rand::rngs::SmallRng;
        use rand::{Rng, SeedableRng};
        let mut rng = SmallRng::seed_from_u64(2525);
        for n in [1usize, 5, 8, 17, 32, 39] {
            for offset in [0usize, 1, 2, 3] {
                let sums0: Vec<u32> = (0..n).map(|_| rng.gen_range(0..200_000u32)).collect();
                let sums1: Vec<u32> = (0..n).map(|_| rng.gen_range(0..200_000u32)).collect();
                let scales: Vec<f32> = (0..n).map(|_| rng.gen_range(-2.0f32..-0.01)).collect();
                let mf: Vec<f32> = (0..n).map(|_| rng.gen_range(0.0f32..3.0)).collect();
                let pad = |v: &[f32]| -> Vec<u8> {
                    let mut b = vec![0u8; offset];
                    for x in v {
                        b.extend_from_slice(&x.to_le_bytes());
                    }
                    b
                };
                let (ps, pm) = (pad(&scales), pad(&mf));
                let (a_ip, b_ip, neg_cq, rq_margin_ip) = (0.012f32, -1.75f32, -120.5f32, 0.85f32);

                let mut simd_1b = vec![0f32; n];
                let mut scal_1b = vec![0f32; n];
                let min_s = unsafe {
                    estimate_batch_ip_raw(
                        &sums0,
                        ps.as_ptr().add(offset),
                        pm.as_ptr().add(offset),
                        a_ip,
                        b_ip,
                        neg_cq,
                        rq_margin_ip,
                        &mut simd_1b,
                        n,
                    )
                };
                let min_r = unsafe {
                    estimate_batch_ip_raw_scalar(
                        &sums0,
                        ps.as_ptr().add(offset),
                        pm.as_ptr().add(offset),
                        a_ip,
                        b_ip,
                        neg_cq,
                        rq_margin_ip,
                        &mut scal_1b,
                        n,
                    )
                };
                assert!((min_s - min_r).abs() <= 1e-3 * min_r.abs().max(1.0));
                for i in 0..n {
                    assert!(
                        (simd_1b[i] - scal_1b[i]).abs() <= 1e-3 * scal_1b[i].abs().max(1.0),
                        "1b n={n} off={offset} i={i}: {} vs {}",
                        simd_1b[i],
                        scal_1b[i]
                    );
                }

                let mut simd_2b = vec![0f32; n];
                let mut scal_2b = vec![0f32; n];
                let min2_s = estimate_batch_ip_2bit(
                    &sums0,
                    &sums1,
                    &scales,
                    &mf,
                    a_ip,
                    b_ip,
                    neg_cq,
                    rq_margin_ip,
                    &mut simd_2b,
                    n,
                );
                let min2_r = estimate_batch_ip_2bit_scalar(
                    &sums0,
                    &sums1,
                    &scales,
                    &mf,
                    a_ip,
                    b_ip,
                    neg_cq,
                    rq_margin_ip,
                    &mut scal_2b,
                    n,
                );
                assert!((min2_s - min2_r).abs() <= 1e-3 * min2_r.abs().max(1.0));
                for i in 0..n {
                    assert!(
                        (simd_2b[i] - scal_2b[i]).abs() <= 1e-3 * scal_2b[i].abs().max(1.0),
                        "2b n={n} i={i}: {} vs {}",
                        simd_2b[i],
                        scal_2b[i]
                    );
                }
            }
        }
    }

    #[test]
    fn sum_batch_is_exact_beyond_u16_range() {
        for code_len in [1usize, 128, 129, 256, 512, 1024, 8192] {
            let table = vec![255u8; code_len * BATCH_SIZE];
            let codes = vec![0xFFu8; code_len * BATCH_SIZE];
            let mut out = [0u32; BATCH_SIZE];
            sum_batch(&codes, code_len, &table, &mut out);
            let expected = 510u32 * code_len as u32;
            for (row, got) in out.iter().enumerate() {
                assert_eq!(
                    *got, expected,
                    "code_len={code_len} row={row}: {got} != {expected}"
                );
            }
        }
    }

    #[test]
    fn sum_batch_groups_match_scalar() {
        use rand::rngs::SmallRng;
        use rand::{Rng, SeedableRng};
        let mut rng = SmallRng::seed_from_u64(99);
        for code_len in [
            1usize,
            GROUP_CHUNKS - 1,
            GROUP_CHUNKS,
            GROUP_CHUNKS + 1,
            2 * GROUP_CHUNKS,
            2 * GROUP_CHUNKS + 7,
            1024,
        ] {
            let table: Vec<u8> = (0..code_len * BATCH_SIZE)
                .map(|_| rng.gen::<u8>())
                .collect();
            let codes: Vec<u8> = (0..code_len * BATCH_SIZE)
                .map(|_| rng.gen::<u8>())
                .collect();
            let mut fast = [0u32; BATCH_SIZE];
            let mut reference = [0u32; BATCH_SIZE];
            sum_batch(&codes, code_len, &table, &mut fast);
            sum_batch_scalar(&codes, code_len, &table, &mut reference);
            assert_eq!(fast, reference, "code_len={code_len}");
        }
    }

    #[test]
    fn transpose_roundtrip_matches_row_major_sum() {
        use rand::rngs::SmallRng;
        use rand::{Rng, SeedableRng};
        let mut rng = SmallRng::seed_from_u64(42);
        let code_len = 16usize;
        let n_rows = 100usize;

        let table_f32: Vec<f32> = (0..code_len * 32)
            .map(|_| rng.gen_range(-3.0..3.0))
            .collect();
        let (table_u8, qmin, range_scale) = quantize_table(&table_f32);

        let codes: Vec<u8> = (0..n_rows * code_len).map(|_| rng.gen::<u8>()).collect();
        let transposed = transpose_1bit(&codes, n_rows, code_len);

        let n_chunks = code_len * 2;
        for row in 0..n_rows {
            let mut ref_sum = 0.0f32;
            for b in 0..code_len {
                let byte = codes[row * code_len + b];
                let lo = (byte & 0x0F) as usize;
                let hi = (byte >> 4) as usize;
                ref_sum += table_f32[b * 32 + lo] + table_f32[b * 32 + 16 + hi];
            }
            let mut q_sum = 0u32;
            for b in 0..code_len {
                let byte = codes[row * code_len + b];
                let lo = (byte & 0x0F) as usize;
                let hi = (byte >> 4) as usize;
                q_sum += table_u8[b * 32 + lo] as u32 + table_u8[b * 32 + 16 + hi] as u32;
            }
            let deq = q_sum as f32 * range_scale + n_chunks as f32 * qmin;
            assert!(
                (deq - ref_sum).abs() <= 0.1 * ref_sum.abs().max(1.0),
                "row {row}: deq {deq} vs {ref_sum}"
            );
        }

        let recovered = untranspose_1bit(&transposed, n_rows, code_len);
        assert_eq!(recovered, codes, "untranspose must invert transpose");

        let n_batches = n_rows.div_ceil(BATCH_SIZE);
        for batch in 0..n_batches {
            let mut out = [0u32; BATCH_SIZE];
            let cbatch =
                &transposed[batch * code_len * BATCH_SIZE..(batch + 1) * code_len * BATCH_SIZE];
            sum_batch(cbatch, code_len, &table_u8, &mut out);
            for r in 0..BATCH_SIZE {
                let row = batch * BATCH_SIZE + r;
                if row >= n_rows {
                    continue;
                }
                let mut q_sum = 0u32;
                for b in 0..code_len {
                    let byte = codes[row * code_len + b];
                    let lo = (byte & 0x0F) as usize;
                    let hi = (byte >> 4) as usize;
                    q_sum += table_u8[b * 32 + lo] as u32 + table_u8[b * 32 + 16 + hi] as u32;
                }
                assert_eq!(out[r], q_sum, "batch {batch} row {r}");
            }
        }
    }
}
