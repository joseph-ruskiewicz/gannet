//! Batched LOESS for multi-column inputs.
//!
//! Vectorises across columns at the best SIMD width available at runtime:
//! AVX2 + FMA on x86_64 (4 f64 lanes), NEON on aarch64 (2 f64 lanes), or
//! a per-column rayon scalar fallback elsewhere. The entry point
//! `loess_batch_simd` is what `arrow_compat::loess_batch` calls.
//!
//! Correctness is guarded by the column-by-column equivalence test in
//! `tests/arrow_compat.rs` — batched output must match the scalar
//! `loess()` to ~1e-12.

mod simd_kernel {
    use crate::error::LoessError;
    use crate::transforms::smoothing::loess::loess as scalar_loess;
    use crate::validation::check_finite;
    use rayon::prelude::*;

    pub(crate) fn loess_batch_simd(
        cols: &[&[f64]],
        span: f64,
        degree: u8,
        out: &mut [Vec<f64>],
    ) -> Result<(), LoessError> {
        if degree > 1 {
            // Degree 2 is rare; fall back to per-column scalar LOESS.
            return scalar_fallback(cols, span, degree, out);
        }
        if cols.is_empty() {
            return Ok(());
        }
        let n = cols[0].len();
        if n == 0 {
            return Err(LoessError::Empty);
        }
        if !(span > 0.0 && span <= 1.0) {
            return Err(LoessError::InvalidSpan(span));
        }
        for c in cols {
            if c.len() != n {
                return Err(LoessError::Empty);
            }
            check_finite(c).map_err(|_| LoessError::NonFinite)?;
        }

        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            return run_packed(cols, span, degree, out, |packed, groups, group, window| {
                // SAFETY: the runtime check above covers AVX2 and FMA.
                unsafe { x86::process_chunk(packed, n, groups, group, window, degree) }
            });
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            return run_packed(cols, span, degree, out, |packed, groups, group, window| {
                // SAFETY: this target enables NEON on every worker.
                unsafe { arm::process_chunk(packed, n, groups, group, window, degree) }
            });
        }
        #[allow(unreachable_code)]
        scalar_fallback(cols, span, degree, out)
    }

    // Pack rows into full vectors. Only the last group can have padding,
    // and unpacking visits only the real columns of that group.
    #[cfg(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    fn run_packed<const LANES: usize>(
        cols: &[&[f64]],
        span: f64,
        degree: u8,
        out: &mut [Vec<f64>],
        process: impl Fn(&[[f64; LANES]], usize, usize, usize) -> Vec<[f64; LANES]> + Sync,
    ) -> Result<(), LoessError> {
        let n = cols[0].len();
        let window = ((span * n as f64).ceil() as usize)
            .max(degree as usize + 2)
            .min(n);
        let groups = cols.len().div_ceil(LANES);
        let mut packed = vec![[0.0; LANES]; n.checked_mul(groups).expect("LOESS batch too large")];
        for (j, col) in cols.iter().enumerate() {
            for (k, &value) in col.iter().enumerate() {
                packed[k * groups + j / LANES][j % LANES] = value;
            }
        }
        assert_eq!(out.len(), cols.len());
        out.par_chunks_mut(LANES)
            .enumerate()
            .for_each(|(group, columns)| {
                let rows = process(&packed, groups, group, window);
                for (lane, column) in columns.iter_mut().enumerate() {
                    assert_eq!(column.len(), rows.len());
                    for (dst, row) in column.iter_mut().zip(&rows) {
                        *dst = row[lane];
                    }
                }
            });
        Ok(())
    }

    /// Per-column scalar LOESS via rayon. Used for `degree > 1` and as
    /// the fallback when neither AVX2+FMA nor NEON is available.
    fn scalar_fallback(
        cols: &[&[f64]],
        span: f64,
        degree: u8,
        out: &mut [Vec<f64>],
    ) -> Result<(), LoessError> {
        let results: Result<Vec<Vec<f64>>, LoessError> = cols
            .par_iter()
            .map(|c| scalar_loess(c, span, degree))
            .collect();
        let results = results?;
        for (slot, src) in out.iter_mut().zip(results) {
            *slot = src;
        }
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn has_avx2_fma() -> bool {
        use std::sync::OnceLock;
        static CACHED: OnceLock<bool> = OnceLock::new();
        *CACHED.get_or_init(|| {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        })
    }

    // ── x86_64 AVX2 + FMA implementation (4 f64 lanes) ──────────────────

    #[cfg(target_arch = "x86_64")]
    mod x86 {
        use core::arch::x86_64::*;

        const LANES: usize = size_of::<__m256d>() / size_of::<f64>();

        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn process_chunk(
            packed: &[[f64; LANES]],
            n: usize,
            n_chunks: usize,
            chunk_idx: usize,
            window: usize,
            degree: u8,
        ) -> Vec<[f64; LANES]> {
            // SAFETY: fit_point uses the same CPU features. Each store
            // fills one exclusively borrowed array of exactly LANES elements.
            unsafe {
                let mut out_chunk = vec![[0.0; LANES]; n];
                for (i, dst) in out_chunk.iter_mut().enumerate() {
                    let alpha = fit_point(packed, n, n_chunks, chunk_idx, i, window, degree);
                    _mm256_storeu_pd(dst.as_mut_ptr(), alpha);
                }
                out_chunk
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn fit_point(
            packed: &[[f64; LANES]],
            n: usize,
            n_chunks: usize,
            chunk_idx: usize,
            i: usize,
            window: usize,
            degree: u8,
        ) -> __m256d {
            // SAFETY: indexing selects a complete LANES array even in the
            // zero-padded final column group. Loads need no vector alignment.
            unsafe {
                let half = window / 2;
                let lo_unclamped = (i as isize) - (half as isize);
                let lo = (lo_unclamped.max(0) as usize).min(n.saturating_sub(window));
                let hi = (lo + window).min(n);

                let left = (i as f64 - lo as f64).abs();
                let right = ((hi - 1) as f64 - i as f64).abs();
                let max_dist = left.max(right).max(1.0) + 1.0;

                let mut wsum = 0.0f64;
                let mut swdx = 0.0f64;
                let mut swdx2 = 0.0f64;
                let mut wy = _mm256_setzero_pd();
                let mut swdxy = _mm256_setzero_pd();

                for k in lo..hi {
                    let dx = k as f64 - i as f64;
                    let abs_d = dx.abs() / max_dist;
                    let w = if abs_d >= 1.0 {
                        0.0
                    } else {
                        let u = 1.0 - abs_d * abs_d * abs_d;
                        u * u * u
                    };
                    if w == 0.0 {
                        continue;
                    }
                    wsum += w;
                    swdx += w * dx;
                    swdx2 += w * dx * dx;

                    let yvec = _mm256_loadu_pd(packed[k * n_chunks + chunk_idx].as_ptr());
                    let wv = _mm256_set1_pd(w);
                    // wy += w * yvec
                    wy = _mm256_fmadd_pd(wv, yvec, wy);
                    if degree >= 1 {
                        let wdv = _mm256_set1_pd(w * dx);
                        swdxy = _mm256_fmadd_pd(wdv, yvec, swdxy);
                    }
                }

                if wsum == 0.0 {
                    let nearest = i.min(n - 1);
                    return _mm256_loadu_pd(packed[nearest * n_chunks + chunk_idx].as_ptr());
                }
                if degree == 0 {
                    return _mm256_div_pd(wy, _mm256_set1_pd(wsum));
                }
                let det = wsum * swdx2 - swdx * swdx;
                if det.abs() < 1e-12 {
                    return _mm256_div_pd(wy, _mm256_set1_pd(wsum));
                }
                // (swdx2 * wy − swdx * swdxy) / det
                let numer = _mm256_sub_pd(
                    _mm256_mul_pd(_mm256_set1_pd(swdx2), wy),
                    _mm256_mul_pd(_mm256_set1_pd(swdx), swdxy),
                );
                _mm256_div_pd(numer, _mm256_set1_pd(det))
            }
        }
    }

    // ── aarch64 NEON implementation (2 f64 lanes) ───────────────────────

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    mod arm {
        use core::arch::aarch64::*;

        const LANES: usize = size_of::<float64x2_t>() / size_of::<f64>();

        #[target_feature(enable = "neon")]
        pub(super) unsafe fn process_chunk(
            packed: &[[f64; LANES]],
            n: usize,
            n_chunks: usize,
            chunk_idx: usize,
            window: usize,
            degree: u8,
        ) -> Vec<[f64; LANES]> {
            // SAFETY: fit_point uses the same CPU features. Each store
            // fills one exclusively borrowed array of exactly LANES elements.
            unsafe {
                let mut out_chunk = vec![[0.0; LANES]; n];
                for (i, dst) in out_chunk.iter_mut().enumerate() {
                    let alpha = fit_point(packed, n, n_chunks, chunk_idx, i, window, degree);
                    vst1q_f64(dst.as_mut_ptr(), alpha);
                }
                out_chunk
            }
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn fit_point(
            packed: &[[f64; LANES]],
            n: usize,
            n_chunks: usize,
            chunk_idx: usize,
            i: usize,
            window: usize,
            degree: u8,
        ) -> float64x2_t {
            // SAFETY: indexing selects a complete LANES array even in the
            // zero-padded final column group. Loads need no vector alignment.
            unsafe {
                let half = window / 2;
                let lo_unclamped = (i as isize) - (half as isize);
                let lo = (lo_unclamped.max(0) as usize).min(n.saturating_sub(window));
                let hi = (lo + window).min(n);

                let left = (i as f64 - lo as f64).abs();
                let right = ((hi - 1) as f64 - i as f64).abs();
                let max_dist = left.max(right).max(1.0) + 1.0;

                let mut wsum = 0.0f64;
                let mut swdx = 0.0f64;
                let mut swdx2 = 0.0f64;
                let mut wy = vdupq_n_f64(0.0);
                let mut swdxy = vdupq_n_f64(0.0);

                for k in lo..hi {
                    let dx = k as f64 - i as f64;
                    let abs_d = dx.abs() / max_dist;
                    let w = if abs_d >= 1.0 {
                        0.0
                    } else {
                        let u = 1.0 - abs_d * abs_d * abs_d;
                        u * u * u
                    };
                    if w == 0.0 {
                        continue;
                    }
                    wsum += w;
                    swdx += w * dx;
                    swdx2 += w * dx * dx;

                    let yvec = vld1q_f64(packed[k * n_chunks + chunk_idx].as_ptr());
                    let wv = vdupq_n_f64(w);
                    // vfmaq_f64(addend, factor_a, factor_b) = addend + a*b
                    wy = vfmaq_f64(wy, wv, yvec);
                    if degree >= 1 {
                        let wdv = vdupq_n_f64(w * dx);
                        swdxy = vfmaq_f64(swdxy, wdv, yvec);
                    }
                }

                if wsum == 0.0 {
                    let nearest = i.min(n - 1);
                    return vld1q_f64(packed[nearest * n_chunks + chunk_idx].as_ptr());
                }
                if degree == 0 {
                    return vdivq_f64(wy, vdupq_n_f64(wsum));
                }
                let det = wsum * swdx2 - swdx * swdx;
                if det.abs() < 1e-12 {
                    return vdivq_f64(wy, vdupq_n_f64(wsum));
                }
                let numer = vsubq_f64(
                    vmulq_f64(vdupq_n_f64(swdx2), wy),
                    vmulq_f64(vdupq_n_f64(swdx), swdxy),
                );
                vdivq_f64(numer, vdupq_n_f64(det))
            }
        }
    }
}

pub(crate) use simd_kernel::loess_batch_simd;

#[cfg(test)]
mod tests {
    use super::loess_batch_simd;
    use crate::transforms::smoothing::loess;

    #[test]
    fn simd_loess_handles_partial_groups_and_short_windows() {
        for n in [1, 2, 3, 7, 16] {
            let data: Vec<Vec<f64>> = (0..9)
                .map(|j| (0..n).map(|i| ((i + 3 * j) as f64).sin()).collect())
                .collect();
            let cols: Vec<_> = data.iter().map(Vec::as_slice).collect();
            for degree in [0, 1] {
                let expected: Vec<_> = cols
                    .iter()
                    .map(|c| loess(c, 0.6, degree).unwrap())
                    .collect();
                for width in 1..=cols.len() {
                    let mut out = vec![vec![f64::NAN; n]; width];
                    loess_batch_simd(&cols[..width], 0.6, degree, &mut out).unwrap();
                    for (got, want) in out.iter().zip(&expected) {
                        for (a, b) in got.iter().zip(want) {
                            assert!(
                                (a - b).abs() < 1e-12,
                                "n={n} width={width} degree={degree}: {a} vs {b}"
                            );
                        }
                    }
                }
            }
        }
    }
}
