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
            // SAFETY: feature gate verified at runtime above.
            return unsafe { x86::run(cols, span, degree, out) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is baseline on tier-1 aarch64 targets.
            return unsafe { arm::run(cols, span, degree, out) };
        }
        #[allow(unreachable_code)]
        scalar_fallback(cols, span, degree, out)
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
        use rayon::prelude::*;

        use crate::error::LoessError;

        const LANES: usize = 4;

        /// SAFETY: caller has verified AVX2 + FMA at runtime.
        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn run(
            cols: &[&[f64]],
            span: f64,
            degree: u8,
            out: &mut [Vec<f64>],
        ) -> Result<(), LoessError> {
            let n = cols[0].len();
            let p = cols.len();
            let window = ((span * n as f64).ceil() as usize)
                .max((degree as usize) + 2)
                .min(n);
            let p_padded = p.div_ceil(LANES) * LANES;
            let n_chunks = p_padded / LANES;

            // Row-major pack: each row has `p_padded` f64s so a chunk of
            // `LANES` columns can be loaded as one __m256d.
            let mut packed = vec![0.0f64; n * p_padded];
            for j in 0..p {
                let col = cols[j];
                for k in 0..n {
                    packed[k * p_padded + j] = col[k];
                }
            }

            let packed_ref: &[f64] = &packed;
            let chunk_outputs: Vec<Vec<f64>> = (0..n_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    // SAFETY: outer `run` is target_feature-gated, and
                    // process_chunk's gate matches, so the AVX2 path is
                    // available on this CPU.
                    unsafe { process_chunk(packed_ref, n, p_padded, chunk_idx, window, degree) }
                })
                .collect();

            for (chunk_idx, chunk) in chunk_outputs.iter().enumerate() {
                let c0 = chunk_idx * LANES;
                for lane in 0..LANES {
                    let j = c0 + lane;
                    if j >= p {
                        break;
                    }
                    let dst = &mut out[j];
                    for i in 0..n {
                        dst[i] = chunk[i * LANES + lane];
                    }
                }
            }
            Ok(())
        }

        #[target_feature(enable = "avx2,fma")]
        unsafe fn process_chunk(
            packed: &[f64],
            n: usize,
            p_padded: usize,
            chunk_idx: usize,
            window: usize,
            degree: u8,
        ) -> Vec<f64> {
            unsafe {
                let c0 = chunk_idx * LANES;
                let mut out_chunk = vec![0.0f64; n * LANES];
                for i in 0..n {
                    let alpha = fit_point(packed, n, p_padded, c0, i, window, degree);
                    _mm256_storeu_pd(out_chunk[i * LANES..].as_mut_ptr(), alpha);
                }
                out_chunk
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn fit_point(
            packed: &[f64],
            n: usize,
            p_padded: usize,
            c0: usize,
            i: usize,
            window: usize,
            degree: u8,
        ) -> __m256d {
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

                    let yvec = _mm256_loadu_pd(packed[k * p_padded + c0..].as_ptr());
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
                    return _mm256_loadu_pd(packed[nearest * p_padded + c0..].as_ptr());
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

    #[cfg(target_arch = "aarch64")]
    mod arm {
        use core::arch::aarch64::*;
        use rayon::prelude::*;

        use crate::error::LoessError;

        const LANES: usize = 2;

        /// SAFETY: NEON is baseline on tier-1 aarch64 targets.
        #[target_feature(enable = "neon")]
        pub(super) unsafe fn run(
            cols: &[&[f64]],
            span: f64,
            degree: u8,
            out: &mut [Vec<f64>],
        ) -> Result<(), LoessError> {
            let n = cols[0].len();
            let p = cols.len();
            let window = ((span * n as f64).ceil() as usize)
                .max((degree as usize) + 2)
                .min(n);
            let p_padded = p.div_ceil(LANES) * LANES;
            let n_chunks = p_padded / LANES;

            let mut packed = vec![0.0f64; n * p_padded];
            for j in 0..p {
                let col = cols[j];
                for k in 0..n {
                    packed[k * p_padded + j] = col[k];
                }
            }

            let packed_ref: &[f64] = &packed;
            let chunk_outputs: Vec<Vec<f64>> = (0..n_chunks)
                .into_par_iter()
                .map(|chunk_idx| unsafe {
                    process_chunk(packed_ref, n, p_padded, chunk_idx, window, degree)
                })
                .collect();

            for (chunk_idx, chunk) in chunk_outputs.iter().enumerate() {
                let c0 = chunk_idx * LANES;
                for lane in 0..LANES {
                    let j = c0 + lane;
                    if j >= p {
                        break;
                    }
                    let dst = &mut out[j];
                    for i in 0..n {
                        dst[i] = chunk[i * LANES + lane];
                    }
                }
            }
            Ok(())
        }

        #[target_feature(enable = "neon")]
        unsafe fn process_chunk(
            packed: &[f64],
            n: usize,
            p_padded: usize,
            chunk_idx: usize,
            window: usize,
            degree: u8,
        ) -> Vec<f64> {
            unsafe {
                let c0 = chunk_idx * LANES;
                let mut out_chunk = vec![0.0f64; n * LANES];
                for i in 0..n {
                    let alpha = fit_point(packed, n, p_padded, c0, i, window, degree);
                    vst1q_f64(out_chunk[i * LANES..].as_mut_ptr(), alpha);
                }
                out_chunk
            }
        }

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn fit_point(
            packed: &[f64],
            n: usize,
            p_padded: usize,
            c0: usize,
            i: usize,
            window: usize,
            degree: u8,
        ) -> float64x2_t {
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

                    let yvec = vld1q_f64(packed[k * p_padded + c0..].as_ptr());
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
                    return vld1q_f64(packed[nearest * p_padded + c0..].as_ptr());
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
