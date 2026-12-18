//! Transforms over `&[f64]`: scaling, centring, the Box-Cox and
//! Yeo-Johnson power transforms, differencing, smoothing,
//! decomposition, and feature extraction.
//!
//! Each transform comes in two forms:
//!
//! - **Functions** ([`standardize`], [`min_max_scale`], [`robust_scale`],
//!   [`quantile_transform`], [`center`], [`box_cox`], [`yeo_johnson`]
//!   and their inverses) are stateless.
//!   They consume a slice and produce a `Vec<f64>` of the same length,
//!   computing what they need from their input and keeping nothing.
//! - **Fitted types** ([`StandardScaler`], [`MinMaxScaler`],
//!   [`RobustScaler`], [`QuantileTransformer`], [`BoxCox`],
//!   [`YeoJohnson`]) learn their parameters from one series with `fit`,
//!   apply them to others with `transform`, and undo them with
//!   `inverse_transform`. Use these to scale train and test data alike,
//!   or to map forecasts back to original units.
//!
//! Differencing ([`difference`], [`seasonal_difference`], [`Differencer`],
//! [`SeasonalDifferencer`]) follows the same two-form split, but its
//! output is shorter than its input.
//!
//! [`forward_fill`], [`backward_fill`], and [`linear_interpolate`] fill
//! gaps before anything else runs.
//!
//! [`smoothing`] holds [`loess()`], the [`sma`] moving average, and the
//! [`ewma`] exponentially weighted moving average.
//! [`decomposition`] holds [`stl()`], [`mstl`], [`seasonal_decompose`],
//! and the [`Deseasonalizer`] and [`Detrender`] built on them.
//! [`features`] holds the catch22 feature set and the builders for
//! trend, seasonal-dummy, and Fourier regressor columns.
//!
//! All aggregates (mean, std, min, max)
//! are computed over the finite entries; `NaN` inputs propagate to the
//! corresponding output positions, but do not contaminate the
//! aggregates themselves.
//!
//! `center`, `standardize`, and `min_max_scale` dispatch through hand-rolled
//! `core::arch` intrinsics for runtime SIMD acceleration: AVX2 + FMA on
//! x86_64 (gated on CPUID detection), NEON on aarch64, scalar fallback
//! elsewhere. The power transforms are scalar — their transcendental
//! kernels (`ln` / `powf`) have no SIMD analogue in `core::arch`.
//!
//! Edge cases:
//!
//! - Empty input → empty output (no error).
//! - Constant input (or all-NaN aggregate) → an all-zero output for
//!   `standardize` and `min_max_scale`. `NaN` positions still propagate.
//! - `box_cox` requires strictly positive finite values and returns
//!   [`BoxCoxError::NonPositive`](crate::error::BoxCoxError::NonPositive)
//!   otherwise. `yeo_johnson` accepts any real value.

pub mod decomposition;
mod differencer;
pub mod features;
pub(crate) mod impute;
mod power;
mod scaler;
pub mod smoothing;

pub use decomposition::{
    DecomposeMode, Decomposition, Deseasonalizer, Detrender, Missing, MstlDecomposition, MstlOpts,
    SeasonalDecomposeOpts, SeasonalWindow, StlOpts, deseasonalize, detrend, mstl,
    seasonal_decompose, stl,
};
pub use differencer::{Differencer, SeasonalDifferencer, difference, seasonal_difference};
pub use impute::{backward_fill, forward_fill, linear_interpolate};
pub use power::{
    BoxCox, BoxCoxOutput, Lambda, YeoJohnson, YeoJohnsonOutput, box_cox, inv_box_cox,
    inv_yeo_johnson, yeo_johnson,
};
pub use scaler::{
    MinMaxScaler, OutputDistribution, QuantileTransformer, RobustScaler, StandardScaler,
    min_max_scale, quantile_transform, robust_scale, standardize,
};
pub use smoothing::{ewma, loess, loess_at, loess_timed, loess_timed_at, sma};

/// Subtract the (finite-entry) mean from every value.
///
/// `NaN` inputs propagate to the same positions in the output. An
/// all-NaN input is treated as having a mean of zero.
pub fn center(y: &[f64]) -> Vec<f64> {
    simd_impl::center(y)
}

// ============================================================================
// Scalar reference implementations.
//
// Kept private and compiled only under `cfg(test)`: they exist solely as
// an oracle for the SIMD parity tests below. External callers always go
// through the public functions, which dispatch to the `core::arch`
// SIMD kernels.
// ============================================================================

#[cfg(test)]
mod scalar {
    fn finite_mean(y: &[f64]) -> f64 {
        let mut sum = 0.0;
        let mut count = 0usize;
        for &v in y {
            if v.is_finite() {
                sum += v;
                count += 1;
            }
        }
        if count == 0 { 0.0 } else { sum / count as f64 }
    }

    /// Sample standard deviation (ddof = 1) over the finite entries.
    /// Returns `0.0` when fewer than two finite entries are present.
    fn finite_std_ddof1(y: &[f64], mean: f64) -> f64 {
        let mut sum_sq = 0.0;
        let mut count = 0usize;
        for &v in y {
            if v.is_finite() {
                let d = v - mean;
                sum_sq += d * d;
                count += 1;
            }
        }
        if count < 2 {
            0.0
        } else {
            (sum_sq / (count - 1) as f64).sqrt()
        }
    }

    fn finite_min_max(y: &[f64]) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut any = false;
        for &v in y {
            if v.is_finite() {
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
                any = true;
            }
        }
        if any { (lo, hi) } else { (0.0, 0.0) }
    }

    pub(super) fn center(y: &[f64]) -> Vec<f64> {
        let mean = finite_mean(y);
        y.iter().map(|&v| v - mean).collect()
    }

    pub(super) fn standardize(y: &[f64]) -> Vec<f64> {
        let mean = finite_mean(y);
        let std = finite_std_ddof1(y, mean);
        if std == 0.0 {
            y.iter().map(|&v| (v - mean) * 0.0).collect()
        } else {
            y.iter().map(|&v| (v - mean) / std).collect()
        }
    }

    pub(super) fn min_max_scale(y: &[f64]) -> Vec<f64> {
        let (lo, hi) = finite_min_max(y);
        let range = hi - lo;
        if range == 0.0 {
            y.iter().map(|&v| (v - lo) * 0.0).collect()
        } else {
            y.iter().map(|&v| (v - lo) / range).collect()
        }
    }
}

// ============================================================================
// SIMD kernels — hand-rolled `core::arch` intrinsics with runtime dispatch.
//
//   x86_64 → AVX2 + FMA (4 f64 lanes), gated on runtime CPUID detection.
//   aarch64 → NEON       (2 f64 lanes), baseline on tier-1 aarch64 targets.
//   elsewhere → scalar fallback.
//
// The kernels preserve the scalar contracts: NaN inputs propagate to the
// same output positions, aggregates are computed over the finite entries
// only, and degenerate inputs (empty / constant / fewer than two finite
// values) produce the same zeros-or-NaN pattern as the scalar path.
// ============================================================================

pub(crate) mod simd_impl {
    // ── Public entry points ─────────────────────────────────────────────

    pub(super) fn center(y: &[f64]) -> Vec<f64> {
        let (sum, cnt) = finite_sum_count(y);
        let mean = if cnt == 0 { 0.0 } else { sum / cnt as f64 };
        let mut out = vec![0.0; y.len()];
        affine_into(y, &mut out, mean, 1.0);
        out
    }

    pub(super) fn standardize(y: &[f64]) -> Vec<f64> {
        let (mean, std) = mean_std(y);
        // std == 0 → multiplying by 0 inside `affine_into` preserves NaN
        // (NaN * 0 = NaN) and zeros every finite position — the same as
        // the scalar `(v - mean) * 0.0` contract.
        let inv = if std == 0.0 { 0.0 } else { 1.0 / std };
        let mut out = vec![0.0; y.len()];
        affine_into(y, &mut out, mean, inv);
        out
    }

    pub(super) fn min_max_scale(y: &[f64]) -> Vec<f64> {
        let (lo, hi) = finite_extrema(y);
        let range = hi - lo;
        let inv = if range == 0.0 { 0.0 } else { 1.0 / range };
        let mut out = vec![0.0; y.len()];
        affine_into(y, &mut out, lo, inv);
        out
    }

    /// `(y − c) · k` per element — used by `StandardScaler` and
    /// `MinMaxScaler` for the forward direction.
    pub(crate) fn affine(y: &[f64], c: f64, k: f64) -> Vec<f64> {
        let mut out = vec![0.0; y.len()];
        affine_into(y, &mut out, c, k);
        out
    }

    /// `y · k + c` per element — used by the scaler `inverse_transform`
    /// methods to undo a previously-applied affine.
    pub(crate) fn mul_add(y: &[f64], k: f64, c: f64) -> Vec<f64> {
        let mut out = vec![0.0; y.len()];
        mul_add_into(y, &mut out, k, c);
        out
    }

    /// Fit-time mean + sample SD (ddof = 1) over the finite entries.
    /// Used by `StandardScaler::fit`. Returns `(mean, std)`; either may
    /// be `0.0` for degenerate inputs (empty / single finite value).
    pub(crate) fn mean_std(y: &[f64]) -> (f64, f64) {
        let (sum, cnt) = finite_sum_count(y);
        let mean = if cnt == 0 { 0.0 } else { sum / cnt as f64 };
        let std = if cnt < 2 {
            0.0
        } else {
            (finite_sum_sq(y, mean) / (cnt - 1) as f64).sqrt()
        };
        (mean, std)
    }

    /// Fit-time min + max over the finite entries. Returns `(0.0, 0.0)`
    /// when no finite value is present.
    pub(crate) fn finite_extrema(y: &[f64]) -> (f64, f64) {
        finite_min_max(y)
    }

    // ── Dispatch layer ──────────────────────────────────────────────────

    fn finite_sum_count(y: &[f64]) -> (f64, usize) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: the runtime check covers both AVX2 and FMA.
            return unsafe { x86::finite_sum_count_avx2(y) };
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        // SAFETY: the target enables NEON.
        return unsafe { arm::finite_sum_count_neon(y) };
        #[allow(unreachable_code)]
        scalar::finite_sum_count(y)
    }

    fn finite_sum_sq(y: &[f64], mean: f64) -> f64 {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: the runtime check covers both AVX2 and FMA.
            return unsafe { x86::finite_sum_sq_avx2(y, mean) };
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        // SAFETY: the target enables NEON.
        return unsafe { arm::finite_sum_sq_neon(y, mean) };
        #[allow(unreachable_code)]
        scalar::finite_sum_sq(y, mean)
    }

    fn finite_min_max(y: &[f64]) -> (f64, f64) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: the runtime check covers both AVX2 and FMA.
            return unsafe { x86::finite_min_max_avx2(y) };
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        // SAFETY: the target enables NEON.
        return unsafe { arm::finite_min_max_neon(y) };
        #[allow(unreachable_code)]
        scalar::finite_min_max(y)
    }

    fn affine_into(y: &[f64], out: &mut [f64], c: f64, k: f64) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: the runtime check covers both AVX2 and FMA.
            unsafe { x86::affine_into_avx2(y, out, c, k) };
            return;
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: the target enables NEON.
            unsafe { arm::affine_into_neon(y, out, c, k) };
            return;
        }
        #[allow(unreachable_code)]
        scalar::affine_into(y, out, c, k);
    }

    fn mul_add_into(y: &[f64], out: &mut [f64], k: f64, c: f64) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: the runtime check covers both AVX2 and FMA.
            unsafe { x86::mul_add_into_avx2(y, out, k, c) };
            return;
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: the target enables NEON.
            unsafe { arm::mul_add_into_neon(y, out, k, c) };
            return;
        }
        #[allow(unreachable_code)]
        scalar::mul_add_into(y, out, k, c);
    }

    // ── x86_64 feature detection (cached) ───────────────────────────────

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn has_avx2_fma() -> bool {
        use std::sync::OnceLock;
        static CACHED: OnceLock<bool> = OnceLock::new();
        *CACHED.get_or_init(|| {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        })
    }

    // ── x86_64 AVX2 + FMA kernels (4 f64 lanes) ─────────────────────────

    #[cfg(target_arch = "x86_64")]
    mod x86 {
        use core::arch::x86_64::*;

        const LANES: usize = size_of::<__m256d>() / size_of::<f64>();

        #[target_feature(enable = "avx")]
        fn abs_pd(v: __m256d) -> __m256d {
            // andnot(sign_mask, v) clears bit 63 of every lane.
            _mm256_andnot_pd(_mm256_set1_pd(-0.0_f64), v)
        }

        /// Lanewise finite mask: `abs(v) < +∞`. NaN propagates as false
        /// because any comparison with NaN under `_CMP_LT_OQ` is false.
        #[target_feature(enable = "avx")]
        fn finite_mask(v: __m256d) -> __m256d {
            _mm256_cmp_pd::<_CMP_LT_OQ>(abs_pd(v), _mm256_set1_pd(f64::INFINITY))
        }

        #[inline]
        #[target_feature(enable = "avx")]
        fn reduce_sum(v: __m256d) -> f64 {
            let hi = _mm256_extractf128_pd::<1>(v);
            let lo = _mm256_castpd256_pd128(v);
            let s = _mm_add_pd(lo, hi);
            let s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
            _mm_cvtsd_f64(s)
        }

        #[inline]
        #[target_feature(enable = "avx")]
        fn reduce_min(v: __m256d) -> f64 {
            let hi = _mm256_extractf128_pd::<1>(v);
            let lo = _mm256_castpd256_pd128(v);
            let m = _mm_min_pd(lo, hi);
            let m = _mm_min_sd(m, _mm_unpackhi_pd(m, m));
            _mm_cvtsd_f64(m)
        }

        #[inline]
        #[target_feature(enable = "avx")]
        fn reduce_max(v: __m256d) -> f64 {
            let hi = _mm256_extractf128_pd::<1>(v);
            let lo = _mm256_castpd256_pd128(v);
            let m = _mm_max_pd(lo, hi);
            let m = _mm_max_sd(m, _mm_unpackhi_pd(m, m));
            _mm_cvtsd_f64(m)
        }

        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn finite_sum_count_avx2(y: &[f64]) -> (f64, usize) {
            // SAFETY: each unaligned load reads exactly one full LANES array.
            // The scalar loop handles the remaining elements.
            unsafe {
                let zero = _mm256_setzero_pd();
                let one = _mm256_set1_pd(1.0);
                let mut sum_v = zero;
                let mut cnt_v = zero;

                let (chunks, tail) = y.as_chunks::<LANES>();
                for chunk in chunks {
                    let v = _mm256_loadu_pd(chunk.as_ptr());
                    let m = finite_mask(v);
                    sum_v = _mm256_add_pd(sum_v, _mm256_blendv_pd(zero, v, m));
                    cnt_v = _mm256_add_pd(cnt_v, _mm256_blendv_pd(zero, one, m));
                }

                let mut sum = reduce_sum(sum_v);
                let mut cnt = reduce_sum(cnt_v) as usize;
                for &v in tail {
                    if v.is_finite() {
                        sum += v;
                        cnt += 1;
                    }
                }
                (sum, cnt)
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn finite_sum_sq_avx2(y: &[f64], mean: f64) -> f64 {
            // SAFETY: each unaligned load reads exactly one full LANES array.
            // The scalar loop handles the remaining elements.
            unsafe {
                let mean_v = _mm256_set1_pd(mean);
                let zero = _mm256_setzero_pd();
                let mut acc = zero;

                let (chunks, tail) = y.as_chunks::<LANES>();
                for chunk in chunks {
                    let v = _mm256_loadu_pd(chunk.as_ptr());
                    let m = finite_mask(v);
                    let d = _mm256_sub_pd(v, mean_v);
                    let dd = _mm256_mul_pd(d, d);
                    acc = _mm256_add_pd(acc, _mm256_blendv_pd(zero, dd, m));
                }

                let mut s = reduce_sum(acc);
                for &v in tail {
                    if v.is_finite() {
                        let d = v - mean;
                        s += d * d;
                    }
                }
                s
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn finite_min_max_avx2(y: &[f64]) -> (f64, f64) {
            // SAFETY: each unaligned load reads exactly one full LANES array.
            // The scalar loop handles the remaining elements.
            unsafe {
                let pos_inf = _mm256_set1_pd(f64::INFINITY);
                let neg_inf = _mm256_set1_pd(f64::NEG_INFINITY);
                let mut lo_v = pos_inf;
                let mut hi_v = neg_inf;

                let (chunks, tail) = y.as_chunks::<LANES>();
                for chunk in chunks {
                    let v = _mm256_loadu_pd(chunk.as_ptr());
                    let m = finite_mask(v);
                    // Non-finite lanes become the losing sentinel before each
                    // reduce so they can't poison the min/max.
                    lo_v = _mm256_min_pd(lo_v, _mm256_blendv_pd(pos_inf, v, m));
                    hi_v = _mm256_max_pd(hi_v, _mm256_blendv_pd(neg_inf, v, m));
                }

                let mut lo = reduce_min(lo_v);
                let mut hi = reduce_max(hi_v);
                for &v in tail {
                    if v.is_finite() {
                        if v < lo {
                            lo = v;
                        }
                        if v > hi {
                            hi = v;
                        }
                    }
                }
                // No finite value at all → collapse to (0, 0).
                if lo == f64::INFINITY && hi == f64::NEG_INFINITY {
                    (0.0, 0.0)
                } else {
                    (lo, hi)
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn affine_into_avx2(y: &[f64], out: &mut [f64], c: f64, k: f64) {
            // SAFETY: zipped full arrays provide LANES readable and writable
            // elements. The exclusive output borrow prevents aliasing.
            unsafe {
                let c_v = _mm256_set1_pd(c);
                let k_v = _mm256_set1_pd(k);

                let (inputs, y_tail) = y.as_chunks::<LANES>();
                let (outputs, o_tail) = out.as_chunks_mut::<LANES>();
                for (yc, oc) in inputs.iter().zip(outputs) {
                    let v = _mm256_loadu_pd(yc.as_ptr());
                    let r = _mm256_mul_pd(_mm256_sub_pd(v, c_v), k_v);
                    _mm256_storeu_pd(oc.as_mut_ptr(), r);
                }
                for (yv, ov) in y_tail.iter().zip(o_tail.iter_mut()) {
                    *ov = (*yv - c) * k;
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn mul_add_into_avx2(y: &[f64], out: &mut [f64], k: f64, c: f64) {
            // SAFETY: zipped full arrays provide LANES readable and writable
            // elements. The exclusive output borrow prevents aliasing.
            unsafe {
                let c_v = _mm256_set1_pd(c);
                let k_v = _mm256_set1_pd(k);

                let (inputs, y_tail) = y.as_chunks::<LANES>();
                let (outputs, o_tail) = out.as_chunks_mut::<LANES>();
                for (yc, oc) in inputs.iter().zip(outputs) {
                    let v = _mm256_loadu_pd(yc.as_ptr());
                    // y * k + c — one fused multiply-add per chunk.
                    let r = _mm256_fmadd_pd(v, k_v, c_v);
                    _mm256_storeu_pd(oc.as_mut_ptr(), r);
                }
                for (yv, ov) in y_tail.iter().zip(o_tail.iter_mut()) {
                    *ov = *yv * k + c;
                }
            }
        }
    }

    // ── aarch64 NEON kernels (2 f64 lanes) ──────────────────────────────

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    mod arm {
        use core::arch::aarch64::*;

        const LANES: usize = size_of::<float64x2_t>() / size_of::<f64>();

        #[target_feature(enable = "neon")]
        fn finite_mask(v: float64x2_t) -> uint64x2_t {
            vcltq_f64(vabsq_f64(v), vdupq_n_f64(f64::INFINITY))
        }

        #[target_feature(enable = "neon")]
        pub(super) unsafe fn finite_sum_count_neon(y: &[f64]) -> (f64, usize) {
            // SAFETY: each unaligned load reads exactly one full LANES array.
            // The scalar loop handles the remaining elements.
            unsafe {
                let zero = vdupq_n_f64(0.0);
                let one = vdupq_n_f64(1.0);
                let mut sum_v = zero;
                let mut cnt_v = zero;

                let (chunks, tail) = y.as_chunks::<LANES>();
                for chunk in chunks {
                    let v = vld1q_f64(chunk.as_ptr());
                    let m = finite_mask(v);
                    sum_v = vaddq_f64(sum_v, vbslq_f64(m, v, zero));
                    cnt_v = vaddq_f64(cnt_v, vbslq_f64(m, one, zero));
                }

                let mut sum = vaddvq_f64(sum_v);
                let mut cnt = vaddvq_f64(cnt_v) as usize;
                for &v in tail {
                    if v.is_finite() {
                        sum += v;
                        cnt += 1;
                    }
                }
                (sum, cnt)
            }
        }

        #[target_feature(enable = "neon")]
        pub(super) unsafe fn finite_sum_sq_neon(y: &[f64], mean: f64) -> f64 {
            // SAFETY: each unaligned load reads exactly one full LANES array.
            // The scalar loop handles the remaining elements.
            unsafe {
                let mean_v = vdupq_n_f64(mean);
                let zero = vdupq_n_f64(0.0);
                let mut acc = zero;

                let (chunks, tail) = y.as_chunks::<LANES>();
                for chunk in chunks {
                    let v = vld1q_f64(chunk.as_ptr());
                    let m = finite_mask(v);
                    let d = vsubq_f64(v, mean_v);
                    let dd = vmulq_f64(d, d);
                    acc = vaddq_f64(acc, vbslq_f64(m, dd, zero));
                }

                let mut s = vaddvq_f64(acc);
                for &v in tail {
                    if v.is_finite() {
                        let d = v - mean;
                        s += d * d;
                    }
                }
                s
            }
        }

        #[target_feature(enable = "neon")]
        pub(super) unsafe fn finite_min_max_neon(y: &[f64]) -> (f64, f64) {
            // SAFETY: each unaligned load reads exactly one full LANES array.
            // The scalar loop handles the remaining elements.
            unsafe {
                let pos_inf = vdupq_n_f64(f64::INFINITY);
                let neg_inf = vdupq_n_f64(f64::NEG_INFINITY);
                let mut lo_v = pos_inf;
                let mut hi_v = neg_inf;

                let (chunks, tail) = y.as_chunks::<LANES>();
                for chunk in chunks {
                    let v = vld1q_f64(chunk.as_ptr());
                    let m = finite_mask(v);
                    lo_v = vminq_f64(lo_v, vbslq_f64(m, v, pos_inf));
                    hi_v = vmaxq_f64(hi_v, vbslq_f64(m, v, neg_inf));
                }

                let mut lo = vminvq_f64(lo_v);
                let mut hi = vmaxvq_f64(hi_v);
                for &v in tail {
                    if v.is_finite() {
                        if v < lo {
                            lo = v;
                        }
                        if v > hi {
                            hi = v;
                        }
                    }
                }
                if lo == f64::INFINITY && hi == f64::NEG_INFINITY {
                    (0.0, 0.0)
                } else {
                    (lo, hi)
                }
            }
        }

        #[target_feature(enable = "neon")]
        pub(super) unsafe fn affine_into_neon(y: &[f64], out: &mut [f64], c: f64, k: f64) {
            // SAFETY: zipped full arrays provide LANES readable and writable
            // elements. The exclusive output borrow prevents aliasing.
            unsafe {
                let c_v = vdupq_n_f64(c);
                let k_v = vdupq_n_f64(k);

                let (inputs, y_tail) = y.as_chunks::<LANES>();
                let (outputs, o_tail) = out.as_chunks_mut::<LANES>();
                for (yc, oc) in inputs.iter().zip(outputs) {
                    let v = vld1q_f64(yc.as_ptr());
                    let r = vmulq_f64(vsubq_f64(v, c_v), k_v);
                    vst1q_f64(oc.as_mut_ptr(), r);
                }
                for (yv, ov) in y_tail.iter().zip(o_tail.iter_mut()) {
                    *ov = (*yv - c) * k;
                }
            }
        }

        #[target_feature(enable = "neon")]
        pub(super) unsafe fn mul_add_into_neon(y: &[f64], out: &mut [f64], k: f64, c: f64) {
            // SAFETY: zipped full arrays provide LANES readable and writable
            // elements. The exclusive output borrow prevents aliasing.
            unsafe {
                let c_v = vdupq_n_f64(c);
                let k_v = vdupq_n_f64(k);

                let (inputs, y_tail) = y.as_chunks::<LANES>();
                let (outputs, o_tail) = out.as_chunks_mut::<LANES>();
                for (yc, oc) in inputs.iter().zip(outputs) {
                    let v = vld1q_f64(yc.as_ptr());
                    // vfmaq_f64(a, b, c) = a + b*c — i.e. addend, factor_a, factor_b.
                    let r = vfmaq_f64(c_v, v, k_v);
                    vst1q_f64(oc.as_mut_ptr(), r);
                }
                for (yv, ov) in y_tail.iter().zip(o_tail.iter_mut()) {
                    *ov = *yv * k + c;
                }
            }
        }
    }

    // ── Scalar fallback ─────────────────────────────────────────────────

    mod scalar {
        pub(super) fn finite_sum_count(y: &[f64]) -> (f64, usize) {
            let mut sum = 0.0;
            let mut cnt = 0;
            for &v in y {
                if v.is_finite() {
                    sum += v;
                    cnt += 1;
                }
            }
            (sum, cnt)
        }

        pub(super) fn finite_sum_sq(y: &[f64], mean: f64) -> f64 {
            let mut s = 0.0;
            for &v in y {
                if v.is_finite() {
                    let d = v - mean;
                    s += d * d;
                }
            }
            s
        }

        pub(super) fn finite_min_max(y: &[f64]) -> (f64, f64) {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &v in y {
                if v.is_finite() {
                    if v < lo {
                        lo = v;
                    }
                    if v > hi {
                        hi = v;
                    }
                }
            }
            if lo == f64::INFINITY && hi == f64::NEG_INFINITY {
                (0.0, 0.0)
            } else {
                (lo, hi)
            }
        }

        pub(super) fn affine_into(y: &[f64], out: &mut [f64], c: f64, k: f64) {
            for (yv, ov) in y.iter().zip(out.iter_mut()) {
                *ov = (*yv - c) * k;
            }
        }

        pub(super) fn mul_add_into(y: &[f64], out: &mut [f64], k: f64, c: f64) {
            for (yv, ov) in y.iter().zip(out.iter_mut()) {
                *ov = *yv * k + c;
            }
        }
    }
    #[test]
    fn simd_offset_slices_preserve_guards_and_skip_nonfinite_values() {
        for offset in 0..4 {
            for n in 0..=17 {
                let data: Vec<_> = (0..offset + n).map(|i| i as f64 - 7.0).collect();
                let y = &data[offset..];
                let mut buf = vec![-999.0; offset + n + 1];
                let mut expected = buf.clone();
                let range = offset..offset + n;
                affine_into(y, &mut buf[range.clone()], 3.0, 2.0);
                scalar::affine_into(y, &mut expected[range.clone()], 3.0, 2.0);
                assert_eq!(buf, expected);
                mul_add_into(y, &mut buf[range.clone()], 2.0, 3.0);
                scalar::mul_add_into(y, &mut expected[range], 2.0, 3.0);
                assert_eq!(buf, expected);

                let mut mixed = data;
                for (i, v) in mixed[offset..].iter_mut().enumerate() {
                    *v = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, *v][(i + offset) % 4];
                }
                let values = &mixed[offset..];
                assert_eq!(finite_sum_count(values), scalar::finite_sum_count(values));
                assert_eq!(finite_min_max(values), scalar::finite_min_max(values));
                assert_eq!(
                    finite_sum_sq(values, 0.5),
                    scalar::finite_sum_sq(values, 0.5)
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use proptest::prelude::*;

    #[test]
    fn center_subtracts_mean() {
        let out = center(&[1.0, 2.0, 3.0]);
        assert_eq!(out, vec![-1.0, 0.0, 1.0]);
    }

    #[test]
    fn center_empty() {
        assert_eq!(center(&[]), Vec::<f64>::new());
    }

    #[test]
    fn center_propagates_nan() {
        let out = center(&[1.0, f64::NAN, 3.0]);
        // mean over finite = 2.0
        assert_relative_eq!(out[0], -1.0);
        assert!(out[1].is_nan());
        assert_relative_eq!(out[2], 1.0);
    }

    #[test]
    fn standardize_unit_variance() {
        let out = standardize(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        // mean=3, std=sqrt(2.5)
        let s = (2.5_f64).sqrt();
        assert_relative_eq!(out[0], -2.0 / s, max_relative = 1e-12);
        assert_relative_eq!(out[4], 2.0 / s, max_relative = 1e-12);
    }

    #[test]
    fn standardize_constant_returns_zeros() {
        assert_eq!(standardize(&[4.0, 4.0, 4.0]), vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn min_max_scale_basic() {
        let out = min_max_scale(&[0.0, 5.0, 10.0]);
        assert_eq!(out, vec![0.0, 0.5, 1.0]);
    }

    #[test]
    fn min_max_scale_constant() {
        assert_eq!(min_max_scale(&[7.0, 7.0]), vec![0.0, 0.0]);
    }

    // --- SIMD vs. scalar parity ---
    //
    // The public functions go through `core::arch` SIMD; the private
    // `scalar` module is the oracle. Outputs must agree to ~1e-12 on a
    // mixed-size input that crosses the SIMD lane boundary and includes
    // NaN.

    fn parity_check(scalar_out: &[f64], simd_out: &[f64], ctx: &str) {
        assert_eq!(scalar_out.len(), simd_out.len(), "{ctx}: length mismatch");
        for (i, (a, b)) in scalar_out.iter().zip(simd_out.iter()).enumerate() {
            if a.is_nan() {
                assert!(b.is_nan(), "{ctx}[{i}]: scalar NaN but simd {b}");
            } else {
                assert!(
                    (a - b).abs() < 1e-12,
                    "{ctx}[{i}]: scalar {a}, simd {b}, |Δ| = {}",
                    (a - b).abs()
                );
            }
        }
    }

    proptest! {
        #[test]
        fn simd_scaling_matches_scalar(
            y in prop::collection::vec(
                prop_oneof![9 => -100.0f64..100.0, 1 => Just(f64::NAN)],
                0..=129,
            )
        ) {
            parity_check(&super::scalar::center(&y), &center(&y), "center");
            parity_check(&super::scalar::standardize(&y), &standardize(&y), "standardize");
            parity_check(&super::scalar::min_max_scale(&y), &min_max_scale(&y), "min_max");
        }
    }

    fn make_fixture() -> Vec<f64> {
        // length 11 — guarantees a remainder past any 2/4/8-lane SIMD chunk
        vec![
            1.0,
            -2.5,
            3.25,
            f64::NAN,
            5.5,
            0.0,
            -7.125,
            8.75,
            f64::NAN,
            11.5,
            -3.0,
        ]
    }

    #[test]
    fn simd_center_matches_scalar() {
        let y = make_fixture();
        parity_check(&super::scalar::center(&y), &center(&y), "center");
    }

    #[test]
    fn simd_standardize_matches_scalar() {
        let y = make_fixture();
        parity_check(
            &super::scalar::standardize(&y),
            &standardize(&y),
            "standardize",
        );

        // Constant path: SIMD must also collapse to zeros.
        let constant = vec![4.2; 9];
        parity_check(
            &super::scalar::standardize(&constant),
            &standardize(&constant),
            "standardize constant",
        );
    }

    #[test]
    fn simd_min_max_matches_scalar() {
        let y = make_fixture();
        parity_check(
            &super::scalar::min_max_scale(&y),
            &min_max_scale(&y),
            "min_max",
        );
    }

    #[test]
    fn simd_handles_empty_and_short_inputs() {
        assert!(center(&[]).is_empty());
        assert!(standardize(&[]).is_empty());
        assert!(min_max_scale(&[]).is_empty());

        let y = vec![1.0, 2.0, 3.0];
        parity_check(&super::scalar::center(&y), &center(&y), "short center");
        parity_check(
            &super::scalar::standardize(&y),
            &standardize(&y),
            "short standardize",
        );
        parity_check(
            &super::scalar::min_max_scale(&y),
            &min_max_scale(&y),
            "short min_max",
        );
    }
}
