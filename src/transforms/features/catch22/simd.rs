//! Vector kernels for the loops that dominate catch22.
//!
//! Three reductions carry most of the cost of a panel: the cubed and counted
//! first differences, and the straight-line fit and residual of every window
//! in the two fluctuation analyses. A plain loop over any of them is held
//! back by one chain of additions, each waiting on the one before.
//!
//! Every kernel here splits its sum across [`LANES`] independent partial
//! sums: element `i` goes to lane `i % LANES`, the lanes are combined as
//! `(l0 + l2) + (l1 + l3)`, and elements past the last full block are added
//! one at a time. That order is the definition of the result, not a detail
//! of one backend, so every backend returns the same bits:
//!
//!   x86_64 with AVX2 + FMA → the lanes fill one 256-bit register.
//!   aarch64 with NEON      → NEON, two 128-bit registers.
//!   elsewhere              → the [`portable`] code, as written.
//!
//! No backend fuses a multiply into an add, so a series gives the same
//! features on every machine. The tests compare each backend with
//! [`portable`] exactly, and [`portable`] with a plain sequential loop to
//! within rounding.

/// Independent partial sums per kernel.
pub(crate) const LANES: usize = 4;

/// Sum of cubed first differences of `x`, and how many of those differences
/// exceed `jump` in size.
pub(crate) fn diff_cubes_and_jumps(x: &[f64], jump: f64) -> (f64, usize) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: feature gate verified at runtime.
        return unsafe { x86::diff_cubes_and_jumps(x, jump) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: This branch is compiled only with NEON enabled.
    return unsafe { arm::diff_cubes_and_jumps(x, jump) };
    #[allow(unreachable_code)]
    portable::diff_cubes_and_jumps(x, jump)
}

/// `(Σ y[k], Σ (k + 1)·y[k])`: the two sums a straight-line fit of `y`
/// against the positions `1, 2, …` needs.
pub(crate) fn ramp_sums(y: &[f64]) -> (f64, f64) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: feature gate verified at runtime.
        return unsafe { x86::ramp_sums(y) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: This branch is compiled only with NEON enabled.
    return unsafe { arm::ramp_sums(y) };
    #[allow(unreachable_code)]
    portable::ramp_sums(y)
}

/// Smallest and largest residual of `y` about the line
/// `slope·(k + 1) + intercept`. NaN residuals are skipped, and a slice with
/// no usable residual gives `(∞, −∞)`.
pub(crate) fn detrended_range(y: &[f64], slope: f64, intercept: f64) -> (f64, f64) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: feature gate verified at runtime.
        return unsafe { x86::detrended_range(y, slope, intercept) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: This branch is compiled only with NEON enabled.
    return unsafe { arm::detrended_range(y, slope, intercept) };
    #[allow(unreachable_code)]
    portable::detrended_range(y, slope, intercept)
}

/// Sum of squared residuals of `y` about the line
/// `slope·(k + 1) + intercept`.
pub(crate) fn detrended_energy(y: &[f64], slope: f64, intercept: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: feature gate verified at runtime.
        return unsafe { x86::detrended_energy(y, slope, intercept) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: This branch is compiled only with NEON enabled.
    return unsafe { arm::detrended_energy(y, slope, intercept) };
    #[allow(unreachable_code)]
    portable::detrended_energy(y, slope, intercept)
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

/// The reference implementation, and the fallback where no vector backend
/// applies. Written lane by lane so the compiler can keep the four partial
/// sums in registers, and so the other backends have an order to match.
#[cfg_attr(
    all(target_arch = "aarch64", target_feature = "neon"),
    allow(dead_code)
)]
pub(crate) mod portable {
    use super::LANES;

    #[inline(always)]
    fn reduce(l: [f64; LANES]) -> f64 {
        (l[0] + l[2]) + (l[1] + l[3])
    }

    #[inline(always)]
    pub(crate) fn diff_cubes_and_jumps(x: &[f64], jump: f64) -> (f64, usize) {
        if x.len() < 2 {
            return (0.0, 0);
        }
        let (lead, trail) = (&x[1..], &x[..x.len() - 1]);
        let mut cubes = [0.0f64; LANES];
        let mut jumps = [0usize; LANES];
        let (a, a_rest) = lead.as_chunks::<LANES>();
        let (b, b_rest) = trail.as_chunks::<LANES>();
        for (a, b) in a.iter().zip(b) {
            for lane in 0..LANES {
                let d = a[lane] - b[lane];
                cubes[lane] += d * d * d;
                jumps[lane] += usize::from(d.abs() > jump);
            }
        }
        let mut sum = reduce(cubes);
        let mut count: usize = jumps.iter().sum();
        for (a, b) in a_rest.iter().zip(b_rest) {
            let d = a - b;
            sum += d * d * d;
            count += usize::from(d.abs() > jump);
        }
        (sum, count)
    }

    #[inline(always)]
    pub(crate) fn ramp_sums(y: &[f64]) -> (f64, f64) {
        let mut plain = [0.0f64; LANES];
        let mut ramped = [0.0f64; LANES];
        let (blocks, rest) = y.as_chunks::<LANES>();
        let mut position = 1.0f64;
        for block in blocks {
            for lane in 0..LANES {
                plain[lane] += block[lane];
                ramped[lane] += (position + lane as f64) * block[lane];
            }
            position += LANES as f64;
        }
        let (mut sum, mut ramp) = (reduce(plain), reduce(ramped));
        for &v in rest {
            sum += v;
            ramp += position * v;
            position += 1.0;
        }
        (sum, ramp)
    }

    #[inline(always)]
    pub(crate) fn detrended_range(y: &[f64], slope: f64, intercept: f64) -> (f64, f64) {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut position = 1.0f64;
        for &v in y {
            let r = v - (slope * position + intercept);
            if r < lo {
                lo = r;
            }
            if r > hi {
                hi = r;
            }
            position += 1.0;
        }
        (lo, hi)
    }

    #[inline(always)]
    pub(crate) fn detrended_energy(y: &[f64], slope: f64, intercept: f64) -> f64 {
        let mut energy = [0.0f64; LANES];
        let (blocks, rest) = y.as_chunks::<LANES>();
        let mut position = 1.0f64;
        for block in blocks {
            for lane in 0..LANES {
                let r = block[lane] - (slope * (position + lane as f64) + intercept);
                energy[lane] += r * r;
            }
            position += LANES as f64;
        }
        let mut sum = reduce(energy);
        for &v in rest {
            let r = v - (slope * position + intercept);
            sum += r * r;
            position += 1.0;
        }
        sum
    }
}

/// AVX2 + FMA. The lane code in [`portable`] is compiled again with the
/// wider registers switched on, which lets each group of four lanes fill one
/// 256-bit register. Rust never contracts `a * b + c` on its own, so the
/// arithmetic, and with it every result, stays the same as [`portable`].
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::portable;

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn diff_cubes_and_jumps(x: &[f64], jump: f64) -> (f64, usize) {
        portable::diff_cubes_and_jumps(x, jump)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn ramp_sums(y: &[f64]) -> (f64, f64) {
        portable::ramp_sums(y)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn detrended_range(y: &[f64], slope: f64, intercept: f64) -> (f64, f64) {
        portable::detrended_range(y, slope, intercept)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn detrended_energy(y: &[f64], slope: f64, intercept: f64) -> f64 {
        portable::detrended_energy(y, slope, intercept)
    }
}

/// NEON, two f64 lanes per register and two registers per kernel.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod arm {
    use super::LANES;
    use core::arch::aarch64::*;

    const _: () = assert!(LANES == 4);

    /// `(l0 + l2) + (l1 + l3)` for lanes held as `even = [l0, l1]` and
    /// `odd = [l2, l3]`.
    #[target_feature(enable = "neon")]
    fn reduce(even: float64x2_t, odd: float64x2_t) -> f64 {
        vaddvq_f64(vaddq_f64(even, odd))
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn diff_cubes_and_jumps(x: &[f64], jump: f64) -> (f64, usize) {
        // SAFETY: both shifted slices are split into four-element arrays.
        // Each pair of loads reads lanes 0..2 and 2..4 of one array.
        unsafe {
            if x.len() < 2 {
                return (0.0, 0);
            }
            let (lead, trail) = (&x[1..], &x[..x.len() - 1]);
            let jump_v = vdupq_n_f64(jump);
            let (mut cubes0, mut cubes1) = (vdupq_n_f64(0.0), vdupq_n_f64(0.0));
            let (mut jumps0, mut jumps1) = (vdupq_n_u64(0), vdupq_n_u64(0));
            let (a, a_rest) = lead.as_chunks::<LANES>();
            let (b, b_rest) = trail.as_chunks::<LANES>();
            for (a, b) in a.iter().zip(b) {
                let d0 = vsubq_f64(vld1q_f64(a.as_ptr()), vld1q_f64(b.as_ptr()));
                let d1 = vsubq_f64(vld1q_f64(a.as_ptr().add(2)), vld1q_f64(b.as_ptr().add(2)));
                cubes0 = vaddq_f64(cubes0, vmulq_f64(vmulq_f64(d0, d0), d0));
                cubes1 = vaddq_f64(cubes1, vmulq_f64(vmulq_f64(d1, d1), d1));
                // A true comparison is all ones, which is −1: subtract to count.
                jumps0 = vsubq_u64(jumps0, vcgtq_f64(vabsq_f64(d0), jump_v));
                jumps1 = vsubq_u64(jumps1, vcgtq_f64(vabsq_f64(d1), jump_v));
            }
            let mut sum = reduce(cubes0, cubes1);
            let mut count = vaddvq_u64(vaddq_u64(jumps0, jumps1)) as usize;
            for (a, b) in a_rest.iter().zip(b_rest) {
                let d = a - b;
                sum += d * d * d;
                count += usize::from(d.abs() > jump);
            }
            (sum, count)
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn ramp_sums(y: &[f64]) -> (f64, f64) {
        // SAFETY: the ramp and each full input block contain four f64s.
        // Two unaligned loads at offsets 0 and 2 cover exactly those values.
        unsafe {
            let (mut plain0, mut plain1) = (vdupq_n_f64(0.0), vdupq_n_f64(0.0));
            let (mut ramped0, mut ramped1) = (vdupq_n_f64(0.0), vdupq_n_f64(0.0));
            let ramp: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
            let mut position0 = vld1q_f64(ramp.as_ptr());
            let mut position1 = vld1q_f64(ramp.as_ptr().add(2));
            let step = vdupq_n_f64(LANES as f64);
            let (blocks, rest) = y.as_chunks::<LANES>();
            for block in blocks {
                let v0 = vld1q_f64(block.as_ptr());
                let v1 = vld1q_f64(block.as_ptr().add(2));
                plain0 = vaddq_f64(plain0, v0);
                plain1 = vaddq_f64(plain1, v1);
                ramped0 = vaddq_f64(ramped0, vmulq_f64(position0, v0));
                ramped1 = vaddq_f64(ramped1, vmulq_f64(position1, v1));
                position0 = vaddq_f64(position0, step);
                position1 = vaddq_f64(position1, step);
            }
            let (mut sum, mut ramp) = (reduce(plain0, plain1), reduce(ramped0, ramped1));
            let mut position = vgetq_lane_f64::<0>(position0);
            for &v in rest {
                sum += v;
                ramp += position * v;
                position += 1.0;
            }
            (sum, ramp)
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn detrended_range(y: &[f64], slope: f64, intercept: f64) -> (f64, f64) {
        // SAFETY: the ramp and each full input block contain four f64s.
        // Two unaligned loads at offsets 0 and 2 cover exactly those values.
        unsafe {
            let (slope_v, intercept_v) = (vdupq_n_f64(slope), vdupq_n_f64(intercept));
            let (mut lo0, mut lo1) = (vdupq_n_f64(f64::INFINITY), vdupq_n_f64(f64::INFINITY));
            let (mut hi0, mut hi1) = (
                vdupq_n_f64(f64::NEG_INFINITY),
                vdupq_n_f64(f64::NEG_INFINITY),
            );
            let ramp: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
            let mut position0 = vld1q_f64(ramp.as_ptr());
            let mut position1 = vld1q_f64(ramp.as_ptr().add(2));
            let step = vdupq_n_f64(LANES as f64);
            let (blocks, rest) = y.as_chunks::<LANES>();
            for block in blocks {
                let fit0 = vaddq_f64(vmulq_f64(slope_v, position0), intercept_v);
                let fit1 = vaddq_f64(vmulq_f64(slope_v, position1), intercept_v);
                let r0 = vsubq_f64(vld1q_f64(block.as_ptr()), fit0);
                let r1 = vsubq_f64(vld1q_f64(block.as_ptr().add(2)), fit1);
                // The "number" forms return the other operand when one is NaN,
                // which is what the scalar `if r < lo` does.
                lo0 = vminnmq_f64(lo0, r0);
                lo1 = vminnmq_f64(lo1, r1);
                hi0 = vmaxnmq_f64(hi0, r0);
                hi1 = vmaxnmq_f64(hi1, r1);
                position0 = vaddq_f64(position0, step);
                position1 = vaddq_f64(position1, step);
            }
            let mut lo = vminnmvq_f64(vminnmq_f64(lo0, lo1));
            let mut hi = vmaxnmvq_f64(vmaxnmq_f64(hi0, hi1));
            let mut position = vgetq_lane_f64::<0>(position0);
            for &v in rest {
                let r = v - (slope * position + intercept);
                if r < lo {
                    lo = r;
                }
                if r > hi {
                    hi = r;
                }
                position += 1.0;
            }
            (lo, hi)
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn detrended_energy(y: &[f64], slope: f64, intercept: f64) -> f64 {
        // SAFETY: the ramp and each full input block contain four f64s.
        // Two unaligned loads at offsets 0 and 2 cover exactly those values.
        unsafe {
            let (slope_v, intercept_v) = (vdupq_n_f64(slope), vdupq_n_f64(intercept));
            let (mut energy0, mut energy1) = (vdupq_n_f64(0.0), vdupq_n_f64(0.0));
            let ramp: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
            let mut position0 = vld1q_f64(ramp.as_ptr());
            let mut position1 = vld1q_f64(ramp.as_ptr().add(2));
            let step = vdupq_n_f64(LANES as f64);
            let (blocks, rest) = y.as_chunks::<LANES>();
            for block in blocks {
                let fit0 = vaddq_f64(vmulq_f64(slope_v, position0), intercept_v);
                let fit1 = vaddq_f64(vmulq_f64(slope_v, position1), intercept_v);
                let r0 = vsubq_f64(vld1q_f64(block.as_ptr()), fit0);
                let r1 = vsubq_f64(vld1q_f64(block.as_ptr().add(2)), fit1);
                energy0 = vaddq_f64(energy0, vmulq_f64(r0, r0));
                energy1 = vaddq_f64(energy1, vmulq_f64(r1, r1));
                position0 = vaddq_f64(position0, step);
                position1 = vaddq_f64(position1, step);
            }
            let mut sum = reduce(energy0, energy1);
            let mut position = vgetq_lane_f64::<0>(position0);
            for &v in rest {
                let r = v - (slope * position + intercept);
                sum += r * r;
                position += 1.0;
            }
            sum
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plain sequential loops: what the kernels compute, in the simplest
    /// order.
    mod sequential {
        pub(super) fn diff_cubes_and_jumps(x: &[f64], jump: f64) -> (f64, usize) {
            let diffs = x.windows(2).map(|w| w[1] - w[0]);
            (
                diffs.clone().map(|d| d * d * d).sum(),
                diffs.filter(|d| d.abs() > jump).count(),
            )
        }

        pub(super) fn ramp_sums(y: &[f64]) -> (f64, f64) {
            (
                y.iter().sum(),
                y.iter().enumerate().map(|(k, v)| (k + 1) as f64 * v).sum(),
            )
        }

        fn residuals(y: &[f64], slope: f64, intercept: f64) -> impl Iterator<Item = f64> + '_ {
            y.iter()
                .enumerate()
                .map(move |(k, v)| v - (slope * (k + 1) as f64 + intercept))
        }

        pub(super) fn detrended_range(y: &[f64], slope: f64, intercept: f64) -> (f64, f64) {
            residuals(y, slope, intercept)
                .filter(|r| !r.is_nan())
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), r| {
                    (lo.min(r), hi.max(r))
                })
        }

        pub(super) fn detrended_energy(y: &[f64], slope: f64, intercept: f64) -> f64 {
            residuals(y, slope, intercept).map(|r| r * r).sum()
        }
    }

    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
            })
            .collect()
    }

    fn bits(v: f64) -> u64 {
        v.to_bits()
    }

    #[track_caller]
    fn close(a: f64, b: f64, scale: f64) {
        assert!(
            (a - b).abs() <= 1e-12 * scale.max(1.0),
            "{a} and {b} differ by more than rounding"
        );
    }

    /// Lengths either side of every block boundary, plus a few long ones.
    const LENGTHS: [usize; 18] = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17, 64, 255, 1_001,
    ];

    #[test]
    fn dispatched_kernels_match_the_portable_lanes_exactly() {
        for &n in &LENGTHS {
            let y = noise(n, n as u64 + 3);
            let (slope, intercept) = (0.037, -0.4);

            let (a, b) = (
                diff_cubes_and_jumps(&y, 0.04),
                portable::diff_cubes_and_jumps(&y, 0.04),
            );
            assert_eq!((bits(a.0), a.1), (bits(b.0), b.1), "diffs, n = {n}");

            let (a, b) = (ramp_sums(&y), portable::ramp_sums(&y));
            assert_eq!(
                (bits(a.0), bits(a.1)),
                (bits(b.0), bits(b.1)),
                "ramp, n = {n}"
            );

            // Extremes may differ in the sign of a zero, never in value.
            assert_eq!(
                detrended_range(&y, slope, intercept),
                portable::detrended_range(&y, slope, intercept),
                "range, n = {n}"
            );

            let (a, b) = (
                detrended_energy(&y, slope, intercept),
                portable::detrended_energy(&y, slope, intercept),
            );
            assert_eq!(bits(a), bits(b), "energy, n = {n}");
        }
    }

    #[test]
    fn kernels_match_sequential_loops_to_rounding() {
        for &n in &LENGTHS {
            let y = noise(n, 7 * n as u64 + 1);
            let (slope, intercept) = (-0.21, 0.6);
            let size = n.max(1) as f64;

            let (got, want) = (
                diff_cubes_and_jumps(&y, 0.04),
                sequential::diff_cubes_and_jumps(&y, 0.04),
            );
            close(got.0, want.0, size);
            assert_eq!(got.1, want.1, "jump count, n = {n}");

            let (got, want) = (ramp_sums(&y), sequential::ramp_sums(&y));
            close(got.0, want.0, size);
            close(got.1, want.1, size * size);

            // Extremes involve no summation, so they match exactly.
            assert_eq!(
                detrended_range(&y, slope, intercept),
                sequential::detrended_range(&y, slope, intercept),
                "range, n = {n}"
            );

            close(
                detrended_energy(&y, slope, intercept),
                sequential::detrended_energy(&y, slope, intercept),
                size * size * size,
            );
        }
    }

    #[test]
    fn range_skips_nan_and_reports_empty_as_inverted() {
        assert_eq!(
            detrended_range(&[], 1.0, 0.0),
            (f64::INFINITY, f64::NEG_INFINITY)
        );
        for n in [1usize, 2, 4, 5, 9] {
            let all_nan = vec![f64::NAN; n];
            assert_eq!(
                detrended_range(&all_nan, 0.0, 0.0),
                (f64::INFINITY, f64::NEG_INFINITY),
                "n = {n}"
            );
        }
        // One NaN among numbers is ignored wherever it falls in a block.
        for hole in 0..9 {
            let mut y = noise(9, 11);
            y[hole] = f64::NAN;
            let got = detrended_range(&y, 0.0, 0.0);
            assert_eq!(
                got,
                sequential::detrended_range(&y, 0.0, 0.0),
                "hole {hole}"
            );
            assert_eq!(got, portable::detrended_range(&y, 0.0, 0.0), "hole {hole}");
        }
    }

    #[test]
    fn sums_propagate_nan() {
        for hole in 0..9 {
            let mut y = noise(9, 5);
            y[hole] = f64::NAN;
            assert!(diff_cubes_and_jumps(&y, 0.04).0.is_nan());
            assert!(ramp_sums(&y).0.is_nan() && ramp_sums(&y).1.is_nan());
            assert!(detrended_energy(&y, 0.1, 0.2).is_nan());
        }
    }

    #[test]
    fn jump_count_is_strict_and_two_sided() {
        let x = [0.0, 0.04, 0.0, 0.05, 0.0, -0.5, -0.5, 0.0];
        // Differences: 0.04, −0.04, 0.05, −0.05, −0.5, 0, 0.5.
        assert_eq!(diff_cubes_and_jumps(&x, 0.04).1, 4);
        assert_eq!(portable::diff_cubes_and_jumps(&x, 0.04).1, 4);
    }
}
