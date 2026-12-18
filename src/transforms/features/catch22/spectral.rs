//! The power spectrum of a series, and the two things read from it: the
//! autocorrelation and the Welch summaries.
//!
//! The autocorrelation of a series is the inverse transform of its power
//! spectrum, provided the series is zero-padded to at least twice its length
//! so that lags do not wrap around. A Welch spectrum with one rectangular
//! segment is the same power spectrum at half the resolution, which is every
//! second bin. One forward transform therefore serves both.

use realfft::RealFftPlanner;
use realfft::num_complex::Complex;
use std::f64::consts::TAU;

/// FFT plans and buffers, kept between transforms so that a run over many
/// series plans each length once and allocates only when a series is longer
/// than any before it.
pub(crate) struct Fft {
    planner: RealFftPlanner<f64>,
    time: Vec<f64>,
    freq: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
}

impl Fft {
    pub(crate) fn new() -> Self {
        Self {
            planner: RealFftPlanner::new(),
            time: Vec::new(),
            freq: Vec::new(),
            scratch: Vec::new(),
        }
    }

    /// Drops the buffers and keeps the plans.
    pub(crate) fn release(&mut self) {
        self.time = Vec::new();
        self.freq = Vec::new();
        self.scratch = Vec::new();
    }

    fn scratch(&mut self, len: usize) {
        if self.scratch.len() < len {
            self.scratch.resize(len, Complex::new(0.0, 0.0));
        }
    }

    /// Writes `|FFT(x − offset)|²` into `power`, with `x − offset`
    /// zero-padded to `len` points. `power` ends up with `len / 2 + 1`
    /// entries. Returns `false`, leaving `power` unspecified, if the
    /// transform fails.
    pub(crate) fn power_spectrum(
        &mut self,
        x: &[f64],
        offset: f64,
        len: usize,
        power: &mut Vec<f64>,
    ) -> bool {
        debug_assert!(x.len() <= len);
        self.time.clear();
        self.time.extend(x.iter().map(|v| v - offset));
        self.time.resize(len, 0.0);

        let forward = self.planner.plan_fft_forward(len);
        let need = forward.get_scratch_len();
        self.scratch(need);
        self.freq.clear();
        self.freq.resize(len / 2 + 1, Complex::new(0.0, 0.0));
        if forward
            .process_with_scratch(&mut self.time, &mut self.freq, &mut self.scratch[..need])
            .is_err()
        {
            return false;
        }
        power.clear();
        power.extend(self.freq.iter().map(|s| s.re * s.re + s.im * s.im));
        true
    }

    /// Inverse transform of a power spectrum of `len / 2 + 1` bins: the
    /// circular autocovariance, scaled up by `len`. The slice has `len`
    /// entries and entry `k` is `len · Σ x[t]·x[t + k]`.
    pub(crate) fn correlation(&mut self, power: &[f64]) -> Option<&[f64]> {
        let len = (power.len() - 1) * 2;
        self.freq.clear();
        self.freq
            .extend(power.iter().map(|&p| Complex::new(p, 0.0)));
        let inverse = self.planner.plan_fft_inverse(len);
        let need = inverse.get_scratch_len();
        self.scratch(need);
        self.time.clear();
        self.time.resize(len, 0.0);
        inverse
            .process_with_scratch(&mut self.freq, &mut self.time, &mut self.scratch[..need])
            .ok()?;
        Some(&self.time)
    }

    /// [`Fft::power_spectrum`] then [`Fft::correlation`], for callers that
    /// have no use for the spectrum itself.
    pub(crate) fn autocovariance(
        &mut self,
        x: &[f64],
        offset: f64,
        len: usize,
        power: &mut Vec<f64>,
    ) -> Option<&[f64]> {
        if !self.power_spectrum(x, offset, len, power) {
            return None;
        }
        self.correlation(power)
    }
}

/// Transform length that keeps every lag of a series of `n` points free of
/// wrap-around. Twice the Welch length for any `n ≥ 2`.
pub(crate) fn padded_len(n: usize) -> usize {
    (2 * n).next_power_of_two().max(2)
}

/// Writes the autocorrelation of `x` at lags `0..x.len()` into `acf`, from
/// the power spectrum that [`Fft::power_spectrum`] produced for `x` at
/// [`padded_len`]. `power_ok` is what that call returned.
///
/// Returns the autocovariance at lag zero, `Σ (x − mean)²`, which is what
/// every lag was divided by. Lag zero of `acf` is exactly one.
///
/// A series whose spread is zero or not finite, or whose transform failed,
/// gets all zeros and a return value of zero.
pub(crate) fn autocorrelation_from_power(
    fft: &mut Fft,
    n: usize,
    power: &[f64],
    power_ok: bool,
    acf: &mut Vec<f64>,
) -> f64 {
    acf.clear();
    let unscaled = if power_ok {
        fft.correlation(power)
    } else {
        None
    };
    match unscaled {
        Some(out) if out[0] != 0.0 && out[0].is_finite() => {
            let lag0 = out[0];
            acf.extend(out[..n].iter().map(|&v| v / lag0));
            lag0 / out.len() as f64
        }
        _ => {
            acf.resize(n, 0.0);
            0.0
        }
    }
}

/// Strict comparisons can turn a tied autocorrelation into a different
/// integer lag. Resolve only ambiguous cases using the v1.0 radix-two
/// evaluation order and its rounded angle constant.
pub(crate) fn resolve_ties(x: &[f64], centre: f64, acf: &mut [f64]) {
    let mut minimum = false;
    let mut zero = false;
    for (i, pair) in acf.windows(2).enumerate() {
        if !zero && pair[1].abs() < 1e-11 || !minimum && (pair[0] - pair[1]).abs() < 1e-11 {
            radix_two_acf(x, centre, acf);
            return;
        }
        zero |= pair[1] < 0.0;
        minimum |= i > 0 && acf[i - 1] > pair[0] && pair[0] < pair[1];
        if minimum && zero {
            return;
        }
    }
}

fn radix_two_acf(x: &[f64], centre: f64, out: &mut [f64]) {
    let n = padded_len(x.len());
    let mut a = vec![Complex::new(0.0, 0.0); n];
    for (v, &sample) in a.iter_mut().zip(x) {
        v.re = sample - centre;
    }
    let roots = reference_roots(n);
    radix_two(&mut a, &roots);
    for z in &mut a {
        *z = Complex::new(z.norm_sqr(), 0.0);
    }
    radix_two(&mut a, &roots);
    let scale = a[0].re;
    if scale > 0.0 {
        for (v, z) in out.iter_mut().zip(a) {
            *v = z.re / scale;
        }
    }
}

fn reference_roots(n: usize) -> Vec<Complex<f64>> {
    #[allow(clippy::approx_constant)]
    const ANGLE: f64 = 3.14159265359;
    (0..n / 2)
        .map(|j| Complex::from_polar(1.0, -ANGLE * (2 * j) as f64 / n as f64))
        .collect()
}

fn radix_two(a: &mut [Complex<f64>], roots: &[Complex<f64>]) {
    let n = a.len();
    for j in 1..n {
        let k = j.reverse_bits() >> (usize::BITS - n.trailing_zeros());
        if j < k {
            a.swap(j, k);
        }
    }
    let mut width = 2;
    while width <= n {
        for block in a.chunks_exact_mut(width) {
            let (left, right) = block.split_at_mut(width / 2);
            for (j, (l, r)) in left.iter_mut().zip(right).enumerate() {
                let t = roots[j * (n / width)] * *r;
                *r = *l - t;
                *l += t;
            }
        }
        width *= 2;
    }
}

/// Positive frequencies of the one-sided FFT, including Nyquist. The
/// autocorrelation transform has twice the required padding.
struct Welch<'a> {
    power: &'a [f64],
    n: f64,
    bins: usize,
    floor: f64,
}
impl<'a> Welch<'a> {
    fn new(power: &'a [f64], n: usize) -> Self {
        debug_assert_eq!(power.len(), padded_len(n) / 2 + 1);
        let top = power.iter().skip(2).step_by(2).copied().fold(0.0, f64::max);
        Self {
            power,
            n: n as f64,
            bins: (power.len() - 1) / 2,
            floor: top * 1e-12,
        }
    }
    fn nfft(&self) -> usize {
        self.bins * 2
    }
    fn values(&self) -> impl Iterator<Item = f64> + '_ {
        self.power
            .iter()
            .skip(2)
            .step_by(2)
            .map(|p| 2.0 * p.max(self.floor) / self.n / TAU)
    }
    fn has_infinite(&self) -> bool {
        self.floor.is_infinite()
    }
}

/// Power in the lowest fifth of the Welch spectrum of a series of `n`
/// points, given its power spectrum at [`padded_len`].
pub(crate) fn welch_low_band_area(power: &[f64], n: usize) -> f64 {
    let welch = Welch::new(power, n);
    if welch.has_infinite() {
        return 0.0;
    }
    let bin_width = TAU / welch.nfft() as f64;
    welch.values().take(welch.bins / 5).sum::<f64>() * bin_width
}

/// Angular frequency below which half the power of the Welch spectrum lies,
/// given the power spectrum of a series of `n` points at [`padded_len`].
pub(crate) fn welch_centroid(power: &[f64], x: &[f64]) -> f64 {
    let n = x.len();
    let welch = Welch::new(power, n);
    if welch.has_infinite() {
        return 0.0;
    }
    let half = welch.values().sum::<f64>() * 0.5;
    let mut running = 0.0;
    let step = TAU / welch.nfft() as f64;
    for (i, p) in welch.values().enumerate() {
        running += p;
        if (running - half).abs() <= 1e-10 * half {
            return median_frequency_at_tie(x);
        }
        if running > half {
            return step * (i + 1) as f64;
        }
    }
    0.0
}

// When a cumulative bin lands on half the power, even a one-bit change
// can move the reported frequency. Re-evaluate at the native FFT length.
fn median_frequency_at_tie(x: &[f64]) -> f64 {
    let n = x.len().next_power_of_two();
    let mut a = vec![Complex::new(0.0, 0.0); n];
    for (z, &value) in a.iter_mut().zip(x) {
        z.re = value;
    }
    radix_two(&mut a, &reference_roots(n));
    let mut density: Vec<_> = a[1..=n / 2]
        .iter()
        .map(|z| {
            let r = z.norm();
            2.0 * r * r / x.len() as f64 / TAU
        })
        .collect();
    let floor = density.iter().copied().fold(0.0, f64::max) * 1e-12;
    for p in &mut density {
        *p = p.max(floor);
    }
    let half = density.iter().sum::<f64>() / 2.0;
    let mut sum = 0.0;
    for (i, p) in density.iter().enumerate() {
        sum += p;
        if sum >= half {
            return TAU * (i + 1) as f64 / n as f64;
        }
    }
    0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| (i as f64 * 0.37).sin() + 0.3 * (i as f64 * 1.9).cos() + 0.01 * i as f64)
            .collect()
    }

    fn mean(x: &[f64]) -> f64 {
        x.iter().sum::<f64>() / x.len() as f64
    }

    #[test]
    fn autocorrelation_matches_the_direct_sum() {
        for n in [2usize, 3, 5, 8, 31, 64, 100, 257] {
            let x = wave(n);
            let m = mean(&x);
            let (mut fft, mut power, mut acf) = (Fft::new(), Vec::new(), Vec::new());
            let ok = fft.power_spectrum(&x, m, padded_len(n), &mut power);
            let scale = autocorrelation_from_power(&mut fft, n, &power, ok, &mut acf);
            assert!(scale > 0.0);
            assert_eq!(acf.len(), n);
            assert_eq!(acf[0], 1.0);

            let direct =
                |lag: usize| -> f64 { (0..n - lag).map(|t| (x[t] - m) * (x[t + lag] - m)).sum() };
            let lag0 = direct(0);
            assert!((scale - lag0).abs() <= 1e-10 * lag0, "n = {n}");
            for (lag, &got) in acf.iter().enumerate() {
                assert!(
                    (got - direct(lag) / lag0).abs() < 1e-10,
                    "n = {n}, lag {lag}: {got} vs {}",
                    direct(lag) / lag0
                );
            }
        }
    }

    #[test]
    fn a_flat_series_has_an_all_zero_autocorrelation() {
        let x = [2.5; 16];
        let (mut fft, mut power, mut acf) = (Fft::new(), Vec::new(), vec![9.0; 3]);
        let ok = fft.power_spectrum(&x, 2.5, padded_len(16), &mut power);
        let scale = autocorrelation_from_power(&mut fft, 16, &power, ok, &mut acf);
        assert_eq!(scale, 0.0);
        assert_eq!(acf, vec![0.0; 16]);
    }

    /// The Welch spectrum computed the long way: its own transform at the
    /// Welch length.
    fn welch_reference(x: &[f64]) -> Vec<f64> {
        let n = x.len();
        let nfft = n.next_power_of_two();
        let (mut fft, mut power) = (Fft::new(), Vec::new());
        assert!(fft.power_spectrum(x, mean(x), nfft, &mut power));
        let floor = power[1..].iter().copied().fold(0.0, f64::max) * 1e-12;
        power[1..]
            .iter()
            .map(|p| 2.0 * p.max(floor) / n as f64 / TAU)
            .collect()
    }

    #[test]
    fn welch_bins_are_every_second_bin_of_the_padded_spectrum() {
        for n in [4usize, 5, 8, 9, 100, 128, 1_000] {
            let x = wave(n);
            let (mut fft, mut power) = (Fft::new(), Vec::new());
            assert!(fft.power_spectrum(&x, mean(&x), padded_len(n), &mut power));
            let welch = Welch::new(&power, n);
            let want = welch_reference(&x);
            assert_eq!(welch.bins, want.len(), "n = {n}");
            assert_eq!(welch.nfft(), n.next_power_of_two());
            let top = want.iter().cloned().fold(0.0, f64::max);
            for (i, (got, want)) in welch.values().zip(&want).enumerate() {
                assert!(
                    (got - want).abs() <= 1e-12 * top,
                    "n = {n}, bin {i}: {got} vs {want}"
                );
            }

            // The summaries follow from those bins.
            let bin_width = TAU / n.next_power_of_two() as f64;
            let want_area = want[..want.len() / 5].iter().sum::<f64>() * bin_width;
            assert!((welch_low_band_area(&power, n) - want_area).abs() <= 1e-12 * top.max(1.0));
            let half = want.iter().sum::<f64>() / 2.0;
            let mut running = 0.0;
            let crossing = want
                .iter()
                .position(|v| {
                    running += v;
                    running >= half
                })
                .unwrap();
            let centroid = welch_centroid(&power, &x);
            assert!(
                (centroid - (crossing + 1) as f64 * bin_width).abs() < 1e-12,
                "n = {n}"
            );
        }
    }

    #[test]
    fn an_infinite_spectrum_gives_zero() {
        let mut power = vec![1.0; padded_len(8) / 2 + 1];
        power[4] = f64::INFINITY;
        assert_eq!(welch_low_band_area(&power, 8), 0.0);
        assert_eq!(welch_centroid(&power, &[0.0; 8]), 0.0);
    }
}
