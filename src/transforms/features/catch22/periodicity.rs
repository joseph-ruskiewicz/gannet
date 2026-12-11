//! Wang's periodicity measure: the lag of the first convincing peak in the
//! autocovariance of the detrended series.
//!
//! The trend is a least-squares cubic spline with one interior knot. What is
//! left after removing it is correlated with itself, and the feature marks
//! the first lag that is a local maximum, follows a local minimum, stands at
//! least 0.01 above that minimum, and is not negative.

use super::spectral::Fft;
use crate::linalg::gauss_solve_n;

/// Number of spline coefficients.
const TERMS: usize = 5;

/// Least-squares cubic spline through a series, with one knot just before
/// the midpoint. The basis is `1, t, t², t³` and the cube of the distance
/// past the knot, with `t` running from 0 to 1 over the series. Any basis
/// for the same spline space gives the same fitted curve.
struct Spline {
    coefficients: [f64; TERMS],
    knot: f64,
    scale: f64,
}

impl Spline {
    fn fit(y: &[f64]) -> Option<Self> {
        let n = y.len();
        if n < TERMS {
            return None;
        }
        let scale = (n - 1) as f64;
        let knot = ((n / 2) as f64 - 1.0) / scale;

        // Normal equations, built without storing the n × 5 design matrix.
        // Only the upper triangle is accumulated: the lower one would hold
        // the same sums.
        let mut gram = [[0.0f64; TERMS]; TERMS];
        let mut moment = [0.0f64; TERMS];
        for (k, &value) in y.iter().enumerate() {
            let row = Self::basis(k, knot, scale);
            for i in 0..TERMS {
                moment[i] += row[i] * value;
                for j in i..TERMS {
                    gram[i][j] += row[i] * row[j];
                }
            }
        }
        for i in 1..TERMS {
            for j in 0..i {
                gram[i][j] = gram[j][i];
            }
        }
        let coefficients = gauss_solve_n(TERMS, gram.concat(), moment.to_vec())?
            .try_into()
            .ok()?;
        Some(Self {
            coefficients,
            knot,
            scale,
        })
    }

    #[inline(always)]
    fn basis(k: usize, knot: f64, scale: f64) -> [f64; TERMS] {
        let t = k as f64 / scale;
        let (t2, past) = (t * t, t - knot);
        let hinge = if t > knot { past * past * past } else { 0.0 };
        [1.0, t, t2, t2 * t, hinge]
    }

    /// The fitted curve at position `k`.
    #[inline(always)]
    fn at(&self, k: usize) -> f64 {
        let [_, t, t2, t3, hinge] = Self::basis(k, self.knot, self.scale);
        let c = &self.coefficients;
        c[0] + c[1] * t + c[2] * t2 + c[3] * t3 + c[4] * hinge
    }
}

/// Writes `x` less its spline trend into `residuals`. Returns `false`,
/// leaving `residuals` unspecified, for fewer than five points or when the
/// fit has no unique solution.
pub(crate) fn detrend_into(x: &[f64], residuals: &mut Vec<f64>) -> bool {
    let Some(spline) = Spline::fit(x) else {
        return false;
    };
    residuals.clear();
    residuals.extend(x.iter().enumerate().map(|(k, &v)| v - spline.at(k)));
    true
}

/// A peak must stand this far above the trough before it.
const MIN_RISE: f64 = 0.01;

/// Longest lag searched: a third of the series, rounded up.
fn max_lag(size: usize) -> usize {
    size.div_ceil(3)
}

/// The peak search. `autocovariance(lag)` is the mean lagged product of the
/// `size` residuals at `lag`. Returns one less than the lag of the first
/// qualifying peak, or 0 if there is none.
///
/// The reference stores lag 1 at index 0 and reports the index of the peak,
/// so a series with period `p` scores `p − 1`. This keeps that convention.
fn first_peak(size: usize, autocovariance: impl Fn(usize) -> f64) -> f64 {
    let lags = max_lag(size);
    if size < TERMS || lags < 3 {
        return 0.0;
    }
    let mut trough: Option<f64> = None;
    let (mut before, mut here) = (autocovariance(1), autocovariance(2));
    for lag in 2..lags {
        let after = autocovariance(lag + 1);
        let (rise_in, rise_out) = (here - before, after - here);
        if rise_in < 0.0 && rise_out > 0.0 {
            trough = Some(here);
        } else if rise_in > 0.0 && rise_out < 0.0 {
            if let Some(floor) = trough {
                let too_low = here - floor < MIN_RISE || here < 0.0;
                if !too_low {
                    return (lag - 1) as f64;
                }
            }
        }
        (before, here) = (here, after);
    }
    0.0
}

/// Shortest fast transform length of at least `need` points. Lags up to
/// `max_lag` stay clear of wrap-around once the transform is that much
/// longer than the series, which is less than the doubling the full
/// autocorrelation needs. Lengths of the form `3·2ᵏ` transform as fast per
/// point as powers of two, and taking the smaller of the two kinds saves up
/// to a quarter of the work.
fn transform_len(need: usize) -> usize {
    let power = need.next_power_of_two().max(8);
    let three_quarters = power / 4 * 3;
    if three_quarters >= need {
        three_quarters
    } else {
        power
    }
}

/// Wang's periodicity measure of a series, given what is left of it after
/// [`detrend_into`]: one less than the lag of the first qualifying peak (see
/// [`first_peak`]), or 0 if no lag qualifies.
///
/// `power` is scratch for the transform.
pub(crate) fn first_peak_lag(residuals: &[f64], fft: &mut Fft, power: &mut Vec<f64>) -> f64 {
    let size = residuals.len();
    if size < TERMS {
        return 0.0;
    }
    let len = transform_len(size + max_lag(size));
    match fft.autocovariance(residuals, 0.0, len, power) {
        Some(out) => {
            // The round trip through the transform scales by its length.
            let unscale = 1.0 / len as f64;
            first_peak(size, |lag| out[lag] * unscale / (size - lag) as f64)
        }
        None => first_peak(size, |_| 0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn periodicity(x: &[f64]) -> f64 {
        let mut residuals = Vec::new();
        if !detrend_into(x, &mut residuals) {
            return 0.0;
        }
        first_peak_lag(&residuals, &mut Fft::new(), &mut Vec::new())
    }

    #[test]
    fn a_cubic_is_removed_entirely() {
        let x: Vec<f64> = (0..60)
            .map(|i| {
                let t = i as f64 / 59.0;
                2.0 - 3.0 * t + 0.5 * t * t + 4.0 * t * t * t
            })
            .collect();
        let mut residuals = Vec::new();
        assert!(detrend_into(&x, &mut residuals));
        assert!(residuals.iter().all(|r| r.abs() < 1e-8), "{residuals:?}");
    }

    #[test]
    fn residuals_are_orthogonal_to_the_basis() {
        let x = noise(200, 4);
        let mut residuals = Vec::new();
        assert!(detrend_into(&x, &mut residuals));
        let scale = 199.0;
        let knot = (100.0 - 1.0) / scale;
        for term in 0..TERMS {
            let dot: f64 = residuals
                .iter()
                .enumerate()
                .map(|(k, r)| r * Spline::basis(k, knot, scale)[term])
                .sum();
            assert!(dot.abs() < 1e-8, "term {term}: {dot}");
        }
    }

    #[test]
    fn too_few_points_cannot_be_detrended() {
        let mut residuals = Vec::new();
        assert!(!detrend_into(&[1.0, 2.0, 3.0, 4.0], &mut residuals));
        assert_eq!(periodicity(&[1.0, 2.0, 3.0, 4.0]), 0.0);
        assert_eq!(
            first_peak_lag(&[0.1, -0.1, 0.1, -0.1], &mut Fft::new(), &mut Vec::new()),
            0.0
        );
    }

    #[test]
    fn the_peak_search_follows_its_four_rules() {
        fn lookup(values: &[f64]) -> impl Fn(usize) -> f64 + '_ {
            move |lag| values[lag - 1]
        }
        // 30 points search lags 1..=10.
        // A trough at lag 3, then a peak at lag 5 that clears it by enough.
        // The result is one less than the lag.
        let found = [0.5, 0.3, 0.1, 0.3, 0.6, 0.2, 0.1, 0.0, 0.0, 0.0];
        assert_eq!(first_peak(30, lookup(&found)), 4.0);
        // A peak with no trough before it does not count.
        let early = [0.1, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, -0.1, -0.2, -0.3];
        assert_eq!(first_peak(30, lookup(&early)), 0.0);
        // A rise of less than 0.01 above the trough is skipped.
        let shallow = [0.5, 0.3, 0.1, 0.105, 0.10, 0.09, 0.08, 0.07, 0.06, 0.05];
        assert_eq!(first_peak(30, lookup(&shallow)), 0.0);
        // A negative peak is skipped, and a later good one is taken.
        let negative = [0.0, -0.5, -0.9, -0.1, -0.6, -0.9, 0.4, 0.1, 0.0, 0.0];
        assert_eq!(first_peak(30, lookup(&negative)), 6.0);
        // Too short to search.
        assert_eq!(first_peak(4, |_| 1.0), 0.0);
        assert_eq!(first_peak(6, |_| 1.0), 0.0);
    }

    #[test]
    fn a_sine_reports_one_less_than_its_period() {
        for period in [8usize, 20, 37] {
            let x: Vec<f64> = (0..600)
                .map(|i| (std::f64::consts::TAU * i as f64 / period as f64).sin())
                .collect();
            assert_eq!(periodicity(&x), (period - 1) as f64);
        }
    }

    #[test]
    fn transform_lengths_are_even_and_long_enough() {
        for need in 1..=5_000usize {
            let len = transform_len(need);
            assert!(len >= need && len.is_multiple_of(2), "need {need}: {len}");
            assert!(len < 2 * need.max(4), "need {need}: {len}");
            let odd_part = len >> len.trailing_zeros();
            assert!(odd_part == 1 || odd_part == 3, "need {need}: {len}");
        }
        assert_eq!(transform_len(267), 384);
        assert_eq!(transform_len(385), 512);
        assert_eq!(transform_len(133_334), 196_608);
    }

    #[test]
    fn the_shorter_transform_gives_the_same_lags_as_direct_sums() {
        let x = noise(333, 6);
        let mut residuals = Vec::new();
        assert!(detrend_into(&x, &mut residuals));
        let n = residuals.len();
        let direct = |lag: usize| -> f64 {
            (0..n - lag)
                .map(|t| residuals[t] * residuals[t + lag])
                .sum::<f64>()
                / (n - lag) as f64
        };
        let want = first_peak(n, direct);
        let got = first_peak_lag(&residuals, &mut Fft::new(), &mut Vec::new());
        assert_eq!(got, want);
        assert!(got > 0.0);
    }
}
