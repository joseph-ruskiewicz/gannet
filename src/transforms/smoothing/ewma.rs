//! Exponentially weighted moving average.

/// Exponentially weighted moving average with smoothing factor `alpha`.
///
/// Starts at the first observation and updates recursively:
///
/// ```text
/// s[0] = y[0]
/// s[t] = alpha · y[t] + (1 − alpha) · s[t−1]
/// ```
///
/// The output has the same length as `y` and no missing edges. Unlike
/// [`sma`](super::sma) it is one-sided: `s[t]` uses only `y[..=t]`, so
/// it lags a trend and never looks ahead. A larger `alpha` follows the
/// data more closely, and `alpha = 1` returns `y` unchanged.
///
/// `alpha` must lie in `(0, 1]`. Anything else gives all `NaN`, as an
/// invalid window does in `sma`. A `NaN` input makes that value and
/// every later one `NaN`.
///
/// Matches pandas `Series.ewm(alpha=alpha, adjust=False).mean()`, and
/// is the level of simple exponential smoothing. To set the factor
/// from a span or a half-life, use [`alpha_from_span`] or
/// [`alpha_from_half_life`].
///
/// ```
/// use gannet::transforms::ewma;
///
/// let s = ewma(&[1.0, 2.0, 3.0], 0.5);
/// assert_eq!(s, [1.0, 1.5, 2.25]);
/// ```
pub fn ewma(y: &[f64], alpha: f64) -> Vec<f64> {
    if !(alpha > 0.0 && alpha <= 1.0) {
        return vec![f64::NAN; y.len()];
    }
    let keep = 1.0 - alpha;
    let mut out = Vec::with_capacity(y.len());
    let mut level = f64::NAN;
    for (t, &v) in y.iter().enumerate() {
        level = if t == 0 { v } else { alpha * v + keep * level };
        out.push(level);
    }
    out
}

/// Smoothing factor for a span of `span` periods: `2 / (span + 1)`.
///
/// This is the usual "N-day EMA" convention, and pandas'
/// `ewm(span=...)`. `span` must be at least 1; a smaller value gives
/// `NaN`.
///
/// ```
/// use gannet::transforms::smoothing::alpha_from_span;
///
/// assert_eq!(alpha_from_span(9.0), 0.2);
/// ```
pub fn alpha_from_span(span: f64) -> f64 {
    if span >= 1.0 {
        2.0 / (span + 1.0)
    } else {
        f64::NAN
    }
}

/// Smoothing factor for which an observation's weight halves every
/// `half_life` periods: `1 − 0.5^(1 / half_life)`.
///
/// Matches pandas' `ewm(halflife=...)`. `half_life` must be positive; a
/// non-positive value gives `NaN`.
///
/// ```
/// use gannet::transforms::smoothing::alpha_from_half_life;
///
/// assert_eq!(alpha_from_half_life(1.0), 0.5);
/// ```
pub fn alpha_from_half_life(half_life: f64) -> f64 {
    if half_life > 0.0 {
        1.0 - 0.5f64.powf(1.0 / half_life)
    } else {
        f64::NAN
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const Y: [f64; 12] = [3.0, 1.5, 4.0, 1.5, 9.0, 2.5, 6.0, 5.0, 3.5, 40.0, 1.5, 7.0];

    #[test]
    fn matches_pandas_ewm_adjust_false() {
        // pd.Series(Y).ewm(alpha=0.3, adjust=False).mean(), pandas 3.0.2
        let want = [
            3.0,
            2.55,
            2.985,
            2.5395,
            4.47765,
            3.884355,
            4.519048499999999,
            4.663333949999999,
            4.314333765,
            15.020033635499999,
            10.964023544849999,
            9.774816481394998,
        ];
        let got = ewma(&Y, 0.3);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-12, "{g} vs {w}");
        }
    }

    #[test]
    fn alpha_one_is_the_identity_and_constants_stay_put() {
        assert_eq!(ewma(&Y, 1.0), Y);
        assert_eq!(ewma(&[4.0; 6], 0.2), [4.0; 6]);
        assert!(ewma(&[], 0.5).is_empty());
    }

    #[test]
    fn invalid_alpha_gives_nan() {
        for alpha in [0.0, -0.1, 1.0001, f64::NAN, f64::INFINITY] {
            let out = ewma(&Y, alpha);
            assert_eq!(out.len(), Y.len());
            assert!(out.iter().all(|v| v.is_nan()), "alpha={alpha}");
        }
    }

    #[test]
    fn nan_poisons_everything_after_it() {
        let out = ewma(&[1.0, 2.0, f64::NAN, 4.0], 0.5);
        assert_eq!(&out[..2], &[1.0, 1.5]);
        assert!(out[2].is_nan() && out[3].is_nan());
    }

    #[test]
    fn span_and_half_life_conversions() {
        assert_eq!(alpha_from_span(1.0), 1.0);
        assert!((alpha_from_span(19.0) - 0.1).abs() < 1e-15);
        assert!(alpha_from_span(0.5).is_nan());
        // After `h` steps the weight on an old observation is halved.
        let h = 7.0;
        let a = alpha_from_half_life(h);
        assert!(((1.0 - a).powf(h) - 0.5).abs() < 1e-14);
        assert!(alpha_from_half_life(0.0).is_nan());
    }
}
