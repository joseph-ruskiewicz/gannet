//! Automatic selection of exponential smoothing innovations models.
use super::{Normal, SIM_PATHS, State, nelder_mead, sorted_quantile, valid_alpha};
use crate::{ForecastResult, Forecaster};

/// Selected model with conditional Gaussian innovations and fixed initial states.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EtsFit {
    /// Additive errors if false, relative errors if true.
    pub multiplicative_error: bool,
    /// Whether a linear trend is active.
    pub trend: bool,
    /// Zero for nonseasonal fits.
    pub period: usize,
    /// Multiplicative seasonal indices if true.
    pub multiplicative_season: bool,
    /// Level gain.
    pub alpha: f64,
    /// Trend gain, zero without a trend.
    pub beta: f64,
    /// Seasonal gain, zero without seasonality.
    pub gamma: f64,
    /// Damping factor, one for undamped fits.
    pub phi: f64,
    /// Corrected Akaike information criterion.
    pub aicc: f64,
    /// Estimated innovation variance.
    pub sigma2: f64,
    /// One-step predictions from the initialized recursion.
    pub fitted: Vec<f64>,
    state: State,
}

impl EtsFit {
    fn predict(&self, s: &State, t: usize) -> f64 {
        let base = s.level + self.phi * s.trend;
        if self.period == 0 {
            base
        } else if self.multiplicative_season {
            base * s.seasonal[t % self.period]
        } else {
            base + s.seasonal[t % self.period]
        }
    }

    // e is always on the observed scale, including for relative innovations.
    fn advance(&self, s: &mut State, t: usize, e: f64) {
        let base = s.level + self.phi * s.trend;
        let adjusted = if self.multiplicative_season {
            e / s.seasonal[t % self.period]
        } else {
            e
        };
        s.level = base + self.alpha * adjusted;
        s.trend = self.phi * s.trend + self.beta * adjusted;
        if self.period > 0 {
            s.seasonal[t % self.period] += self.gamma
                * if self.multiplicative_season {
                    e / base
                } else {
                    e
                };
        }
    }

    fn evaluate(&self, y: &[f64], keep: bool) -> (f64, State, Vec<f64>, f64) {
        let mut state = self.state.clone();
        let mut fitted = vec![];
        let (mut rss, mut log_scale) = (0., 0.);
        for (t, &v) in y.iter().enumerate() {
            let pred = self.predict(&state, t);
            if keep {
                fitted.push(pred);
            }
            let error = v - pred;
            if self.multiplicative_error {
                if pred <= 0.
                    || (self.multiplicative_season && state.level + self.phi * state.trend <= 0.)
                {
                    return (f64::INFINITY, state, fitted, 0.);
                }
                log_scale += pred.ln();
                rss += (error / pred).powi(2);
            } else {
                rss += error * error;
            }
            self.advance(&mut state, t, error);
        }
        let n = y.len() as f64;
        let var = rss / n;
        let deviance =
            n * ((std::f64::consts::TAU * var.max(f64::MIN_POSITIVE)).ln() + 1.) + 2. * log_scale;
        (deviance, state, fitted, var)
    }

    fn tune(mut self, y: &[f64], damped: bool) -> Option<Self> {
        let dim = 1 + usize::from(self.trend) + usize::from(self.period > 0) + usize::from(damped);
        // Include the level, optional slope, m-1 independent seasonal
        // indices and innovation variance in the small-sample penalty.
        let k = dim + 2 + usize::from(self.trend) + self.period.saturating_sub(1);
        if y.len() <= k + 1 {
            return None;
        }
        let params = |x: &[f64]| {
            let mut it = x.iter().map(|v| 0.0001 + 0.9998 / (1. + (-v).exp()));
            let a = it.next().unwrap();
            let b = if self.trend {
                a * it.next().unwrap()
            } else {
                0.
            };
            let g = if self.period > 0 {
                (1. - a) * it.next().unwrap()
            } else {
                0.
            };
            let phi = if damped {
                0.8 + 0.18 * it.next().unwrap()
            } else {
                1.
            };
            (a, b, g, phi)
        };
        let objective = |x: &[f64]| {
            let mut trial = self.clone();
            (trial.alpha, trial.beta, trial.gamma, trial.phi) = params(x);
            let d = trial.evaluate(y, false).0;
            if d.is_finite() { d } else { 1e300 }
        };
        let mut best = (vec![], f64::INFINITY);
        for seed in [-1.4, 1.] {
            let (x, d, _) = nelder_mead::minimize(&vec![seed; dim], &objective, 200 * dim, 1e-7);
            if d < best.1 {
                best = (x, d);
            }
        }
        if best.1 >= 1e300 {
            return None;
        }
        (self.alpha, self.beta, self.gamma, self.phi) = params(&best.0);
        let (d, state, fitted, var) = self.evaluate(y, true);
        self.state = state;
        self.fitted = fitted;
        self.sigma2 = var;
        self.aicc = d + 2. * k as f64 * y.len() as f64 / (y.len() - k - 1) as f64;
        Some(self)
    }
}

/// Choose the lowest AICc among level, linear and damped trend models.
/// A period of at least two adds seasonal candidates when two cycles
/// are available. Positive series also allow relative errors and
/// multiplicative seasonality. Initial states use the first observations
/// or seasonal cycles, held fixed during likelihood optimization.
pub fn auto_ets(y: &[f64], period: usize) -> Result<EtsFit, String> {
    if y.len() < 5 || y.iter().any(|v| !v.is_finite()) {
        return Err("auto_ets needs at least five finite observations".into());
    }
    let positive = y.iter().all(|&v| v > 0.);
    let mut best: Option<EtsFit> = None;
    let mut seasons = vec![(0, false)];
    if period >= 2 && period <= y.len() / 2 {
        seasons.extend([(period, false), (period, true)]);
    }
    for (m, mul) in seasons {
        for relative in [false, true] {
            if (relative && !positive) || (mul && !relative) {
                continue;
            }
            for (trend, damped) in [(false, false), (true, false), (true, true)] {
                let avg = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
                let slope = if !trend {
                    0.
                } else if m == 0 {
                    y[1] - y[0]
                } else {
                    (avg(&y[m..2 * m]) - avg(&y[..m])) / m as f64
                };
                let level = if m == 0 {
                    y[0] - slope
                } else {
                    avg(&y[..m]) - slope * (m + 1) as f64 / 2.
                };
                let seasonal = y[..m]
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let base = level + (i + 1) as f64 * slope;
                        if mul { v / base } else { v - base }
                    })
                    .collect();
                let init = EtsFit {
                    multiplicative_error: relative,
                    trend,
                    period: m,
                    multiplicative_season: mul,
                    alpha: 0.,
                    beta: 0.,
                    gamma: 0.,
                    phi: 1.,
                    aicc: 0.,
                    sigma2: 0.,
                    fitted: vec![],
                    state: State {
                        level,
                        trend: slope,
                        seasonal,
                    },
                };
                if let Some(fit) = init.tune(y, damped)
                    && best.as_ref().is_none_or(|b| fit.aicc < b.aicc)
                {
                    best = Some(fit);
                }
            }
        }
    }
    best.ok_or_else(|| "no finite ETS fit".into())
}

impl Forecaster for EtsFit {
    fn forecast(&self, steps: usize) -> Vec<f64> {
        let mut s = self.state.clone();
        (0..steps)
            .map(|h| {
                let t = self.fitted.len() + h;
                let pred = self.predict(&s, t);
                s.level += self.phi * s.trend;
                s.trend *= self.phi;
                pred
            })
            .collect()
    }

    fn forecast_with_intervals(&self, steps: usize, alpha: f64) -> ForecastResult {
        let mean = self.forecast(steps);
        let mut out = ForecastResult {
            mean,
            variance: vec![f64::NAN; steps],
            lower: vec![f64::NAN; steps],
            upper: vec![f64::NAN; steps],
        };
        if !valid_alpha(alpha) || steps == 0 {
            return out;
        }
        if !self.multiplicative_error {
            // A unit innovation changes level by alpha, trend by beta,
            // and the matching seasonal phase by gamma.
            let z = crate::stats::distributions::interval_z(alpha);
            let mut variance = self.sigma2;
            let mut trend_sum = 0.;
            for h in 0..steps {
                if h > 0 {
                    trend_sum = self.phi * (1. + trend_sum);
                    let seasonal = if self.period > 0 && h % self.period == 0 {
                        self.gamma
                    } else {
                        0.
                    };
                    variance +=
                        self.sigma2 * (self.alpha + self.beta * trend_sum + seasonal).powi(2);
                }
                out.variance[h] = variance;
                out.lower[h] = out.mean[h] - z * variance.sqrt();
                out.upper[h] = out.mean[h] + z * variance.sqrt();
            }
            return out;
        }
        // Generate one horizon at a time so extending a forecast leaves
        // earlier intervals unchanged. Only one column of draws is retained.
        let mut rng = Normal::new(0x9E3779B97F4A7C15);
        let mut paths = vec![self.state.clone(); SIM_PATHS];
        let mut col = Vec::with_capacity(SIM_PATHS);
        for h in 0..steps {
            col.clear();
            let t = self.fitted.len() + h;
            for s in &mut paths {
                let pred = self.predict(s, t);
                let e = self.sigma2.sqrt() * rng.next() * pred;
                col.push(pred + e);
                self.advance(s, t, e);
            }
            col.sort_unstable_by(f64::total_cmp);
            let avg = col.iter().sum::<f64>() / SIM_PATHS as f64;
            out.variance[h] =
                col.iter().map(|x| (x - avg).powi(2)).sum::<f64>() / (SIM_PATHS - 1) as f64;
            out.lower[h] = sorted_quantile(&col, alpha / 2.);
            out.upper[h] = sorted_quantile(&col, 1. - alpha / 2.);
        }
        out
    }
}
