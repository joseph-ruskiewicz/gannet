//! Shared kernels for the NumPy and Polars front ends.
use super::*;
use gannet::stats as s;

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Numeric {
    Mean,
    Median,
    Variance { ddof: usize },
    StdDev { ddof: usize },
    Skewness,
    Kurtosis,
    Quantile { q: f64 },
    Quantiles { qs: Vec<f64> },
    RollingMean { window: usize },
    RollingMedian { window: usize },
    RollingSum { window: usize },
    RollingMin { window: usize },
    RollingMax { window: usize },
    RollingVar { window: usize, ddof: usize },
    RollingStd { window: usize, ddof: usize },
    RollingQuantile { window: usize, q: f64 },
    LoessAt { x: f64, span: f64, degree: u8 },
    Rfft,
    Irfft { n: usize },
    Rfftfreq { fs: f64 },
    CatchFeature { name: String },
    DnHistogramMode { bins: usize },
    WelchCentroid,
}

impl Numeric {
    pub fn run(&self, y: &[f64]) -> Result<Vec<f64>, String> {
        use Numeric::*;
        Ok(match *self {
            Mean => vec![s::mean(y)],
            Median => vec![s::median(y)],
            Variance { ddof } => vec![s::variance(y, ddof)],
            StdDev { ddof } => vec![s::std_dev(y, ddof)],
            Skewness => vec![s::skewness(y)],
            Kurtosis => vec![s::kurtosis(y)],
            Quantile { q } => vec![s::try_quantile(y, q).map_err(text)?],
            Quantiles { ref qs } => s::try_quantiles(y, qs).map_err(text)?,
            RollingMean { window } => s::rolling_mean(y, window),
            RollingMedian { window } => s::rolling_median(y, window),
            RollingSum { window } => s::rolling_sum(y, window),
            RollingMin { window } => s::rolling_min(y, window),
            RollingMax { window } => s::rolling_max(y, window),
            RollingVar { window, ddof } => s::rolling_var(y, window, ddof),
            RollingStd { window, ddof } => s::rolling_std(y, window, ddof),
            RollingQuantile { window, q } => s::rolling_quantile(y, window, q),
            LoessAt { x, span, degree } => {
                vec![gannet::loess_at(y, x, span, degree).map_err(text)?]
            }
            Rfft => s::rfft(y).iter().flat_map(|z| [z.re, z.im]).collect(),
            Irfft { n } => {
                if n == 0 || y.len() / 2 != n / 2 + 1 || !y.len().is_multiple_of(2) {
                    return Err("irfft expects n/2 + 1 complex bins".into());
                }
                let spectrum: Vec<_> = y
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|z| s::Complex::new(z[0], z[1]))
                    .collect();
                s::irfft(&spectrum, n)
            }
            Rfftfreq { fs } => s::rfftfreq(y.len(), fs),
            CatchFeature { ref name } => {
                let feature = catch22::Feature::from_name(name)
                    .ok_or_else(|| format!("unknown feature {name}"))?;
                vec![catch22::Catch22::new(y).feature(feature)]
            }
            DnHistogramMode { bins } => {
                if bins == 0 {
                    return Err("bins must be positive".into());
                }
                vec![catch22::features::dn_histogram_mode(y, bins)]
            }
            WelchCentroid => vec![catch22::features::sp_summaries_welch_rect_centroid(y)],
        })
    }
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub struct StlSettings {
    pub seasonal_window: Option<u32>,
    pub periodic: bool,
    pub trend_window: Option<u32>,
    pub inner_iters: Option<u32>,
    pub outer_iters: Option<u32>,
    pub mode: Option<String>,
    pub seasonal_jump: Option<u32>,
    pub trend_jump: Option<u32>,
    pub low_pass_jump: Option<u32>,
    pub missing: Option<String>,
}
pub fn missing(policy: &str) -> Result<gannet::Missing, String> {
    match policy {
        "error" => Ok(gannet::Missing::Error),
        "interpolate" => Ok(gannet::Missing::Interpolate),
        _ => Err("missing must be error or interpolate".into()),
    }
}
impl StlSettings {
    pub fn options(&self, period: u32) -> Result<StlOpts, String> {
        let mut opts =
            StlOpts::new(period).with_missing(missing(self.missing.as_deref().unwrap_or("error"))?);
        if let Some(mode) = &self.mode {
            opts = opts.with_mode(decompose_mode(mode)?);
        }
        if self.periodic {
            opts = opts.with_seasonal_window(gannet::SeasonalWindow::Periodic);
        }
        if let Some(n) = self.seasonal_window {
            opts = opts.with_seasonal_window(gannet::SeasonalWindow::Window(n));
        }
        if let Some(n) = self.trend_window {
            opts = opts.with_trend_window(Some(n));
        }
        if let Some(n) = self.inner_iters {
            opts = opts.with_inner_iters(n);
        }
        if let Some(n) = self.outer_iters {
            opts = opts.with_outer_iters(n);
        }
        if let Some(n) = self.seasonal_jump {
            opts = opts.with_seasonal_jump(n);
        }
        if let Some(n) = self.trend_jump {
            opts = opts.with_trend_jump(n);
        }
        if let Some(n) = self.low_pass_jump {
            opts = opts.with_low_pass_jump(n);
        }
        Ok(opts)
    }
}

#[derive(Default, Deserialize, Clone, Debug)]
#[serde(default)]
pub struct Search {
    pub max_p: Option<u32>,
    pub max_d: Option<u32>,
    pub max_q: Option<u32>,
    pub max_seasonal_p: Option<u32>,
    pub max_seasonal_d: Option<u32>,
    pub max_seasonal_q: Option<u32>,
    pub method: Option<String>,
    pub include_constant: Option<bool>,
    pub max_iter: Option<usize>,
}
impl Search {
    pub fn options(&self, period: u32) -> Result<AutoArimaOpts, String> {
        let mut opts = if period >= 2 {
            AutoArimaOpts::seasonal(period)
        } else {
            AutoArimaOpts::new()
        };
        if let Some(n) = self.max_p {
            opts = opts.with_max_p(n);
        }
        if let Some(n) = self.max_d {
            opts = opts.with_max_d(n);
        }
        if let Some(n) = self.max_q {
            opts = opts.with_max_q(n);
        }
        if let Some(n) = self.max_seasonal_p {
            opts = opts.with_max_seasonal_p(n);
        }
        if let Some(n) = self.max_seasonal_d {
            opts = opts.with_max_seasonal_d(n);
        }
        if let Some(n) = self.max_seasonal_q {
            opts = opts.with_max_seasonal_q(n);
        }
        if let Some(n) = self.max_iter {
            opts = opts.with_max_iter(n);
        }
        opts = opts.with_include_constant(self.include_constant);
        Ok(
            opts.with_method(match self.method.as_deref().unwrap_or("css") {
                "css" => ArimaMethod::Css,
                "mle" => ArimaMethod::Mle,
                "css-mle" => ArimaMethod::CssMle,
                _ => return Err("method must be css, mle or css-mle".into()),
            }),
        )
    }
}
