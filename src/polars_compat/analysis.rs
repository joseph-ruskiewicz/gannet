//! Native group-wise expressions for Gannet kernels.
//!
//! All operations receive numeric columns in row order. Use a sorted frame
//! or a sorted expression when observations have a time key. A scalar
//! reduction produces one value per group. A vector or matrix can have
//! a different length from its input, so use select or group_by().agg().
use super::expressions::{numeric, require_numeric, slices};
use crate::{Forecaster, diagnostics as tests, stats};
use polars::prelude::*;

/// Return type for fallible Gannet pipelines inside a Polars expression.
pub type KernelResult<T> = Result<T, Box<dyn std::error::Error>>;

fn kernel<T: 'static>(
    inputs: Vec<Expr>,
    dtype: DataType,
    scalar: bool,
    compute: impl Fn(&[&[f64]]) -> KernelResult<T> + Send + Sync + 'static,
    build: impl Fn(PlSmallStr, T) -> Series + Send + Sync + 'static,
) -> Expr {
    apply_multiple(
        move |cols| {
            let data = cols.iter().map(numeric).collect::<PolarsResult<Vec<_>>>()?;
            let output = compute(&slices(&data)?)
                .map_err(|err| polars_err!(ComputeError: "Gannet: {err}"))?;
            Ok(build(cols[0].name().clone(), output).into_column())
        },
        inputs,
        move |_, fields| {
            for field in fields {
                require_numeric("Gannet", field)?;
            }
            Ok(Field::new(fields[0].name().clone(), dtype.clone()))
        },
        scalar,
    )
}

/// Run a numeric reduction on one series and zero or more additional columns.
pub fn reduce_with(
    input: Expr,
    other: impl IntoIterator<Item = Expr>,
    f: impl Fn(&[&[f64]]) -> KernelResult<f64> + Send + Sync + 'static,
) -> Expr {
    kernel(
        std::iter::once(input).chain(other).collect(),
        DataType::Float64,
        true,
        f,
        |name, x| Series::new(name, [x]),
    )
}

/// Run a vector-producing kernel on one or more columns, once per group.
pub fn map_with(
    input: Expr,
    other: impl IntoIterator<Item = Expr>,
    f: impl Fn(&[&[f64]]) -> KernelResult<Vec<f64>> + Send + Sync + 'static,
) -> Expr {
    kernel(
        std::iter::once(input).chain(other).collect(),
        DataType::Float64,
        false,
        f,
        Series::new,
    )
}

/// Smooth numeric elapsed times in ascending order within each group.
pub fn loess_timed(input: Expr, timestamps: Expr, span: f64, degree: u8) -> Expr {
    map_with(input, [timestamps], move |v| {
        Ok(crate::loess_timed(v[0], v[1], span, degree)?)
    })
}

/// Compute one scalar per group from a Gannet kernel.
pub fn reduce(
    input: Expr,
    f: impl Fn(&[f64]) -> KernelResult<f64> + Send + Sync + 'static,
) -> Expr {
    reduce_with(input, [], move |columns| f(columns[0]))
}

/// Compose several Gannet kernels as a vector-valued lazy expression.
pub fn map(
    input: Expr,
    f: impl Fn(&[f64]) -> KernelResult<Vec<f64>> + Send + Sync + 'static,
) -> Expr {
    map_with(input, [], move |columns| f(columns[0]))
}

/// Return a list column, one list per output row of a matrix-valued kernel.
pub fn matrix(
    input: Expr,
    f: impl Fn(&[f64]) -> KernelResult<Vec<Vec<f64>>> + Send + Sync + 'static,
) -> Expr {
    kernel(
        vec![input],
        DataType::List(Box::new(DataType::Float64)),
        false,
        move |columns| f(columns[0]),
        |name, rows| {
            if rows.is_empty() {
                return Series::new_empty(name, &DataType::List(Box::new(DataType::Float64)));
            }
            let series: Vec<_> = rows
                .into_iter()
                .map(|row| Series::new(PlSmallStr::EMPTY, row))
                .collect();
            Series::new(name, series)
        },
    )
}

macro_rules! unary {
    ($builder:ident, $($name:ident($($arg:ident:$ty:ty),*)),* $(,)?)=>{$(
        #[doc=concat!("Group-wise expression for [`stats::",stringify!($name),"`].")]
        pub fn $name(input:Expr,$($arg:$ty),*)->Expr{
            $builder(input,move |y|Ok(stats::$name(y,$($arg),*)))
        }
    )*}
}
unary!(
    reduce,
    mean(),
    median(),
    variance(ddof: usize),
    std_dev(ddof: usize),
    quantile(q: f64),
    skewness(),
    kurtosis()
);
unary!(
    map,
    rolling_sum(window: usize),
    rolling_mean(window: usize),
    rolling_var(window: usize, ddof: usize),
    rolling_std(window: usize, ddof: usize),
    rolling_min(window: usize),
    rolling_max(window: usize),
    rolling_median(window: usize),
    rolling_quantile(window: usize, q: f64),
    acf(lags: usize),
    pacf(lags: usize),
    acovf(lags: usize)
);

/// Quantiles in the requested probability order.
pub fn quantiles(input: Expr, qs: Vec<f64>) -> Expr {
    map(input, move |y| Ok(stats::try_quantiles(y, &qs)?))
}
/// Evaluate timestamp-aware LOESS at a single time per group.
pub fn loess_timed_at(input: Expr, timestamps: Expr, query: f64, span: f64, degree: u8) -> Expr {
    reduce_with(input, [timestamps], move |v| {
        Ok(crate::loess_timed_at(v[0], v[1], query, span, degree)?)
    })
}

/// Fit a local polynomial at one possibly fractional position per group.
pub fn loess_at(input: Expr, x: f64, span: f64, degree: u8) -> Expr {
    reduce(input, move |y| Ok(crate::loess_at(y, x, span, degree)?))
}
/// Real FFT as interleaved real and imaginary values.
#[cfg(feature = "spectral")]
pub fn rfft(input: Expr) -> Expr {
    map(input, |y| {
        Ok(stats::rfft(y).iter().flat_map(|z| [z.re, z.im]).collect())
    })
}
/// Invert interleaved real FFT bins.
#[cfg(feature = "spectral")]
pub fn irfft(input: Expr, n: usize) -> Expr {
    map(input, move |y| {
        if n == 0 || y.len() / 2 != n / 2 + 1 || !y.len().is_multiple_of(2) {
            return Err("invalid real spectrum length".into());
        }
        let bins: Vec<_> = y
            .as_chunks::<2>()
            .0
            .iter()
            .map(|z| stats::Complex::new(z[0], z[1]))
            .collect();
        Ok(stats::irfft(&bins, n))
    })
}
/// Real FFT frequency bins at sampling frequency fs.
#[cfg(feature = "spectral")]
pub fn rfftfreq(input: Expr, fs: f64) -> Expr {
    map(input, move |y| Ok(stats::rfftfreq(y.len(), fs)))
}
/// Periodogram power at each frequency.
#[cfg(feature = "spectral")]
pub fn periodogram(input: Expr, fs: f64) -> Expr {
    map(input, move |y| Ok(stats::periodogram(y, fs).power))
}
/// Welch power at each frequency.
#[cfg(feature = "spectral")]
pub fn welch(input: Expr, options: stats::WelchOpts) -> Expr {
    map(input, move |y| Ok(stats::welch(y, options).power))
}
/// ADF statistic for a specified regression and lag selection.
pub fn adf(input: Expr, options: tests::AdfOpts) -> Expr {
    reduce(input, move |y| Ok(tests::adf(y, options).statistic))
}
/// Compute the Ljung-Box statistic, p-value and degrees of freedom of a fitted model.
pub fn arima_ljung_box(input: Expr, options: crate::ArimaOpts, lags: usize) -> Expr {
    map(input, move |y| {
        let lb = crate::arima(y, options)?.ljung_box(lags);
        Ok(vec![lb.q, lb.p_value, lb.df as f64])
    })
}
/// Automatic order selection and forecast means for each group.
pub fn auto_arima(input: Expr, options: crate::AutoArimaOpts, steps: usize) -> Expr {
    map(input, move |y| {
        Ok(crate::auto_arima(y, options)?.forecast(steps))
    })
}
/// Evaluate selected catch22 or catch24 features in the supplied order.
#[cfg(feature = "catch22")]
pub fn features(input: Expr, features: Vec<crate::transforms::features::catch22::Feature>) -> Expr {
    map(input, move |y| {
        Ok(crate::transforms::features::catch22::Catch22::new(y).features(&features))
    })
}
/// Return a full catch22 vector per group.
#[cfg(feature = "catch22")]
pub fn catch22(input: Expr) -> Expr {
    map(input, |y| {
        Ok(crate::transforms::features::catch22::catch22(y).to_vec())
    })
}
/// Return a full catch24 vector per group.
#[cfg(feature = "catch22")]
pub fn catch24(input: Expr) -> Expr {
    map(input, |y| {
        Ok(crate::transforms::features::catch22::catch24(y).to_vec())
    })
}

macro_rules! forecasts {
    ($($name:ident($($arg:ident:$ty:ty),*)),* $(,)?) => {$(
        #[doc=concat!("Forecast means per group using [`fn@crate::",stringify!($name),"`].")]
        pub fn $name(input:Expr,$($arg:$ty,)* steps:usize)->Expr{
            map(input,move |y|Ok(crate::$name(y,$($arg.clone()),*)?.forecast(steps)))
        }
    )*}
}

forecasts!(
    naive(),
    drift(),
    historic_average(),
    seasonal_naive(period: u32),
    auto_ets(period: usize),
    auto_holt_winters(opts: crate::AutoHoltWintersOpts),
    holt_winters(opts: crate::HoltWintersOpts),
    croston(opts: crate::CrostonOpts),
    theta(opts: crate::ThetaOpts),
    dynamic_theta(opts: crate::ThetaOpts),
);

macro_rules! statistics {
    ($($name:ident($($arg:ident:$ty:ty),*)),* $(,)?)=>{$(
        #[doc=concat!("Per-group test statistic for [`crate::diagnostics::",stringify!($name),"`].")]
        pub fn $name(input:Expr,$($arg:$ty),*)->Expr{
            reduce(input,move |y|Ok(tests::$name(y,$($arg.clone()),*).statistic))
        }
    )*}
}
statistics!(
    kpss(regression: tests::KpssRegression),
    phillips_perron(opts: tests::PhillipsPerronOpts),
    zivot_andrews(opts: tests::ZivotAndrewsOpts),
    qs_test(period: usize),
    friedman_test(period: usize),
    kruskal_wallis_test(period: usize),
    canova_hansen(period: usize),
    ocsb(period: usize, opts: tests::OcsbOpts),
    jarque_bera(),
    shapiro_wilk(),
    lilliefors(),
    kolmogorov_smirnov(mean: f64, sd: f64),
    arch_lm(lags: Option<usize>),
);

/// Ljung-Box Q for residuals with a specified number of estimated parameters.
pub fn ljung_box(input: Expr, lags: usize, fitted_params: usize) -> Expr {
    reduce(input, move |y| {
        Ok(tests::ljung_box(y, lags, fitted_params).q)
    })
}
/// Estimated number of ordinary differences.
pub fn ndiffs(input: Expr, max_d: u32) -> Expr {
    reduce(input, move |y| Ok(tests::ndiffs(y, max_d) as f64))
}
/// Estimated number of seasonal differences.
pub fn nsdiffs(input: Expr, period: u32, max_d: u32) -> Expr {
    reduce(input, move |y| Ok(tests::nsdiffs(y, period, max_d) as f64))
}
/// Seasonal strength per group.
pub fn seasonal_strength(input: Expr, period: u32) -> Expr {
    reduce(input, move |y| Ok(tests::seasonal_strength(y, period)))
}

macro_rules! distances {
    ($($name:ident($($arg:ident:$ty:ty),*)),* $(,)?)=>{$(
        #[doc=concat!("Distance between two series in each group using [`crate::stats::",stringify!($name),"`].")]
        pub fn $name(a:Expr,b:Expr,$($arg:$ty),*)->Expr{
            reduce_with(a,[b],move |v|Ok(stats::$name(v[0],v[1],$($arg),*)?))
        }
    )*}
}
distances!(
    dtw(),
    euclidean(),
    sbd(),
    soft_dtw(gamma: f64),
    soft_dtw_divergence(gamma: f64),
    lb_keogh(window: usize)
);

/// Target followed by lags in caller order, omitting rows without full history.
pub fn lag_matrix(input: Expr, lags: Vec<usize>) -> Expr {
    matrix(input, move |y| {
        let lag = crate::transforms::features::lag_matrix(y, &lags)?;
        Ok(lag
            .target
            .iter()
            .enumerate()
            .map(|(i, &target)| {
                std::iter::once(target)
                    .chain(lag.columns.iter().map(|c| c[i]))
                    .collect()
            })
            .collect())
    })
}
/// Time index starting at the given offset.
pub fn linear_trend(input: Expr, start: usize) -> Expr {
    map(input, move |y| {
        Ok(crate::transforms::features::linear_trend(y.len(), start))
    })
}
/// Residuals from regressing a target on one or more numeric predictors.
pub fn regression_residuals(
    input: Expr,
    predictors: Vec<Expr>,
    opts: crate::RegressionOpts,
) -> Expr {
    map_with(input, predictors, move |v| {
        Ok(crate::linear_regression(v[0], &v[1..], opts)?.residuals)
    })
}
/// Fitted values for ordinary least squares.
pub fn regression_fitted(input: Expr, predictors: Vec<Expr>, opts: crate::RegressionOpts) -> Expr {
    map_with(input, predictors, move |v| {
        Ok(crate::linear_regression(v[0], &v[1..], opts)?.fitted)
    })
}
