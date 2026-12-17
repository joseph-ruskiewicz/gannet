//! Polars adapters for gannet. Enabled with the `polars` feature.
//!
//! Enable `polars-lazy` and import `gannet::polars_compat::GannetExpr`
//! for scaling, smoothing, gap filling, decomposition, forecasting and metrics.
//! Use `by` to order each series and `every` to validate timestamp spacing.
//!
//! Thin wrappers that pull a `Series`' contiguous `f64` buffer, run the
//! core algorithm on it, and pack the result back as a `Series` or
//! `DataFrame`. The cost is at most one contiguous-slice extraction per
//! call (free for single-chunk no-null Series, one `rechunk` otherwise).
//!
//! Null policy: any null in an input column returns
//! `PolarsCompatError::HasNulls`. Use `Series::drop_nulls` upstream or
//! the `Missing::Interpolate` option for STL / `seasonal_decompose` if
//! you want imputation. The gap fills ([`forward_fill`],
//! [`backward_fill`], [`linear_interpolate`]) are the exception: nulls
//! are what they fill.
//!
//! The same-length transforms ([`standardize`], [`ewma`], [`detrend`],
//! and the rest) read a single-chunk, no-null `Series` in place and
//! hand their output buffer to Polars without a copy.
//!
//! Clustering takes a collection of series in one of two layouts. The
//! `*_columns` functions read a `DataFrame` where each Float64 column is
//! one series, so every series has the same length. The `*_series`
//! functions read one `List(Float64)` `Series` where each row is one
//! series, so lengths may differ (useful with DTW and k-medoids).

use std::borrow::Cow;

use polars::prelude::*;

use crate::error::{
    BoxCoxError, DetrendError, LoessError, SeasonalDecomposeError, StlError, YeoJohnsonError,
};
use crate::error::{ClusteringError, DistanceError};
use crate::models::clustering::{
    KMeansFit, KMeansOpts, KMedoidsFit, KMedoidsOpts, KShapeFit, KShapeOpts, kmeans as core_kmeans,
    kmedoids as core_kmedoids, kshape as core_kshape,
};
use crate::stats::{Metric, pairwise_distances as core_pairwise};
use crate::transforms::impute::try_linear_interpolate as interpolate_missing;
use crate::transforms::smoothing::loess as core_loess;
use crate::transforms::{
    self as core, DecomposeMode, Lambda, Missing, OutputDistribution, SeasonalDecomposeOpts,
    StlOpts, seasonal_decompose as core_sd, stl as core_stl,
};

/// Errors returned by the Polars adapters.
#[derive(Debug, thiserror::Error)]
pub enum PolarsCompatError {
    /// The named column is not a Float64 series.
    #[error("column '{0}' is not Float64")]
    NotFloat64(String),
    /// The named column is not a `List(Float64)` series.
    #[error("column '{0}' is not List(Float64)")]
    NotFloat64List(String),
    /// The named column contains nulls, which gannet does not accept.
    #[error("column '{col}' has {nulls} null(s); gannet requires non-null inputs")]
    HasNulls {
        /// Name of the offending column.
        col: String,
        /// Number of null entries found.
        nulls: usize,
    },
    /// An error propagated from Polars itself.
    #[error(transparent)]
    Polars(#[from] polars::error::PolarsError),
    /// An error propagated from the core LOESS routine.
    #[error(transparent)]
    Loess(#[from] LoessError),
    /// An error propagated from the core STL routine.
    #[error(transparent)]
    Stl(#[from] StlError),
    /// An error propagated from the core seasonal-decompose routine.
    #[error(transparent)]
    SeasonalDecompose(#[from] SeasonalDecomposeError),
    /// An error propagated from the core Box-Cox transform.
    #[error(transparent)]
    BoxCox(#[from] BoxCoxError),
    /// An error propagated from the core Yeo-Johnson transform.
    #[error(transparent)]
    YeoJohnson(#[from] YeoJohnsonError),
    /// An error propagated from the core detrending routine.
    #[error(transparent)]
    Detrend(#[from] DetrendError),
    /// An error propagated from the core clustering models.
    #[error(transparent)]
    Clustering(#[from] ClusteringError),
    /// An error propagated from the core distances, or centroids of
    /// different lengths passed to `centroids_frame`.
    #[error(transparent)]
    Distance(#[from] DistanceError),
}

/// Pull a `Series`' values into a `Vec<f64>`. Errors if the series
/// isn't Float64. Nulls are handled per `missing`: `Missing::Error`
/// fails fast with `HasNulls`, `Missing::Interpolate` substitutes
/// `f64::NAN` so the core's linear-interpolation path picks them up.
fn series_to_vec(s: &Series, missing: Missing) -> Result<Vec<f64>, PolarsCompatError> {
    let ca = s
        .f64()
        .map_err(|_| PolarsCompatError::NotFloat64(s.name().to_string()))?;
    if ca.null_count() == 0 {
        return Ok(ca.into_no_null_iter().collect());
    }
    match missing {
        Missing::Error => Err(PolarsCompatError::HasNulls {
            col: s.name().to_string(),
            nulls: ca.null_count(),
        }),
        Missing::Interpolate => Ok(ca.iter().map(|opt| opt.unwrap_or(f64::NAN)).collect()),
    }
}

/// LOESS on a Polars `Series`. `missing` controls how Polars nulls are
/// handled: `Missing::Error` (the typical choice) fails fast with
/// `HasNulls`; `Missing::Interpolate` linearly fills nulls (and any
/// pre-existing `NaN`/`Inf`) at the polars layer before the LOESS fit.
/// Output keeps the input's name and has no NaN edges — at imputed
/// positions, the output is the smoother's estimate.
pub fn loess(
    s: &Series,
    span: f64,
    degree: u8,
    missing: Missing,
) -> Result<Series, PolarsCompatError> {
    let v = prepare_for_loess(s, missing)?;
    let out = core_loess(&v, span, degree)?;
    Ok(Series::new(s.name().clone(), out))
}

/// Extract a Series' values for LOESS, applying the missing-data
/// policy. With `Missing::Interpolate` we run our linear-interpolation
/// helper *before* calling the core, since the core `loess()` has no
/// `Missing` option of its own.
fn prepare_for_loess(s: &Series, missing: Missing) -> Result<Vec<f64>, PolarsCompatError> {
    let v = series_to_vec(s, missing)?;
    match missing {
        Missing::Error => Ok(v),
        Missing::Interpolate => {
            if v.iter().any(|x| !x.is_finite()) {
                interpolate_missing(&v).ok_or(PolarsCompatError::Loess(LoessError::Empty))
            } else {
                Ok(v)
            }
        }
    }
}

/// Output of a single-series seasonal-trend decomposition. Each
/// component is a same-length `Series` named after its role — the
/// caller can rename or assemble into a DataFrame via `df!` if needed.
#[derive(Debug, Clone)]
pub struct PolarsDecomposition {
    /// Trend component, as a `Series` named `"trend"`.
    pub trend: Series,
    /// Seasonal component, as a `Series` named `"seasonal"`.
    pub seasonal: Series,
    /// Residual component, as a `Series` named `"residual"`.
    pub residual: Series,
}

fn decomp_to_struct(d: crate::transforms::Decomposition) -> PolarsDecomposition {
    PolarsDecomposition {
        trend: Series::new("trend".into(), d.trend),
        seasonal: Series::new("seasonal".into(), d.seasonal),
        residual: Series::new("residual".into(), d.residual),
    }
}

/// Cleveland 1990 STL on a Polars `Series`. Returns a
/// `PolarsDecomposition` whose three `Series` reconstruct `s`
/// (additive: `trend + seasonal + residual`; multiplicative:
/// `trend * seasonal * residual`). Honours `opts.missing` — set to
/// `Missing::Interpolate` to linearly fill Polars nulls before the
/// decomposition (residual will be NaN at those positions on output).
pub fn stl(s: &Series, opts: StlOpts) -> Result<PolarsDecomposition, PolarsCompatError> {
    let v = series_to_vec(s, opts.missing())?;
    Ok(decomp_to_struct(core_stl(&v, opts)?))
}

/// Classical seasonal_decompose on a Polars `Series`. Same output shape
/// as `stl`, but `trend` and `residual` are `NaN` at the first/last
/// `period/2` positions where the centred MA can't be computed.
/// Honours `opts.missing` the same way `stl` does.
pub fn seasonal_decompose(
    s: &Series,
    opts: SeasonalDecomposeOpts,
) -> Result<PolarsDecomposition, PolarsCompatError> {
    let v = series_to_vec(s, opts.missing())?;
    Ok(decomp_to_struct(core_sd(&v, opts)?))
}

// ── Batched (multi-column) adapters ─────────────────────────────────────

/// Output of a batched seasonal-trend decomposition. Each field is a
/// `DataFrame` with the same schema as the input (one Float64 column
/// per input series).
#[derive(Debug, Clone)]
pub struct PolarsDecompositionBatch {
    /// Trend components, one Float64 column per input series.
    pub trend: DataFrame,
    /// Seasonal components, one Float64 column per input series.
    pub seasonal: DataFrame,
    /// Residual components, one Float64 column per input series.
    pub residual: DataFrame,
}

/// Validate that every column is Float64 and convert to `Vec<f64>`.
/// Nulls handled per `missing` (see `series_to_vec`).
fn validated_columns(df: &DataFrame, missing: Missing) -> Result<Vec<Vec<f64>>, PolarsCompatError> {
    let mut out = Vec::with_capacity(df.width());
    for col in df.columns() {
        out.push(series_to_vec(col.as_materialized_series(), missing)?);
    }
    Ok(out)
}

fn rebuild_df(schema_src: &DataFrame, cols: Vec<Vec<f64>>) -> Result<DataFrame, PolarsCompatError> {
    let columns: Vec<Column> = schema_src
        .columns()
        .iter()
        .zip(cols)
        .map(|(src, vals)| Series::new(src.name().clone(), vals).into_column())
        .collect();
    DataFrame::new(schema_src.height(), columns).map_err(PolarsCompatError::Polars)
}

/// LOESS over every column of `df`. Returns a `DataFrame` with the same
/// schema where each column is the smoothed input. Routes through the
/// shared batched LOESS path when the `arrow` feature is also enabled
/// (so polars+arrow users get the SIMD kernel); otherwise falls back to
/// rayon-over-columns scalar LOESS.
pub fn loess_batch(
    df: &DataFrame,
    span: f64,
    degree: u8,
    missing: Missing,
) -> Result<DataFrame, PolarsCompatError> {
    let mut cols = validated_columns(df, missing)?;
    if matches!(missing, Missing::Interpolate) {
        for col in cols.iter_mut() {
            if col.iter().any(|x| !x.is_finite()) {
                *col =
                    interpolate_missing(col).ok_or(PolarsCompatError::Loess(LoessError::Empty))?;
            }
        }
    }
    let outs = run_loess_batch(&cols, span, degree)?;
    rebuild_df(df, outs)
}

#[cfg(feature = "arrow")]
fn run_loess_batch(
    cols: &[Vec<f64>],
    span: f64,
    degree: u8,
) -> Result<Vec<Vec<f64>>, PolarsCompatError> {
    let n = cols.first().map(|c| c.len()).unwrap_or(0);
    let mut outs: Vec<Vec<f64>> = (0..cols.len()).map(|_| vec![0.0; n]).collect();
    let col_refs: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
    crate::transforms::smoothing::loess_batch::loess_batch_simd(
        &col_refs, span, degree, &mut outs,
    )?;
    Ok(outs)
}

#[cfg(not(feature = "arrow"))]
fn run_loess_batch(
    cols: &[Vec<f64>],
    span: f64,
    degree: u8,
) -> Result<Vec<Vec<f64>>, PolarsCompatError> {
    use rayon::prelude::*;
    let results: Result<Vec<Vec<f64>>, LoessError> = cols
        .par_iter()
        .map(|c| core_loess(c, span, degree))
        .collect();
    Ok(results?)
}

fn decomposition_frames(
    df: &DataFrame,
    parts: Vec<crate::transforms::Decomposition>,
) -> Result<PolarsDecompositionBatch, PolarsCompatError> {
    let mut trend = Vec::with_capacity(parts.len());
    let mut seasonal = Vec::with_capacity(parts.len());
    let mut residual = Vec::with_capacity(parts.len());
    for d in parts {
        trend.push(d.trend);
        seasonal.push(d.seasonal);
        residual.push(d.residual);
    }
    Ok(PolarsDecompositionBatch {
        trend: rebuild_df(df, trend)?,
        seasonal: rebuild_df(df, seasonal)?,
        residual: rebuild_df(df, residual)?,
    })
}

/// STL over every column. Returns three same-shape DataFrames in a
/// `PolarsDecompositionBatch`.
pub fn stl_batch(
    df: &DataFrame,
    opts: StlOpts,
) -> Result<PolarsDecompositionBatch, PolarsCompatError> {
    use rayon::prelude::*;
    let cols = validated_columns(df, opts.missing())?;
    let parts: Result<Vec<crate::transforms::Decomposition>, StlError> =
        cols.par_iter().map(|c| core_stl(c, opts.clone())).collect();
    decomposition_frames(df, parts?)
}

/// Classical seasonal_decompose over every column.
pub fn seasonal_decompose_batch(
    df: &DataFrame,
    opts: SeasonalDecomposeOpts,
) -> Result<PolarsDecompositionBatch, PolarsCompatError> {
    use rayon::prelude::*;
    let cols = validated_columns(df, opts.missing())?;
    let parts: Result<Vec<crate::transforms::Decomposition>, SeasonalDecomposeError> =
        cols.par_iter().map(|c| core_sd(c, opts.clone())).collect();
    decomposition_frames(df, parts?)
}

// ── Same-length transforms ──────────────────────────────────────────────
//
// Each takes a Float64 `Series` and returns one of the same length and
// name. `NaN` values are handled as the core functions handle them.

/// Borrow a `Series`' values when it is one chunk with no nulls, and
/// copy them out otherwise. Nulls are an error.
fn values(s: &Series) -> Result<Cow<'_, [f64]>, PolarsCompatError> {
    let ca = s
        .f64()
        .map_err(|_| PolarsCompatError::NotFloat64(s.name().to_string()))?;
    if ca.null_count() > 0 {
        return Err(PolarsCompatError::HasNulls {
            col: s.name().to_string(),
            nulls: ca.null_count(),
        });
    }
    Ok(match ca.cont_slice() {
        Ok(slice) => Cow::Borrowed(slice),
        Err(_) => Cow::Owned(ca.into_no_null_iter().collect()),
    })
}

/// A `Series` named after `like` that takes over `out` without a copy.
fn same_name(like: &Series, out: Vec<f64>) -> Series {
    Float64Chunked::from_vec(like.name().clone(), out).into_series()
}

/// Subtract the mean. See [`center`](crate::transforms::center).
pub fn center(s: &Series) -> Result<Series, PolarsCompatError> {
    Ok(same_name(s, core::center(&values(s)?)))
}

/// Subtract the mean and divide by the sample standard deviation. See
/// [`standardize`](crate::transforms::standardize).
pub fn standardize(s: &Series) -> Result<Series, PolarsCompatError> {
    Ok(same_name(s, core::standardize(&values(s)?)))
}

/// Rescale into `[0, 1]`. See
/// [`min_max_scale`](crate::transforms::min_max_scale).
pub fn min_max_scale(s: &Series) -> Result<Series, PolarsCompatError> {
    Ok(same_name(s, core::min_max_scale(&values(s)?)))
}

/// Subtract the median and divide by the interquartile range. See
/// [`robust_scale`](crate::transforms::robust_scale).
pub fn robust_scale(s: &Series) -> Result<Series, PolarsCompatError> {
    Ok(same_name(s, core::robust_scale(&values(s)?)))
}

/// Map a `Series` onto a uniform or normal distribution by its own
/// quantiles. See
/// [`quantile_transform`](crate::transforms::quantile_transform).
pub fn quantile_transform(
    s: &Series,
    output: OutputDistribution,
) -> Result<Series, PolarsCompatError> {
    Ok(same_name(s, core::quantile_transform(&values(s)?, output)))
}

/// Output of a power transform on a `Series`: the transformed values
/// and the λ that was used.
#[derive(Debug, Clone)]
pub struct PolarsPowerTransform {
    /// The transformed series, named after the input.
    pub transformed: Series,
    /// The λ applied: the caller's, or the estimate.
    pub lambda: f64,
}

/// Box-Cox transform of a strictly positive `Series`. `lambda` is a
/// number or a [`Lambda`] estimator. See
/// [`box_cox`](crate::transforms::box_cox).
pub fn box_cox(
    s: &Series,
    lambda: impl Into<Lambda>,
) -> Result<PolarsPowerTransform, PolarsCompatError> {
    let out = core::box_cox(&values(s)?, lambda)?;
    Ok(PolarsPowerTransform {
        transformed: same_name(s, out.transformed),
        lambda: out.lambda,
    })
}

/// Undo [`box_cox`] for a given λ.
pub fn inv_box_cox(s: &Series, lambda: f64) -> Result<Series, PolarsCompatError> {
    Ok(same_name(s, core::inv_box_cox(&values(s)?, lambda)?))
}

/// Yeo-Johnson transform of a `Series`. `lambda` is a number or a
/// [`Lambda`] estimator. See
/// [`yeo_johnson`](crate::transforms::yeo_johnson).
pub fn yeo_johnson(
    s: &Series,
    lambda: impl Into<Lambda>,
) -> Result<PolarsPowerTransform, PolarsCompatError> {
    let out = core::yeo_johnson(&values(s)?, lambda)?;
    Ok(PolarsPowerTransform {
        transformed: same_name(s, out.transformed),
        lambda: out.lambda,
    })
}

/// Undo [`yeo_johnson`] for a given λ.
pub fn inv_yeo_johnson(s: &Series, lambda: f64) -> Result<Series, PolarsCompatError> {
    Ok(same_name(s, core::inv_yeo_johnson(&values(s)?, lambda)?))
}

/// Centred moving average. The first and last `window / 2` values are
/// `NaN`. See [`sma`](crate::transforms::sma).
pub fn sma(s: &Series, window: usize) -> Result<Series, PolarsCompatError> {
    Ok(same_name(s, core::sma(&values(s)?, window)))
}

/// Exponentially weighted moving average with smoothing factor `alpha`
/// in `(0, 1]`. See [`ewma`](crate::transforms::ewma).
pub fn ewma(s: &Series, alpha: f64) -> Result<Series, PolarsCompatError> {
    Ok(same_name(s, core::ewma(&values(s)?, alpha)))
}

/// Subtract a least-squares polynomial trend of the given `degree`.
/// See [`detrend`](crate::transforms::detrend).
pub fn detrend(s: &Series, degree: usize) -> Result<Series, PolarsCompatError> {
    Ok(same_name(s, core::detrend(&values(s)?, degree)?))
}

/// Remove the seasonal pattern of the given `period`. See
/// [`deseasonalize`](crate::transforms::deseasonalize).
pub fn deseasonalize(
    s: &Series,
    period: u32,
    mode: DecomposeMode,
) -> Result<Series, PolarsCompatError> {
    Ok(same_name(
        s,
        core::deseasonalize(&values(s)?, period, mode)?,
    ))
}

/// Run a gap fill. Nulls and non-finite values both count as missing.
/// A row the fill can't reach keeps what it had: a null stays null and
/// a `NaN` stays `NaN`.
fn fill(s: &Series, fill: fn(&[f64]) -> Vec<f64>) -> Result<Series, PolarsCompatError> {
    let ca = s
        .f64()
        .map_err(|_| PolarsCompatError::NotFloat64(s.name().to_string()))?;
    if ca.null_count() == 0 {
        return Ok(same_name(s, fill(&values(s)?)));
    }
    let input: Vec<f64> = ca.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    let out: Float64Chunked = fill(&input)
        .into_iter()
        .zip(ca.iter())
        .map(|(filled, was)| (filled.is_finite() || was.is_some()).then_some(filled))
        .collect();
    Ok(out.with_name(s.name().clone()).into_series())
}

/// Replace each missing value (null or non-finite) with the last value
/// before it. See [`forward_fill`](crate::transforms::forward_fill).
pub fn forward_fill(s: &Series) -> Result<Series, PolarsCompatError> {
    fill(s, core::forward_fill)
}

/// Replace each missing value (null or non-finite) with the next value
/// after it. See [`backward_fill`](crate::transforms::backward_fill).
pub fn backward_fill(s: &Series) -> Result<Series, PolarsCompatError> {
    fill(s, core::backward_fill)
}

/// Fill each gap (nulls or non-finite values) with a straight line
/// between its neighbours. See
/// [`linear_interpolate`](crate::transforms::linear_interpolate).
pub fn linear_interpolate(s: &Series) -> Result<Series, PolarsCompatError> {
    fill(s, core::linear_interpolate)
}

// ── Clustering ──────────────────────────────────────────────────────────
//
// Two layouts. Wide: each Float64 column of a `DataFrame` is one series,
// and labels come back in column order. List: each row of a
// `List(Float64)` `Series` is one series, lengths may differ, and labels
// come back in row order. The fits are the core fit types unchanged;
// use `labels_series` and `centroids_frame` to turn them into Polars.

/// Validate a `List(Float64)` series and convert each row to `Vec<f64>`.
/// A null row or a null inside a row returns `HasNulls`, counting both.
fn list_rows(s: &Series) -> Result<Vec<Vec<f64>>, PolarsCompatError> {
    let not_list = || PolarsCompatError::NotFloat64List(s.name().to_string());
    let ca = s.list().map_err(|_| not_list())?;
    if ca.inner_dtype() != &DataType::Float64 {
        return Err(not_list());
    }
    let mut nulls = ca.null_count();
    let mut out = Vec::with_capacity(ca.len());
    for i in 0..ca.len() {
        let Some(row) = ca.get_as_series(i) else {
            continue;
        };
        let row = row.f64().map_err(|_| not_list())?;
        nulls += row.null_count();
        out.push(row.into_no_null_iter().collect());
    }
    if nulls > 0 {
        return Err(PolarsCompatError::HasNulls {
            col: s.name().to_string(),
            nulls,
        });
    }
    Ok(out)
}

/// k-means over the columns of `df`, one series per Float64 column.
/// `fit.labels[j]` is the cluster of column `j`. See
/// [`kmeans`](crate::models::clustering::kmeans) for the options.
pub fn kmeans_columns(df: &DataFrame, opts: KMeansOpts) -> Result<KMeansFit, PolarsCompatError> {
    let cols = validated_columns(df, Missing::Error)?;
    Ok(core_kmeans(&cols, opts)?)
}

/// k-means over the rows of a `List(Float64)` series, one series per
/// row. Rows may differ in length under DTW and soft-DTW; Euclidean
/// needs them equal. `fit.labels[i]` is the cluster of row `i`.
pub fn kmeans_series(s: &Series, opts: KMeansOpts) -> Result<KMeansFit, PolarsCompatError> {
    let rows = list_rows(s)?;
    Ok(core_kmeans(&rows, opts)?)
}

/// k-Shape over the columns of `df`, one series per Float64 column.
/// See [`kshape`](crate::models::clustering::kshape).
pub fn kshape_columns(df: &DataFrame, opts: KShapeOpts) -> Result<KShapeFit, PolarsCompatError> {
    let cols = validated_columns(df, Missing::Error)?;
    Ok(core_kshape(&cols, opts)?)
}

/// k-Shape over the rows of a `List(Float64)` series. k-Shape needs
/// every row to have the same length.
pub fn kshape_series(s: &Series, opts: KShapeOpts) -> Result<KShapeFit, PolarsCompatError> {
    let rows = list_rows(s)?;
    Ok(core_kshape(&rows, opts)?)
}

/// k-medoids over the columns of `df`, one series per Float64 column.
/// `fit.medoid_indices` are column positions. See
/// [`kmedoids`](crate::models::clustering::kmedoids).
pub fn kmedoids_columns(
    df: &DataFrame,
    opts: KMedoidsOpts,
) -> Result<KMedoidsFit, PolarsCompatError> {
    let cols = validated_columns(df, Missing::Error)?;
    Ok(core_kmedoids(&cols, opts)?)
}

/// k-medoids over the rows of a `List(Float64)` series. Rows may differ
/// in length under any metric but Euclidean. `fit.medoid_indices` are
/// row positions.
pub fn kmedoids_series(s: &Series, opts: KMedoidsOpts) -> Result<KMedoidsFit, PolarsCompatError> {
    let rows = list_rows(s)?;
    Ok(core_kmedoids(&rows, opts)?)
}

fn square_frame(
    names: Vec<PlSmallStr>,
    dist: Vec<Vec<f64>>,
) -> Result<DataFrame, PolarsCompatError> {
    // The matrix is symmetric, so row j read as a column is column j.
    let height = dist.len();
    let columns: Vec<Column> = names
        .into_iter()
        .zip(dist)
        .map(|(name, vals)| Series::new(name, vals).into_column())
        .collect();
    DataFrame::new(height, columns).map_err(PolarsCompatError::Polars)
}

/// Distance between every pair of columns of `df`, as a square
/// `DataFrame`. Column `j` and row `j` both stand for input column `j`,
/// and the output columns keep the input names. See
/// [`pairwise_distances`](crate::stats::pairwise_distances).
pub fn pairwise_distances_columns(
    df: &DataFrame,
    metric: Metric,
) -> Result<DataFrame, PolarsCompatError> {
    let cols = validated_columns(df, Missing::Error)?;
    let dist = core_pairwise(&cols, metric)?;
    let names = df.columns().iter().map(|c| c.name().clone()).collect();
    square_frame(names, dist)
}

/// Distance between every pair of rows of a `List(Float64)` series, as
/// a square `DataFrame`. Column `"j"` and row `j` both stand for input
/// row `j`.
pub fn pairwise_distances_series(
    s: &Series,
    metric: Metric,
) -> Result<DataFrame, PolarsCompatError> {
    let rows = list_rows(s)?;
    let dist = core_pairwise(&rows, metric)?;
    let names = (0..dist.len()).map(|j| j.to_string().into()).collect();
    square_frame(names, dist)
}

/// Cluster labels as a UInt32 `Series` named `"cluster"`. Rename it
/// with `Series::with_name` to attach it to a frame that already has
/// that column.
pub fn labels_series(labels: &[usize]) -> Series {
    let vals: Vec<u32> = labels.iter().map(|&l| l as u32).collect();
    Series::new("cluster".into(), vals)
}

/// Centroids (or medoids) as a `DataFrame` with one Float64 column per
/// cluster, named `"cluster_0"`, `"cluster_1"`, and so on. Fails with
/// `DistanceError::LengthMismatch` when the centroids differ in length,
/// which DTW k-means can produce from rows of different lengths.
pub fn centroids_frame(centroids: &[Vec<f64>]) -> Result<DataFrame, PolarsCompatError> {
    let height = centroids.first().map_or(0, |c| c.len());
    if let Some(c) = centroids.iter().find(|c| c.len() != height) {
        return Err(DistanceError::LengthMismatch {
            expected: height,
            got: c.len(),
        }
        .into());
    }
    let columns: Vec<Column> = centroids
        .iter()
        .enumerate()
        .map(|(j, c)| Series::new(format!("cluster_{j}").into(), c.clone()).into_column())
        .collect();
    DataFrame::new(height, columns).map_err(PolarsCompatError::Polars)
}

#[cfg(feature = "polars-lazy")]
mod arima;
#[cfg(feature = "polars-lazy")]
mod expressions;
#[cfg(feature = "polars-lazy")]
mod lazy;
#[cfg(feature = "polars-lazy")]
mod time;
#[cfg(feature = "polars-lazy")]
mod transforms;
#[cfg(feature = "polars-lazy")]
#[cfg_attr(docsrs, doc(cfg(feature = "polars-lazy")))]
pub use arima::ArimaExpr;
#[cfg(feature = "polars-lazy")]
#[cfg_attr(docsrs, doc(cfg(feature = "polars-lazy")))]
pub use lazy::GannetExpr;
#[cfg(feature = "polars-lazy")]
#[cfg_attr(docsrs, doc(cfg(feature = "polars-lazy")))]
pub use time::TimeExpr;
#[cfg(feature = "polars-lazy")]
#[cfg_attr(docsrs, doc(cfg(feature = "polars-lazy")))]
pub use transforms::Transform;

#[cfg(feature = "polars-lazy")]
#[cfg_attr(docsrs, doc(cfg(feature = "polars-lazy")))]
pub mod analysis;
