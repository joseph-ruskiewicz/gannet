//! Polars adapters for gannet. Enabled with the `polars` feature.
//!
//! Thin wrappers that pull a `Series`' contiguous `f64` buffer, run the
//! core algorithm on it, and pack the result back as a `Series` or
//! `DataFrame`. The cost is at most one contiguous-slice extraction per
//! call (free for single-chunk no-null Series, one `rechunk` otherwise).
//!
//! Null policy: any null in an input column returns
//! `PolarsCompatError::HasNulls`. Use `Series::drop_nulls` upstream or
//! the `Missing::Interpolate` option for STL / `seasonal_decompose` if
//! you want imputation.

use polars::prelude::*;

use crate::error::{LoessError, SeasonalDecomposeError, StlError};
use crate::transforms::impute::try_linear_interpolate as interpolate_missing;
use crate::transforms::smoothing::loess as core_loess;
use crate::transforms::{
    seasonal_decompose as core_sd, stl as core_stl, Missing, SeasonalDecomposeOpts, StlOpts,
};

/// Errors returned by the Polars adapters.
#[derive(Debug, thiserror::Error)]
pub enum PolarsCompatError {
    /// The named column is not a Float64 series.
    #[error("column '{0}' is not Float64")]
    NotFloat64(String),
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
                interpolate_missing(&v).ok_or_else(|| PolarsCompatError::Loess(LoessError::Empty))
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
    let height = cols.first().map(|c| c.len()).unwrap_or(0);
    let columns: Vec<Column> = schema_src
        .columns()
        .iter()
        .zip(cols.into_iter())
        .map(|(src, vals)| Series::new(src.name().clone(), vals).into_column())
        .collect();
    DataFrame::new(height, columns).map_err(PolarsCompatError::Polars)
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
                *col = interpolate_missing(col)
                    .ok_or_else(|| PolarsCompatError::Loess(LoessError::Empty))?;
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

fn allocate_outs(n: usize, p: usize) -> Vec<Vec<f64>> {
    (0..p).map(|_| vec![0.0; n]).collect()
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
    let parts = parts?;
    let n = if cols.is_empty() { 0 } else { cols[0].len() };
    let p = cols.len();
    let mut trend = allocate_outs(n, p);
    let mut seasonal = allocate_outs(n, p);
    let mut residual = allocate_outs(n, p);
    for (j, d) in parts.into_iter().enumerate() {
        trend[j] = d.trend;
        seasonal[j] = d.seasonal;
        residual[j] = d.residual;
    }
    Ok(PolarsDecompositionBatch {
        trend: rebuild_df(df, trend)?,
        seasonal: rebuild_df(df, seasonal)?,
        residual: rebuild_df(df, residual)?,
    })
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
    let parts = parts?;
    let n = if cols.is_empty() { 0 } else { cols[0].len() };
    let p = cols.len();
    let mut trend = allocate_outs(n, p);
    let mut seasonal = allocate_outs(n, p);
    let mut residual = allocate_outs(n, p);
    for (j, d) in parts.into_iter().enumerate() {
        trend[j] = d.trend;
        seasonal[j] = d.seasonal;
        residual[j] = d.residual;
    }
    Ok(PolarsDecompositionBatch {
        trend: rebuild_df(df, trend)?,
        seasonal: rebuild_df(df, seasonal)?,
        residual: rebuild_df(df, residual)?,
    })
}
