//! Apache Arrow adapters for gannet. Enabled with the `arrow` feature.
//!
//! Thin wrappers that unpack `Float64Array` / `RecordBatch` into the
//! borrowed-slice form the core API uses, then repackage the outputs as
//! Arrow. The point is interop with Polars, DataFusion, DuckDB, PyArrow,
//! and Parquet — not a performance win.
//!
//! Null policy: any null in an input array returns `ArrowError::HasNulls`.
//! Use `arrow::compute::filter` or Polars' `drop_nulls` upstream if you
//! want statsmodels-style `missing='drop'` semantics. The gap fills
//! ([`forward_fill`], [`backward_fill`], [`linear_interpolate`]) are the
//! exception: nulls are what they fill.
//!
//! Clustering reads a collection of series from a `RecordBatch` (one
//! series per Float64 column, equal lengths) or from a `ListArray` of
//! Float64 (one series per row, lengths may differ).

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, Float64Array, GenericListArray, OffsetSizeTrait, RecordBatch, UInt32Array,
};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use rayon::prelude::*;

use crate::error::{
    BoxCoxError, DetrendError, LoessError, SeasonalDecomposeError, StlError, YeoJohnsonError,
};
use crate::error::{ClusteringError, DistanceError};
use crate::models::clustering::{
    kmeans as kmeans_core, kmedoids as kmedoids_core, kshape as kshape_core, KMeansFit, KMeansOpts,
    KMedoidsFit, KMedoidsOpts, KShapeFit, KShapeOpts,
};
use crate::stats::{pairwise_distances as pairwise_core, Metric};
use crate::transforms::smoothing::loess as loess_core;
use crate::transforms::{
    self as core, seasonal_decompose as sd_core, stl as stl_core, DecomposeMode, Decomposition,
    Lambda, OutputDistribution, SeasonalDecomposeOpts, StlOpts,
};

/// Errors from the Arrow compatibility adapters.
#[derive(Debug, thiserror::Error)]
pub enum ArrowError {
    /// A column contains nulls, which gannet does not accept.
    #[error("column '{col}' has {nulls} nulls; gannet requires non-null inputs")]
    HasNulls {
        /// Name of the offending column.
        col: String,
        /// Number of null values found in the column.
        nulls: usize,
    },
    /// A column has an unsupported Arrow type; only `Float64` is accepted.
    #[error("column '{col}' has type {got}; expected Float64")]
    WrongType {
        /// Name of the offending column.
        col: String,
        /// The actual Arrow data type of the column.
        got: DataType,
    },
    /// An error propagated from the LOESS smoother.
    #[error(transparent)]
    Loess(#[from] LoessError),
    /// An error propagated from STL decomposition.
    #[error(transparent)]
    Stl(#[from] StlError),
    /// An error propagated from classical seasonal decomposition.
    #[error(transparent)]
    SeasonalDecompose(#[from] SeasonalDecomposeError),
    /// An error propagated from the Box-Cox transform.
    #[error(transparent)]
    BoxCox(#[from] BoxCoxError),
    /// An error propagated from the Yeo-Johnson transform.
    #[error(transparent)]
    YeoJohnson(#[from] YeoJohnsonError),
    /// An error propagated from detrending.
    #[error(transparent)]
    Detrend(#[from] DetrendError),
    /// An error propagated from the clustering models.
    #[error(transparent)]
    Clustering(#[from] ClusteringError),
    /// An error propagated from the distances.
    #[error(transparent)]
    Distance(#[from] DistanceError),
}

fn as_slice<'a>(arr: &'a Float64Array, name: &str) -> Result<&'a [f64], ArrowError> {
    if arr.null_count() > 0 {
        return Err(ArrowError::HasNulls {
            col: name.into(),
            nulls: arr.null_count(),
        });
    }
    Ok(arr.values())
}

fn float_col<'a>(batch: &'a RecordBatch, j: usize) -> Result<&'a Float64Array, ArrowError> {
    let field = batch.schema().field(j).clone();
    let arr = batch.column(j);
    arr.as_any()
        .downcast_ref::<Float64Array>()
        .ok_or(ArrowError::WrongType {
            col: field.name().clone(),
            got: arr.data_type().clone(),
        })
}

/// LOESS on an Arrow `Float64Array`. Output array length equals input length.
pub fn loess(y: &Float64Array, span: f64, degree: u8) -> Result<Float64Array, ArrowError> {
    let out = loess_core(as_slice(y, "y")?, span, degree)?;
    Ok(Float64Array::from(out))
}

fn decomposition_to_batch(d: Decomposition) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("trend", DataType::Float64, true),
        Field::new("seasonal", DataType::Float64, true),
        Field::new("residual", DataType::Float64, true),
    ]));
    let cols: Vec<ArrayRef> = vec![
        Arc::new(Float64Array::from(d.trend)),
        Arc::new(Float64Array::from(d.seasonal)),
        Arc::new(Float64Array::from(d.residual)),
    ];
    RecordBatch::try_new(schema, cols).expect("schema/columns match by construction")
}

/// Cleveland 1990 STL on an Arrow series. Returns a `RecordBatch` with
/// `trend`, `seasonal`, `residual` columns.
pub fn stl(y: &Float64Array, opts: StlOpts) -> Result<RecordBatch, ArrowError> {
    Ok(decomposition_to_batch(stl_core(as_slice(y, "y")?, opts)?))
}

/// Classical seasonal_decompose on an Arrow series. Returns a `RecordBatch`
/// with `trend`, `seasonal`, `residual` columns; the first/last `period/2`
/// rows of `trend`/`residual` are NaN (encoded as Arrow NaN, not nulls).
pub fn seasonal_decompose(
    y: &Float64Array,
    opts: SeasonalDecomposeOpts,
) -> Result<RecordBatch, ArrowError> {
    Ok(decomposition_to_batch(sd_core(as_slice(y, "y")?, opts)?))
}

// ── Batched (multi-column) adapters ─────────────────────────────────────
//
// All three functions take a `RecordBatch` of `Float64` series and apply
// the same operation to every column. The output schema matches the
// input (same field names, same order). Validation is performed up
// front for the whole batch, so a malformed column fails fast before
// any compute starts.
//
// `loess_batch` for degree 0/1 runs through a hand-rolled `core::arch`
// cross-column SIMD kernel — see `crate::transforms::smoothing::loess_batch`. The
// tricube weights and `Σw·dx^r` moments depend only on the shared
// x-grid, so one scalar pass per output point feeds an L-wide SIMD
// accumulator for the per-column `Σw·y` and `Σw·dx·y`, with the 2×2
// normal-equation solve broadcast across lanes. AVX2+FMA on x86_64
// (4 f64 lanes, runtime CPUID-gated), NEON on aarch64 (2 f64 lanes);
// elsewhere we fall back to per-column scalar LOESS via rayon.
// `stl_batch` and `seasonal_decompose_batch` still parallelise
// per-column with rayon; STL's inner LOESS is the natural next
// candidate but isn't done yet.

/// Output of a batched seasonal-trend decomposition. Each component is a
/// `RecordBatch` with the same schema as the input — column `j` of `trend`
/// is the trend of input column `j`, and similarly for `seasonal` /
/// `residual`.
#[derive(Debug, Clone)]
pub struct DecompositionBatch {
    /// Trend component, column `j` matching input column `j`.
    pub trend: RecordBatch,
    /// Seasonal component, column `j` matching input column `j`.
    pub seasonal: RecordBatch,
    /// Residual component, column `j` matching input column `j`.
    pub residual: RecordBatch,
}

/// Validate that every column is `Float64` and null-free, returning the
/// per-column borrowed slices in input order.
fn validated_columns<'a>(batch: &'a RecordBatch) -> Result<Vec<&'a [f64]>, ArrowError> {
    let p = batch.num_columns();
    let mut out = Vec::with_capacity(p);
    for j in 0..p {
        let arr = float_col(batch, j)?;
        out.push(as_slice(arr, batch.schema().field(j).name())?);
    }
    Ok(out)
}

/// Build a `RecordBatch` from `cols` using the supplied schema.
fn batch_from_columns(schema: SchemaRef, cols: Vec<Vec<f64>>) -> RecordBatch {
    let arrays: Vec<ArrayRef> = cols
        .into_iter()
        .map(|c| Arc::new(Float64Array::from(c)) as ArrayRef)
        .collect();
    RecordBatch::try_new(schema, arrays).expect("schema/columns match by construction")
}

/// LOESS over every column of `batch`. Returns a `RecordBatch` with the
/// same schema, where each column is the smoothed input.
///
/// For `degree` 0 and 1 this uses a hand-rolled `core::arch`
/// cross-column SIMD kernel (`crate::transforms::smoothing::loess_batch::loess_batch_simd`);
/// for `degree=2` it falls back to per-column scalar LOESS parallelised
/// across columns with rayon.
pub fn loess_batch(batch: &RecordBatch, span: f64, degree: u8) -> Result<RecordBatch, ArrowError> {
    let cols = validated_columns(batch)?;
    let n = batch.num_rows();

    if degree <= 1 {
        let mut out: Vec<Vec<f64>> = (0..cols.len()).map(|_| vec![0.0; n]).collect();
        crate::transforms::smoothing::loess_batch::loess_batch_simd(&cols, span, degree, &mut out)?;
        return Ok(batch_from_columns(batch.schema(), out));
    }

    let smoothed: Result<Vec<Vec<f64>>, LoessError> = cols
        .par_iter()
        .map(|c| loess_core(c, span, degree))
        .collect();
    Ok(batch_from_columns(batch.schema(), smoothed?))
}

fn empty_like(schema: SchemaRef, n: usize) -> Vec<Vec<f64>> {
    (0..schema.fields().len()).map(|_| vec![0.0; n]).collect()
}

/// STL over every column of `batch`. Returns `DecompositionBatch` whose
/// three fields share the input schema; column `j` of each field is the
/// decomposition of input column `j`.
pub fn stl_batch(batch: &RecordBatch, opts: StlOpts) -> Result<DecompositionBatch, ArrowError> {
    let cols = validated_columns(batch)?;
    let parts: Result<Vec<Decomposition>, StlError> =
        cols.par_iter().map(|c| stl_core(c, opts.clone())).collect();
    let parts = parts?;
    let n = batch.num_rows();
    let mut trend = empty_like(batch.schema(), n);
    let mut seasonal = empty_like(batch.schema(), n);
    let mut residual = empty_like(batch.schema(), n);
    for (j, d) in parts.into_iter().enumerate() {
        trend[j] = d.trend;
        seasonal[j] = d.seasonal;
        residual[j] = d.residual;
    }
    Ok(DecompositionBatch {
        trend: batch_from_columns(batch.schema(), trend),
        seasonal: batch_from_columns(batch.schema(), seasonal),
        residual: batch_from_columns(batch.schema(), residual),
    })
}

/// Classical seasonal_decompose over every column of `batch`. Returns
/// `DecompositionBatch` whose three fields share the input schema. NaN
/// edges (first/last `period/2` rows of trend and residual) are preserved
/// per column.
pub fn seasonal_decompose_batch(
    batch: &RecordBatch,
    opts: SeasonalDecomposeOpts,
) -> Result<DecompositionBatch, ArrowError> {
    let cols = validated_columns(batch)?;
    let parts: Result<Vec<Decomposition>, SeasonalDecomposeError> =
        cols.par_iter().map(|c| sd_core(c, opts.clone())).collect();
    let parts = parts?;
    let n = batch.num_rows();
    let mut trend = empty_like(batch.schema(), n);
    let mut seasonal = empty_like(batch.schema(), n);
    let mut residual = empty_like(batch.schema(), n);
    for (j, d) in parts.into_iter().enumerate() {
        trend[j] = d.trend;
        seasonal[j] = d.seasonal;
        residual[j] = d.residual;
    }
    Ok(DecompositionBatch {
        trend: batch_from_columns(batch.schema(), trend),
        seasonal: batch_from_columns(batch.schema(), seasonal),
        residual: batch_from_columns(batch.schema(), residual),
    })
}

// ── Same-length transforms ──────────────────────────────────────────────
//
// Each takes a `Float64Array` and returns one of the same length. The
// input's buffer is read in place. `NaN` values are handled as the core
// functions handle them.

/// Subtract the mean. See [`center`](crate::transforms::center).
pub fn center(y: &Float64Array) -> Result<Float64Array, ArrowError> {
    Ok(core::center(as_slice(y, "y")?).into())
}

/// Subtract the mean and divide by the sample standard deviation. See
/// [`standardize`](crate::transforms::standardize).
pub fn standardize(y: &Float64Array) -> Result<Float64Array, ArrowError> {
    Ok(core::standardize(as_slice(y, "y")?).into())
}

/// Rescale into `[0, 1]`. See
/// [`min_max_scale`](crate::transforms::min_max_scale).
pub fn min_max_scale(y: &Float64Array) -> Result<Float64Array, ArrowError> {
    Ok(core::min_max_scale(as_slice(y, "y")?).into())
}

/// Subtract the median and divide by the interquartile range. See
/// [`robust_scale`](crate::transforms::robust_scale).
pub fn robust_scale(y: &Float64Array) -> Result<Float64Array, ArrowError> {
    Ok(core::robust_scale(as_slice(y, "y")?).into())
}

/// Map an array onto a uniform or normal distribution by its own
/// quantiles. See
/// [`quantile_transform`](crate::transforms::quantile_transform).
pub fn quantile_transform(
    y: &Float64Array,
    output: OutputDistribution,
) -> Result<Float64Array, ArrowError> {
    Ok(core::quantile_transform(as_slice(y, "y")?, output).into())
}

/// Output of a power transform on an Arrow array: the transformed
/// values and the λ that was used.
#[derive(Debug, Clone)]
pub struct PowerTransform {
    /// The transformed array, the same length as the input.
    pub transformed: Float64Array,
    /// The λ applied: the caller's, or the estimate.
    pub lambda: f64,
}

/// Box-Cox transform of a strictly positive array. `lambda` is a number
/// or a [`Lambda`] estimator. See [`box_cox`](crate::transforms::box_cox).
pub fn box_cox(y: &Float64Array, lambda: impl Into<Lambda>) -> Result<PowerTransform, ArrowError> {
    let out = core::box_cox(as_slice(y, "y")?, lambda)?;
    Ok(PowerTransform {
        transformed: out.transformed.into(),
        lambda: out.lambda,
    })
}

/// Undo [`box_cox`] for a given λ.
pub fn inv_box_cox(y: &Float64Array, lambda: f64) -> Result<Float64Array, ArrowError> {
    Ok(core::inv_box_cox(as_slice(y, "y")?, lambda)?.into())
}

/// Yeo-Johnson transform of an array. `lambda` is a number or a
/// [`Lambda`] estimator. See
/// [`yeo_johnson`](crate::transforms::yeo_johnson).
pub fn yeo_johnson(
    y: &Float64Array,
    lambda: impl Into<Lambda>,
) -> Result<PowerTransform, ArrowError> {
    let out = core::yeo_johnson(as_slice(y, "y")?, lambda)?;
    Ok(PowerTransform {
        transformed: out.transformed.into(),
        lambda: out.lambda,
    })
}

/// Undo [`yeo_johnson`] for a given λ.
pub fn inv_yeo_johnson(y: &Float64Array, lambda: f64) -> Result<Float64Array, ArrowError> {
    Ok(core::inv_yeo_johnson(as_slice(y, "y")?, lambda)?.into())
}

/// Centred moving average. The first and last `window / 2` values are
/// `NaN`, not nulls. See [`sma`](crate::transforms::sma).
pub fn sma(y: &Float64Array, window: usize) -> Result<Float64Array, ArrowError> {
    Ok(core::sma(as_slice(y, "y")?, window).into())
}

/// Exponentially weighted moving average with smoothing factor `alpha`
/// in `(0, 1]`. See [`ewma`](crate::transforms::ewma).
pub fn ewma(y: &Float64Array, alpha: f64) -> Result<Float64Array, ArrowError> {
    Ok(core::ewma(as_slice(y, "y")?, alpha).into())
}

/// Subtract a least-squares polynomial trend of the given `degree`.
/// See [`detrend`](crate::transforms::detrend).
pub fn detrend(y: &Float64Array, degree: usize) -> Result<Float64Array, ArrowError> {
    Ok(core::detrend(as_slice(y, "y")?, degree)?.into())
}

/// Remove the seasonal pattern of the given `period`. See
/// [`deseasonalize`](crate::transforms::deseasonalize).
pub fn deseasonalize(
    y: &Float64Array,
    period: u32,
    mode: DecomposeMode,
) -> Result<Float64Array, ArrowError> {
    Ok(core::deseasonalize(as_slice(y, "y")?, period, mode)?.into())
}

/// Run a gap fill. Nulls and non-finite values both count as missing.
/// A slot the fill can't reach keeps what it had: a null stays null and
/// a `NaN` stays `NaN`.
fn fill(y: &Float64Array, fill: fn(&[f64]) -> Vec<f64>) -> Float64Array {
    if y.null_count() == 0 {
        return fill(y.values()).into();
    }
    let input: Vec<f64> = y.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    fill(&input)
        .into_iter()
        .zip(y.iter())
        .map(|(filled, was)| (filled.is_finite() || was.is_some()).then_some(filled))
        .collect()
}

/// Replace each missing value (null or non-finite) with the last value
/// before it. See [`forward_fill`](crate::transforms::forward_fill).
pub fn forward_fill(y: &Float64Array) -> Float64Array {
    fill(y, core::forward_fill)
}

/// Replace each missing value (null or non-finite) with the next value
/// after it. See [`backward_fill`](crate::transforms::backward_fill).
pub fn backward_fill(y: &Float64Array) -> Float64Array {
    fill(y, core::backward_fill)
}

/// Fill each gap (nulls or non-finite values) with a straight line
/// between its neighbours. See
/// [`linear_interpolate`](crate::transforms::linear_interpolate).
pub fn linear_interpolate(y: &Float64Array) -> Float64Array {
    fill(y, core::linear_interpolate)
}

// ── Clustering ──────────────────────────────────────────────────────────
//
// `*_batch` reads one series per `Float64` column of a `RecordBatch`, and
// labels come back in column order. `*_list` reads one series per row of
// a `ListArray` (or `LargeListArray`) of `Float64`, borrowing each row
// from the child buffer without copying, and labels come back in row
// order. The fits are the core fit types; `labels_array` turns labels
// into Arrow.

/// Validate a list of `Float64` and borrow each row as a slice. A null
/// row or a null value inside a row returns `HasNulls`, counting both.
fn list_rows<O: OffsetSizeTrait>(list: &GenericListArray<O>) -> Result<Vec<&[f64]>, ArrowError> {
    let child = list.values();
    let values = child
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or(ArrowError::WrongType {
            col: "list".into(),
            got: child.data_type().clone(),
        })?;
    let mut nulls = list.null_count();
    let mut out = Vec::with_capacity(list.len());
    for (i, w) in list.value_offsets().windows(2).enumerate() {
        if list.is_null(i) {
            continue;
        }
        let (start, end) = (w[0].as_usize(), w[1].as_usize());
        nulls += (start..end).filter(|&k| values.is_null(k)).count();
        out.push(&values.values()[start..end]);
    }
    if nulls > 0 {
        return Err(ArrowError::HasNulls {
            col: "list".into(),
            nulls,
        });
    }
    Ok(out)
}

/// k-means over the columns of `batch`, one series per `Float64` column.
/// `fit.labels[j]` is the cluster of column `j`. See
/// [`kmeans`](crate::models::clustering::kmeans) for the options.
pub fn kmeans_batch(batch: &RecordBatch, opts: KMeansOpts) -> Result<KMeansFit, ArrowError> {
    Ok(kmeans_core(&validated_columns(batch)?, opts)?)
}

/// k-means over the rows of a list of `Float64`. Rows may differ in
/// length under DTW and soft-DTW; Euclidean needs them equal.
pub fn kmeans_list<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    opts: KMeansOpts,
) -> Result<KMeansFit, ArrowError> {
    Ok(kmeans_core(&list_rows(list)?, opts)?)
}

/// k-Shape over the columns of `batch`. See
/// [`kshape`](crate::models::clustering::kshape).
pub fn kshape_batch(batch: &RecordBatch, opts: KShapeOpts) -> Result<KShapeFit, ArrowError> {
    Ok(kshape_core(&validated_columns(batch)?, opts)?)
}

/// k-Shape over the rows of a list of `Float64`. Every row must have the
/// same length.
pub fn kshape_list<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    opts: KShapeOpts,
) -> Result<KShapeFit, ArrowError> {
    Ok(kshape_core(&list_rows(list)?, opts)?)
}

/// k-medoids over the columns of `batch`. `fit.medoid_indices` are column
/// positions. See [`kmedoids`](crate::models::clustering::kmedoids).
pub fn kmedoids_batch(batch: &RecordBatch, opts: KMedoidsOpts) -> Result<KMedoidsFit, ArrowError> {
    Ok(kmedoids_core(&validated_columns(batch)?, opts)?)
}

/// k-medoids over the rows of a list of `Float64`. Rows may differ in
/// length under any metric but Euclidean.
pub fn kmedoids_list<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    opts: KMedoidsOpts,
) -> Result<KMedoidsFit, ArrowError> {
    Ok(kmedoids_core(&list_rows(list)?, opts)?)
}

/// Distance between every pair of columns of `batch`, as a square
/// `RecordBatch` with the input schema: row `i` of column `j` is the
/// distance between input columns `i` and `j`. See
/// [`pairwise_distances`](crate::stats::pairwise_distances).
pub fn pairwise_distances_batch(
    batch: &RecordBatch,
    metric: Metric,
) -> Result<RecordBatch, ArrowError> {
    let dist = pairwise_core(&validated_columns(batch)?, metric)?;
    Ok(square_batch(batch.schema(), dist))
}

/// Distance between every pair of rows of a list of `Float64`, as a
/// square `RecordBatch` whose columns are named `"0"`, `"1"`, and so on:
/// row `i` of column `"j"` is the distance between input rows `i` and `j`.
pub fn pairwise_distances_list<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    metric: Metric,
) -> Result<RecordBatch, ArrowError> {
    let dist = pairwise_core(&list_rows(list)?, metric)?;
    let fields: Vec<Field> = (0..dist.len())
        .map(|j| Field::new(j.to_string(), DataType::Float64, false))
        .collect();
    Ok(square_batch(Arc::new(Schema::new(fields)), dist))
}

/// Pack a symmetric distance matrix as a `RecordBatch`: row `j` read as a
/// column is column `j`. Sets the row count so an empty input gives an
/// empty batch instead of failing.
fn square_batch(schema: SchemaRef, dist: Vec<Vec<f64>>) -> RecordBatch {
    let n = dist.len();
    let arrays: Vec<ArrayRef> = dist
        .into_iter()
        .map(|c| Arc::new(Float64Array::from(c)) as ArrayRef)
        .collect();
    let options = arrow::array::RecordBatchOptions::new().with_row_count(Some(n));
    RecordBatch::try_new_with_options(schema, arrays, &options)
        .expect("schema/columns match by construction")
}

/// Cluster labels as a `UInt32Array`.
pub fn labels_array(labels: &[usize]) -> UInt32Array {
    labels
        .iter()
        .map(|&l| l as u32)
        .collect::<Vec<u32>>()
        .into()
}
