//! Long-form exports for grouped, synthetic and irregular data.
use super::{
    ActivityDataset, Anomalies, Changes, LabeledDataset, Sales, TimedSeries, TourismSeries,
};

/// Convert a dataset or forecast to a table in observation order.
/// Import this trait to call the conversion methods on slices and panels.
pub trait DatasetTable {
    /// Build a Polars frame.
    #[cfg(feature = "polars")]
    fn to_polars(&self) -> polars::prelude::PolarsResult<polars::prelude::DataFrame>;
    /// Build an Arrow record batch.
    #[cfg(feature = "arrow")]
    fn to_arrow(&self) -> Result<arrow::record_batch::RecordBatch, arrow::error::ArrowError>;
}

enum Values {
    Numbers(Vec<f64>),
    Indices(Vec<i64>),
    Labels(Vec<String>),
    Days(Vec<i32>),
    #[cfg(feature = "models")]
    Times(Vec<i64>),
    Flags(Vec<bool>),
}
use Values::{Days, Flags, Indices, Labels, Numbers};
type Fields = Vec<(&'static str, Values)>;
trait Layout {
    fn columns(&self) -> Result<Fields, String>;
}

impl<T: Layout + ?Sized> DatasetTable for T {
    #[cfg(feature = "polars")]
    fn to_polars(&self) -> polars::prelude::PolarsResult<polars::prelude::DataFrame> {
        use polars::prelude::{Column, DataFrame, DataType, PolarsError};
        let fields = self
            .columns()
            .map_err(|e| PolarsError::ComputeError(e.into()))?;
        let mut columns = Vec::new();
        for (name, v) in fields {
            let name = name.into();
            columns.push(match v {
                Numbers(x) => Column::new(name, x),
                Indices(x) => Column::new(name, x),
                Labels(x) => Column::new(name, x),
                Flags(x) => Column::new(name, x),
                Days(x) => Column::new(name, x).cast(&DataType::Date)?,
                #[cfg(feature = "models")]
                Values::Times(x) => Column::new(name, x).cast(&DataType::Datetime(
                    polars::prelude::TimeUnit::Milliseconds,
                    None,
                ))?,
            });
        }
        DataFrame::new(columns.first().map_or(0, Column::len), columns)
    }

    #[cfg(feature = "arrow")]
    fn to_arrow(&self) -> Result<arrow::record_batch::RecordBatch, arrow::error::ArrowError> {
        use arrow::{
            array::{ArrayRef, BooleanArray, Date32Array, Float64Array, Int64Array, StringArray},
            error::ArrowError,
            record_batch::RecordBatch,
        };
        use std::sync::Arc;
        let fields = self.columns().map_err(ArrowError::InvalidArgumentError)?;
        RecordBatch::try_from_iter(fields.into_iter().map(|(name, v)| {
            let array: ArrayRef = match v {
                Numbers(x) => Arc::new(Float64Array::from(x)),
                Indices(x) => Arc::new(Int64Array::from(x)),
                Labels(x) => Arc::new(StringArray::from(x)),
                Flags(x) => Arc::new(BooleanArray::from(x)),
                Days(x) => Arc::new(Date32Array::from(x)),
                #[cfg(feature = "models")]
                Values::Times(x) => Arc::new(arrow::array::TimestampMillisecondArray::from(x)),
            };
            (name, array)
        }))
    }
}

fn steps(n: usize) -> Values {
    Indices((0..n as i64).collect())
}
impl Layout for TimedSeries {
    fn columns(&self) -> Result<Fields, String> {
        let mut fields = vec![
            ("timestamp", Numbers(self.timestamps.clone())),
            ("y", Numbers(self.values.clone())),
        ];
        if let Some(truth) = &self.truth {
            fields.push(("truth", Numbers(truth.clone())))
        }
        Ok(fields)
    }
}
impl Layout for Anomalies {
    fn columns(&self) -> Result<Fields, String> {
        Ok(vec![
            ("step", steps(self.values.len())),
            ("y", Numbers(self.values.clone())),
            ("clean", Numbers(self.clean.clone())),
            (
                "label",
                Indices(self.labels.iter().map(|&v| v.into()).collect()),
            ),
        ])
    }
}
impl Layout for Changes {
    fn columns(&self) -> Result<Fields, String> {
        let mut changes = vec![false; self.values.len()];
        for &i in &self.points {
            *changes.get_mut(i).ok_or("Change point outside series")? = true;
        }
        Ok(vec![
            ("step", steps(self.values.len())),
            ("y", Numbers(self.values.clone())),
            ("level", Numbers(self.levels.clone())),
            ("change", Flags(changes)),
        ])
    }
}
impl Layout for [f64] {
    fn columns(&self) -> Result<Fields, String> {
        Ok(vec![
            ("step", steps(self.len())),
            ("y", Numbers(self.to_vec())),
        ])
    }
}
fn signals(
    x: &[Vec<f64>],
    y: &[usize],
    names: &[&str],
    subjects: Option<&[usize]>,
) -> Result<Fields, String> {
    let (mut ids, mut samples, mut values, mut labels, mut classes, mut people) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for (i, row) in x.iter().enumerate() {
        let label = *y.get(i).ok_or("Missing signal label")?;
        let class = names.get(label).ok_or("Unknown signal label")?;
        for (j, &v) in row.iter().enumerate() {
            ids.push(i as i64);
            samples.push(j as i64);
            values.push(v);
            labels.push(label as i64);
            classes.push(class.to_string());
            if let Some(s) = subjects {
                people.push(*s.get(i).ok_or("Missing subject")? as i64)
            }
        }
    }
    let mut fields = vec![
        ("series", Indices(ids)),
        ("sample", Indices(samples)),
        ("y", Numbers(values)),
        ("label", Indices(labels)),
        ("class_name", Labels(classes)),
    ];
    if subjects.is_some() {
        fields.push(("subject", Indices(people)))
    }
    Ok(fields)
}
impl Layout for ActivityDataset {
    fn columns(&self) -> Result<Fields, String> {
        signals(&self.x, &self.y, self.class_names, Some(&self.subjects))
    }
}
impl Layout for LabeledDataset {
    fn columns(&self) -> Result<Fields, String> {
        signals(&self.x, &self.y, &self.class_names, None)
    }
}
impl Layout for Sales {
    fn columns(&self) -> Result<Fields, String> {
        let (mut nodes, mut parents, mut days, mut values) = (vec![], vec![], vec![], vec![]);
        for (i, row) in self.values.iter().enumerate() {
            let node = self.names.get(i).ok_or("Missing hierarchy name")?;
            let parent = self
                .parents
                .get(i)
                .ok_or("Missing hierarchy parent")?
                .map_or(-1, |p| p as i64);
            for (j, &v) in row.iter().enumerate() {
                nodes.push(node.clone());
                parents.push(parent);
                days.push(j as i64);
                values.push(v)
            }
        }
        Ok(vec![
            ("node", Labels(nodes)),
            ("parent", Indices(parents)),
            ("day", Indices(days)),
            ("y", Numbers(values)),
        ])
    }
}
impl Layout for [TourismSeries] {
    fn columns(&self) -> Result<Fields, String> {
        let (mut states, mut regions, mut purposes, mut days, mut values) =
            (vec![], vec![], vec![], vec![], vec![]);
        let start = chrono::NaiveDate::from_ymd_opt(1998, 1, 1).unwrap();
        for series in self {
            for (i, &v) in series.values.iter().enumerate() {
                let date = start
                    .checked_add_months(chrono::Months::new(3 * i as u32))
                    .ok_or("Quarter out of range")?;
                states.push(series.state.to_owned());
                regions.push(series.region.to_owned());
                purposes.push(series.purpose.to_owned());
                days.push((date - chrono::NaiveDate::default()).num_days() as i32);
                values.push(v)
            }
        }
        Ok(vec![
            ("state", Labels(states)),
            ("region", Labels(regions)),
            ("purpose", Labels(purposes)),
            ("date", Days(days)),
            ("y", Numbers(values)),
        ])
    }
}
#[cfg(feature = "models")]
impl Layout for super::DatedForecast {
    fn columns(&self) -> Result<Fields, String> {
        Ok(vec![
            (
                "date",
                Values::Times(
                    self.dates
                        .iter()
                        .map(|t| t.and_utc().timestamp_millis())
                        .collect(),
                ),
            ),
            ("mean", Numbers(self.forecast.mean.clone())),
            ("lower", Numbers(self.forecast.lower.clone())),
            ("upper", Numbers(self.forecast.upper.clone())),
        ])
    }
}
