use super::Dataset;

impl<S> std::ops::Deref for Dataset<S> {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        &self.values
    }
}

impl<S> AsRef<[f64]> for Dataset<S> {
    fn as_ref(&self) -> &[f64] {
        &self.values
    }
}

#[cfg(any(feature = "arrow", feature = "polars"))]
mod tables {
    use super::Dataset;
    use crate::datasets::Frequency::*;
    use chrono::NaiveDate;

    enum Dates {
        Days(Vec<i32>),
        Millis(Vec<i64>),
    }

    impl<S: AsRef<str>> Dataset<S> {
        fn dates(&self) -> Result<Dates, String> {
            let dates = self.dates_for(0, self.len())?;
            if self.frequency == HalfHourly {
                Ok(Dates::Millis(
                    dates
                        .iter()
                        .map(|date| date.and_utc().timestamp_millis())
                        .collect(),
                ))
            } else {
                Ok(Dates::Days(
                    dates
                        .iter()
                        .map(|date| (date.date() - NaiveDate::default()).num_days() as i32)
                        .collect(),
                ))
            }
        }

        /// Build a Polars frame with date, y and any named predictors in observation order.
        #[cfg(feature = "polars")]
        pub fn to_polars(&self) -> polars::prelude::PolarsResult<polars::prelude::DataFrame> {
            use polars::prelude::{Column, DataFrame, DataType, PolarsError, TimeUnit};
            let error = |msg: String| PolarsError::ComputeError(msg.into());
            let date = match self.dates().map_err(error)? {
                Dates::Days(v) => Column::new("date".into(), v).cast(&DataType::Date)?,
                Dates::Millis(v) => Column::new("date".into(), v)
                    .cast(&DataType::Datetime(TimeUnit::Milliseconds, None))?,
            };
            let mut columns = vec![date, Column::new("y".into(), &self.values)];
            for (name, v) in self
                .predictor_columns(self.predictor_names)
                .map_err(error)?
            {
                columns.push(Column::new(name.into(), v));
            }
            DataFrame::new(self.len(), columns)
        }

        /// Build an Arrow record batch with date, y and any named predictors.
        #[cfg(feature = "arrow")]
        pub fn to_arrow(
            &self,
        ) -> Result<arrow::record_batch::RecordBatch, arrow::error::ArrowError> {
            use arrow::{
                array::{ArrayRef, Date32Array, Float64Array, TimestampMillisecondArray},
                error::ArrowError,
                record_batch::RecordBatch,
            };
            use std::sync::Arc;
            let error = ArrowError::InvalidArgumentError;
            let date: ArrayRef = match self.dates().map_err(error)? {
                Dates::Days(v) => Arc::new(Date32Array::from(v)),
                Dates::Millis(v) => Arc::new(TimestampMillisecondArray::from(v)),
            };
            let mut columns = vec![
                ("date", date),
                ("y", Arc::new(Float64Array::from(self.values.clone()))),
            ];
            for (name, v) in self
                .predictor_columns(self.predictor_names)
                .map_err(error)?
            {
                columns.push((name, Arc::new(Float64Array::from(v))));
            }
            RecordBatch::try_from_iter(columns)
        }
    }
}
