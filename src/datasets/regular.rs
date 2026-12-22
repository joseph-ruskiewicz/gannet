//! Calendar-aware operations on regular series.
use super::{Dataset, Frequency, Frequency::*};
use chrono::{Datelike, Duration, Months, NaiveDate, NaiveDateTime, Timelike};

/// A forecast with one calendar timestamp per lead.
#[cfg(feature = "models")]
pub struct DatedForecast {
    /// First observation after training through the last lead.
    pub dates: Vec<NaiveDateTime>,
    /// Predicted values, variances and interval bounds.
    pub forecast: crate::ForecastResult,
}

impl Dataset {
    /// Make a regular series with a runtime start and optional seasonal cycle.
    pub fn from_values(
        values: Vec<f64>,
        start: impl Into<String>,
        frequency: Frequency,
        period: Option<usize>,
    ) -> Result<Dataset<String>, String> {
        let dataset = Dataset {
            name: "custom",
            description: "",
            source: "",
            start: start.into(),
            frequency,
            period,
            values,
            predictors: vec![],
            predictor_names: &[],
        };
        if dataset.period.is_some_and(|p| p < 2) {
            return Err("A seasonal period must be at least two observations".into());
        }
        dataset.origin()?;
        Ok(dataset)
    }
}

impl<S: AsRef<str>> Dataset<S> {
    fn origin(&self) -> Result<NaiveDateTime, String> {
        let start = self.start.as_ref();
        let invalid = || format!("Invalid {:?} period start: {start}", self.frequency);
        let date = match self.frequency {
            HalfHourly => {
                return NaiveDateTime::parse_from_str(start, "%Y-%m-%dT%H:%M")
                    .ok()
                    .filter(|d| matches!(d.minute(), 0 | 30))
                    .ok_or_else(invalid);
            }
            Yearly => format!("{start}-01-01"),
            Quarterly => {
                let (year, q) = start.split_once("-Q").ok_or_else(invalid)?;
                let m = match q {
                    "1" => 1,
                    "2" => 4,
                    "3" => 7,
                    "4" => 10,
                    _ => return Err(invalid()),
                };
                format!("{year}-{m:02}-01")
            }
            Monthly => format!("{start}-01"),
            _ => start.to_string(),
        };
        NaiveDate::parse_from_str(&date, "%Y-%m-%d")
            .map(|d| d.and_time(chrono::NaiveTime::MIN))
            .map_err(|_| invalid())
    }

    /// Compute timestamps starting at an observation offset, including future dates.
    pub fn dates_for(&self, offset: usize, count: usize) -> Result<Vec<NaiveDateTime>, String> {
        let origin = self.origin()?;
        let invalid = || "Observation range exceeds the calendar".to_string();
        (offset..offset.checked_add(count).ok_or_else(invalid)?)
            .map(|i| {
                let i = u32::try_from(i).map_err(|_| invalid())?;
                match self.frequency {
                    Yearly | Quarterly | Monthly => {
                        let months = if self.frequency == Yearly {
                            12
                        } else if self.frequency == Quarterly {
                            3
                        } else {
                            1
                        };
                        origin.checked_add_months(Months::new(
                            i.checked_mul(months).ok_or_else(invalid)?,
                        ))
                    }
                    Weekly => origin.checked_add_signed(Duration::weeks(i64::from(i))),
                    Daily => origin.checked_add_signed(Duration::days(i64::from(i))),
                    HalfHourly => origin.checked_add_signed(Duration::minutes(30 * i64::from(i))),
                }
                .ok_or_else(invalid)
            })
            .collect()
    }

    /// Preserve aligned predictors and the first retained observation's date.
    pub fn slice(&self, range: std::ops::Range<usize>) -> Result<Dataset<String>, String> {
        let values = self
            .values
            .get(range.clone())
            .ok_or("Invalid observation range")?
            .to_vec();
        let date = self.dates_for(range.start, 1)?[0];
        let start = match self.frequency {
            Quarterly => format!("{:04}-Q{}", date.year(), date.month0() / 3 + 1),
            Yearly => date.format("%Y").to_string(),
            Monthly => date.format("%Y-%m").to_string(),
            HalfHourly => date.format("%Y-%m-%dT%H:%M").to_string(),
            _ => date.format("%Y-%m-%d").to_string(),
        };
        let predictors = if self.predictors.is_empty() {
            vec![]
        } else {
            self.predictors
                .get(range)
                .ok_or("Predictor rows do not match observations")?
                .to_vec()
        };
        Ok(Dataset {
            name: self.name,
            description: self.description,
            source: self.source,
            period: self.period,
            frequency: self.frequency,
            predictor_names: self.predictor_names,
            start,
            values,
            predictors,
        })
    }

    /// Hold out the last n observations without shuffling.
    pub fn train_test_split(&self, n: usize) -> Result<(Dataset<String>, Dataset<String>), String> {
        if n == 0 || n >= self.len() {
            return Err("Holdout must leave both training and test observations".into());
        }
        let cut = self.len() - n;
        Ok((self.slice(0..cut)?, self.slice(cut..self.len())?))
    }

    /// Select predictor columns by name in model input order.
    pub fn predictor_columns<'a>(
        &self,
        names: &'a [&'a str],
    ) -> Result<Vec<(&'a str, Vec<f64>)>, String> {
        if (!self.predictor_names.is_empty() && self.predictors.len() != self.len())
            || self
                .predictors
                .iter()
                .any(|row| row.len() != self.predictor_names.len())
        {
            return Err("Predictor dimensions must match observations and column names".into());
        }
        names
            .iter()
            .enumerate()
            .map(|(k, &name)| {
                if names[..k].contains(&name) {
                    return Err(format!("Duplicate predictor: {name}"));
                }
                let i = self
                    .predictor_names
                    .iter()
                    .position(|&n| n == name)
                    .ok_or_else(|| format!("Unknown predictor: {name}"))?;
                Ok((name, self.predictors.iter().map(|row| row[i]).collect()))
            })
            .collect()
    }

    /// Resolve the fixed seasonal period without guessing a cycle.
    pub fn seasonal_period(&self) -> Result<u32, String> {
        self.period
            .and_then(|p| u32::try_from(p).ok())
            .filter(|&p| p >= 2)
            .ok_or_else(|| {
                format!(
                    "{} has no fixed seasonal period. Supply a period explicitly.",
                    self.name
                )
            })
    }

    /// Decompose with the dataset's fixed seasonal period.
    pub fn stl(&self) -> Result<crate::Decomposition, String> {
        crate::stl(self, crate::StlOpts::new(self.seasonal_period()?)).map_err(|e| e.to_string())
    }

    /// Forecast from the end of this training series with dated prediction intervals.
    #[cfg(feature = "models")]
    pub fn forecast(
        &self,
        fit: &impl crate::TryForecaster,
        steps: usize,
        alpha: f64,
    ) -> Result<DatedForecast, String> {
        let forecast = fit
            .forecast_with_intervals_checked(steps, &[], alpha)
            .map_err(|e| e.to_string())?;
        Ok(DatedForecast {
            dates: self.dates_for(self.len(), steps)?,
            forecast,
        })
    }
}

impl<S: AsRef<str>> Dataset<S> {
    /// Fit lag regression and use a consecutive holdout's named predictors.
    /// Pass None for all training columns. The holdout's target is never used.
    #[cfg(feature = "models")]
    pub fn lag_forecast<T: AsRef<str>>(
        &self,
        future: &Dataset<T>,
        names: Option<&[&str]>,
        opts: crate::LagRegressionOpts,
        alpha: f64,
    ) -> Result<DatedForecast, String> {
        let names = names.unwrap_or(self.predictor_names);
        if names.is_empty() {
            return Err(
                "Choose a dataset with predictors or fit a univariate lag regression".into(),
            );
        }
        if !(0.0 < alpha && alpha < 1.0) {
            return Err("Interval alpha must be between zero and one".into());
        }
        let dates = self.dates_for(self.len(), future.len())?;
        if future.is_empty() || future.frequency != self.frequency || future.origin()? != dates[0] {
            return Err("Future predictors must start at the next training period and use the same frequency".into());
        }
        let history = self.predictor_columns(names)?;
        let next = future.predictor_columns(names)?;
        let training: Vec<_> = history.iter().map(|(_, v)| v.as_slice()).collect();
        let prediction: Vec<_> = next.iter().map(|(_, v)| v.as_slice()).collect();
        let fit = crate::lag_regression_with_predictors(self, &training, opts)
            .map_err(|e| e.to_string())?;
        let forecast = fit
            .forecast_intervals_with_predictors(&prediction, alpha)
            .map_err(|e| e.to_string())?;
        Ok(DatedForecast { dates, forecast })
    }

    /// Return a standalone SVG of observations. Gaps are marked along the bottom.
    pub fn plot_svg(&self) -> Result<String, String> {
        use std::fmt::Write;
        if self.is_empty() {
            return Err("Select at least one observation to plot".into());
        }
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for &v in self.iter().filter(|v| v.is_finite()) {
            low = low.min(v);
            high = high.max(v);
        }
        let dates = self.dates_for(0, self.len())?;
        let mut svg = String::from(
            r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 310" role="img" aria-label="Time series"><rect width="840" height="310" fill="white"/><g font-family="sans-serif" font-size="13" fill="midnightblue">"#,
        );
        if low.is_finite() {
            for i in 0..=4 {
                let frac = i as f64 / 4.;
                let y = 242. - 212. * frac;
                let label = low * (1. - frac) + high * frac;
                if low == high && i != 2 {
                    continue;
                }
                write!(svg,r#"<path d="M100 {y}H816" stroke="gainsboro"/><text x="91" y="{}" text-anchor="end">{label:.2}</text>"#,y+4.).unwrap();
            }
        }
        let mut path = String::new();
        let mut command = 'M';
        let scale = low.abs().max(high.abs());
        let mut missing = 0;
        for (i, &v) in self.iter().enumerate() {
            let x = 100. + 716. * i as f64 / (self.len() - 1).max(1) as f64;
            if !v.is_finite() {
                missing += 1;
                write!(svg, r#"<path d="M{x:.1} 248v8" stroke="firebrick"/>"#).unwrap();
                command = 'M';
                continue;
            }
            let frac = if low == high {
                0.5
            } else {
                (v / scale - low / scale) / (high / scale - low / scale)
            };
            let y = 242. - 212. * frac;
            if command == 'M' && self.get(i + 1).is_none_or(|v| !v.is_finite()) {
                write!(
                    svg,
                    r#"<circle cx="{x:.1}" cy="{y:.1}" r="3" fill="teal"/>"#
                )
                .unwrap();
            }
            write!(path, "{command}{x:.1} {y:.1}").unwrap();
            command = 'L';
        }
        write!(svg,r#"<path d="{path}" fill="none" stroke="teal" stroke-width="1.8"/><text x="100" y="281">{}</text><text x="458" y="281" text-anchor="middle">{missing} missing</text><text x="816" y="281" text-anchor="end">{}</text></g></svg>"#,dates[0],dates[dates.len()-1]).unwrap();
        Ok(svg)
    }
}
