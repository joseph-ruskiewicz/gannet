//! Real and synthetic time series, for examples, docs
//! and tests.
//!
//! Each series is compiled into the crate, so loading one needs no file
//! and no network. A loader returns the values with the details a user
//! would otherwise look up: the seasonal period, the frequency, the
//! start date and the source.
//!
//! | Loader | Series | Length | Period |
//! |---|---|---|---|
//! | [`air_passengers`] | Monthly airline passengers, 1949–1960 | 144 | 12 |
//! | [`co2`] | Monthly CO2 at Mauna Loa, 1959–1997 | 468 | 12 |
//! | [`sunspots`] | Yearly sunspot numbers, 1700–2008 | 309 | – |
//! | [`lynx`] | Yearly Canadian lynx trappings, 1821–1934 | 114 | – |
//! | [`nile`] | Yearly flow of the Nile at Aswan, 1871–1970 | 100 | – |
//! | [`bike_sharing`] | Daily Capital Bikeshare rentals, 2011–2012 | 731 | 7 |
//! | [`ausbeer`] | Quarterly Australian beer production, 1956–2010 | 218 | 4 |
//! | [`a10`] | Australian anti-diabetic drug subsidies in millions of AUD | 204 | 12 |
//! | [`elecequip`] | Euro area electrical equipment index, 2005 = 100 | 195 | 12 |
//! | [`uschange`] | US consumption growth in percent | 187 | 4 |
//! | [`elecdemand`] | Victorian electricity demand in GW | 17520 | 48 |
//! | [`gasoline`] | US gasoline supplied in millions of barrels per day | 1355 | – |
//!
//! [`tourism`] returns a separate panel of 304 quarterly series.
//! For explicit elapsed times see [`old_faithful`], [`online_retail`],
//! [`bike_sharing_hourly`], [`co2_observed`] and [`irregular_sampling`].
//! These return a [`TimedSeries`] separately from the regular series in [`list`].
//!
//! [`cbf`] generates the Cylinder-Bell-Funnel set, three labeled classes
//! of series, for clustering and distances.
//!
//! ```
//! let air = gannet::datasets::air_passengers();
//! assert_eq!(air.values.len(), 144);
//! assert_eq!(air.period, Some(12));
//! ```

mod activity;
mod cbf;
mod rng;
mod synthetic;
mod timed;
pub use timed::{
    TimedSeries, bike_sharing_hourly, co2_observed, irregular_sampling, old_faithful, online_retail,
};

pub use activity::{ActivityDataset, Split, human_activity, human_activity_from};
pub use synthetic::{
    Anomalies, Changes, Sales, anomalies, change_points, hierarchical_sales, intermittent_demand,
};

/// Attribution and preparation notes for the UCI datasets.
pub const UCI_ATTRIBUTION: &str = include_str!("data/UCI.md");

pub use cbf::{LabeledDataset, cbf};

/// How often a series is observed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Frequency {
    /// One observation a year.
    Yearly,
    /// One observation a quarter.
    Quarterly,
    /// One observation a month.
    Monthly,
    /// One observation a week.
    Weekly,
    /// One observation every thirty minutes.
    HalfHourly,
    /// One observation a day.
    Daily,
}

/// A bundled series and its details.
#[derive(Debug, Clone, PartialEq)]
pub struct Dataset<S = &'static str> {
    /// The name [`load`] finds it by, which is also its loader's name.
    pub name: &'static str,
    /// What the series measures, with its unit.
    pub description: &'static str,
    /// The observations, oldest first.
    pub values: Vec<f64>,
    /// One predictor row per observation, empty for univariate datasets.
    pub predictors: Vec<Vec<f64>>,
    /// Predictor columns in their original order.
    pub predictor_names: &'static [&'static str],
    /// The seasonal period in observations, if the series has a fixed
    /// one. Sunspots and lynx cycle, but not on a fixed period.
    pub period: Option<usize>,
    /// How often the series is observed.
    pub frequency: Frequency,
    /// When the first observation falls: `YYYY` for yearly, `YYYY-Qn` for quarterly,
    /// `YYYY-MM` for monthly or `YYYY-MM-DD` for daily or weekly. Half-hourly starts include the time.
    pub start: S,
    /// Where the series was published.
    pub source: &'static str,
}

mod conversions;
mod regular;
#[cfg(feature = "models")]
pub use regular::DatedForecast;

/// A series as it is stored: its details and its file.
struct Spec {
    name: &'static str,
    description: &'static str,
    csv: &'static str,
    period: Option<usize>,
    frequency: Frequency,
    start: &'static str,
    source: &'static str,
}

const SPECS: [Spec; 12] = [
    Spec {
        name: "air_passengers",
        description: "Monthly international airline passengers, in thousands",
        csv: include_str!("data/air_passengers.csv"),
        period: Some(12),
        frequency: Frequency::Monthly,
        start: "1949-01",
        source: "Box, Jenkins and Reinsel (1976), Time Series Analysis: \
                 Forecasting and Control, Series G",
    },
    Spec {
        name: "co2",
        description: "Monthly atmospheric CO2 at Mauna Loa, in parts per million",
        csv: include_str!("data/co2.csv"),
        period: Some(12),
        frequency: Frequency::Monthly,
        start: "1959-01",
        source: "Keeling and Whorf (1997), Scripps Institution of Oceanography",
    },
    Spec {
        name: "sunspots",
        description: "Yearly mean sunspot numbers",
        csv: include_str!("data/sunspots.csv"),
        period: None,
        frequency: Frequency::Yearly,
        start: "1700",
        source: "NOAA National Geophysical Data Center",
    },
    Spec {
        name: "lynx",
        description: "Yearly Canadian lynx trappings",
        csv: include_str!("data/lynx.csv"),
        period: None,
        frequency: Frequency::Yearly,
        start: "1821",
        source: "Campbell and Walker (1977), Journal of the Royal \
                 Statistical Society A 140, 411-431",
    },
    Spec {
        name: "nile",
        description: "Yearly flow of the Nile at Aswan, in 10^8 cubic metres",
        csv: include_str!("data/nile.csv"),
        period: None,
        frequency: Frequency::Yearly,
        start: "1871",
        source: "Cobb (1978), Biometrika 65, 243-251",
    },
    Spec {
        name: "bike_sharing",
        description: "Daily Capital Bikeshare rental count",
        csv: include_str!("data/bike_sharing.csv"),
        period: Some(7),
        frequency: Frequency::Daily,
        start: "2011-01-01",
        source: "H. Fanaee-T (2013), Bike Sharing, UCI, https://doi.org/10.24432/C5W894 (CC BY 4.0)",
    },
    Spec {
        name: "ausbeer",
        description: "Quarterly Australian beer production in megalitres",
        csv: include_str!("data/ausbeer.csv"),
        period: Some(4),
        frequency: Frequency::Quarterly,
        start: "1956-Q1",
        source: "Australian Bureau of Statistics, 8301.0.55.001, via fpp2::ausbeer",
    },
    Spec {
        name: "a10",
        description: "Australian anti-diabetic drug subsidies in millions of AUD",
        csv: include_str!("data/a10.csv"),
        period: Some(12),
        frequency: Frequency::Monthly,
        start: "1991-07",
        source: "Australian Health Insurance Commission, via fpp2::a10",
    },
    Spec {
        name: "elecequip",
        description: "Euro area electrical equipment index, 2005 = 100",
        csv: include_str!("data/elecequip.csv"),
        period: Some(12),
        frequency: Frequency::Monthly,
        start: "1996-01",
        source: "Eurostat, via fpp2::elecequip",
    },
    Spec {
        name: "uschange",
        description: "US consumption growth in percent",
        csv: include_str!("data/uschange.csv"),
        period: Some(4),
        frequency: Frequency::Quarterly,
        start: "1970-Q1",
        source: "Federal Reserve Economic Data, via fpp2::uschange",
    },
    Spec {
        name: "elecdemand",
        description: "Victorian electricity demand in GW",
        csv: include_str!("data/elecdemand.csv"),
        period: Some(48),
        frequency: Frequency::HalfHourly,
        start: "2014-01-01T00:00",
        source: "Australian Energy Market Operator and Bureau of Meteorology, via fpp2::elecdemand",
    },
    Spec {
        name: "gasoline",
        description: "US gasoline supplied in millions of barrels per day",
        csv: include_str!("data/gasoline.csv"),
        period: None,
        frequency: Frequency::Weekly,
        start: "1991-02-02",
        source: "US Energy Information Administration, via fpp2::gasoline",
    },
];

impl Spec {
    fn dataset(&self) -> Dataset {
        let predictor_names: &[&str] = match self.name {
            "uschange" => &["Income", "Production", "Savings", "Unemployment"],
            "elecdemand" => &["WorkDay", "Temperature"],
            "bike_sharing" => &[
                "season",
                "yr",
                "mnth",
                "holiday",
                "weekday",
                "workingday",
                "weathersit",
                "temp",
                "atemp",
                "hum",
                "windspeed",
            ],
            _ => &[],
        };
        let mut values = Vec::new();
        let mut predictors = Vec::new();
        for line in self
            .csv
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.starts_with('#'))
        {
            let mut fields = line
                .split(',')
                .map(|v| v.parse::<f64>().expect("numeric bundled data"));
            values.push(fields.next().expect("target column"));
            if !predictor_names.is_empty() {
                predictors.push(fields.collect());
            }
        }
        Dataset {
            name: self.name,
            description: self.description,
            values,
            predictors,
            predictor_names,
            period: self.period,
            frequency: self.frequency,
            start: self.start,
            source: self.source,
        }
    }
}

/// Every bundled series, in the order of the table above.
pub fn list() -> Vec<Dataset> {
    SPECS.iter().map(Spec::dataset).collect()
}

/// The bundled series called `name`, or `None` if there isn't one.
///
/// ```
/// let nile = gannet::datasets::load("nile").unwrap();
/// assert_eq!(nile.start, "1871");
/// assert!(gannet::datasets::load("thames").is_none());
/// ```
pub fn load(name: &str) -> Option<Dataset> {
    SPECS.iter().find(|s| s.name == name).map(Spec::dataset)
}

fn bundled(name: &str) -> Dataset {
    load(name).expect("a bundled series")
}

/// Monthly international airline passengers, in thousands, from January
/// 1949 to December 1960. Trend with seasonal swings that grow with the
/// level, so it suits multiplicative decomposition and Box-Cox.
pub fn air_passengers() -> Dataset {
    bundled("air_passengers")
}

/// Monthly atmospheric CO2 at Mauna Loa, in parts per million, from
/// January 1959 to December 1997. A smooth trend with a steady yearly
/// cycle. February to April 1964 were missing and are interpolated.
pub fn co2() -> Dataset {
    bundled("co2")
}

/// Yearly mean sunspot numbers from 1700 to 2008. Cycles of about eleven
/// years whose length and height vary.
pub fn sunspots() -> Dataset {
    bundled("sunspots")
}

/// Yearly Canadian lynx trappings from 1821 to 1934. Sharp cycles of
/// about ten years.
pub fn lynx() -> Dataset {
    bundled("lynx")
}

/// Yearly flow of the Nile at Aswan, in 10^8 cubic metres, from 1871 to
/// 1970. No trend or season, with a drop in level near 1898.
pub fn nile() -> Dataset {
    bundled("nile")
}

/// Daily Capital Bikeshare demand and calendar and weather predictors.
/// Observed weather is not known at forecast time. See [`UCI_ATTRIBUTION`].
pub fn bike_sharing() -> Dataset {
    bundled("bike_sharing")
}

/// Australian anti-diabetic drug subsidies in millions of AUD, starting 1991-07.
pub fn a10() -> Dataset {
    bundled("a10")
}

/// Euro area electrical equipment index, 2005 = 100, starting 1996-01.
pub fn elecequip() -> Dataset {
    bundled("elecequip")
}

/// US consumption growth in percent, starting 1970-Q1.
pub fn uschange() -> Dataset {
    bundled("uschange")
}

/// Victorian electricity demand in GW, starting 2014-01-01T00:00.
pub fn elecdemand() -> Dataset {
    bundled("elecdemand")
}

/// US gasoline supplied in millions of barrels per day, starting 1991-02-02.
pub fn gasoline() -> Dataset {
    bundled("gasoline")
}

/// A quarterly series from Tourism Research Australia, in thousands of
/// overnight trips. Each row covers 1998 Q1 through 2017 Q4.
#[derive(Debug, Clone, PartialEq)]
pub struct TourismSeries {
    /// State or territory.
    pub state: &'static str,
    /// Tourism region.
    pub region: &'static str,
    /// Purpose of travel.
    pub purpose: &'static str,
    /// Trips by quarter, oldest first.
    pub values: Vec<f64>,
}

/// All 304 region and travel purpose combinations in tsibble::tourism.
pub fn tourism() -> Vec<TourismSeries> {
    include_str!("data/tourism.tsv")
        .lines()
        .map(|row| {
            let mut fields = row.split('\t');
            TourismSeries {
                state: fields.next().expect("state"),
                region: fields.next().expect("region"),
                purpose: fields.next().expect("purpose"),
                values: fields
                    .map(|x| x.parse().expect("numeric trip count"))
                    .collect(),
            }
        })
        .collect()
}

/// Quarterly Australian beer production in megalitres, 1956 Q1 to 2010 Q2,
/// from the second edition of *Forecasting: Principles and Practice*.
pub fn ausbeer() -> Dataset {
    bundled("ausbeer")
}

#[cfg(any(feature = "arrow", feature = "polars"))]
mod tables;
#[cfg(any(feature = "arrow", feature = "polars"))]
pub use tables::DatasetTable;
