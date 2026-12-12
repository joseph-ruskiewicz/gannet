//! Small classic time series and a labeled generator, for examples, docs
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
//!
//! [`cbf`] generates the Cylinder-Bell-Funnel set, three labeled classes
//! of series, for clustering and distances.
//!
//! ```
//! let air = gannet::datasets::air_passengers();
//! assert_eq!(air.values.len(), 144);
//! assert_eq!(air.period, Some(12));
//! ```

mod cbf;

pub use cbf::{cbf, LabeledDataset};

/// How often a series is observed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Frequency {
    /// One observation a year.
    Yearly,
    /// One observation a month.
    Monthly,
}

/// A bundled series and its details.
#[derive(Debug, Clone, PartialEq)]
pub struct Dataset {
    /// The name [`load`] finds it by, which is also its loader's name.
    pub name: &'static str,
    /// What the series measures, with its unit.
    pub description: &'static str,
    /// The observations, oldest first.
    pub values: Vec<f64>,
    /// The seasonal period in observations, if the series has a fixed
    /// one. Sunspots and lynx cycle, but not on a fixed period.
    pub period: Option<usize>,
    /// How often the series is observed.
    pub frequency: Frequency,
    /// When the first observation falls: `YYYY` for a yearly series and
    /// `YYYY-MM` for a monthly one.
    pub start: &'static str,
    /// Where the series was published.
    pub source: &'static str,
}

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

const SPECS: [Spec; 5] = [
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
];

impl Spec {
    fn dataset(&self) -> Dataset {
        let values = self
            .csv
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .map(|line| {
                line.parse()
                    .unwrap_or_else(|_| panic!("{}: bad value {line:?}", self.name))
            })
            .collect();
        Dataset {
            name: self.name,
            description: self.description,
            values,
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
