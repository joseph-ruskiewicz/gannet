//! Observations with explicit elapsed times, without filling gaps.
use super::rng::Rng;

/// A series on a strictly increasing numeric time axis.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedSeries {
    /// Elapsed time relative to the origin described by the loader.
    pub timestamps: Vec<f64>,
    /// One measurement at each timestamp.
    pub values: Vec<f64>,
    /// Unit of the time axis.
    pub unit: &'static str,
    /// Noise-free signal for simulated observations.
    pub truth: Option<Vec<f64>>,
}

fn pairs(text: &str, unit: &'static str) -> TimedSeries {
    let (timestamps, values) = text
        .lines()
        .map(|row| {
            let (t, y) = row.split_once(',').expect("bundled time,value");
            (t.parse::<f64>().unwrap(), y.parse::<f64>().unwrap())
        })
        .unzip();
    TimedSeries {
        timestamps,
        values,
        unit,
        truth: None,
    }
}

/// Eruption durations in minutes. Time is cumulative waiting time since the first eruption.
pub fn old_faithful() -> TimedSeries {
    pairs(include_str!("data/old_faithful.csv"), "minutes")
}

/// Positive, non-cancelled units per active minute since 2010-12-01 08:26 (UCI Online Retail).
pub fn online_retail() -> TimedSeries {
    pairs(include_str!("data/online_retail.csv"), "minutes")
}

/// Capital Bikeshare counts by recorded calendar hour since 2011-01-01 00:00.
pub fn bike_sharing_hourly() -> TimedSeries {
    pairs(include_str!("data/bike_sharing_hourly.csv"), "hours")
}

/// Monthly Mauna Loa CO₂ in ppm since January 1959, omitting February–April 1964.
pub fn co2_observed() -> TimedSeries {
    let mut values = super::co2().values;
    let mut timestamps = (0..values.len()).map(|i| i as f64).collect::<Vec<_>>();
    timestamps.drain(61..64);
    values.drain(61..64);
    TimedSeries {
        timestamps,
        values,
        unit: "months",
        truth: None,
    }
}

/// Sample a sine wave with period 24, random intervals of 0.25–1.75 time units,
/// and Gaussian noise with standard deviation 0.15. Returns the underlying truth too.
pub fn irregular_sampling(n: usize, seed: u64) -> Result<TimedSeries, String> {
    if n == 0 {
        return Err("n must be positive".into());
    }
    let mut rng = Rng(seed);
    let mut t = 0.0;
    let mut timestamps = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n);
    let mut truth = Vec::with_capacity(n);
    for _ in 0..n {
        let signal = (std::f64::consts::TAU * t / 24.0).sin();
        timestamps.push(t);
        truth.push(signal);
        values.push(signal + 0.15 * rng.normal());
        t += 0.25 + 1.5 * rng.uniform();
    }
    Ok(TimedSeries {
        timestamps,
        values,
        unit: "time units",
        truth: Some(truth),
    })
}
