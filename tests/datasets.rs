//! The bundled datasets in `gannet::datasets`.
//!
//! Lengths, endpoints and sums are pinned to the published series: R's
//! `datasets` package for AirPassengers, co2, lynx and Nile, and
//! statsmodels' `sunspots` for the yearly sunspot numbers.
#![cfg(feature = "datasets")]

use gannet::datasets::{self, Dataset, Frequency};

/// Checks a series against its published length, first value, last value
/// and sum.
fn assert_series(d: &Dataset, len: usize, first: f64, last: f64, sum: f64) {
    assert_eq!(d.values.len(), len, "{}: length", d.name);
    assert_eq!(d.values[0], first, "{}: first value", d.name);
    assert_eq!(d.values[len - 1], last, "{}: last value", d.name);
    let got: f64 = d.values.iter().sum();
    assert!(
        (got - sum).abs() < 1e-6,
        "{}: sum {got}, expected {sum}",
        d.name
    );
}

#[test]
fn air_passengers_is_the_box_jenkins_series_g() {
    let d = datasets::air_passengers();
    assert_series(&d, 144, 112.0, 432.0, 40363.0);
    assert_eq!(d.name, "air_passengers");
    assert_eq!(d.period, Some(12));
    assert_eq!(d.frequency, Frequency::Monthly);
    assert_eq!(d.start, "1949-01");
}

#[test]
fn co2_is_the_monthly_mauna_loa_series() {
    let d = datasets::co2();
    assert_series(&d, 468, 315.42, 364.34, 157741.05);
    assert_eq!(d.period, Some(12));
    assert_eq!(d.frequency, Frequency::Monthly);
    assert_eq!(d.start, "1959-01");
}

#[test]
fn sunspots_is_the_yearly_series_from_1700() {
    let d = datasets::sunspots();
    assert_series(&d, 309, 5.0, 2.9, 15373.4);
    assert_eq!(d.period, None);
    assert_eq!(d.frequency, Frequency::Yearly);
    assert_eq!(d.start, "1700");
}

#[test]
fn lynx_is_the_yearly_trappings_from_1821() {
    let d = datasets::lynx();
    assert_series(&d, 114, 269.0, 3396.0, 175334.0);
    assert_eq!(d.period, None);
    assert_eq!(d.frequency, Frequency::Yearly);
    assert_eq!(d.start, "1821");
}

#[test]
fn nile_is_the_yearly_flow_from_1871() {
    let d = datasets::nile();
    assert_series(&d, 100, 1120.0, 740.0, 91935.0);
    assert_eq!(d.period, None);
    assert_eq!(d.frequency, Frequency::Yearly);
    assert_eq!(d.start, "1871");
}

#[test]
fn ausbeer_matches_fpp2() {
    let d = datasets::ausbeer();
    assert_series(&d, 218, 284.0, 374.0, 90551.0);
    assert_eq!(d.frequency, Frequency::Quarterly);
    assert_eq!(d.period, Some(4));
    assert_eq!(d.start, "1956-Q1");
    assert_eq!(datasets::load("ausbeer"), Some(d));
}

#[test]
fn list_returns_every_series_with_its_details() {
    let all = datasets::list();
    let names: Vec<&str> = all.iter().map(|d| d.name).collect();
    assert_eq!(
        names,
        [
            "air_passengers",
            "co2",
            "sunspots",
            "lynx",
            "nile",
            "bike_sharing",
            "ausbeer",
            "a10",
            "elecequip",
            "uschange",
            "elecdemand",
            "gasoline",
        ]
    );
    for d in &all {
        assert!(d.values.iter().all(|v| v.is_finite()), "{}", d.name);
        assert!(!d.description.is_empty(), "{}: description", d.name);
        assert!(!d.source.is_empty(), "{}: source", d.name);
    }
}

#[test]
fn load_finds_a_series_by_name() {
    assert_eq!(datasets::load("nile"), Some(datasets::nile()));
    assert_eq!(
        datasets::load("air_passengers"),
        Some(datasets::air_passengers())
    );
    assert_eq!(datasets::load("no_such_series"), None);
}

#[test]
fn cbf_makes_equal_classes_of_length_128() {
    let d = datasets::cbf(10, 7);
    assert_eq!(d.x.len(), 30);
    assert!(d.x.iter().all(|s| s.len() == 128));
    assert!(d.x.iter().flatten().all(|v| v.is_finite()));
    let expected: Vec<usize> = (0..3).flat_map(|c| [c; 10]).collect();
    assert_eq!(d.y, expected);
    assert_eq!(d.class_names, ["cylinder", "bell", "funnel"]);
}

#[test]
fn cbf_repeats_from_a_seed() {
    assert_eq!(datasets::cbf(5, 42), datasets::cbf(5, 42));
    assert_ne!(datasets::cbf(5, 42).x, datasets::cbf(5, 43).x);
}

/// Where a series' mass sits: the mean time index weighted by value.
fn centre_of_mass(series: &[f64]) -> f64 {
    let total: f64 = series.iter().sum();
    series
        .iter()
        .enumerate()
        .map(|(t, v)| t as f64 * v)
        .sum::<f64>()
        / total
}

#[test]
fn cbf_classes_have_their_shapes() {
    // Averaging a class removes the noise and leaves its shape: every
    // class is raised above zero, a bell ramps up so its mass sits late,
    // and a funnel ramps down so its mass sits early.
    let per = 200;
    let d = datasets::cbf(per, 1);
    let mean_of = |class: usize| -> Vec<f64> {
        let rows = &d.x[class * per..(class + 1) * per];
        (0..128)
            .map(|t| rows.iter().map(|r| r[t]).sum::<f64>() / per as f64)
            .collect()
    };
    let (cylinder, bell, funnel) = (mean_of(0), mean_of(1), mean_of(2));
    for (name, shape) in [
        ("cylinder", &cylinder),
        ("bell", &bell),
        ("funnel", &funnel),
    ] {
        let level = shape.iter().sum::<f64>() / 128.0;
        assert!(level > 0.5, "{name}: mean level {level}");
    }
    assert!(centre_of_mass(&bell) > centre_of_mass(&cylinder) + 3.0);
    assert!(centre_of_mass(&funnel) < centre_of_mass(&cylinder) - 3.0);
    // The plateau: a cylinder holds about 6 between its start and end.
    let peak = cylinder.iter().cloned().fold(f64::MIN, f64::max);
    assert!((4.0..7.0).contains(&peak), "cylinder peak {peak}");
}

#[test]
fn bikes_have_aligned_weather_and_calendar_data() {
    let d = datasets::bike_sharing();
    assert_series(&d, 731, 985., 2729., 3292679.);
    assert_eq!(d.frequency, Frequency::Daily);
    assert_eq!(d.predictors.len(), 731);
    assert_eq!(d.predictor_names[7], "temp");
    assert_eq!(d.predictors[0][7], 0.344167);
    assert_eq!(d, datasets::load("bike_sharing").unwrap());
}

#[test]
fn activity_sample_keeps_subjects_apart() {
    let a = datasets::human_activity(datasets::Split::Train);
    let b = datasets::human_activity(datasets::Split::Test);
    assert_eq!(a.x.len(), 126);
    assert_eq!(b.x.len(), 54);
    assert!(a.subjects.iter().all(|v| !b.subjects.contains(v)));
    assert_eq!(a.x[0][0], -0.25445380);
}

#[test]
fn generated_ground_truth() {
    let d = datasets::anomalies(240, 24, 3).unwrap();
    assert_eq!(d, datasets::anomalies(240, 24, 3).unwrap());
    assert_eq!(d.labels.iter().filter(|&&x| x != 0).count(), 26);
    let c = datasets::change_points(120, 3, 4).unwrap();
    let changes: Vec<_> = (1..120)
        .filter(|&i| c.levels[i] != c.levels[i - 1])
        .collect();
    assert_eq!(c.points, changes);
    let h = datasets::hierarchical_sales(50, 2, 3, 0).unwrap();
    assert_eq!(h.values.len(), 9);
    for i in 0..50 {
        assert_eq!(h.values[0][i], h.values[1][i] + h.values[2][i]);
    }
    assert_eq!(datasets::intermittent_demand(5, 0., 0).unwrap(), [0.; 5]);
}

#[test]
fn fpp_series_and_panel() {
    assert_series(&datasets::a10(), 204, 3.526591, 19.43174, 2181.66363476);
    assert_series(&datasets::elecequip(), 195, 79.35, 97.8, 18658.67);
    assert_series(
        &datasets::uschange(),
        187,
        0.615986218,
        0.729597795,
        139.590038266,
    );
    assert_series(
        &datasets::elecdemand(),
        17520,
        3.9146471299999996,
        4.21704656,
        80766.27336145843,
    );
    assert_series(&datasets::gasoline(), 1355, 6.621, 8.039, 11589.727);
    for d in [datasets::uschange(), datasets::elecdemand()] {
        assert_eq!(d.predictors.len(), d.values.len());
        assert!(
            d.predictors
                .iter()
                .all(|row| row.len() == d.predictor_names.len())
        );
    }
    let t = datasets::tourism();
    assert_eq!(t.len(), 304);
    assert!(t.iter().all(|row| row.values.len() == 80));
    assert!((t.iter().flat_map(|r| &r.values).sum::<f64>() - 1724201.6179700894).abs() < 1e-7);
}

#[test]
fn datasets_are_series_inputs() {
    for d in datasets::list() {
        assert_eq!(gannet::stats::mean(&d), gannet::stats::mean(&d.values));
        assert_eq!(d.as_ref(), d.values.as_slice());
    }
}

#[cfg(feature = "arrow")]
#[test]
fn arrow_table_contains_dates_target_and_predictors() {
    use arrow::array::{Date32Array, Float64Array, TimestampMillisecondArray};
    for d in datasets::list() {
        let batch = d.to_arrow().unwrap();
        assert_eq!(batch.num_rows(), d.len());
        assert_eq!(batch.num_columns(), 2 + d.predictor_names.len());
        let date = batch.column_by_name("date").unwrap();
        if d.frequency == Frequency::HalfHourly {
            let dates = date
                .as_any()
                .downcast_ref::<TimestampMillisecondArray>()
                .unwrap();
            assert_eq!(dates.value(1) - dates.value(0), 1_800_000);
        } else {
            let days = date.as_any().downcast_ref::<Date32Array>().unwrap();
            if d.name == "uschange" {
                assert_eq!(&days.values()[..3], &[0, 90, 181]);
            }
        }
        let column = |name| {
            batch
                .column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap()
        };
        assert_eq!(column("y").values().as_ref(), d.as_ref());
        for (i, name) in d.predictor_names.iter().enumerate() {
            assert_eq!(column(name).value(1), d.predictors[1][i]);
        }
    }
}

#[cfg(feature = "polars")]
#[test]
fn polars_table_contains_dates_target_and_predictors() {
    use polars::prelude::{DataType, TimeUnit};
    for d in datasets::list() {
        let frame = d.to_polars().unwrap();
        assert_eq!(frame.shape(), (d.len(), d.predictor_names.len() + 2));
        let date = frame.column("date").unwrap();
        let expected = if d.frequency == Frequency::HalfHourly {
            DataType::Datetime(TimeUnit::Milliseconds, None)
        } else {
            DataType::Date
        };
        assert_eq!(date.dtype(), &expected);
        assert_eq!(date.null_count(), 0);
        assert_eq!(frame.column("y").unwrap().f64().unwrap().get(0), Some(d[0]));
        for (i, name) in d.predictor_names.iter().enumerate() {
            assert_eq!(
                frame.column(name).unwrap().f64().unwrap().get(1),
                Some(d.predictors[1][i])
            );
        }
    }
}

#[test]
fn split_preserves_calendar_and_predictors() {
    for data in datasets::list() {
        let (train, test) = data.train_test_split(5).unwrap();
        assert_eq!(
            train.dates_for(train.len(), 5).unwrap(),
            test.dates_for(0, 5).unwrap()
        );
        assert_eq!(&data[data.len() - 5..], test.as_ref());
        assert_eq!(train.period, data.period);
        assert!(train.train_test_split(0).is_err());
    }
    let data = datasets::uschange();
    let cols = data.predictor_columns(&["Savings", "Income"]).unwrap();
    assert_eq!(cols[0].1[0], data.predictors[0][2]);
    assert!(data.predictor_columns(&["y"]).is_err());
    let custom =
        Dataset::from_values(vec![1.; 36], "2024-01", Frequency::Monthly, Some(12)).unwrap();
    assert_eq!(custom.slice(12..24).unwrap().start, "2025-01");
    assert_eq!(custom.stl().unwrap().trend.len(), 36);
    assert!(datasets::gasoline().stl().is_err());
}

#[cfg(all(feature = "arrow", feature = "polars"))]
#[test]
fn table_exports_for_other_layouts() {
    use gannet::datasets::DatasetTable;
    assert_eq!(datasets::tourism().to_polars().unwrap().height(), 304 * 80);
    assert_eq!(datasets::cbf(2, 7).to_arrow().unwrap().num_rows(), 6 * 128);
    let data = datasets::old_faithful();
    assert_eq!(data.to_polars().unwrap().height(), data.values.len());
    let (train, test) = datasets::air_passengers().train_test_split(12).unwrap();
    let model = gannet::seasonal_naive(&train, train.seasonal_period().unwrap()).unwrap();
    let pred = train.forecast(&model, 12, 0.05).unwrap();
    assert_eq!(pred.dates, test.dates_for(0, 12).unwrap());
    assert_eq!(pred.to_arrow().unwrap().num_rows(), 12);
}

#[cfg(feature = "models")]
#[test]
fn dated_lag_predictors_and_plot() {
    let (train, mut test) = datasets::uschange().train_test_split(4).unwrap();
    let opts = gannet::LagRegressionOpts::new(&[1, 4]);
    let first = train.lag_forecast(&test, None, opts.clone(), 0.05).unwrap();
    test.values.fill(f64::NAN);
    let second = train
        .lag_forecast(&test, Some(train.predictor_names), opts, 0.05)
        .unwrap();
    assert_eq!(first.forecast.mean, second.forecast.mean);
    assert!(test.plot_svg().unwrap().contains("4 missing"));
}
