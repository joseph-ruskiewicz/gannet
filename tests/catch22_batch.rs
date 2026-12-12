//! The shared-work route through catch22 — [`Catch22`], [`Workspace`],
//! [`Feature`], and the batch functions — must return exactly what the
//! standalone kernels in `catch22::features` return for the same series.
//!
//! The kernels are pinned to pycatch22 and the C reference by
//! `catch22_pycatch22.rs` and `catch22_c_reference.rs`. These tests pin the
//! context to the kernels, value for value.

#![cfg(feature = "catch22")]

use gannet::transforms::features::catch22::features as k;
use gannet::transforms::features::catch22::{
    catch22, catch22_batch, catch24, catch24_batch, features_batch, Catch22, Feature, Workspace,
    CATCH22_NAMES, CATCH22_SHORT_NAMES, CATCH24_EXTRA_NAMES, CATCH24_EXTRA_SHORT_NAMES,
};

/// xorshift64 with a Box-Muller transform, as in the benches.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gauss(&mut self) -> f64 {
        let a = self.uniform().max(1e-300);
        let b = self.uniform();
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }

    fn below(&mut self, k: usize) -> usize {
        ((self.uniform() * k as f64) as usize).min(k - 1)
    }
}

const KINDS: usize = 11;

fn family(kind: usize, len: usize, rng: &mut Rng) -> Vec<f64> {
    let tau = std::f64::consts::TAU;
    match kind {
        0 => (0..len).map(|_| rng.gauss()).collect(),
        1 | 2 => {
            let phi = if kind == 1 { 0.9 } else { -0.7 };
            let mut prev = 0.0;
            (0..len)
                .map(|_| {
                    prev = phi * prev + rng.gauss();
                    prev
                })
                .collect()
        }
        3 => {
            let mut acc = 0.0;
            (0..len)
                .map(|_| {
                    acc += rng.gauss();
                    acc
                })
                .collect()
        }
        4 => {
            let period = 3.0 + rng.uniform() * 40.0;
            (0..len).map(|i| (tau * i as f64 / period).sin()).collect()
        }
        5 => {
            let period = 3.0 + rng.uniform() * 40.0;
            (0..len)
                .map(|i| (tau * i as f64 / period).sin() + 0.2 * rng.gauss())
                .collect()
        }
        6 => {
            let period = 1 + rng.below(12);
            (0..len)
                .map(|i| {
                    if (i / period).is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    }
                })
                .collect()
        }
        7 => (0..len).map(|i| i as f64).collect(),
        // Integer-valued: many exact ties.
        8 => (0..len).map(|_| (rng.gauss() * 3.0).round()).collect(),
        // Mostly zero with a few spikes.
        9 => (0..len)
            .map(|_| {
                if rng.uniform() < 0.05 {
                    rng.gauss() * 10.0
                } else {
                    0.0
                }
            })
            .collect(),
        // A large offset on the raw series.
        _ => (0..len).map(|_| 1.0e6 + rng.gauss()).collect(),
    }
}

/// A spread of series across every family and a range of lengths, including
/// lengths either side of the point where `catch22` starts using the pool.
fn corpus() -> Vec<Vec<f64>> {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut out = Vec::new();
    let lengths = [
        2usize, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 23, 24, 25, 40, 79, 80, 81, 127, 128, 200, 255,
        256, 257, 500, 1_000, 2_048, 3_001,
    ];
    for &len in &lengths {
        for kind in 0..KINDS {
            out.push(family(kind, len, &mut rng));
        }
    }
    out
}

/// catch24 for `y` straight from the standalone kernels, with no shared
/// state beyond the autocorrelation `catch22` has always shared.
fn from_kernels(y: &[f64]) -> [f64; 24] {
    let (mean, std) = (k::dn_mean(y), k::dn_spread_std(y));
    if !std.is_finite() || std == 0.0 {
        return Feature::CATCH24.map(|feature| match feature {
            Feature::AcfTimescale | Feature::AcfFirstMin | Feature::Periodicity => 0.0,
            Feature::Mean => mean,
            Feature::SpreadStd => std,
            _ => f64::NAN,
        });
    }
    let x: Vec<f64> = y.iter().map(|v| (v - mean) / std).collect();
    let x = x.as_slice();
    let acf = k::autocorr_fft(x);
    let first_zero = k::first_zero_in_acf(&acf);
    Feature::CATCH24.map(|feature| match feature {
        Feature::Mode5 => k::dn_histogram_mode(x, 5),
        Feature::Mode10 => k::dn_histogram_mode(x, 10),
        Feature::AcfTimescale => k::co_f1ecac(&acf),
        Feature::AcfFirstMin => k::co_first_min_ac(&acf),
        Feature::Ami2 => k::co_histogram_ami_even_2_5(x),
        Feature::Trev => k::co_trev_1_num(x),
        Feature::HighFluctuation => k::md_hrv_classic_pnn40(x),
        Feature::StretchHigh => k::sb_binary_stats_mean_longstretch1(x),
        Feature::TransitionMatrix => k::sb_transition_matrix_3ac_sumdiagcov(x, first_zero),
        Feature::Periodicity => {
            k::pd_periodicity_wang_th0_01(k::pd_compute_residuals(x).as_deref())
        }
        Feature::EmbeddingDist => k::co_embed2_dist_tau_d_expfit_meandiff(x, first_zero),
        Feature::AmiTimescale => k::in_automutualinfostats_40_gaussian_fmmi(x),
        Feature::WhitenTimescale => k::fc_local_simple_mean1_tauresrat(x, first_zero),
        Feature::OutlierTimingPos => k::dn_outlier_include(x, 1),
        Feature::OutlierTimingNeg => k::dn_outlier_include(x, -1),
        Feature::WelchLowBandArea => k::sp_summaries_welch_rect_area_5_1(x),
        Feature::StretchDecreasing => k::sb_binary_stats_diff_longstretch0(x),
        Feature::EntropyPairs => k::sb_motifthree_quantile_hh(x),
        Feature::RsRange => k::sc_fluctanal_2_rsrangefit_50_1_logi_prop_r1(x),
        Feature::Dfa => k::sc_fluctanal_2_dfa_50_1_2_logi_prop_r1(x),
        Feature::WelchCentroid => k::sp_summaries_welch_rect_centroid(x),
        Feature::ForecastError => k::fc_local_simple_mean3_stderr(x),
        Feature::Mean => mean,
        Feature::SpreadStd => std,
    })
}

/// Equal as numbers, or both NaN.
fn same(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

#[track_caller]
fn assert_rows_match(what: &str, series: usize, len: usize, want: &[f64], got: &[f64]) {
    assert_eq!(want.len(), got.len(), "{what}: row length");
    for (i, (w, g)) in want.iter().zip(got).enumerate() {
        assert!(
            same(*w, *g),
            "{what}: series #{series} (n = {len}), {}: kernels give {w}, got {g}",
            Feature::CATCH24[i]
        );
    }
}

#[test]
fn context_matches_the_standalone_kernels() {
    for (i, y) in corpus().iter().enumerate() {
        let want = from_kernels(y);
        let got24 = Catch22::new(y).catch24();
        assert_rows_match("Catch22::catch24", i, y.len(), &want, &got24);
        let got22 = Catch22::new(y).catch22();
        assert_rows_match("Catch22::catch22", i, y.len(), &want[..22], &got22);
    }
}

#[test]
fn free_functions_match_on_both_sides_of_the_pool_cutoff() {
    for (i, y) in corpus().iter().enumerate() {
        let want = from_kernels(y);
        assert_rows_match("catch22", i, y.len(), &want[..22], &catch22(y));
        assert_rows_match("catch24", i, y.len(), &want, &catch24(y));
    }
}

#[test]
fn parallel_panels_match_on_every_length() {
    // `par_catch24` spreads the feature groups across threads whatever the
    // length, so this covers short series the free functions keep serial.
    let mut ws = Workspace::new();
    for (i, y) in corpus().iter().enumerate() {
        let want = from_kernels(y);
        let got = Catch22::with_workspace(y, &mut ws).par_catch24();
        assert_rows_match("par_catch24", i, y.len(), &want, &got);
        let got = Catch22::new(y).par_catch22();
        assert_rows_match("par_catch22", i, y.len(), &want[..22], &got);

        // Part of the panel first, then the rest in parallel.
        let mut c = Catch22::with_workspace(y, &mut ws);
        let _ = c.feature(Feature::WelchCentroid);
        let _ = c.feature(Feature::OutlierTimingNeg);
        assert_rows_match("serial then parallel", i, y.len(), &want, &c.par_catch24());
    }
}

#[test]
fn calls_nested_inside_a_thread_pool_agree() {
    // Each call below is long enough to hand work to the pool and wait. While
    // it waits, its thread can pick up another of these calls, which then
    // finds the thread's workspace in use and has to manage without it.
    use rayon::prelude::*;
    let mut rng = Rng(0xABCD_EF01);
    let series: Vec<Vec<f64>> = (0..48)
        .map(|k| family(k % KINDS, 2_000 + 37 * k, &mut rng))
        .collect();
    let want: Vec<[f64; 24]> = series.iter().map(|y| Catch22::new(y).catch24()).collect();
    for _ in 0..3 {
        let got: Vec<[f64; 24]> = series.par_iter().map(|y| catch24(y)).collect();
        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            assert_rows_match("nested catch24", i, series[i].len(), w, g);
        }
    }
}

#[test]
fn very_short_series_give_the_same_values_on_every_route() {
    // Lengths 0 to 12 run into every early exit: features that need three,
    // four, or five points, and the fluctuation features that need many more.
    let mut rng = Rng(0x5EED_0001);
    let mut ws = Workspace::new();
    for len in 0..=12usize {
        for kind in 0..KINDS {
            let y = family(kind, len, &mut rng);
            let want = from_kernels(&y);
            assert_rows_match("catch24", kind, len, &want, &catch24(&y));
            assert_rows_match("Catch22", kind, len, &want, &Catch22::new(&y).catch24());
            let got = Catch22::with_workspace(&y, &mut ws).par_catch24();
            assert_rows_match("par_catch24", kind, len, &want, &got);
            assert_rows_match("batch", kind, len, &want, &catch24_batch(&[&y[..]])[0]);
            // The extras never depend on anything but the raw values.
            assert!(same(want[22], k::dn_mean(&y)) && same(want[23], k::dn_spread_std(&y)));
        }
    }
    // Two distinct points can be z-scored, and most features still have
    // nothing to say about them.
    let two = catch24(&[1.0, 3.0]);
    let finite: Vec<Feature> = Feature::CATCH24
        .into_iter()
        .filter(|f| two[f.index()].is_finite())
        .collect();
    assert_eq!(two[Feature::Mean.index()], 2.0);
    assert!(finite.contains(&Feature::Trev) && finite.contains(&Feature::Periodicity));
    assert!(two[Feature::OutlierTimingPos.index()].is_nan());
    assert!(two[Feature::EntropyPairs.index()].is_nan());
    assert!(two[Feature::Dfa.index()].is_nan());
}

/// In a release build a series with a non-finite entry has no usable
/// standard deviation and gets the constant-series result on every route.
#[test]
#[cfg(not(debug_assertions))]
fn non_finite_input_gets_the_constant_series_result_in_release() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for len in [3usize, 50, 300, 3_000] {
            let mut y: Vec<f64> = (0..len).map(|i| (i as f64 * 0.4).sin()).collect();
            y[len / 2] = bad;
            let got = catch24(&y);
            assert_rows_match("non-finite", 0, len, &from_kernels(&y), &got);
            assert_rows_match("non-finite", 0, len, &got, &Catch22::new(&y).catch24());
            assert_rows_match("non-finite", 0, len, &got, &catch24_batch(&[&y[..]])[0]);
            for feature in Feature::CATCH22 {
                let zero = matches!(
                    feature,
                    Feature::AcfTimescale | Feature::AcfFirstMin | Feature::Periodicity
                );
                let value = got[feature.index()];
                assert!(if zero { value == 0.0 } else { value.is_nan() });
            }
            assert!(!got[Feature::SpreadStd.index()].is_finite());
        }
    }
}

/// In a debug build the same input is refused.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "non-finite")]
fn non_finite_input_panics_in_debug() {
    let mut y: Vec<f64> = (0..50).map(|i| (i as f64 * 0.4).sin()).collect();
    y[25] = f64::INFINITY;
    let _ = Catch22::new(&y);
}

#[test]
fn reference_conventions_are_kept() {
    // Three places where the reference is surprising. They are pinned here
    // so that a tidy-up cannot quietly "fix" them.
    //
    // A sine with period p scores p − 1 on the periodicity feature: the
    // reference reports the index of the peak in a list that starts at lag 1.
    for period in [8usize, 20, 37] {
        let y: Vec<f64> = (0..600)
            .map(|i| (std::f64::consts::TAU * i as f64 / period as f64).sin())
            .collect();
        let got = catch22(&y)[Feature::Periodicity.index()];
        assert_eq!(got, (period - 1) as f64, "period {period}");
    }
    // The longest-stretch features measure the gap between the points that
    // end a stretch and leave out the last point, so a run of four above the
    // mean scores five, and pycatch22 agrees (5 and 2 for this series).
    let y = [
        0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 3.0, -1.0, 2.0,
    ];
    let panel = catch22(&y);
    assert_eq!(panel[Feature::StretchHigh.index()], 5.0);
    assert_eq!(panel[Feature::StretchDecreasing.index()], 2.0);
    // pycatch22's short names for the two Welch features are swapped.
    assert_eq!(Feature::WelchLowBandArea.short_name(), "centroid_freq");
    assert_eq!(Feature::WelchCentroid.short_name(), "low_freq_power");
}

#[test]
fn batch_matches_one_series_at_a_time() {
    let series = corpus();
    assert!(
        series.len() >= 4 * rayon::current_num_threads(),
        "corpus too small to exercise the per-thread route"
    );
    let rows22 = catch22_batch(&series);
    let rows24 = catch24_batch(&series);
    assert_eq!(rows22.len(), series.len());
    assert_eq!(rows24.len(), series.len());
    for (i, y) in series.iter().enumerate() {
        let want = from_kernels(y);
        assert_rows_match("catch22_batch", i, y.len(), &want[..22], &rows22[i]);
        assert_rows_match("catch24_batch", i, y.len(), &want, &rows24[i]);
    }
}

#[test]
fn batch_of_a_few_series_matches_too() {
    // Fewer series than worker threads takes the other route through `batch`.
    let mut rng = Rng(99);
    let series = vec![family(5, 6_000, &mut rng)];
    let rows = catch22_batch(&series);
    assert_eq!(rows.len(), 1);
    assert_rows_match(
        "catch22_batch (one series)",
        0,
        6_000,
        &from_kernels(&series[0])[..22],
        &rows[0],
    );
    assert!(catch22_batch::<Vec<f64>>(&[]).is_empty());
}

#[test]
fn batch_accepts_slices_and_mixed_lengths() {
    let owned = corpus();
    let borrowed: Vec<&[f64]> = owned.iter().map(Vec::as_slice).collect();
    assert_eq!(
        format!("{:?}", catch22_batch(&owned)),
        format!("{:?}", catch22_batch(&borrowed))
    );
}

#[test]
fn a_reused_workspace_carries_nothing_over() {
    let series = corpus();
    let mut order: Vec<usize> = (0..series.len()).collect();
    let mut rng = Rng(7);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i + 1));
    }

    let mut ws = Workspace::new();
    for &i in &order {
        let y = &series[i];
        // Reading a few features first leaves some intermediates built and
        // others not, which the full panel then has to complete.
        let mut c = Catch22::with_workspace(y, &mut ws);
        let _ = c.feature(Feature::CATCH22[rng.below(22)]);
        let got = c.catch24();
        assert_rows_match("reused workspace", i, y.len(), &from_kernels(y), &got);
    }
}

#[test]
fn subsets_match_the_full_panel_in_any_order() {
    let series = corpus();
    let mut rng = Rng(31);
    let mut ws = Workspace::new();
    for (i, y) in series.iter().enumerate() {
        let want = from_kernels(y);
        let picks: Vec<Feature> = (0..1 + rng.below(9))
            .map(|_| Feature::CATCH24[rng.below(24)])
            .collect();
        let got = Catch22::with_workspace(y, &mut ws).features(&picks);
        assert_eq!(got.len(), picks.len());
        for (feature, value) in picks.iter().zip(&got) {
            assert!(
                same(want[feature.index()], *value),
                "series #{i} (n = {}), {feature} alone: kernels give {}, got {value}",
                y.len(),
                want[feature.index()]
            );
        }
    }

    let picks = [
        Feature::Trev,
        Feature::OutlierTimingNeg,
        Feature::AmiTimescale,
        Feature::Mean,
        Feature::Trev,
    ];
    let rows = features_batch(&series, &picks);
    assert_eq!(rows.len(), series.len());
    for (i, (y, row)) in series.iter().zip(&rows).enumerate() {
        let want = from_kernels(y);
        let want: Vec<f64> = picks.iter().map(|f| want[f.index()]).collect();
        assert_eq!(row.len(), picks.len());
        for (w, g) in want.iter().zip(row) {
            assert!(
                same(*w, *g),
                "features_batch: series #{i}: want {w}, got {g}"
            );
        }
    }
    assert!(features_batch(&series, &[]).iter().all(Vec::is_empty));
}

#[test]
fn exact_zeros_sit_on_both_sides_of_the_outlier_split() {
    // The outlier features split the z-scored series at zero, and a value of
    // exactly zero belongs to both halves. Each series here is a run of small
    // integers, about half of them zero, followed by its own negation. The
    // sum is exactly zero, so the zeros survive z-scoring.
    let mut rng = Rng(0xC0FF_EE11);
    for half in [6usize, 20, 57, 150, 400, 1_500] {
        for round in 0..6 {
            let head: Vec<f64> = (0..half)
                .map(|_| {
                    if rng.uniform() < 0.5 {
                        0.0
                    } else {
                        (rng.gauss() * 2.0).round()
                    }
                })
                .collect();
            let y: Vec<f64> = head
                .iter()
                .copied()
                .chain(head.iter().map(|v| -v))
                .collect();
            let mut c = Catch22::new(&y);
            if c.is_empty() {
                continue; // every draw was zero
            }
            assert!(
                c.zscored().iter().filter(|&&z| z == 0.0).count() >= half / 4,
                "n = {} round {round}: expected many exact zeros",
                y.len()
            );
            let got = c.catch24();
            assert_rows_match("exact zeros", round, y.len(), &from_kernels(&y), &got);
        }
    }
}

#[test]
fn degenerate_series_follow_the_pycatch22_contract() {
    let constant = [4.0; 50];
    let single = [1.5];
    let empty: [f64; 0] = [];
    let cases: [&[f64]; 3] = [&constant, &single, &empty];
    for y in cases {
        let mut c = Catch22::new(y);
        assert!(
            c.is_empty(),
            "a series that can't be z-scored has no z-scores"
        );
        assert!(c.zscored().is_empty());
        let got = c.catch24();
        assert_rows_match("degenerate", 0, y.len(), &from_kernels(y), &got);
        for feature in Feature::CATCH22 {
            let zero = matches!(
                feature,
                Feature::AcfTimescale | Feature::AcfFirstMin | Feature::Periodicity
            );
            let value = got[feature.index()];
            assert!(
                if zero { value == 0.0 } else { value.is_nan() },
                "n = {}: {feature} = {value}",
                y.len()
            );
        }
        assert_rows_match("degenerate catch22", 0, y.len(), &got[..22], &catch22(y));
    }
    // The catch24 extras still describe the raw series.
    let got = Catch22::new(&constant).catch24();
    assert_eq!(got[Feature::Mean.index()], 4.0);
    assert_eq!(got[Feature::SpreadStd.index()], 0.0);
}

#[test]
fn accessors_describe_the_loaded_series() {
    let y: Vec<f64> = (0..100).map(|i| 3.0 + (i as f64 * 0.3).sin()).collect();
    let mut c = Catch22::new(&y);
    assert_eq!(c.len(), 100);
    assert!(!c.is_empty());
    assert_eq!(c.mean(), k::dn_mean(&y));
    assert_eq!(c.std(), k::dn_spread_std(&y));
    assert_eq!(c.mean(), c.feature(Feature::Mean));
    assert_eq!(c.std(), c.feature(Feature::SpreadStd));

    let z = c.zscored();
    assert_eq!(z.len(), 100);
    assert!(k::dn_mean(z).abs() < 1e-12);
    assert!((k::dn_spread_std(z) - 1.0).abs() < 1e-12);

    // Asking twice gives the same answer and does not disturb the panel.
    let first = c.feature(Feature::EntropyPairs);
    assert_eq!(first, c.feature(Feature::EntropyPairs));
    assert_eq!(c.catch22(), Catch22::new(&y).catch22());
}

#[test]
fn feature_enum_agrees_with_the_name_tables() {
    assert_eq!(Feature::CATCH22.len(), 22);
    assert_eq!(Feature::CATCH24.len(), 24);
    assert_eq!(&Feature::CATCH24[..22], &Feature::CATCH22[..]);
    assert_eq!(
        &Feature::CATCH24[22..],
        &[Feature::Mean, Feature::SpreadStd]
    );

    for (i, feature) in Feature::CATCH24.into_iter().enumerate() {
        assert_eq!(feature.index(), i);
        assert_eq!(feature as usize, i);
        assert_eq!(feature.to_string(), feature.name());
        assert_eq!(Feature::from_name(feature.name()), Some(feature));
        assert_eq!(Feature::from_name(feature.short_name()), Some(feature));
    }
    assert_eq!(Feature::from_name("not_a_feature"), None);

    for (i, feature) in Feature::CATCH22.into_iter().enumerate() {
        assert_eq!(feature.name(), CATCH22_NAMES[i]);
        assert_eq!(feature.short_name(), CATCH22_SHORT_NAMES[i]);
    }
    assert_eq!(Feature::Mean.name(), CATCH24_EXTRA_NAMES[0]);
    assert_eq!(Feature::SpreadStd.name(), CATCH24_EXTRA_NAMES[1]);
    assert_eq!(Feature::Mean.short_name(), CATCH24_EXTRA_SHORT_NAMES[0]);
    assert_eq!(
        Feature::SpreadStd.short_name(),
        CATCH24_EXTRA_SHORT_NAMES[1]
    );

    // Spot-check the canonical strings, so a slip in the enum can't hide
    // behind tables that are generated from it.
    assert_eq!(CATCH22_NAMES[0], "DN_HistogramMode_5");
    assert_eq!(CATCH22_NAMES[11], "IN_AutoMutualInfoStats_40_gaussian_fmmi");
    assert_eq!(CATCH22_NAMES[21], "FC_LocalSimple_mean3_stderr");
    assert_eq!(CATCH22_SHORT_NAMES[15], "centroid_freq");
    assert_eq!(CATCH22_SHORT_NAMES[20], "low_freq_power");
    assert_eq!(CATCH24_EXTRA_NAMES, ["DN_Mean", "DN_Spread_Std"]);
    assert_eq!(CATCH24_EXTRA_SHORT_NAMES, ["mean", "SD"]);
}
