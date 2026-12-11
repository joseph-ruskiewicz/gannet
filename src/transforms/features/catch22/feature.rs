//! [`Feature`]: the name of each catch22 and catch24 feature.

use std::fmt;

/// One catch22 or catch24 feature.
///
/// Variants are named after pycatch22's short names. [`Feature::name`] gives
/// the canonical long name and [`Feature::short_name`] the pycatch22 short
/// one. The discriminant is the feature's position in the canonical order,
/// so `Feature::CATCH24[i] as usize == i`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Feature {
    /// `DN_HistogramMode_5`: mode of a 5-bin histogram.
    Mode5,
    /// `DN_HistogramMode_10`: mode of a 10-bin histogram.
    Mode10,
    /// `CO_f1ecac`: lag at which the autocorrelation first falls below 1/e.
    AcfTimescale,
    /// `CO_FirstMin_ac`: first local minimum of the autocorrelation.
    AcfFirstMin,
    /// `CO_HistogramAMI_even_2_5`: histogram mutual information at lag 2.
    Ami2,
    /// `CO_trev_1_num`: time-reversal asymmetry, the mean cubed first
    /// difference.
    Trev,
    /// `MD_hrv_classic_pnn40`: share of first differences larger than 0.04.
    HighFluctuation,
    /// `SB_BinaryStats_mean_longstretch1`: longest run above the mean.
    StretchHigh,
    /// `SB_TransitionMatrix_3ac_sumdiagcov`: transition-matrix statistic of
    /// the series coarse-grained into three symbols.
    TransitionMatrix,
    /// `PD_PeriodicityWang_th0_01`: Wang's periodicity measure.
    Periodicity,
    /// `CO_Embed2_Dist_tau_d_expfit_meandiff`: fit of an exponential to
    /// distances in a two-dimensional embedding.
    EmbeddingDist,
    /// `IN_AutoMutualInfoStats_40_gaussian_fmmi`: first minimum of the
    /// Gaussian auto mutual information.
    AmiTimescale,
    /// `FC_LocalSimple_mean1_tauresrat`: change in autocorrelation timescale
    /// after first differencing.
    WhitenTimescale,
    /// `DN_OutlierInclude_p_001_mdrmd`: timing of positive outliers.
    OutlierTimingPos,
    /// `DN_OutlierInclude_n_001_mdrmd`: timing of negative outliers.
    OutlierTimingNeg,
    /// `SP_Summaries_welch_rect_area_5_1`: power in the lowest fifth of the
    /// spectrum.
    ///
    /// pycatch22's short name for this feature is `centroid_freq`, which
    /// reads as if it belonged to [`Feature::WelchCentroid`]. The two short
    /// names are swapped upstream and [`Feature::short_name`] reproduces
    /// them as they are.
    WelchLowBandArea,
    /// `SB_BinaryStats_diff_longstretch0`: longest run of decreases.
    StretchDecreasing,
    /// `SB_MotifThree_quantile_hh`: entropy of successive pairs in a
    /// three-symbol coarse-graining.
    EntropyPairs,
    /// `SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1`: rescaled-range
    /// fluctuation analysis.
    RsRange,
    /// `SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1`: detrended fluctuation
    /// analysis.
    Dfa,
    /// `SP_Summaries_welch_rect_centroid`: frequency that splits the
    /// spectrum's power in half.
    ///
    /// pycatch22's short name for this feature is `low_freq_power`. See
    /// [`Feature::WelchLowBandArea`].
    WelchCentroid,
    /// `FC_LocalSimple_mean3_stderr`: error of a mean-of-three forecast.
    ForecastError,
    /// `DN_Mean`: mean of the raw series. A catch24 extra.
    Mean,
    /// `DN_Spread_Std`: sample standard deviation of the raw series. A
    /// catch24 extra.
    SpreadStd,
}

impl Feature {
    /// The 22 catch22 features in canonical (pycatch22) order.
    pub const CATCH22: [Feature; 22] = [
        Feature::Mode5,
        Feature::Mode10,
        Feature::AcfTimescale,
        Feature::AcfFirstMin,
        Feature::Ami2,
        Feature::Trev,
        Feature::HighFluctuation,
        Feature::StretchHigh,
        Feature::TransitionMatrix,
        Feature::Periodicity,
        Feature::EmbeddingDist,
        Feature::AmiTimescale,
        Feature::WhitenTimescale,
        Feature::OutlierTimingPos,
        Feature::OutlierTimingNeg,
        Feature::WelchLowBandArea,
        Feature::StretchDecreasing,
        Feature::EntropyPairs,
        Feature::RsRange,
        Feature::Dfa,
        Feature::WelchCentroid,
        Feature::ForecastError,
    ];

    /// The catch22 features followed by the two catch24 extras.
    pub const CATCH24: [Feature; 24] = {
        let mut all = [Feature::Mean; 24];
        let mut i = 0;
        while i < 22 {
            all[i] = Feature::CATCH22[i];
            i += 1;
        }
        all[23] = Feature::SpreadStd;
        all
    };

    /// Canonical long name, as catch22 and pycatch22 report it.
    pub const fn name(self) -> &'static str {
        match self {
            Feature::Mode5 => "DN_HistogramMode_5",
            Feature::Mode10 => "DN_HistogramMode_10",
            Feature::AcfTimescale => "CO_f1ecac",
            Feature::AcfFirstMin => "CO_FirstMin_ac",
            Feature::Ami2 => "CO_HistogramAMI_even_2_5",
            Feature::Trev => "CO_trev_1_num",
            Feature::HighFluctuation => "MD_hrv_classic_pnn40",
            Feature::StretchHigh => "SB_BinaryStats_mean_longstretch1",
            Feature::TransitionMatrix => "SB_TransitionMatrix_3ac_sumdiagcov",
            Feature::Periodicity => "PD_PeriodicityWang_th0_01",
            Feature::EmbeddingDist => "CO_Embed2_Dist_tau_d_expfit_meandiff",
            Feature::AmiTimescale => "IN_AutoMutualInfoStats_40_gaussian_fmmi",
            Feature::WhitenTimescale => "FC_LocalSimple_mean1_tauresrat",
            Feature::OutlierTimingPos => "DN_OutlierInclude_p_001_mdrmd",
            Feature::OutlierTimingNeg => "DN_OutlierInclude_n_001_mdrmd",
            Feature::WelchLowBandArea => "SP_Summaries_welch_rect_area_5_1",
            Feature::StretchDecreasing => "SB_BinaryStats_diff_longstretch0",
            Feature::EntropyPairs => "SB_MotifThree_quantile_hh",
            Feature::RsRange => "SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1",
            Feature::Dfa => "SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1",
            Feature::WelchCentroid => "SP_Summaries_welch_rect_centroid",
            Feature::ForecastError => "FC_LocalSimple_mean3_stderr",
            Feature::Mean => "DN_Mean",
            Feature::SpreadStd => "DN_Spread_Std",
        }
    }

    /// Short name, as `pycatch22.catch22_all(short_names=True)` reports it.
    ///
    /// pycatch22 has `centroid_freq` and `low_freq_power` the other way
    /// round from what the long names suggest. This mirrors it verbatim.
    pub const fn short_name(self) -> &'static str {
        match self {
            Feature::Mode5 => "mode_5",
            Feature::Mode10 => "mode_10",
            Feature::AcfTimescale => "acf_timescale",
            Feature::AcfFirstMin => "acf_first_min",
            Feature::Ami2 => "ami2",
            Feature::Trev => "trev",
            Feature::HighFluctuation => "high_fluctuation",
            Feature::StretchHigh => "stretch_high",
            Feature::TransitionMatrix => "transition_matrix",
            Feature::Periodicity => "periodicity",
            Feature::EmbeddingDist => "embedding_dist",
            Feature::AmiTimescale => "ami_timescale",
            Feature::WhitenTimescale => "whiten_timescale",
            Feature::OutlierTimingPos => "outlier_timing_pos",
            Feature::OutlierTimingNeg => "outlier_timing_neg",
            Feature::WelchLowBandArea => "centroid_freq",
            Feature::StretchDecreasing => "stretch_decreasing",
            Feature::EntropyPairs => "entropy_pairs",
            Feature::RsRange => "rs_range",
            Feature::Dfa => "dfa",
            Feature::WelchCentroid => "low_freq_power",
            Feature::ForecastError => "forecast_error",
            Feature::Mean => "mean",
            Feature::SpreadStd => "SD",
        }
    }

    /// Looks a feature up by its long or short name.
    pub fn from_name(name: &str) -> Option<Feature> {
        Feature::CATCH24
            .into_iter()
            .find(|f| f.name() == name || f.short_name() == name)
    }

    /// Position in [`Feature::CATCH24`].
    pub const fn index(self) -> usize {
        self as usize
    }
}

impl fmt::Display for Feature {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(self.name())
    }
}
