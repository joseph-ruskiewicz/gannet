//! [`Feature`]: the name of each catch22 and catch24 feature.

use std::fmt;

/// One catch22 or catch24 feature.
///
/// Variant names remain compatible with Gannet 0.1.2. [`Feature::name`] gives
/// the canonical long name and [`Feature::short_name`] the pycatch22 short
/// one. The discriminant is the feature's position in the canonical order,
/// so `Feature::CATCH24[i] as usize == i`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Feature {
    /// `DN_HistogramMode_5`: mode of a 5-bin histogram.
    Mode5,
    /// `DN_HistogramMode_10`: mode of a 10-bin histogram.
    Mode10,
    /// `DN_OutlierInclude_p_001_mdrmd`: timing of positive outliers.
    OutlierTimingPos,
    /// `DN_OutlierInclude_n_001_mdrmd`: timing of negative outliers.
    OutlierTimingNeg,
    /// `CO_FirstCrossing_acf_1e_pointOfCrossing`: lag at which the autocorrelation first falls below 1/e.
    AcfTimescale,
    /// `CO_FirstMin_ac`: first local minimum of the autocorrelation.
    AcfFirstMin,
    /// `SP_Summaries_fft_area_5_1`: power in the lowest fifth of the
    /// spectrum.
    WelchLowBandArea,
    /// `SP_Summaries_fft_wq_50`: frequency that splits the
    /// spectrum's power in half.
    WelchCentroid,
    /// `FC_LocalSimple_mean3_stde`: error of a mean-of-three forecast.
    ForecastError,
    /// `FC_LocalSimple_mean1_taurat`: change in autocorrelation timescale
    /// after first differencing.
    WhitenTimescale,
    /// `MD_pNN_pnn40`: share of first differences larger than 0.04.
    HighFluctuation,
    /// `SB_BinaryStats_mean_longstretch1`: longest run above the mean.
    StretchHigh,
    /// `SB_BinaryStats_diff_longstretch0`: longest non-increasing run.
    StretchDecreasing,
    /// `SB_MotifThree_quantile_hh`: entropy of successive pairs in a
    /// three-symbol coarse-graining.
    EntropyPairs,
    /// `CO_HistogramAMI_even_5bin_ami2`: histogram mutual information at lag 2.
    Ami2,
    /// `CO_trev_1_num`: time-reversal asymmetry, the mean cubed first
    /// difference.
    Trev,
    /// `IN_AutoMutualInfoStats_40_gaussian_fmmi`: first minimum of the
    /// Gaussian auto mutual information.
    AmiTimescale,
    /// `SB_TransitionMatrix_quantile_3_ac_sumdiagcov`: transition-matrix statistic of
    /// the series coarse-grained into three symbols.
    TransitionMatrix,
    /// `PD_PeriodicityWang_th0_01`: Wang's periodicity measure.
    Periodicity,
    /// `CO_Embed2_Dist_tau_d_expfit_meandiff`: fit of an exponential to
    /// distances in a two-dimensional embedding.
    EmbeddingDist,
    /// `SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1`: rescaled-range
    /// fluctuation analysis.
    RsRange,
    /// `SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1`: detrended fluctuation
    /// analysis.
    Dfa,
    /// `DN_mean`: mean of the raw series. A catch24 extra.
    Mean,
    /// `DN_Spread_std`: sample standard deviation of the raw series. A
    /// catch24 extra.
    SpreadStd,
}

impl Feature {
    /// The 22 catch22 features in canonical (pycatch22) order.
    pub const CATCH22: [Feature; 22] = [
        Feature::Mode5,
        Feature::Mode10,
        Feature::OutlierTimingPos,
        Feature::OutlierTimingNeg,
        Feature::AcfTimescale,
        Feature::AcfFirstMin,
        Feature::WelchLowBandArea,
        Feature::WelchCentroid,
        Feature::ForecastError,
        Feature::WhitenTimescale,
        Feature::HighFluctuation,
        Feature::StretchHigh,
        Feature::StretchDecreasing,
        Feature::EntropyPairs,
        Feature::Ami2,
        Feature::Trev,
        Feature::AmiTimescale,
        Feature::TransitionMatrix,
        Feature::Periodicity,
        Feature::EmbeddingDist,
        Feature::RsRange,
        Feature::Dfa,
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
            Feature::OutlierTimingPos => "DN_OutlierInclude_p_001_mdrmd",
            Feature::OutlierTimingNeg => "DN_OutlierInclude_n_001_mdrmd",
            Feature::AcfTimescale => "CO_FirstCrossing_acf_1e_pointOfCrossing",
            Feature::AcfFirstMin => "CO_FirstMin_ac",
            Feature::WelchLowBandArea => "SP_Summaries_fft_area_5_1",
            Feature::WelchCentroid => "SP_Summaries_fft_wq_50",
            Feature::ForecastError => "FC_LocalSimple_mean3_stde",
            Feature::WhitenTimescale => "FC_LocalSimple_mean1_taurat",
            Feature::HighFluctuation => "MD_pNN_pnn40",
            Feature::StretchHigh => "SB_BinaryStats_mean_longstretch1",
            Feature::StretchDecreasing => "SB_BinaryStats_diff_longstretch0",
            Feature::EntropyPairs => "SB_MotifThree_quantile_hh",
            Feature::Ami2 => "CO_HistogramAMI_even_5bin_ami2",
            Feature::Trev => "CO_trev_1_num",
            Feature::AmiTimescale => "IN_AutoMutualInfoStats_40_gaussian_fmmi",
            Feature::TransitionMatrix => "SB_TransitionMatrix_quantile_3_ac_sumdiagcov",
            Feature::Periodicity => "PD_PeriodicityWang_th0_01",
            Feature::EmbeddingDist => "CO_Embed2_Dist_tau_d_expfit_meandiff",
            Feature::RsRange => "SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1",
            Feature::Dfa => "SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1",
            Feature::Mean => "DN_mean",
            Feature::SpreadStd => "DN_Spread_std",
        }
    }

    /// Short name, as `pycatch22.catch22_all(short_names=True)` reports it.
    pub const fn short_name(self) -> &'static str {
        match self {
            Feature::Mode5 => "mode_5",
            Feature::Mode10 => "mode_10",
            Feature::OutlierTimingPos => "outlier_timing_pos",
            Feature::OutlierTimingNeg => "outlier_timing_neg",
            Feature::AcfTimescale => "acf_timescale",
            Feature::AcfFirstMin => "acf_first_min",
            Feature::WelchLowBandArea => "low_freq_power",
            Feature::WelchCentroid => "median_freq",
            Feature::ForecastError => "forecast_error",
            Feature::WhitenTimescale => "whiten_timescale",
            Feature::HighFluctuation => "high_fluctuation",
            Feature::StretchHigh => "stretch_high",
            Feature::StretchDecreasing => "stretch_decreasing",
            Feature::EntropyPairs => "entropy_pairs",
            Feature::Ami2 => "ami2",
            Feature::Trev => "trev",
            Feature::AmiTimescale => "ami_timescale",
            Feature::TransitionMatrix => "transition_variance",
            Feature::Periodicity => "periodicity",
            Feature::EmbeddingDist => "embedding_dist",
            Feature::RsRange => "rs_range",
            Feature::Dfa => "dfa",
            Feature::Mean => "mean",
            Feature::SpreadStd => "std",
        }
    }

    /// Substitute the catch22 v1.0 default for an unestimable feature of
    /// a finite, nonempty series. Raw catch24 statistics are never masked.
    pub fn masked(self, value: f64, n: usize) -> f64 {
        if !value.is_nan() || n == 0 {
            return value;
        }
        match self {
            Self::Mean | Self::SpreadStd => value,
            Self::WelchLowBandArea | Self::RsRange | Self::Dfa => 1.0,
            Self::AcfTimescale => (n - 1) as f64,
            Self::AcfFirstMin => n as f64,
            Self::AmiTimescale => n.div_ceil(2).min(40) as f64,
            Self::TransitionMatrix => 1.0 / 9.0,
            Self::EmbeddingDist => {
                let extra = if n > 2 {
                    (n - 2) as f64 / (((n - 1) as f64 / n as f64).sqrt())
                } else {
                    0.0
                };
                (1000.0 + extra) / std::f64::consts::SQRT_2
            }
            _ => 0.0,
        }
    }

    /// Looks a feature up by its v1.0 name or an unambiguous legacy alias.
    pub fn from_name(name: &str) -> Option<Feature> {
        match name {
            "CO_f1ecac" => Some(Self::AcfTimescale),
            "SP_Summaries_welch_rect_area_5_1" => Some(Self::WelchLowBandArea),
            "SP_Summaries_welch_rect_centroid" => Some(Self::WelchCentroid),
            "FC_LocalSimple_mean3_stderr" => Some(Self::ForecastError),
            "FC_LocalSimple_mean1_tauresrat" => Some(Self::WhitenTimescale),
            "MD_hrv_classic_pnn40" => Some(Self::HighFluctuation),
            "CO_HistogramAMI_even_2_5" => Some(Self::Ami2),
            "SB_TransitionMatrix_3ac_sumdiagcov" => Some(Self::TransitionMatrix),
            "DN_Mean" => Some(Self::Mean),
            "DN_Spread_Std" => Some(Self::SpreadStd),
            "centroid_freq" => Some(Self::WelchCentroid),
            "transition_matrix" => Some(Self::TransitionMatrix),
            "SD" => Some(Self::SpreadStd),
            _ => Feature::CATCH24
                .into_iter()
                .find(|f| f.name() == name || f.short_name() == name),
        }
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
