//! Spectral estimates: the periodogram, Welch's averaged periodogram,
//! and the FFT helpers under them.
//!
//! A power spectral density (PSD) says how the variance of a series is
//! spread across frequencies. A seasonal series shows a peak at
//! `1 / period`. [`periodogram`] is the raw estimate: full frequency
//! resolution, but noisy. [`welch`] averages periodograms of overlapping
//! segments, trading resolution for a steadier curve.
//!
//! Conventions follow `scipy.signal`: one-sided spectra, density scaling
//! (power per unit frequency, so the PSD integrates to the variance),
//! and periodic windows.

use realfft::RealFftPlanner;

pub use realfft::num_complex::Complex;

/// Forward FFT of a real series.
///
/// Returns the `n / 2 + 1` non-negative-frequency bins, unnormalised:
/// bin `k` is `Σ_t y_t · exp(−2πi·k·t / n)`. The other half of the
/// spectrum is the complex conjugate of this one, so nothing is lost.
/// Same as NumPy's `rfft`. [`rfftfreq`] gives the frequency of each bin
/// and [`irfft`] inverts it.
///
/// Any length works. Lengths with small prime factors are fastest.
///
/// ```
/// use gannet::stats::rfft;
///
/// let spec = rfft(&[1.0, 0.0, -1.0, 0.0]);
/// assert_eq!(spec.len(), 3);
/// assert!((spec[1].re - 2.0).abs() < 1e-12); // one cycle over 4 points
/// ```
pub fn rfft(y: &[f64]) -> Vec<Complex<f64>> {
    let n = y.len();
    if n == 0 {
        return Vec::new();
    }
    let plan = RealFftPlanner::<f64>::new().plan_fft_forward(n);
    let mut input = y.to_vec();
    let mut out = plan.make_output_vec();
    plan.process(&mut input, &mut out)
        .expect("buffers are sized by the plan");
    out
}

/// Inverse of [`rfft`]: rebuilds the real series of length `n` from its
/// `n / 2 + 1` non-negative-frequency bins.
///
/// `n` is needed because an even and an odd length share a bin count.
/// The result is scaled so `irfft(&rfft(y), y.len())` returns `y`. Same
/// as NumPy's `irfft`.
///
/// # Panics
///
/// Panics if `spectrum.len() != n / 2 + 1`.
///
/// ```
/// use gannet::stats::{irfft, rfft};
///
/// let y = [3.0, 1.0, 4.0, 1.0, 5.0];
/// let back = irfft(&rfft(&y), y.len());
/// assert!(y.iter().zip(&back).all(|(a, b)| (a - b).abs() < 1e-12));
/// ```
pub fn irfft(spectrum: &[Complex<f64>], n: usize) -> Vec<f64> {
    if n == 0 {
        assert!(
            spectrum.is_empty(),
            "irfft: spectrum must be empty when n is 0"
        );
        return Vec::new();
    }
    assert_eq!(
        spectrum.len(),
        n / 2 + 1,
        "irfft: spectrum must hold n / 2 + 1 bins"
    );
    let plan = RealFftPlanner::<f64>::new().plan_fft_inverse(n);
    let mut spec = spectrum.to_vec();
    // A real series has a real mean and, for even n, a real Nyquist bin.
    // Drop any imaginary part there, as NumPy does.
    spec[0].im = 0.0;
    if n % 2 == 0 {
        spec[n / 2].im = 0.0;
    }
    let mut out = plan.make_output_vec();
    plan.process(&mut spec, &mut out)
        .expect("buffers are sized by the plan");
    let scale = 1.0 / n as f64;
    for v in &mut out {
        *v *= scale;
    }
    out
}

/// Frequencies of the [`rfft`] bins for a series of `n` points sampled
/// `fs` times per unit of time: `k · fs / n` for `k` in `0..=n / 2`.
///
/// With `fs = 1.0` the unit is cycles per observation, and a period of
/// `m` observations sits at `1 / m`. Same as NumPy's
/// `rfftfreq(n, d = 1 / fs)`.
///
/// ```
/// use gannet::stats::rfftfreq;
///
/// assert_eq!(rfftfreq(8, 1.0), vec![0.0, 0.125, 0.25, 0.375, 0.5]);
/// ```
pub fn rfftfreq(n: usize, fs: f64) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    (0..=n / 2).map(|k| k as f64 * fs / n as f64).collect()
}

/// A taper applied to each segment before its FFT.
///
/// Tapering cuts spectral leakage (power from a strong peak smearing
/// into its neighbours) at the cost of a wider peak.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Window {
    /// No taper: every weight is 1. Sharpest peaks, most leakage.
    Boxcar,
    /// Hann (raised cosine). The usual default.
    #[default]
    Hann,
    /// Hamming. Like Hann, but it doesn't fall all the way to zero.
    Hamming,
    /// Blackman. Least leakage of the four, widest peaks.
    Blackman,
}

impl Window {
    /// The `n` window weights.
    ///
    /// These are the periodic form meant for spectral analysis, the one
    /// `scipy.signal.get_window` returns by default: the weights are one
    /// period of the window's cosines, with the repeat of the first
    /// point left off the end.
    ///
    /// ```
    /// use gannet::stats::Window;
    ///
    /// let w = Window::Hann.weights(4);
    /// assert!(w[0].abs() < 1e-12 && (w[2] - 1.0).abs() < 1e-12);
    /// ```
    pub fn weights(self, n: usize) -> Vec<f64> {
        let step = std::f64::consts::TAU / n as f64;
        (0..n)
            .map(|k| {
                let x = step * k as f64;
                match self {
                    Window::Boxcar => 1.0,
                    Window::Hann => 0.5 - 0.5 * x.cos(),
                    Window::Hamming => 0.54 - 0.46 * x.cos(),
                    Window::Blackman => 0.42 - 0.5 * x.cos() + 0.08 * (2.0 * x).cos(),
                }
            })
            .collect()
    }
}

/// What to remove from each segment before its FFT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Detrend {
    /// Leave the segment as it is. The zero-frequency bin then carries
    /// the squared mean.
    None,
    /// Subtract the segment's mean.
    #[default]
    Constant,
    /// Subtract the segment's least-squares straight line.
    Linear,
}

/// A one-sided power spectral density estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct Psd {
    /// Frequency of each bin, from `0` up to the Nyquist frequency
    /// `fs / 2`, in cycles per unit of time.
    pub freqs: Vec<f64>,
    /// Power density at each frequency: squared units of the series per
    /// unit of frequency.
    pub power: Vec<f64>,
}

impl Psd {
    /// The bin with the most power, skipping the zero-frequency bin:
    /// `(frequency, power)`. `None` if there are fewer than two bins or
    /// no finite power.
    ///
    /// The period of the strongest cycle is `1 / frequency`.
    pub fn peak(&self) -> Option<(f64, f64)> {
        let mut best: Option<(f64, f64)> = None;
        for (&f, &p) in self.freqs.iter().zip(&self.power).skip(1) {
            if p.is_finite() && best.is_none_or(|(_, bp)| p > bp) {
                best = Some((f, p));
            }
        }
        best
    }
}

/// Periodogram: the raw power spectral density of a series sampled `fs`
/// times per unit of time.
///
/// The series has its mean removed and goes through one FFT with no
/// taper. The result has `n / 2 + 1` bins at the [`rfftfreq`]
/// frequencies. Pass `fs = 1.0` to read frequencies in cycles per
/// observation.
///
/// This matches `scipy.signal.periodogram(y, fs)` with its defaults.
/// The periodogram is noisy however long the series is: its scatter
/// doesn't shrink as `n` grows. Use [`welch`] for a steadier estimate,
/// or for a tapered periodogram (set `nperseg` to the series length).
///
/// An empty series gives an empty estimate.
///
/// ```
/// use gannet::stats::periodogram;
///
/// // A cycle every 8 observations.
/// let y: Vec<f64> = (0..64)
///     .map(|t| (std::f64::consts::TAU * t as f64 / 8.0).sin())
///     .collect();
/// let (freq, _) = periodogram(&y, 1.0).peak().unwrap();
/// assert_eq!(freq, 0.125);
/// ```
pub fn periodogram(y: &[f64], fs: f64) -> Psd {
    segment_average(y, fs, y.len(), 0, Window::Boxcar, Detrend::Constant)
}

/// Options for [`welch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WelchOpts {
    /// Samples per unit of time. `1.0` reads frequencies in cycles per
    /// observation.
    fs: f64,
    /// Points per segment. Longer segments resolve nearby frequencies
    /// better, and leave fewer segments to average. Capped at the series
    /// length.
    nperseg: usize,
    /// Points shared by neighbouring segments. `None` means half a
    /// segment, `nperseg / 2`.
    noverlap: Option<usize>,
    /// Taper applied to each segment.
    window: Window,
    /// What to remove from each segment first.
    detrend: Detrend,
}

impl Default for WelchOpts {
    /// `scipy.signal.welch`'s defaults: `fs = 1`, segments of 256
    /// points, half overlap, a Hann window, and the mean removed.
    fn default() -> Self {
        WelchOpts {
            fs: 1.0,
            nperseg: 256,
            noverlap: None,
            window: Window::Hann,
            detrend: Detrend::Constant,
        }
    }
}

impl WelchOpts {
    /// Set the sampling frequency.
    ///
    /// Samples per unit of time. `1.0` reads frequencies in cycles per
    /// observation.
    pub fn with_fs(mut self, value: f64) -> Self {
        self.fs = value;
        self
    }
    /// Set the segment length.
    ///
    /// Points per segment. Longer segments resolve nearby frequencies
    /// better, and leave fewer segments to average. Capped at the series
    /// length.
    pub fn with_nperseg(mut self, value: usize) -> Self {
        self.nperseg = value;
        self
    }
    /// Set overlap points (`None` selects half the segment length).
    ///
    /// Points shared by neighbouring segments. `None` means half a
    /// segment, `nperseg / 2`.
    pub fn with_noverlap(mut self, value: Option<usize>) -> Self {
        self.noverlap = value;
        self
    }
    /// Set the segment window.
    ///
    /// Taper applied to each segment.
    pub fn with_window(mut self, value: Window) -> Self {
        self.window = value;
        self
    }
    /// Set segment detrending.
    ///
    /// What to remove from each segment first.
    pub fn with_detrend(mut self, value: Detrend) -> Self {
        self.detrend = value;
        self
    }
    /// Sampling frequency.
    pub fn fs(&self) -> f64 {
        self.fs
    }
    /// Segment length.
    pub fn nperseg(&self) -> usize {
        self.nperseg
    }
    /// Overlap setting.
    pub fn noverlap(&self) -> Option<usize> {
        self.noverlap
    }
    /// Segment window.
    pub fn window(&self) -> Window {
        self.window
    }
    /// Detrending mode.
    pub fn detrend(&self) -> Detrend {
        self.detrend
    }

    /// The defaults with segments of `nperseg` points.
    pub fn new(nperseg: usize) -> Self {
        WelchOpts {
            nperseg,
            ..WelchOpts::default()
        }
    }
}

/// Welch's power spectral density estimate.
///
/// Cuts the series into overlapping segments, takes a tapered
/// periodogram of each, and averages them. The result has
/// `nperseg / 2 + 1` bins. Points left over after the last full segment
/// are dropped.
///
/// Matches `scipy.signal.welch` with density scaling and mean
/// averaging. If `nperseg` is longer than the series it is cut to the
/// series length, giving one segment. An empty series gives an empty
/// estimate.
///
/// # Panics
///
/// Panics if `nperseg` is zero, or `noverlap` isn't less than the
/// (capped) `nperseg`.
///
/// ```
/// use gannet::stats::{welch, WelchOpts};
///
/// // A cycle every 8 observations.
/// let y: Vec<f64> = (0..512)
///     .map(|t| (std::f64::consts::TAU * t as f64 / 8.0).sin())
///     .collect();
/// let psd = welch(&y, WelchOpts::new(64));
/// assert_eq!(psd.freqs.len(), 33);
/// assert_eq!(psd.peak().unwrap().0, 0.125);
/// ```
pub fn welch(y: &[f64], opts: WelchOpts) -> Psd {
    assert!(opts.nperseg > 0, "welch: nperseg must be at least 1");
    let nperseg = opts.nperseg.min(y.len());
    let noverlap = opts.noverlap.unwrap_or(nperseg / 2);
    if nperseg > 0 {
        assert!(
            noverlap < nperseg,
            "welch: noverlap must be less than nperseg"
        );
    }
    segment_average(y, opts.fs, nperseg, noverlap, opts.window, opts.detrend)
}

/// The shared core: average the tapered periodograms of segments of
/// `nperseg` points that overlap by `noverlap`.
fn segment_average(
    y: &[f64],
    fs: f64,
    nperseg: usize,
    noverlap: usize,
    window: Window,
    detrend: Detrend,
) -> Psd {
    if nperseg == 0 {
        return Psd {
            freqs: Vec::new(),
            power: Vec::new(),
        };
    }
    let weights = window.weights(nperseg);
    let scale = 1.0 / (fs * weights.iter().map(|w| w * w).sum::<f64>());
    let step = nperseg - noverlap;
    let nseg = (y.len() - noverlap) / step;

    let plan = RealFftPlanner::<f64>::new().plan_fft_forward(nperseg);
    let mut buf = vec![0.0; nperseg];
    let mut spec = plan.make_output_vec();
    let mut power = vec![0.0; nperseg / 2 + 1];

    for s in 0..nseg {
        buf.copy_from_slice(&y[s * step..s * step + nperseg]);
        remove_trend(&mut buf, detrend);
        for (v, w) in buf.iter_mut().zip(&weights) {
            *v *= w;
        }
        plan.process(&mut buf, &mut spec)
            .expect("buffers are sized by the plan");
        for (p, c) in power.iter_mut().zip(&spec) {
            *p += c.norm_sqr();
        }
    }

    // One-sided: every bin but zero frequency (and Nyquist, when the
    // segment length is even) stands in for its mirror image too.
    let last = power.len() - 1;
    let paired_end = if nperseg % 2 == 0 { last } else { last + 1 };
    let avg = scale / nseg as f64;
    for (k, p) in power.iter_mut().enumerate() {
        *p *= avg;
        if k >= 1 && k < paired_end {
            *p *= 2.0;
        }
    }

    Psd {
        freqs: rfftfreq(nperseg, fs),
        power,
    }
}

fn remove_trend(buf: &mut [f64], detrend: Detrend) {
    let n = buf.len() as f64;
    match detrend {
        Detrend::None => {}
        Detrend::Constant => {
            let mean = buf.iter().sum::<f64>() / n;
            for v in buf.iter_mut() {
                *v -= mean;
            }
        }
        Detrend::Linear => {
            // Least-squares line through (t, y_t), with t centred.
            let mid = (n - 1.0) / 2.0;
            let mean = buf.iter().sum::<f64>() / n;
            let (mut sxy, mut sxx) = (0.0, 0.0);
            for (t, v) in buf.iter().enumerate() {
                let x = t as f64 - mid;
                sxy += x * (v - mean);
                sxx += x * x;
            }
            let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
            for (t, v) in buf.iter_mut().enumerate() {
                *v -= mean + slope * (t as f64 - mid);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn series(n: usize) -> Vec<f64> {
        (0..n)
            .map(|t| ((t * t * 7 + 3 * t) % 23) as f64 + 0.1 * t as f64)
            .collect()
    }

    fn assert_close(got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= tol * w.abs().max(1.0),
                "index {i}: got {g}, want {w}"
            );
        }
    }

    // References throughout: NumPy 2.4.4 and SciPy 1.17.1.
    #[test]
    fn rfft_matches_numpy_for_odd_and_even_lengths() {
        let odd = [
            (90.60000000000001, 0.0),
            (-2.4829662331632, 21.498697305230458),
            (-23.329852068120115, -4.95392705462536),
            (-13.95, -7.534421012924618),
            (-5.53718169871669, 10.699865462496598),
        ];
        let even = [
            (77.80000000000001, 0.0),
            (4.742135623730951, 15.450966799187809),
            (-19.4, 6.399999999999999),
            (-23.54213562373095, 2.6509667991878043),
            (-1.3999999999999986, 0.0),
        ];
        for (n, want) in [(9, odd), (8, even)] {
            let got = rfft(&series(n));
            assert_eq!(got.len(), want.len());
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!((g.re - w.0).abs() < 1e-12, "n {n} bin {k}: {g} vs {w:?}");
                assert!((g.im - w.1).abs() < 1e-12, "n {n} bin {k}: {g} vs {w:?}");
            }
        }
    }

    #[test]
    fn irfft_inverts_rfft() {
        for n in [1, 2, 3, 8, 9, 30, 31, 97] {
            let y = series(n);
            let back = irfft(&rfft(&y), n);
            assert_close(&back, &y, 1e-12);
        }
        assert!(rfft(&[]).is_empty());
        assert!(irfft(&[], 0).is_empty());
    }

    #[test]
    #[should_panic(expected = "n / 2 + 1 bins")]
    fn irfft_rejects_a_wrong_bin_count() {
        irfft(&rfft(&series(8)), 11);
    }

    #[test]
    fn rfftfreq_matches_numpy() {
        let want = [
            0.0,
            0.2222222222222222,
            0.4444444444444444,
            0.6666666666666666,
            0.8888888888888888,
        ];
        assert_close(&rfftfreq(9, 2.0), &want, 1e-15);
        assert_eq!(rfftfreq(8, 1.0).len(), 5);
        assert!(rfftfreq(0, 1.0).is_empty());
    }

    #[test]
    fn windows_match_scipy() {
        let hann = [
            0.0,
            0.34549150281252633,
            0.9045084971874737,
            0.9045084971874737,
            0.34549150281252633,
        ];
        let hamming = [
            0.08000000000000007,
            0.3978521825875243,
            0.9121478174124759,
            0.9121478174124759,
            0.3978521825875243,
        ];
        let blackman = [
            0.0,
            0.2007701432625305,
            0.8492298567374694,
            0.8492298567374694,
            0.2007701432625305,
        ];
        let close = |got: Vec<f64>, want: [f64; 5]| {
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-15, "{got:?}");
            }
        };
        close(Window::Hann.weights(5), hann);
        close(Window::Hamming.weights(5), hamming);
        close(Window::Blackman.weights(5), blackman);
        assert_eq!(Window::Boxcar.weights(3), vec![1.0; 3]);
        assert!(Window::Hann.weights(0).is_empty());
    }

    #[test]
    fn periodogram_matches_scipy() {
        // Odd length, fs = 2: `periodogram(series(33), fs=2.0)`.
        let p = periodogram(&series(33), 2.0);
        assert_eq!(p.freqs.len(), 17);
        assert_close(
            &p.freqs[..4],
            &[
                0.0,
                0.06060606060606061,
                0.12121212121212122,
                0.18181818181818182,
            ],
            1e-15,
        );
        assert!((p.freqs[16] - 0.9696969696969697).abs() < 1e-15);
        assert!(p.power[0].abs() < 1e-20);
        assert_close(
            &p.power[1..6],
            &[
                6.317124306771863,
                14.880343383922565,
                218.0692404201563,
                6.2150000388357265,
                0.6892972730482911,
            ],
            1e-11,
        );
        assert!((p.power[16] - 1.2728663317590683).abs() < 1e-11);

        // Even length: the Nyquist bin is not doubled.
        let p = periodogram(&series(32), 1.0);
        assert_close(
            &p.power[1..3],
            &[4.2512316864920745, 40.8471341031312],
            1e-11,
        );
        assert_close(
            &p.power[15..],
            &[46.42611917934911, 0.21124999999999855],
            1e-11,
        );
    }

    #[test]
    fn periodogram_integrates_to_the_variance() {
        for n in [32, 33] {
            let y = series(n);
            let p = periodogram(&y, 1.0);
            let mean = y.iter().sum::<f64>() / n as f64;
            let var = y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
            let area = p.power.iter().sum::<f64>() / n as f64;
            assert!((area - var).abs() < 1e-10, "n {n}: {area} vs {var}");
        }
    }

    #[test]
    fn welch_matches_scipy_defaults() {
        // `welch(series(64), fs=1.0, nperseg=16)`.
        let p = welch(&series(64), WelchOpts::new(16));
        assert_eq!(p.freqs, rfftfreq(16, 1.0));
        assert_close(
            &p.power,
            &[
                34.03045973830229,
                136.5665573140671,
                89.99001972536401,
                34.50271708467036,
                111.30483095709846,
                146.62163662712788,
                93.60225672056549,
                14.294634721331951,
                11.853449985694692,
            ],
            1e-11,
        );
    }

    #[test]
    fn welch_matches_scipy_with_other_settings() {
        // `welch(x, fs=4.0, nperseg=20, noverlap=5, window="hamming",
        //        detrend="linear")`.
        let p = welch(
            &series(64),
            WelchOpts {
                fs: 4.0,
                nperseg: 20,
                noverlap: Some(5),
                window: Window::Hamming,
                detrend: Detrend::Linear,
            },
        );
        assert_close(
            &p.power,
            &[
                2.789274361781674,
                32.76031873094088,
                36.81847396646548,
                6.990680438756613,
                10.138377788196411,
                30.85252987997052,
                36.03570829819078,
                45.82561972446492,
                7.358199959083887,
                4.877941765829218,
                2.805992508875397,
            ],
            1e-11,
        );
        assert!((p.freqs[10] - 2.0).abs() < 1e-15);

        // `welch(x, fs=1.0, nperseg=15, window="blackman", detrend=False)`.
        let p = welch(
            &series(64),
            WelchOpts {
                window: Window::Blackman,
                detrend: Detrend::None,
                ..WelchOpts::new(15)
            },
        );
        assert_close(
            &p.power,
            &[
                1670.2497496806561,
                1322.5546169165334,
                117.02329896291691,
                56.58517614704436,
                134.81589975921656,
                135.593812806922,
                41.779575462328886,
                13.269106189244756,
            ],
            1e-11,
        );
    }

    #[test]
    fn welch_with_one_boxcar_segment_is_the_periodogram() {
        let y = series(50);
        let w = welch(
            &y,
            WelchOpts {
                noverlap: Some(0),
                window: Window::Boxcar,
                // Longer than the series: capped to it.
                ..WelchOpts::new(400)
            },
        );
        assert_eq!(w, periodogram(&y, 1.0));
    }

    #[test]
    fn peak_finds_a_seasonal_period() {
        let y: Vec<f64> = (0..240)
            .map(|t| 0.02 * t as f64 + (std::f64::consts::TAU * t as f64 / 12.0).sin())
            .collect();
        let (f, _) = welch(
            &y,
            WelchOpts {
                detrend: Detrend::Linear,
                ..WelchOpts::new(120)
            },
        )
        .peak()
        .unwrap();
        assert!((1.0 / f - 12.0).abs() < 1e-9);
    }

    #[test]
    fn empty_and_tiny_inputs() {
        let empty = Psd {
            freqs: vec![],
            power: vec![],
        };
        assert_eq!(periodogram(&[], 1.0), empty);
        assert_eq!(welch(&[], WelchOpts::default()), empty);
        assert_eq!(empty.peak(), None);
        let one = periodogram(&[5.0], 1.0);
        assert_eq!(one.freqs, vec![0.0]);
        assert_eq!(one.power, vec![0.0]);
        assert_eq!(one.peak(), None);
    }

    #[test]
    #[should_panic(expected = "noverlap must be less than nperseg")]
    fn welch_rejects_full_overlap() {
        welch(
            &series(64),
            WelchOpts {
                noverlap: Some(16),
                ..WelchOpts::new(16)
            },
        );
    }

    #[test]
    #[should_panic(expected = "nperseg must be at least 1")]
    fn welch_rejects_zero_nperseg() {
        welch(&series(64), WelchOpts::new(0));
    }
}
