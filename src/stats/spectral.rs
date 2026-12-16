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

use std::sync::{Arc, Mutex};

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

pub use realfft::num_complex::Complex;

type C = Complex<f64>;

/// Forward FFT of a real series.
///
/// Returns the `n / 2 + 1` non-negative-frequency bins, unnormalised:
/// bin `k` is `Σ_t y_t · exp(−2πi·k·t / n)`. The other half of the
/// spectrum is the complex conjugate of this one, so nothing is lost.
/// Same as NumPy's `rfft`. [`rfftfreq`] gives the frequency of each bin
/// and [`irfft`] inverts it.
///
/// Any length works. Even lengths whose prime factors are 2, 3, and 5
/// are fastest, and a power of two has no edge over them: a million
/// points is as quick as 2²⁰. An odd length costs two to three times as
/// much, and a length with a large prime factor several times more
/// again.
///
/// The setup for a length (its tables of sines and cosines) is kept for
/// the next call, for the last few lengths used.
///
/// ```
/// use gannet::stats::rfft;
///
/// let spec = rfft(&[1.0, 0.0, -1.0, 0.0]);
/// assert_eq!(spec.len(), 3);
/// assert!((spec[1].re - 2.0).abs() < 1e-12); // one cycle over 4 points
/// ```
pub fn rfft(y: &[f64]) -> Vec<Complex<f64>> {
    rfft_on(Engine::best(), y)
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
    irfft_on(Engine::best(), spectrum, n)
}

/// Which FFT runs a transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Engine {
    /// The kernel in [`fft`], with the given butterflies.
    Native(fft::Isa),
    /// The `realfft` crate.
    RealFft,
}

impl Engine {
    /// The engine [`rfft`] and the spectral estimates use.
    ///
    /// The kernel in this file has NEON butterflies and scalar ones, but
    /// no AVX ones yet. `realfft` has AVX and SSE kernels, so x86_64
    /// stays on it. Everything else uses the kernel here.
    fn best() -> Engine {
        if cfg!(target_arch = "x86_64") {
            Engine::RealFft
        } else {
            Engine::Native(fft::Isa::best())
        }
    }
}

/// Plans longer than this many points are not kept.
const MAX_CACHED_LEN: usize = 1 << 22;
/// Number of plans a cache keeps.
const CACHE_SLOTS: usize = 8;

/// The plans for the last few lengths used, shared by all threads.
///
/// Building a plan costs between half a transform and a whole one, so a
/// repeat call at the same length skips a good part of the work.
struct PlanCache<P> {
    /// `(length, plan)`, most recently used last.
    slots: Mutex<Vec<(usize, P)>>,
}

impl<P: Clone> PlanCache<P> {
    const fn new() -> Self {
        PlanCache {
            slots: Mutex::new(Vec::new()),
        }
    }

    /// The plan for length `n`, built with `build` if it isn't held.
    fn get(&self, n: usize, build: impl FnOnce() -> P) -> P {
        if n > MAX_CACHED_LEN {
            return build();
        }
        // A panic while the lock is held leaves the list intact.
        let lock = || self.slots.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut slots = lock();
            if let Some(i) = slots.iter().position(|(len, _)| *len == n) {
                let hit = slots.remove(i);
                let plan = hit.1.clone();
                slots.push(hit);
                return plan;
            }
        }
        // Built outside the lock: a long plan takes a while.
        let plan = build();
        let mut slots = lock();
        if slots.iter().all(|(len, _)| *len != n) {
            if slots.len() == CACHE_SLOTS {
                slots.remove(0);
            }
            slots.push((n, plan.clone()));
        }
        plan
    }
}

fn native_plan(n: usize) -> Arc<fft::RealPlan> {
    static PLANS: PlanCache<Arc<fft::RealPlan>> = PlanCache::new();
    PLANS.get(n, || Arc::new(fft::RealPlan::new(n)))
}

fn realfft_forward(n: usize) -> Arc<dyn RealToComplex<f64>> {
    static PLANS: PlanCache<Arc<dyn RealToComplex<f64>>> = PlanCache::new();
    PLANS.get(n, || RealFftPlanner::<f64>::new().plan_fft_forward(n))
}

fn realfft_inverse(n: usize) -> Arc<dyn ComplexToReal<f64>> {
    static PLANS: PlanCache<Arc<dyn ComplexToReal<f64>>> = PlanCache::new();
    PLANS.get(n, || RealFftPlanner::<f64>::new().plan_fft_inverse(n))
}

/// A forward real FFT of one length, set up once and run many times.
enum Forward {
    Native {
        plan: Arc<fft::RealPlan>,
        isa: fft::Isa,
        work: fft::Workspace,
    },
    RealFft {
        plan: Arc<dyn RealToComplex<f64>>,
        scratch: Vec<C>,
    },
}

impl Forward {
    /// Sets up transforms of `n >= 1` points.
    fn new(n: usize, engine: Engine) -> Self {
        match engine {
            Engine::Native(isa) => Forward::Native {
                plan: native_plan(n),
                isa,
                work: fft::Workspace::default(),
            },
            Engine::RealFft => {
                let plan = realfft_forward(n);
                let scratch = plan.make_scratch_vec();
                Forward::RealFft { plan, scratch }
            }
        }
    }

    /// Writes the `n / 2 + 1` bins of the transform of `buf` to `out`.
    /// May overwrite `buf`.
    fn run(&mut self, buf: &mut [f64], out: &mut [C]) {
        match self {
            Forward::Native { plan, isa, work } => plan.forward(buf, out, work, *isa),
            Forward::RealFft { plan, scratch } => plan
                .process_with_scratch(buf, out, scratch)
                .expect("buffers are sized by the plan"),
        }
    }
}

fn rfft_on(engine: Engine, y: &[f64]) -> Vec<C> {
    let n = y.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = vec![C::new(0.0, 0.0); n / 2 + 1];
    match engine {
        // This kernel reads its input in place.
        Engine::Native(isa) => {
            native_plan(n).forward(y, &mut out, &mut fft::Workspace::default(), isa)
        }
        Engine::RealFft => Forward::new(n, engine).run(&mut y.to_vec(), &mut out),
    }
    out
}

fn irfft_on(engine: Engine, spectrum: &[C], n: usize) -> Vec<f64> {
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
    let mut out = vec![0.0; n];
    match engine {
        Engine::Native(isa) => {
            native_plan(n).inverse(spectrum, &mut out, &mut fft::Workspace::default(), isa)
        }
        Engine::RealFft => {
            let plan = realfft_inverse(n);
            let mut spec = spectrum.to_vec();
            // A real series has a real mean and, for even n, a real
            // Nyquist bin. Drop any imaginary part there, as NumPy does.
            spec[0].im = 0.0;
            if n.is_multiple_of(2) {
                spec[n / 2].im = 0.0;
            }
            plan.process(&mut spec, &mut out)
                .expect("buffers are sized by the plan");
            let scale = 1.0 / n as f64;
            for v in &mut out {
                *v *= scale;
            }
        }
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

    // One plan and one set of buffers serve every segment.
    let mut fft = Forward::new(nperseg, Engine::best());
    let mut buf = vec![0.0; nperseg];
    let mut spec = vec![C::new(0.0, 0.0); nperseg / 2 + 1];
    let mut power = vec![0.0; nperseg / 2 + 1];

    for s in 0..nseg {
        buf.copy_from_slice(&y[s * step..s * step + nperseg]);
        remove_trend(&mut buf, detrend);
        if window != Window::Boxcar {
            for (v, w) in buf.iter_mut().zip(&weights) {
                *v *= w;
            }
        }
        fft.run(&mut buf, &mut spec);
        for (p, c) in power.iter_mut().zip(&spec) {
            *p += c.norm_sqr();
        }
    }

    // One-sided: every bin but zero frequency (and Nyquist, when the
    // segment length is even) stands in for its mirror image too.
    let last = power.len() - 1;
    let paired_end = if nperseg.is_multiple_of(2) {
        last
    } else {
        last + 1
    };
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
            let mean = crate::linalg::sum_map(buf, |v| v) / n;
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

/// The FFT under [`rfft`](super::rfft), [`irfft`](super::irfft), and the
/// spectral estimates.
///
/// A real transform of even length `n` runs as one complex transform of
/// length `n / 2`, so it does half the work of a complex transform of
/// the data. An odd length runs as a complex transform of length `n`.
///
/// The complex transform is mixed-radix: butterflies of radix 4, 3, 5,
/// and any other odd prime, over small transforms at the bottom (2, 4,
/// 8, or 16 points, or one odd prime). It reads its input once, in the
/// digit-reversed order the bottom level needs, and works in place
/// from there. When a prime
/// factor is large it switches to Bluestein's algorithm, which turns
/// the transform into a convolution of a longer, smoother length.
///
/// A plan holds the tables for one length. The butterflies are written
/// once, generic over [`Isa`](fft::Isa), and compiled for scalar code
/// and for NEON.
mod fft {
    use super::C;
    use std::sync::OnceLock;

    /// Sub-transforms up to this many complex points run one level at a
    /// time (the data fits in the L1 cache). Longer ones recurse, so each
    /// part is finished while it is still in cache.
    const BLOCK: usize = 1024;

    // ── Roots of unity ──────────────────────────────────────────────────

    /// `exp(-2πi·k / n)` for any `k < n`, from two tables of about `√n`
    /// entries each. Every root costs one complex multiplication and is
    /// accurate to a few units in the last place. The scheme is
    /// pocketfft's.
    struct Roots {
        n: usize,
        shift: u32,
        mask: usize,
        lo: Vec<C>,
        hi: Vec<C>,
    }

    impl Roots {
        fn new(n: usize) -> Self {
            let half = (n + 2) / 2;
            let mut shift = 1u32;
            while (1usize << shift) * (1usize << shift) < half {
                shift += 1;
            }
            let mask = (1usize << shift) - 1;
            let lo = (0..=mask).map(|k| exact_root(k, n)).collect();
            let hi = (0..(half + mask) / (mask + 1))
                .map(|k| exact_root(k * (mask + 1), n))
                .collect();
            Roots {
                n,
                shift,
                mask,
                lo,
                hi,
            }
        }

        #[inline]
        fn get(&self, k: usize) -> C {
            debug_assert!(k < self.n);
            let (k, flip) = if 2 * k <= self.n {
                (k, false)
            } else {
                (self.n - k, true)
            };
            let a = self.lo[k & self.mask];
            let b = self.hi[k >> self.shift];
            let re = a.re * b.re - a.im * b.im;
            let im = a.re * b.im + a.im * b.re;
            // The tables hold exp(+2πi·k / n).
            if flip {
                C::new(re, im)
            } else {
                C::new(re, -im)
            }
        }
    }

    /// `exp(+2πi·k / n)` for `k <= n`, with the angle folded into the
    /// first octant so the sine and cosine keep full precision.
    fn exact_root(k: usize, n: usize) -> C {
        let ang = 0.25 * std::f64::consts::PI / n as f64;
        let cs = |x: usize| {
            let (s, c) = (x as f64 * ang).sin_cos();
            (c, s)
        };
        let mut x = k << 3;
        let (re, im);
        if x < 4 * n {
            // First half of the circle.
            if x < 2 * n {
                if x < n {
                    let (c, s) = cs(x);
                    (re, im) = (c, s);
                } else {
                    let (c, s) = cs(2 * n - x);
                    (re, im) = (s, c);
                }
            } else {
                x -= 2 * n;
                if x < n {
                    let (c, s) = cs(x);
                    (re, im) = (-s, c);
                } else {
                    let (c, s) = cs(2 * n - x);
                    (re, im) = (-c, s);
                }
            }
        } else {
            x = 8 * n - x;
            if x < 2 * n {
                if x < n {
                    let (c, s) = cs(x);
                    (re, im) = (c, -s);
                } else {
                    let (c, s) = cs(2 * n - x);
                    (re, im) = (s, -c);
                }
            } else {
                x -= 2 * n;
                if x < n {
                    let (c, s) = cs(x);
                    (re, im) = (-s, -c);
                } else {
                    let (c, s) = cs(2 * n - x);
                    (re, im) = (-c, -s);
                }
            }
        }
        C::new(re, im)
    }

    // ── Butterflies ─────────────────────────────────────────────────────

    /// One complex number in a register. The butterflies are written
    /// once against this trait and compiled for each instruction set.
    trait Cv: Copy {
        /// # Safety
        /// `p` must be valid for a read of one `C`.
        unsafe fn load(p: *const C) -> Self;
        /// # Safety
        /// `p` must be valid for a write of one `C`.
        unsafe fn store(self, p: *mut C);
        fn add(self, o: Self) -> Self;
        fn sub(self, o: Self) -> Self;
        /// Complex product.
        fn mul(self, w: Self) -> Self;
        /// Product with `-i`.
        fn mul_neg_i(self) -> Self;
        /// Complex conjugate.
        fn conj(self) -> Self;
        /// Product with a real number.
        fn scale(self, s: f64) -> Self;
        /// `self + s · o` for a real `s`.
        fn add_scaled(self, o: Self, s: f64) -> Self;
    }

    impl Cv for C {
        #[inline(always)]
        unsafe fn load(p: *const C) -> Self {
            // SAFETY: Cv::load requires a readable, aligned C.
            unsafe { *p }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut C) {
            // SAFETY: Cv::store requires a writable, aligned C.
            unsafe {
                *p = self;
            }
        }
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            C::new(self.re + o.re, self.im + o.im)
        }
        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            C::new(self.re - o.re, self.im - o.im)
        }
        #[inline(always)]
        fn mul(self, w: Self) -> Self {
            C::new(
                self.re * w.re - self.im * w.im,
                self.re * w.im + self.im * w.re,
            )
        }
        #[inline(always)]
        fn mul_neg_i(self) -> Self {
            C::new(self.im, -self.re)
        }
        #[inline(always)]
        fn conj(self) -> Self {
            C::new(self.re, -self.im)
        }
        #[inline(always)]
        fn scale(self, s: f64) -> Self {
            C::new(self.re * s, self.im * s)
        }
        #[inline(always)]
        fn add_scaled(self, o: Self, s: f64) -> Self {
            C::new(self.re + s * o.re, self.im + s * o.im)
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    mod arm {
        use super::{C, Cv};
        use core::arch::aarch64::*;

        /// A complex number as `[re, im]` in one NEON register.
        #[derive(Clone, Copy)]
        pub(super) struct Neon(float64x2_t);

        impl Cv for Neon {
            #[inline(always)]
            unsafe fn load(p: *const C) -> Self {
                // SAFETY: Cv::load supplies one readable C, two contiguous f64s.
                unsafe { Neon(vld1q_f64(p.cast())) }
            }
            #[inline(always)]
            unsafe fn store(self, p: *mut C) {
                // SAFETY: Cv::store supplies one writable C, two contiguous f64s.
                unsafe { vst1q_f64(p.cast(), self.0) }
            }
            #[inline(always)]
            fn add(self, o: Self) -> Self {
                // SAFETY: this module is compiled only with NEON enabled.
                unsafe { Neon(vaddq_f64(self.0, o.0)) }
            }
            #[inline(always)]
            fn sub(self, o: Self) -> Self {
                // SAFETY: this module is compiled only with NEON enabled.
                unsafe { Neon(vsubq_f64(self.0, o.0)) }
            }
            #[inline(always)]
            fn mul(self, w: Self) -> Self {
                // SAFETY: this module is compiled only with NEON enabled.
                unsafe {
                    let wr = vdupq_laneq_f64::<0>(w.0);
                    let wi = vdupq_laneq_f64::<1>(w.0);
                    // [im, re] · wi = [im·wi, re·wi], then flip the sign
                    // of the first lane and add [re·wr, im·wr].
                    let cross = vmulq_f64(vextq_f64::<1>(self.0, self.0), wi);
                    let cross = flip_lane0(cross);
                    Neon(vfmaq_f64(cross, self.0, wr))
                }
            }
            #[inline(always)]
            fn mul_neg_i(self) -> Self {
                // SAFETY: this module is compiled only with NEON enabled.
                unsafe { Neon(flip_lane1(vextq_f64::<1>(self.0, self.0))) }
            }
            #[inline(always)]
            fn conj(self) -> Self {
                // SAFETY: this module is compiled only with NEON enabled.
                unsafe { Neon(flip_lane1(self.0)) }
            }
            #[inline(always)]
            fn scale(self, s: f64) -> Self {
                // SAFETY: this module is compiled only with NEON enabled.
                unsafe { Neon(vmulq_n_f64(self.0, s)) }
            }
            #[inline(always)]
            fn add_scaled(self, o: Self, s: f64) -> Self {
                // SAFETY: this module is compiled only with NEON enabled.
                unsafe { Neon(vfmaq_n_f64(self.0, o.0, s)) }
            }
        }

        #[inline(always)]
        unsafe fn flip_lane0(v: float64x2_t) -> float64x2_t {
            // SAFETY: this module is compiled only with NEON enabled.
            unsafe {
                let sign = vcombine_u64(vcreate_u64(1 << 63), vcreate_u64(0));
                vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(v), sign))
            }
        }

        #[inline(always)]
        unsafe fn flip_lane1(v: float64x2_t) -> float64x2_t {
            // SAFETY: this module is compiled only with NEON enabled.
            unsafe {
                let sign = vcombine_u64(vcreate_u64(0), vcreate_u64(1 << 63));
                vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(v), sign))
            }
        }
    }

    const SQRT3_2: f64 = 0.866_025_403_784_438_6;
    // cos and sin of 2π/5 and 4π/5.
    const C5_1: f64 = 0.309_016_994_374_947_45;
    const C5_2: f64 = -0.809_016_994_374_947_5;
    const S5_1: f64 = 0.951_056_516_295_153_5;
    const S5_2: f64 = 0.587_785_252_292_473_1;

    #[inline(always)]
    fn dft2<V: Cv>(a: V, b: V) -> [V; 2] {
        [a.add(b), a.sub(b)]
    }

    #[inline(always)]
    fn dft3<V: Cv>(t0: V, t1: V, t2: V) -> [V; 3] {
        let s = t1.add(t2);
        let d = t1.sub(t2).mul_neg_i().scale(SQRT3_2);
        let mid = t0.add_scaled(s, -0.5);
        [t0.add(s), mid.add(d), mid.sub(d)]
    }

    #[inline(always)]
    fn dft4<V: Cv>(t0: V, t1: V, t2: V, t3: V) -> [V; 4] {
        let a = t0.add(t2);
        let b = t0.sub(t2);
        let c = t1.add(t3);
        let d = t1.sub(t3).mul_neg_i();
        [a.add(c), b.add(d), a.sub(c), b.sub(d)]
    }

    #[inline(always)]
    fn dft5<V: Cv>(t0: V, t1: V, t2: V, t3: V, t4: V) -> [V; 5] {
        let a1 = t1.add(t4);
        let b1 = t1.sub(t4);
        let a2 = t2.add(t3);
        let b2 = t2.sub(t3);
        let r1 = t0.add_scaled(a1, C5_1).add_scaled(a2, C5_2);
        let r2 = t0.add_scaled(a1, C5_2).add_scaled(a2, C5_1);
        let i1 = b1.scale(S5_1).add_scaled(b2, S5_2).mul_neg_i();
        let i2 = b1.scale(S5_2).add_scaled(b2, -S5_1).mul_neg_i();
        [
            t0.add(a1).add(a2),
            r1.add(i1),
            r2.add(i2),
            r2.sub(i2),
            r1.sub(i1),
        ]
    }

    /// `exp(-2πi·j / 16)` for `j` = 1, 3, and 9.
    static W16: [C; 3] = [
        C::new(0.923_879_532_511_286_7, -0.382_683_432_365_089_8),
        C::new(0.382_683_432_365_089_8, -0.923_879_532_511_286_7),
        C::new(-0.923_879_532_511_286_7, 0.382_683_432_365_089_8),
    ];

    /// Product with `exp(-2πi / 8)`, which is `(1 - i) / √2`.
    #[inline(always)]
    fn mul_w8<V: Cv>(v: V) -> V {
        v.add(v.mul_neg_i()).scale(std::f64::consts::FRAC_1_SQRT_2)
    }

    #[inline(always)]
    fn dft8<V: Cv>(x: [V; 8]) -> [V; 8] {
        let e = dft4(x[0], x[2], x[4], x[6]);
        let o = dft4(x[1], x[3], x[5], x[7]);
        let o1 = mul_w8(o[1]);
        let o2 = o[2].mul_neg_i();
        let o3 = mul_w8(o[3]).mul_neg_i();
        [
            e[0].add(o[0]),
            e[1].add(o1),
            e[2].add(o2),
            e[3].add(o3),
            e[0].sub(o[0]),
            e[1].sub(o1),
            e[2].sub(o2),
            e[3].sub(o3),
        ]
    }

    #[inline(always)]
    fn dft16<V: Cv>(x: [V; 16]) -> [V; 16] {
        // SAFETY: the pointers are to elements of a static array.
        let (w1, w3, w9) = unsafe { (V::load(&W16[0]), V::load(&W16[1]), V::load(&W16[2])) };
        let y0 = dft4(x[0], x[4], x[8], x[12]);
        let y1 = dft4(x[1], x[5], x[9], x[13]);
        let y2 = dft4(x[2], x[6], x[10], x[14]);
        let y3 = dft4(x[3], x[7], x[11], x[15]);
        // Row k is scaled by w^k, w^2k, and w^3k, with w = exp(-2πi / 16).
        let r0 = dft4(y0[0], y1[0], y2[0], y3[0]);
        let r1 = dft4(y0[1], y1[1].mul(w1), mul_w8(y2[1]), y3[1].mul(w3));
        let r2 = dft4(
            y0[2],
            mul_w8(y1[2]),
            y2[2].mul_neg_i(),
            mul_w8(y3[2]).mul_neg_i(),
        );
        let r3 = dft4(
            y0[3],
            y1[3].mul(w3),
            mul_w8(y2[3]).mul_neg_i(),
            y3[3].mul(w9),
        );
        [
            r0[0], r1[0], r2[0], r3[0], r0[1], r1[1], r2[1], r3[1], r0[2], r1[2], r2[2], r3[2],
            r0[3], r1[3], r2[3], r3[3],
        ]
    }

    /// Size-`p` DFT of `t` in place, for an odd `p`. `roots[j]` is
    /// `exp(-2πi·j / p)` and `tmp` holds `p` values.
    fn dft_odd(t: &mut [C], roots: &[C], tmp: &mut [C]) {
        let p = t.len();
        let h = p / 2;
        let t0 = t[0];
        let mut sum = t0;
        // tmp[q] = t[q] + t[p - q], tmp[p - q] = t[q] - t[p - q].
        for q in 1..=h {
            tmp[q] = t[q] + t[p - q];
            tmp[p - q] = t[q] - t[p - q];
            sum += tmp[q];
        }
        t[0] = sum;
        for r in 1..=h {
            let mut even = t0;
            let mut odd = C::new(0.0, 0.0);
            let mut idx = 0;
            for q in 1..=h {
                idx += r;
                if idx >= p {
                    idx -= p;
                }
                let w = roots[idx];
                even += tmp[q] * w.re;
                // w.im is -sin, and the term is -i·sin·(difference).
                odd += tmp[p - q] * w.im;
            }
            let odd = C::new(-odd.im, odd.re);
            t[r] = even + odd;
            t[p - r] = even - odd;
        }
    }

    /// One level of radix-3 butterflies over every `len`-point chunk of
    /// `data`. `tw` holds 2 twiddles per offset.
    ///
    /// # Safety
    /// `data.len()` must be a multiple of `len`, `len` a multiple of 3,
    /// and `tw` must hold `2 · len / 3` values.
    #[inline(always)]
    unsafe fn pass3<V: Cv>(data: &mut [C], len: usize, tw: &[C]) {
        // SAFETY: k < m, so the last data index is 2m + k < len
        // and the last twiddle index is 2k + 1 < 2m.
        unsafe {
            let m = len / 3;
            debug_assert!(data.len().is_multiple_of(len) && tw.len() >= 2 * m);
            let w = tw.as_ptr();
            for chunk in data.chunks_exact_mut(len) {
                let p = chunk.as_mut_ptr();
                for k in 0..m {
                    let t1 = V::load(p.add(k + m)).mul(V::load(w.add(2 * k)));
                    let t2 = V::load(p.add(k + 2 * m)).mul(V::load(w.add(2 * k + 1)));
                    let [x0, x1, x2] = dft3(V::load(p.add(k)), t1, t2);
                    x0.store(p.add(k));
                    x1.store(p.add(k + m));
                    x2.store(p.add(k + 2 * m));
                }
            }
        }
    }

    /// Radix-4 level. `tw` holds 3 twiddles per offset.
    ///
    /// # Safety
    /// As [`pass3`], with `len` a multiple of 4 and `3 · len / 4` twiddles.
    #[inline(always)]
    unsafe fn pass4<V: Cv>(data: &mut [C], len: usize, tw: &[C]) {
        // SAFETY: k < m, so the last data index is 3m + k < len
        // and the last twiddle index is 3k + 2 < 3m.
        unsafe {
            let m = len / 4;
            debug_assert!(data.len().is_multiple_of(len) && tw.len() >= 3 * m);
            let w = tw.as_ptr();
            for chunk in data.chunks_exact_mut(len) {
                let p = chunk.as_mut_ptr();
                for k in 0..m {
                    let t1 = V::load(p.add(k + m)).mul(V::load(w.add(3 * k)));
                    let t2 = V::load(p.add(k + 2 * m)).mul(V::load(w.add(3 * k + 1)));
                    let t3 = V::load(p.add(k + 3 * m)).mul(V::load(w.add(3 * k + 2)));
                    let [x0, x1, x2, x3] = dft4(V::load(p.add(k)), t1, t2, t3);
                    x0.store(p.add(k));
                    x1.store(p.add(k + m));
                    x2.store(p.add(k + 2 * m));
                    x3.store(p.add(k + 3 * m));
                }
            }
        }
    }

    /// Radix-5 level. `tw` holds 4 twiddles per offset.
    ///
    /// # Safety
    /// As [`pass3`], with `len` a multiple of 5 and `4 · len / 5` twiddles.
    #[inline(always)]
    unsafe fn pass5<V: Cv>(data: &mut [C], len: usize, tw: &[C]) {
        // SAFETY: k < m, so the last data index is 4m + k < len
        // and the last twiddle index is 4k + 3 < 4m.
        unsafe {
            let m = len / 5;
            debug_assert!(data.len().is_multiple_of(len) && tw.len() >= 4 * m);
            let w = tw.as_ptr();
            for chunk in data.chunks_exact_mut(len) {
                let p = chunk.as_mut_ptr();
                for k in 0..m {
                    let t1 = V::load(p.add(k + m)).mul(V::load(w.add(4 * k)));
                    let t2 = V::load(p.add(k + 2 * m)).mul(V::load(w.add(4 * k + 1)));
                    let t3 = V::load(p.add(k + 3 * m)).mul(V::load(w.add(4 * k + 2)));
                    let t4 = V::load(p.add(k + 4 * m)).mul(V::load(w.add(4 * k + 3)));
                    let x = dft5(V::load(p.add(k)), t1, t2, t3, t4);
                    for (q, v) in x.into_iter().enumerate() {
                        v.store(p.add(k + q * m));
                    }
                }
            }
        }
    }

    /// A level of any odd radix `p`. `tw` holds `p - 1` twiddles per
    /// offset, `roots[j]` is `exp(-2πi·j / p)`, and `tmp` holds `2p`
    /// values.
    fn pass_odd(data: &mut [C], len: usize, p: usize, tw: &[C], roots: &[C], tmp: &mut [C]) {
        let m = len / p;
        let (t, tmp) = tmp.split_at_mut(p);
        for chunk in data.chunks_exact_mut(len) {
            for k in 0..m {
                t[0] = chunk[k];
                for q in 1..p {
                    t[q] = chunk[k + q * m] * tw[(p - 1) * k + q - 1];
                }
                dft_odd(t, roots, tmp);
                for q in 0..p {
                    chunk[k + q * m] = t[q];
                }
            }
        }
    }

    /// The bottom level: a plain size-`p` DFT per `p`-point chunk of
    /// `out`, each reading its inputs from `input` at `first + offs[i]·stride`
    /// in steps of `step`.
    ///
    /// # Safety
    /// `p` must be 2, 3, 4, 5, 8, or 16, `out.len()` must be `p · offs.len()`,
    /// and every index read must be inside `input`.
    #[inline(always)]
    unsafe fn leaves<V: Cv>(
        p: usize,
        out: &mut [C],
        input: &[C],
        first: usize,
        stride: usize,
        step: usize,
        offs: &[u32],
    ) {
        // SAFETY: the caller bounds every strided input and supplies
        // exactly one disjoint p-element output group per offset.
        unsafe {
            debug_assert!(out.len() == p * offs.len());
            debug_assert!(
                offs.iter()
                    .all(|&o| first + o as usize * stride + (p - 1) * step < input.len())
            );
            let src = input.as_ptr().add(first);
            let dst = out.as_mut_ptr();
            macro_rules! each_leaf {
                ($n:literal, $dft:expr_2021) => {
                    for (i, &o) in offs.iter().enumerate() {
                        let s = src.add(o as usize * stride);
                        let x: [V; $n] = core::array::from_fn(|j| V::load(s.add(j * step)));
                        for (q, v) in $dft(x).into_iter().enumerate() {
                            v.store(dst.add($n * i + q));
                        }
                    }
                };
            }
            match p {
                2 => each_leaf!(2, |x: [V; 2]| dft2(x[0], x[1])),
                3 => each_leaf!(3, |x: [V; 3]| dft3(x[0], x[1], x[2])),
                4 => each_leaf!(4, |x: [V; 4]| dft4(x[0], x[1], x[2], x[3])),
                5 => each_leaf!(5, |x: [V; 5]| dft5(x[0], x[1], x[2], x[3], x[4])),
                8 => each_leaf!(8, dft8),
                16 => each_leaf!(16, dft16),
                _ => unreachable!("unsupported FFT leaf size"),
            }
        }
    }

    /// Turns the length-`m` complex transform `z` of a real series packed
    /// as `(even, odd)` pairs into the first `m + 1` bins of the series'
    /// own transform, in place. `z` holds `m + 1` values, the last one
    /// unused on entry. `post[k]` is `(i/2)·exp(-2πi·k / 2m)`.
    ///
    /// # Safety
    /// `z.len()` must be `m + 1` with `m >= 1`, and `post` must hold
    /// `m / 2 + 1` values.
    #[inline(always)]
    unsafe fn unpack_real<V: Cv>(z: &mut [C], post: &[C]) {
        // SAFETY: 1 <= k and 2k < m keep k and m-k distinct and inside
        // the first m elements. The caller provides post through m/2.
        unsafe {
            let m = z.len() - 1;
            debug_assert!(post.len() > m / 2);
            let z0 = z[0];
            z[0] = C::new(z0.re + z0.im, 0.0);
            z[m] = C::new(z0.re - z0.im, 0.0);
            let p = z.as_mut_ptr();
            let w = post.as_ptr();
            let mut k = 1;
            while 2 * k < m {
                let a = V::load(p.add(k));
                let b = V::load(p.add(m - k)).conj();
                let s = a.add(b).scale(0.5);
                let t = a.sub(b).mul(V::load(w.add(k)));
                s.sub(t).store(p.add(k));
                s.add(t).conj().store(p.add(m - k));
                k += 1;
            }
            if 2 * k == m {
                let a = z[k];
                let s = Cv::scale(a.add(Cv::conj(a)), 0.5);
                let t = Cv::mul(a.sub(Cv::conj(a)), post[k]);
                z[k] = s.sub(t);
            }
        }
    }

    /// The reverse of [`unpack_real`]: from bins `x[0..=m]` of a real
    /// series of length `2m`, writes the conjugate of the packed complex
    /// transform into `z[0..m]`.
    ///
    /// # Safety
    /// `x.len()` must be `m + 1`, `z.len()` must be `m >= 1`, and `post`
    /// must hold `m / 2 + 1` values.
    #[inline(always)]
    unsafe fn pack_real<V: Cv>(x: &[C], z: &mut [C], post: &[C]) {
        // SAFETY: 1 <= k and 2k < m keep k and m-k distinct and inside
        // the first m elements. The caller provides post through m/2.
        unsafe {
            let m = z.len();
            debug_assert!(x.len() == m + 1 && post.len() > m / 2);
            // A real series has a real mean and a real Nyquist bin.
            let (x0, xm) = (x[0].re, x[m].re);
            z[0] = C::new(0.5 * (x0 + xm), -0.5 * (x0 - xm));
            let src = x.as_ptr();
            let dst = z.as_mut_ptr();
            let w = post.as_ptr();
            let mut k = 1;
            while 2 * k < m {
                let a = V::load(src.add(k));
                let b = V::load(src.add(m - k)).conj();
                let s = a.add(b).scale(0.5);
                // (i/2)·conj(w^k) is minus the conjugate of post[k].
                let t = a.sub(b).mul(V::load(w.add(k)).conj());
                s.sub(t).conj().store(dst.add(k));
                s.add(t).store(dst.add(m - k));
                k += 1;
            }
            if 2 * k == m {
                let a = x[k];
                let s = Cv::scale(a.add(Cv::conj(a)), 0.5);
                let t = Cv::mul(a.sub(Cv::conj(a)), Cv::conj(post[k]));
                z[k] = Cv::conj(s.sub(t));
            }
        }
    }

    /// Which instruction set the butterflies use.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum Isa {
        /// Plain Rust, one complex number at a time.
        Scalar,
        /// NEON on aarch64.
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Neon,
    }

    impl Isa {
        /// The fastest set this machine has.
        pub(super) fn best() -> Isa {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            // This target enables NEON.
            return Isa::Neon;
            #[allow(unreachable_code)]
            Isa::Scalar
        }
    }

    /// Runs `$f::<V>($args)` with `V` picked by `$isa`.
    macro_rules! dispatch {
        ($isa:expr_2021, $f:ident($($arg:expr_2021),*)) => {
            match $isa {
                Isa::Scalar => $f::<C>($($arg),*),
                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                Isa::Neon => $f::<arm::Neon>($($arg),*),
            }
        };
    }

    // ── Complex plans ───────────────────────────────────────────────────

    /// One butterfly level: chunks of `len` points, each `radix` runs of
    /// `len / radix` points that are already transformed.
    struct Level {
        radix: usize,
        len: usize,
        /// `radix - 1` twiddles per offset: `exp(-2πi·q·k / len)` for
        /// `q = 1..radix`, offset `k` first.
        tw: Vec<C>,
    }

    /// Mixed-radix complex FFT of one length.
    struct Mixed {
        n: usize,
        /// Top level first. The bottom level is `leaf`.
        levels: Vec<Level>,
        /// Points per transform at the bottom level, which reads the
        /// input: 2, 3, 4, 5, 8, 16, or an odd prime. 1 if `n` is 1.
        leaf: usize,
        /// Index of the first level that runs breadth-first.
        block: usize,
        block_len: usize,
        /// Where each leaf of a block starts in the input, in units of
        /// the block's stride.
        offsets: Vec<u32>,
        /// `exp(-2πi·j / p)` for each odd radix `p` above 5.
        odd_roots: Vec<(usize, Vec<C>)>,
        /// Largest such `p`, or 0.
        max_odd: usize,
    }

    /// Prime factors of `n`, as radices: 4s, then at most one 2, then
    /// odd primes in rising order.
    fn radices(mut n: usize) -> Vec<usize> {
        let mut f = Vec::new();
        while n.is_multiple_of(4) {
            f.push(4);
            n /= 4;
        }
        if n.is_multiple_of(2) {
            f.push(2);
            n /= 2;
        }
        let mut p = 3;
        while p * p <= n {
            while n.is_multiple_of(p) {
                f.push(p);
                n /= p;
            }
            p += 2;
        }
        if n > 1 {
            f.push(n);
        }
        f
    }

    /// The radix of each butterfly level, top first, and the size of the
    /// bottom level. Factors of two go to the bottom, where the 8- and
    /// 16-point leaves take three or four of them at once.
    fn level_plan(n: usize) -> (Vec<usize>, usize) {
        let mut fours = 0;
        let mut two = false;
        let mut order = Vec::new();
        for p in radices(n) {
            match p {
                4 => fours += 1,
                2 => two = true,
                _ => order.push(p),
            }
        }
        let leaf = if fours >= 1 && two {
            fours -= 1;
            8
        } else if fours >= 2 {
            fours -= 2;
            16
        } else if fours == 1 {
            fours = 0;
            4
        } else if two {
            2
        } else {
            order.pop().unwrap_or(1)
        };
        order.extend(std::iter::repeat_n(4, fours));
        (order, leaf)
    }

    /// Rough operation count of a mixed-radix transform, after pocketfft.
    fn mixed_cost(n: usize) -> f64 {
        let sum: f64 = radices(n)
            .into_iter()
            .map(|p| if p <= 5 { p as f64 } else { 1.1 * p as f64 })
            .sum();
        n as f64 * sum
    }

    /// Smallest length of the form `2^a · 3^b · 5^c` that is at least `n`.
    fn good_size(n: usize) -> usize {
        let mut best = n.next_power_of_two();
        let mut f5 = 1;
        while f5 < best {
            let mut f35 = f5;
            while f35 < best {
                let mut x = f35;
                while x < n {
                    x *= 2;
                }
                best = best.min(x);
                f35 *= 3;
            }
            f5 *= 5;
        }
        best
    }

    fn leaf_offsets(radices: &[usize], base: usize, stride: usize, out: &mut Vec<u32>) {
        match radices.split_first() {
            None => out.push(base as u32),
            Some((&p, rest)) => {
                for q in 0..p {
                    leaf_offsets(rest, base + q * stride, stride * p, out);
                }
            }
        }
    }

    impl Mixed {
        fn new(n: usize) -> Self {
            let (order, leaf) = level_plan(n);
            let roots = Roots::new(n);

            let mut levels = Vec::with_capacity(order.len());
            let mut len = n;
            for &radix in &order {
                let m = len / radix;
                let step = n / len;
                let mut tw = Vec::with_capacity((radix - 1) * m);
                for k in 0..m {
                    for q in 1..radix {
                        tw.push(roots.get(q * k * step));
                    }
                }
                levels.push(Level { radix, len, tw });
                len = m;
            }

            let block = levels
                .iter()
                .position(|l| l.len <= BLOCK)
                .unwrap_or(levels.len());
            let block_len = levels.get(block).map_or(leaf, |l| l.len);
            let mut offsets = Vec::with_capacity(block_len / leaf);
            leaf_offsets(&order[block..], 0, 1, &mut offsets);
            // Validate the immutable lookup table once, before any raw loads.
            let groups = block_len / leaf;
            assert!(block_len.is_multiple_of(leaf) && offsets.len() == groups);
            assert!(offsets.iter().all(|&o| (o as usize) < groups));

            let mut odd_roots: Vec<(usize, Vec<C>)> = Vec::new();
            for &p in order.iter().chain(std::iter::once(&leaf)) {
                if p > 5 && odd_roots.iter().all(|(q, _)| *q != p) {
                    let r = Roots::new(p);
                    odd_roots.push((p, (0..p).map(|j| r.get(j)).collect()));
                }
            }
            let max_odd = odd_roots.iter().map(|(p, _)| *p).max().unwrap_or(0);

            Mixed {
                n,
                levels,
                leaf,
                block,
                block_len,
                offsets,
                odd_roots,
                max_odd,
            }
        }

        fn roots_for(&self, p: usize) -> &[C] {
            let (_, r) = self
                .odd_roots
                .iter()
                .find(|(q, _)| *q == p)
                .expect("roots exist for every odd radix");
            r
        }

        /// `out = FFT(input)`. `tmp` is scratch for the odd radices.
        fn process(&self, input: &[C], out: &mut [C], tmp: &mut Vec<C>, isa: Isa) {
            assert!(input.len() == self.n && out.len() == self.n);
            if tmp.len() < 2 * self.max_odd {
                tmp.resize(2 * self.max_odd, C::new(0.0, 0.0));
            }
            self.recurse(0, out, input, 0, 1, tmp, isa);
        }

        #[allow(clippy::too_many_arguments)]
        fn recurse(
            &self,
            level: usize,
            out: &mut [C],
            input: &[C],
            first: usize,
            stride: usize,
            tmp: &mut [C],
            isa: Isa,
        ) {
            if level == self.block {
                self.run_block(out, input, first, stride, tmp, isa);
                return;
            }
            let radix = self.levels[level].radix;
            let m = out.len() / radix;
            for (q, part) in out.chunks_exact_mut(m).enumerate() {
                self.recurse(
                    level + 1,
                    part,
                    input,
                    first + q * stride,
                    stride * radix,
                    tmp,
                    isa,
                );
            }
            self.pass(level, out, tmp, isa);
        }

        /// A whole sub-transform of `block_len` points, level by level.
        fn run_block(
            &self,
            out: &mut [C],
            input: &[C],
            first: usize,
            stride: usize,
            tmp: &mut [C],
            isa: Isa,
        ) {
            let p = self.leaf;
            let step = stride * (self.block_len / p);
            match p {
                1 => out[0] = input[first],
                2..=5 | 8 | 16 => {
                    // The furthest read is the last point of this block's
                    // slice of the input.
                    assert!(
                        first < input.len()
                            && self.block_len - 1 <= (input.len() - 1 - first) / stride
                    );
                    assert!(out.len() == self.block_len);
                    // SAFETY: `offsets` lists `block_len / p` leaf starts
                    // below `block_len / p`, so every read is at most
                    // `first + (block_len - 1) · stride`, checked above.
                    unsafe {
                        dispatch!(
                            isa,
                            leaves(p, out, input, first, stride, step, &self.offsets)
                        )
                    }
                }
                _ => {
                    let roots = self.roots_for(p);
                    let (t, tmp) = tmp.split_at_mut(p);
                    for (chunk, &o) in out.chunks_exact_mut(p).zip(&self.offsets) {
                        let at = first + o as usize * stride;
                        for (q, v) in t.iter_mut().enumerate() {
                            *v = input[at + q * step];
                        }
                        dft_odd(t, roots, tmp);
                        chunk.copy_from_slice(t);
                    }
                }
            }
            for level in (self.block..self.levels.len()).rev() {
                self.pass(level, out, tmp, isa);
            }
        }

        fn pass(&self, level: usize, data: &mut [C], tmp: &mut [C], isa: Isa) {
            let l = &self.levels[level];
            assert!(
                l.len.is_multiple_of(l.radix)
                    && data.len().is_multiple_of(l.len)
                    && l.tw.len() == (l.radix - 1) * (l.len / l.radix)
            );
            match l.radix {
                // SAFETY: the checked shape provides 3 runs and 2 twiddles per offset.
                3 => unsafe { dispatch!(isa, pass3(data, l.len, &l.tw)) },
                // SAFETY: the checked shape provides 4 runs and 3 twiddles per offset.
                4 => unsafe { dispatch!(isa, pass4(data, l.len, &l.tw)) },
                // SAFETY: the checked shape provides 5 runs and 4 twiddles per offset.
                5 => unsafe { dispatch!(isa, pass5(data, l.len, &l.tw)) },
                p => pass_odd(data, l.len, p, &l.tw, self.roots_for(p), tmp),
            }
        }
    }

    /// Bluestein's algorithm: the first `n_out` bins of a transform of
    /// any length `n`, as a convolution of length `m >= n + n_out - 1`,
    /// where `m` has small factors.
    struct Bluestein {
        n: usize,
        n_out: usize,
        inner: Mixed,
        /// `exp(-πi·j² / n)`.
        chirp: Vec<C>,
        /// Conjugate of the transform of the wrapped, conjugated chirp,
        /// divided by `m`.
        kernel: Vec<C>,
    }

    impl Bluestein {
        /// Padded length for `n_out` bins of a length-`n` transform.
        fn padded_len(n: usize, n_out: usize) -> usize {
            good_size(n + n_out - 1)
        }

        fn new(n: usize, n_out: usize) -> Self {
            assert!(n_out >= 1 && n_out <= n);
            let m = Self::padded_len(n, n_out);
            let inner = Mixed::new(m);
            let roots = Roots::new(2 * n);
            let mut chirp = Vec::with_capacity(n);
            // j² mod 2n, stepped by the odd numbers.
            let mut sq = 0;
            for j in 0..n {
                chirp.push(roots.get(sq));
                sq += 2 * j + 1;
                if sq >= 2 * n {
                    sq -= 2 * n;
                }
            }
            let mut wrapped = vec![C::new(0.0, 0.0); m];
            // Bin k reads the kernel at k - j for every input j, so it
            // needs offsets -(n - 1) up to n_out - 1.
            for j in 0..n_out {
                wrapped[j] = chirp[j].conj();
            }
            for j in 1..n {
                wrapped[m - j] = chirp[j].conj();
            }
            let mut kernel = vec![C::new(0.0, 0.0); m];
            inner.process(&wrapped, &mut kernel, &mut Vec::new(), Isa::best());
            let scale = 1.0 / m as f64;
            for v in &mut kernel {
                *v = v.conj() * scale;
            }
            Bluestein {
                n,
                n_out,
                inner,
                chirp,
                kernel,
            }
        }

        fn process(&self, input: &[C], out: &mut [C], ws: &mut Workspace, isa: Isa) {
            assert!(input.len() == self.n && out.len() == self.n_out);
            let m = self.inner.n;
            let zero = C::new(0.0, 0.0);
            ws.conv_a.clear();
            ws.conv_a
                .extend(input.iter().zip(&self.chirp).map(|(x, c)| x * c));
            ws.conv_a.resize(m, zero);
            ws.conv_b.resize(m, zero);
            self.inner
                .process(&ws.conv_a, &mut ws.conv_b, &mut ws.odd, isa);
            // The inverse transform, as the conjugate of a forward one.
            for ((a, b), k) in ws.conv_a.iter_mut().zip(&ws.conv_b).zip(&self.kernel) {
                *a = b.conj() * k;
            }
            self.inner
                .process(&ws.conv_a, &mut ws.conv_b, &mut ws.odd, isa);
            for ((o, b), c) in out.iter_mut().zip(&ws.conv_b).zip(&self.chirp) {
                *o = b.conj() * c;
            }
        }
    }

    /// Complex FFT of one length that returns the first `n_out` bins.
    enum ComplexFft {
        Mixed(Mixed),
        Bluestein(Box<Bluestein>),
    }

    impl ComplexFft {
        fn new(n: usize, n_out: usize) -> Self {
            // Bluestein runs two transforms of the padded length. The 1.5
            // covers its extra passes over the data.
            let direct = mixed_cost(n);
            let padded = 2.0 * 1.5 * mixed_cost(Bluestein::padded_len(n, n_out));
            if padded < direct {
                ComplexFft::Bluestein(Box::new(Bluestein::new(n, n_out)))
            } else {
                ComplexFft::Mixed(Mixed::new(n))
            }
        }

        /// Writes the first `out.len()` bins of the transform of `input`.
        fn process(&self, input: &[C], out: &mut [C], ws: &mut Workspace, isa: Isa) {
            match self {
                ComplexFft::Mixed(p) if out.len() == p.n => {
                    p.process(input, out, &mut ws.odd, isa);
                }
                ComplexFft::Mixed(p) => {
                    let mut full = std::mem::take(&mut ws.full_out);
                    full.resize(p.n, C::new(0.0, 0.0));
                    p.process(input, &mut full, &mut ws.odd, isa);
                    out.copy_from_slice(&full[..out.len()]);
                    ws.full_out = full;
                }
                ComplexFft::Bluestein(p) => p.process(input, out, ws, isa),
            }
        }
    }

    /// Whether the first `n_out` bins of a length-`n` complex transform
    /// go through Bluestein's algorithm.
    #[cfg(test)]
    pub(super) fn uses_bluestein(n: usize, n_out: usize) -> bool {
        matches!(ComplexFft::new(n, n_out), ComplexFft::Bluestein(_))
    }

    // ── Real plans ──────────────────────────────────────────────────────

    /// Buffers a transform needs beyond its input and output. Reuse one
    /// across calls to skip the allocations.
    #[derive(Default)]
    pub(super) struct Workspace {
        odd: Vec<C>,
        conv_a: Vec<C>,
        conv_b: Vec<C>,
        full_in: Vec<C>,
        full_out: Vec<C>,
    }

    /// FFT of real series of one length, forward and inverse.
    pub(super) struct RealPlan {
        n: usize,
        /// For even `n`, the complex transform of length `n / 2`. For odd
        /// `n`, the first `n / 2 + 1` bins of one of length `n`.
        complex: ComplexFft,
        /// Every bin of a length-`n` transform, for the inverse of an odd
        /// `n` when `complex` is a Bluestein plan that stops early. Built
        /// on first use.
        full: OnceLock<ComplexFft>,
        /// `(i/2)·exp(-2πi·k / n)` for `k` up to `n / 4`. Even `n` only.
        post: Vec<C>,
    }

    // Pair casts and NEON loads both depend on this layout.
    const _: () = {
        assert!(size_of::<C>() == size_of::<[f64; 2]>());
        assert!(align_of::<C>() == align_of::<f64>());
        assert!(std::mem::offset_of!(C, re) == 0);
        assert!(std::mem::offset_of!(C, im) == size_of::<f64>());
    };

    /// `&[f64]` as complex `(re, im)` pairs.
    fn as_pairs(y: &[f64]) -> &[C] {
        assert!(y.len().is_multiple_of(2));
        // SAFETY: `Complex<f64>` is `repr(C)` with two `f64` fields, so it
        // has the layout and alignment of `[f64; 2]`.
        unsafe { std::slice::from_raw_parts(y.as_ptr().cast(), y.len() / 2) }
    }

    fn as_pairs_mut(y: &mut [f64]) -> &mut [C] {
        assert!(y.len().is_multiple_of(2));
        // SAFETY: the same pair layout applies, and the exclusive borrow
        // of y is transferred to the returned slice for its entire lifetime.
        unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr().cast(), y.len() / 2) }
    }

    impl RealPlan {
        /// Builds the plan for series of `n >= 1` points.
        pub(super) fn new(n: usize) -> Self {
            assert!(n >= 1);
            if n % 2 == 1 {
                return RealPlan {
                    n,
                    complex: ComplexFft::new(n, n / 2 + 1),
                    full: OnceLock::new(),
                    post: Vec::new(),
                };
            }
            let m = n / 2;
            let roots = Roots::new(n);
            let post = (0..=m / 2)
                .map(|k| {
                    let w = roots.get(k);
                    C::new(-0.5 * w.im, 0.5 * w.re)
                })
                .collect();
            RealPlan {
                n,
                complex: ComplexFft::new(m, m),
                full: OnceLock::new(),
                post,
            }
        }

        /// Writes the `n / 2 + 1` bins of the transform of `y` to `out`.
        pub(super) fn forward(&self, y: &[f64], out: &mut [C], ws: &mut Workspace, isa: Isa) {
            let n = self.n;
            assert!(y.len() == n && out.len() == n / 2 + 1);
            if n.is_multiple_of(2) {
                let m = n / 2;
                self.complex.process(as_pairs(y), &mut out[..m], ws, isa);
                // SAFETY: `out` holds `m + 1` values and `post` `m / 2 + 1`.
                unsafe { dispatch!(isa, unpack_real(out, &self.post)) }
            } else {
                let mut full_in = std::mem::take(&mut ws.full_in);
                full_in.clear();
                full_in.extend(y.iter().map(|&v| C::new(v, 0.0)));
                self.complex.process(&full_in, out, ws, isa);
                ws.full_in = full_in;
            }
        }

        /// Writes the real series whose transform has bins `spectrum` to
        /// `out`, scaled so it inverts [`RealPlan::forward`]. The
        /// imaginary parts of the mean and Nyquist bins are ignored.
        pub(super) fn inverse(
            &self,
            spectrum: &[C],
            out: &mut [f64],
            ws: &mut Workspace,
            isa: Isa,
        ) {
            let n = self.n;
            assert!(spectrum.len() == n / 2 + 1 && out.len() == n);
            let mut full_in = std::mem::take(&mut ws.full_in);
            if n.is_multiple_of(2) {
                let m = n / 2;
                full_in.resize(m, C::new(0.0, 0.0));
                // SAFETY: `spectrum` holds `m + 1` values, `full_in` holds
                // `m`, and `post` `m / 2 + 1`.
                unsafe { dispatch!(isa, pack_real(spectrum, &mut full_in, &self.post)) }
                self.complex.process(&full_in, as_pairs_mut(out), ws, isa);
                // Undo the conjugation and scale by 1 / m.
                let scale = 1.0 / m as f64;
                for z in as_pairs_mut(out) {
                    z.re *= scale;
                    z.im *= -scale;
                }
            } else {
                let mut full_out = std::mem::take(&mut ws.full_out);
                full_in.clear();
                full_in.resize(n, C::new(0.0, 0.0));
                full_in[0] = C::new(spectrum[0].re, 0.0);
                for k in 1..=n / 2 {
                    full_in[k] = spectrum[k].conj();
                    full_in[n - k] = spectrum[k];
                }
                full_out.resize(n, C::new(0.0, 0.0));
                let fft = match &self.complex {
                    ComplexFft::Mixed(_) => &self.complex,
                    ComplexFft::Bluestein(_) => self.full.get_or_init(|| ComplexFft::new(n, n)),
                };
                fft.process(&full_in, &mut full_out, ws, isa);
                let scale = 1.0 / n as f64;
                for (o, v) in out.iter_mut().zip(&full_out) {
                    *o = v.re * scale;
                }
                ws.full_out = full_out;
            }
            ws.full_in = full_in;
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn roots_are_accurate() {
            for n in [1, 2, 3, 4, 7, 8, 100, 1000, 4096, 99_991, 1_000_000] {
                let roots = Roots::new(n);
                let step = (n / 997).max(1);
                for k in (0..n).step_by(step).chain([n - 1, n / 2, n / 4]) {
                    let got = roots.get(k);
                    let want = exact_root(k, n).conj();
                    assert!((got - want).norm() < 1e-15, "n {n} k {k}: {got} vs {want}");
                }
            }
            // The octant folding agrees with the plain formula.
            for (k, n) in [(1, 8), (3, 16), (5, 12), (7, 9), (11, 12), (0, 5)] {
                let a = std::f64::consts::TAU * k as f64 / n as f64;
                let got = exact_root(k, n);
                assert!((got - C::new(a.cos(), a.sin())).norm() < 1e-15);
            }
        }

        #[test]
        fn radices_multiply_back() {
            for n in 1..=2000usize {
                let r = radices(n);
                assert_eq!(r.iter().product::<usize>(), n);
                assert!(r.iter().filter(|&&p| p == 2).count() <= 1);
                let (order, leaf) = level_plan(n);
                assert_eq!(order.iter().product::<usize>() * leaf, n);
            }
        }

        #[test]
        fn good_sizes_are_smooth_and_tight() {
            for n in 1..=3000usize {
                let g = good_size(n);
                assert!(g >= n && g <= n.next_power_of_two());
                let mut rest = g;
                for p in [2, 3, 5] {
                    while rest.is_multiple_of(p) {
                        rest /= p;
                    }
                }
                assert_eq!(rest, 1, "good_size({n}) = {g}");
            }
            assert_eq!(good_size(1999), 2000);
            assert_eq!(good_size(2001), 2025);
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

    // ── The FFT kernel ──────────────────────────────────────────────────

    /// Uniform noise in [-0.5, 0.5) from a linear congruential generator
    /// that integer arithmetic reproduces exactly in Python.
    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = (x * 1103515245 + 12345) % 2147483648;
                x as f64 / 2147483648.0 - 0.5
            })
            .collect()
    }

    /// The transform by its definition, in O(n²).
    fn direct_dft(y: &[f64]) -> Vec<C> {
        let n = y.len();
        let roots: Vec<C> = (0..n)
            .map(|j| {
                let a = -std::f64::consts::TAU * j as f64 / n as f64;
                C::new(a.cos(), a.sin())
            })
            .collect();
        (0..=n / 2)
            .map(|k| {
                let mut sum = C::new(0.0, 0.0);
                for (t, &v) in y.iter().enumerate() {
                    sum += roots[k * t % n] * v;
                }
                sum
            })
            .collect()
    }

    /// Scalar butterflies, the SIMD ones (the same again where there
    /// are none), and `realfft`.
    fn engines() -> [Engine; 3] {
        [
            Engine::Native(fft::Isa::Scalar),
            Engine::Native(fft::Isa::best()),
            Engine::RealFft,
        ]
    }

    /// Largest distance between matching bins.
    fn max_gap(a: &[C], b: &[C]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).norm())
            .fold(0.0, f64::max)
    }

    /// Rounding error of a transform of noise grows like √n.
    fn fft_tol(n: usize) -> f64 {
        5e-14 * (n as f64).sqrt()
    }

    /// Lengths that reach every path: 1 to 5, small primes, prime
    /// powers, a single 2 with odd factors, odd radices above 5, primes
    /// and near-primes that go through Bluestein, highly composite
    /// lengths, and powers of two past the cache block.
    fn awkward_lengths() -> Vec<usize> {
        let mut v: Vec<usize> = (1..=130).collect();
        v.extend([
            143, 169, 210, 243, 256, 289, 343, 360, 500, 509, 512, 625, 729, 1000, 1001, 1009,
            1024, 1331, 2018, 2048, 2187, 2310, 2401, 3125, 4096,
        ]);
        v
    }

    #[test]
    fn rfft_matches_the_definition_at_awkward_lengths() {
        for n in awkward_lengths() {
            let y = noise(n, 7);
            let want = direct_dft(&y);
            for engine in engines() {
                let gap = max_gap(&rfft_on(engine, &y), &want);
                assert!(gap < fft_tol(n), "n {n} {engine:?}: off by {gap:e}");
            }
        }
    }

    #[test]
    fn irfft_inverts_rfft_at_awkward_lengths() {
        for n in awkward_lengths() {
            let y = noise(n, 11);
            for engine in engines() {
                let back = irfft_on(engine, &rfft_on(engine, &y), n);
                assert_eq!(back.len(), n);
                for (t, (b, v)) in back.iter().zip(&y).enumerate() {
                    assert!((b - v).abs() < 1e-13, "n {n} {engine:?} t {t}: {b} vs {v}");
                }
            }
        }
    }

    #[test]
    fn simd_fft_respects_offset_buffers_and_reused_workspace() {
        let mut ws = fft::Workspace::default();
        let isa = fft::Isa::best();
        let guard = C::new(123.0, -456.0);
        for n in (1..=65).chain([1024, 15, 2, 1]) {
            let plan = fft::RealPlan::new(n);
            let input = noise(n + 1, 7);
            let bins = n / 2 + 1;
            let mut spectrum = vec![guard; bins + 2];
            let mut output = vec![123.0; n + 2];
            plan.forward(&input[1..], &mut spectrum[1..=bins], &mut ws, isa);
            assert_eq!((spectrum[0], spectrum[bins + 1]), (guard, guard));
            plan.inverse(&spectrum[1..=bins], &mut output[1..=n], &mut ws, isa);
            assert_eq!((output[0], output[n + 1]), (123.0, 123.0));
            for (a, b) in output[1..=n].iter().zip(&input[1..]) {
                assert!((a - b).abs() < 1e-12, "n={n}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn simd_butterflies_match_scalar_ones() {
        // Long enough to recurse above the cache block, with every
        // radix at the top and at the bottom.
        let lengths = [
            8192,
            16384,
            2 * 6561,
            2 * 15625,
            30030,
            65536,
            2 * 3 * 16384,
            100_000,
            2 * 16807,
            59049,
            40_014,
        ];
        for n in lengths {
            let y = noise(n, 3);
            let scalar = rfft_on(Engine::Native(fft::Isa::Scalar), &y);
            let simd = rfft_on(Engine::Native(fft::Isa::best()), &y);
            let gap = max_gap(&simd, &scalar);
            assert!(gap < fft_tol(n), "n {n}: off by {gap:e}");

            let a = irfft_on(Engine::Native(fft::Isa::Scalar), &scalar, n);
            let b = irfft_on(Engine::Native(fft::Isa::best()), &scalar, n);
            for (t, ((a, b), v)) in a.iter().zip(&b).zip(&y).enumerate() {
                assert!((a - b).abs() < 1e-13, "n {n} t {t}: {a} vs {b}");
                assert!((a - v).abs() < 1e-13, "n {n} t {t}: {a} vs {v}");
            }
        }
    }

    #[test]
    fn native_kernel_matches_realfft_at_long_lengths() {
        // 10007 and 65537 are prime, 20014 is twice a prime.
        for n in [10_007, 20_014, 32_768, 65_537, 3 * 5 * 7 * 11 * 13, 99_999] {
            let y = noise(n, 5);
            let want = rfft_on(Engine::RealFft, &y);
            let got = rfft_on(Engine::Native(fft::Isa::best()), &y);
            let gap = max_gap(&got, &want);
            assert!(gap < fft_tol(n), "n {n}: off by {gap:e}");
            let back = irfft_on(Engine::Native(fft::Isa::best()), &got, n);
            for (t, (b, v)) in back.iter().zip(&y).enumerate() {
                assert!((b - v).abs() < 1e-13, "n {n} t {t}: {b} vs {v}");
            }
        }
    }

    #[test]
    fn rfft_matches_numpy_at_long_lengths() {
        // `np.fft.rfft(noise(n, 1))`: five bins, and the sums of the real
        // and imaginary parts over all bins. 2²⁰, 10⁶, an odd composite,
        // and a prime.
        type Row = (usize, [(usize, f64, f64); 5], (f64, f64));
        let rows: [Row; 4] = [
            (
                1048576,
                [
                    (1, 276.3498256348151, 110.11444454459811),
                    (149796, -50.963510985564284, 256.45616508451326),
                    (349525, 72.42213302691064, -124.8772649794411),
                    (524287, -172.25378096066066, 110.48426787990135),
                    (524288, 122.106201171875, 0.0),
                ],
                (7549.376220703067, 74810.46305832278),
            ),
            (
                1000000,
                [
                    (1, 290.7057609107691, 77.41842761614598),
                    (142857, 108.87802724296738, 21.762086213652367),
                    (333333, 144.45401314918965, -167.51693664412977),
                    (499999, -262.78847675071756, 59.25121557525736),
                    (500000, 56.00379864871502, 0.0),
                ],
                (7164.873958781391, -27411.293466614326),
            ),
            (
                999999,
                [
                    (1, 291.0455912971148, 77.41773100589434),
                    (142857, 55.466757942167405, -51.870914032173545),
                    (333333, -127.5014842345845, -209.6724741930391),
                    (499998, 107.42397329534805, -284.6513346290979),
                    (499999, 132.75409469526238, 129.39854338611303),
                ],
                (7137.0346111936415, 286556.8809352619),
            ),
            (
                100003,
                [
                    (1, -21.156734140719, 27.140225442120585),
                    (14286, 10.769090717015738, -42.009309737918116),
                    (33334, 14.417116507954566, -77.16559067430137),
                    (50000, 62.463917198334116, -21.0088660219913),
                    (50001, 32.01200150894824, -12.337862164665696),
                ],
                (771.0936526290698, 5712.780968881005),
            ),
        ];
        for (n, bins, (sum_re, sum_im)) in rows {
            let got = rfft(&noise(n, 1));
            assert_eq!(got.len(), n / 2 + 1);
            for (k, re, im) in bins {
                let gap = (got[k] - C::new(re, im)).norm();
                assert!(gap < fft_tol(n), "n {n} bin {k}: {} off by {gap:e}", got[k]);
            }
            let sum: C = got.iter().sum();
            assert!((sum.re - sum_re).abs() < 1e-7, "n {n}: {}", sum.re);
            assert!((sum.im - sum_im).abs() < 1e-7, "n {n}: {}", sum.im);
        }
    }

    #[test]
    fn large_prime_factors_go_through_bluestein() {
        // Small and smooth lengths stay mixed-radix.
        for n in [1, 2, 3, 5, 7, 31, 64, 1000, 3 * 5 * 7 * 11 * 13] {
            assert!(!fft::uses_bluestein(n, n), "n {n}");
        }
        for n in [1009, 10_007, 3 * 1009] {
            assert!(fft::uses_bluestein(n, n), "n {n}");
            assert!(fft::uses_bluestein(n, n / 2 + 1), "n {n}");
        }
    }

    #[test]
    fn irfft_ignores_imaginary_mean_and_nyquist() {
        for n in [8, 9, 20, 22] {
            let clean = rfft(&series(n));
            let mut dirty = clean.clone();
            dirty[0].im = 3.0;
            if n % 2 == 0 {
                dirty[n / 2].im = -2.0;
            }
            for engine in engines() {
                let want = irfft_on(engine, &clean, n);
                let got = irfft_on(engine, &dirty, n);
                assert_close(&got, &want, 1e-13);
            }
        }
    }

    #[test]
    fn repeat_calls_reuse_the_plan_and_agree() {
        // More lengths than the cache holds, so the first is dropped and
        // rebuilt.
        let first = rfft(&noise(96, 1));
        for n in 97..97 + 2 * CACHE_SLOTS {
            assert_eq!(rfft(&noise(n, 1)).len(), n / 2 + 1);
        }
        assert_eq!(rfft(&noise(96, 1)), first);
        assert_eq!(rfft(&noise(96, 1)), first);
    }

    #[test]
    fn plan_cache_keeps_the_most_recent_lengths() {
        let cache: PlanCache<usize> = PlanCache::new();
        let mut built = 0;
        let mut get = |n: usize| {
            cache.get(n, || {
                built += 1;
                n * 10
            })
        };
        for n in 1..=CACHE_SLOTS {
            assert_eq!(get(n), n * 10);
        }
        // Touch 1 so that 2 is now the oldest, then push it out.
        assert_eq!(get(1), 10);
        assert_eq!(get(CACHE_SLOTS + 1), (CACHE_SLOTS + 1) * 10);
        assert_eq!(get(1), 10);
        assert_eq!(get(2), 20);
        // Lengths past the limit are built every time.
        get(MAX_CACHED_LEN + 1);
        get(MAX_CACHED_LEN + 1);
        assert_eq!(built, CACHE_SLOTS + 4);
    }

    #[test]
    fn welch_matches_a_direct_computation() {
        // Segment lengths that are a power of two, odd, and prime.
        let y = noise(5000, 9);
        for nperseg in [256, 255, 250, 127] {
            let p = welch(&y, WelchOpts::new(nperseg));
            let mut want = vec![0.0; nperseg / 2 + 1];
            let w = Window::Hann.weights(nperseg);
            let step = nperseg - nperseg / 2;
            let nseg = (y.len() - nperseg / 2) / step;
            for s in 0..nseg {
                let mut seg = y[s * step..s * step + nperseg].to_vec();
                remove_trend(&mut seg, Detrend::Constant);
                for (v, w) in seg.iter_mut().zip(&w) {
                    *v *= w;
                }
                for (acc, c) in want.iter_mut().zip(direct_dft(&seg)) {
                    *acc += c.norm_sqr();
                }
            }
            let scale = 1.0 / (w.iter().map(|w| w * w).sum::<f64>() * nseg as f64);
            let last = want.len() - 1;
            for (k, v) in want.iter_mut().enumerate() {
                let paired = k >= 1 && (k < last || nperseg % 2 == 1);
                *v *= if paired { 2.0 * scale } else { scale };
            }
            assert_close(&p.power, &want, 1e-11);
        }
    }
}
