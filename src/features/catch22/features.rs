//! catch22 feature implementations.
//!
//! Reference: <https://github.com/DynamicsAndNeuralSystems/catch22>
//!
//! Each function takes a slice of finite f64 values (nulls already stripped).
//! For features that catch22 computes on a normalised series, the caller
//! z-scores the input before calling these (see catch22/mod.rs::compute).

use rayon::prelude::*;
use realfft::num_complex::Complex;
use realfft::RealFftPlanner;
use std::cell::RefCell;
use std::cmp::Ordering;

thread_local! {
    static FFT_PLANNER: RefCell<RealFftPlanner<f64>> = RefCell::new(RealFftPlanner::<f64>::new());
}

/// FFT plans and buffers that outlive a single call.
///
/// The free functions in this module allocate their FFT buffers on every
/// call. A [`Workspace`](super::Workspace) owns one of these so that a run
/// over many series plans each transform length once and allocates only when
/// a series is longer than any seen before.
pub(crate) struct FftScratch {
    planner: RealFftPlanner<f64>,
    input: Vec<f64>,
    spec: Vec<Complex<f64>>,
    output: Vec<f64>,
    scratch: Vec<Complex<f64>>,
}

impl FftScratch {
    pub(crate) fn new() -> Self {
        Self {
            planner: RealFftPlanner::new(),
            input: Vec::new(),
            spec: Vec::new(),
            output: Vec::new(),
            scratch: Vec::new(),
        }
    }

    fn ensure_scratch(&mut self, len: usize) {
        if self.scratch.len() < len {
            self.scratch.resize(len, Complex::new(0.0, 0.0));
        }
    }

    /// Buffered twin of [`fft_squared_magnitude_inverse`]: the same
    /// arithmetic, written into buffers this struct keeps. The returned slice
    /// has the zero-padded transform length.
    pub(crate) fn squared_magnitude_inverse(&mut self, x: &[f64], offset: f64) -> Option<&[f64]> {
        let n = x.len();
        if n < 2 {
            return None;
        }
        let m = (2 * n).next_power_of_two().max(2);
        self.input.clear();
        if offset == 0.0 {
            self.input.extend_from_slice(x);
        } else {
            self.input.extend(x.iter().map(|v| v - offset));
        }
        self.input.resize(m, 0.0);

        let r2c = self.planner.plan_fft_forward(m);
        let c2r = self.planner.plan_fft_inverse(m);
        let (fwd_len, inv_len) = (r2c.get_scratch_len(), c2r.get_scratch_len());
        self.ensure_scratch(fwd_len.max(inv_len));
        self.spec.clear();
        self.spec.resize(m / 2 + 1, Complex::new(0.0, 0.0));
        r2c.process_with_scratch(
            &mut self.input,
            &mut self.spec,
            &mut self.scratch[..fwd_len],
        )
        .ok()?;
        for s in self.spec.iter_mut() {
            let mag2 = s.re * s.re + s.im * s.im;
            s.re = mag2;
            s.im = 0.0;
        }
        self.output.clear();
        self.output.resize(m, 0.0);
        c2r.process_with_scratch(
            &mut self.spec,
            &mut self.output,
            &mut self.scratch[..inv_len],
        )
        .ok()?;
        Some(&self.output)
    }

    /// Forward transform of `x - mean`, zero-padded to `nfft`.
    fn forward(&mut self, x: &[f64], mean: f64, nfft: usize) -> Option<&[Complex<f64>]> {
        self.input.clear();
        self.input.extend(x.iter().map(|v| v - mean));
        self.input.resize(nfft, 0.0);
        let r2c = self.planner.plan_fft_forward(nfft);
        let fwd_len = r2c.get_scratch_len();
        self.ensure_scratch(fwd_len);
        self.spec.clear();
        self.spec.resize(nfft / 2 + 1, Complex::new(0.0, 0.0));
        r2c.process_with_scratch(
            &mut self.input,
            &mut self.spec,
            &mut self.scratch[..fwd_len],
        )
        .ok()?;
        Some(&self.spec)
    }
}

/// Arithmetic mean of `x`; `NaN` for an empty slice.
pub fn dn_mean(x: &[f64]) -> f64 {
    if x.is_empty() {
        return f64::NAN;
    }
    x.iter().sum::<f64>() / x.len() as f64
}

/// Sample standard deviation of `x` (Bessel-corrected, `n-1`); `NaN` for
/// fewer than two elements.
pub fn dn_spread_std(x: &[f64]) -> f64 {
    let n = x.len();
    if n < 2 {
        return f64::NAN;
    }
    let mean = dn_mean(x);
    let var: f64 = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
    var.sqrt()
}

/// Mode of a histogram with `n_bins` equal-width bins between min and max.
/// Returns 0.0 for constant input (matches catch22 reference).
pub fn dn_histogram_mode(x: &[f64], n_bins: usize) -> f64 {
    if x.is_empty() || n_bins == 0 {
        return f64::NAN;
    }
    let (min, max) = match minmax(x) {
        Some(m) => m,
        None => return f64::NAN,
    };
    if max - min == 0.0 {
        return 0.0;
    }
    let bin_width = (max - min) / n_bins as f64;
    let mut counts = vec![0usize; n_bins];
    for &v in x {
        counts[bin_index(v, min, bin_width, n_bins)] += 1;
    }
    let max_count = *counts.iter().max().unwrap();
    let mut sum = 0.0;
    let mut tied = 0usize;
    for (i, &c) in counts.iter().enumerate() {
        if c == max_count {
            sum += min + bin_width * (i as f64 + 0.5);
            tied += 1;
        }
    }
    sum / tied as f64
}

/// First crossing of the 1/e level by the autocorrelation function (linearly interpolated).
pub fn co_f1ecac(acf: &[f64]) -> f64 {
    if acf.len() < 3 {
        return f64::NAN;
    }
    let threshold = 1.0 / std::f64::consts::E;
    for lag in 1..acf.len() {
        if acf[lag - 1] >= threshold && acf[lag] < threshold {
            let denom = acf[lag - 1] - acf[lag];
            if denom == 0.0 {
                return lag as f64;
            }
            let frac = (acf[lag - 1] - threshold) / denom;
            return (lag - 1) as f64 + frac;
        }
    }
    acf.len() as f64
}

/// First local minimum of the autocorrelation function.
pub fn co_first_min_ac(acf: &[f64]) -> f64 {
    if acf.len() < 3 {
        return f64::NAN;
    }
    for lag in 1..acf.len() - 1 {
        if acf[lag] < acf[lag - 1] && acf[lag] < acf[lag + 1] {
            return lag as f64;
        }
    }
    acf.len() as f64
}

/// First lag where ACF drops to <= 0. Returns acf.len() if none.
pub fn first_zero_in_acf(acf: &[f64]) -> usize {
    if acf.len() < 2 {
        return acf.len();
    }
    acf.iter()
        .skip(1)
        .position(|&v| v <= 0.0)
        .map_or(acf.len(), |i| i + 1)
}

/// CO_HistogramAMI_even_2_5: histogram-based mutual information of `(x[t], x[t+2])`
/// using 5 even-width bins over [min - 0.1, max + 0.1].
pub fn co_histogram_ami_even_2_5(x: &[f64]) -> f64 {
    let tau = 2usize;
    let n_bins = 5usize;
    if x.len() <= tau + 1 {
        return f64::NAN;
    }
    let (min, max) = match minmax(x) {
        Some(m) => m,
        None => return f64::NAN,
    };
    if max - min == 0.0 {
        return 0.0;
    }
    let lo = min - 0.1;
    let hi = max + 0.1;
    let bin_width = (hi - lo) / n_bins as f64;

    let pair_count = x.len() - tau;
    let mut joint = vec![0usize; n_bins * n_bins];
    let mut p_x = vec![0usize; n_bins];
    let mut p_y = vec![0usize; n_bins];

    for i in 0..pair_count {
        let bx = bin_index(x[i], lo, bin_width, n_bins);
        let by = bin_index(x[i + tau], lo, bin_width, n_bins);
        joint[bx * n_bins + by] += 1;
        p_x[bx] += 1;
        p_y[by] += 1;
    }

    let n = pair_count as f64;
    let mut ami = 0.0;
    for i in 0..n_bins {
        for j in 0..n_bins {
            let p_ij = joint[i * n_bins + j] as f64 / n;
            if p_ij > 0.0 {
                let p_i = p_x[i] as f64 / n;
                let p_j = p_y[j] as f64 / n;
                ami += p_ij * (p_ij / (p_i * p_j)).ln();
            }
        }
    }
    ami
}

/// Mean of cubed first differences.
pub fn co_trev_1_num(x: &[f64]) -> f64 {
    if x.len() < 2 {
        return f64::NAN;
    }
    let n = (x.len() - 1) as f64;
    x.windows(2).map(|w| (w[1] - w[0]).powi(3)).sum::<f64>() / n
}

/// pNN40 with threshold 0.04 (catch22 expects z-scored input internally).
pub fn md_hrv_classic_pnn40(x: &[f64]) -> f64 {
    if x.len() < 2 {
        return f64::NAN;
    }
    let count = x.windows(2).filter(|w| (w[1] - w[0]).abs() > 0.04).count();
    count as f64 / (x.len() - 1) as f64
}

/// Longest stretch of values strictly above the mean. Matches the catch22 C
/// algorithm: only `size-1` binarized entries are considered (last sample
/// dropped) and stretches are computed as differences between consecutive
/// terminator positions, not run lengths.
pub fn sb_binary_stats_mean_longstretch1(x: &[f64]) -> f64 {
    let size = x.len();
    if size < 2 {
        return f64::NAN;
    }
    let m = dn_mean(x);
    let y_bin: Vec<u8> = x[..size - 1]
        .iter()
        .map(|&v| if v - m > 0.0 { 1 } else { 0 })
        .collect();
    catch22_longstretch(&y_bin, 0)
}

/// Longest stretch of decreases (sign of first differences). Matches the
/// catch22 C algorithm (yBin = 0 only when diff < 0, terminator on yBin == 1).
pub fn sb_binary_stats_diff_longstretch0(x: &[f64]) -> f64 {
    let size = x.len();
    if size < 2 {
        return f64::NAN;
    }
    let y_bin: Vec<u8> = x
        .windows(2)
        .map(|w| if w[1] - w[0] < 0.0 { 0 } else { 1 })
        .collect();
    catch22_longstretch(&y_bin, 1)
}

/// Reproduces the catch22 longstretch loop: scan up to len-1, terminator on
/// `seq[i] == terminator || i == len-1`, stretch = i - last, last = i.
fn catch22_longstretch(seq: &[u8], terminator: u8) -> f64 {
    let n = seq.len();
    if n == 0 {
        return f64::NAN;
    }
    let mut max_stretch = 0usize;
    let mut last = 0usize;
    for (i, &bit) in seq.iter().enumerate() {
        if bit == terminator || i == n - 1 {
            max_stretch = max_stretch.max(i - last);
            last = i;
        }
    }
    max_stretch as f64
}

/// FC_LocalSimple_mean1_tauresrat: ratio of first ACF zero crossing of residuals to that of x.
/// Train length = 1, so prediction = previous value, residuals are first differences.
/// Caller passes the input series' first-zero lag (precomputed once and shared).
pub fn fc_local_simple_mean1_tauresrat(x: &[f64], y_first_zero: usize) -> f64 {
    if x.len() < 4 {
        return f64::NAN;
    }
    if y_first_zero == 0 {
        return f64::NAN;
    }
    let residuals: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let res_acf = autocorr_fft(&residuals);
    let res_zero = first_zero_in_acf(&res_acf);
    res_zero as f64 / y_first_zero as f64
}

/// FC_LocalSimple_mean3_stderr: sample std of residuals from rolling mean-of-3 prediction.
pub fn fc_local_simple_mean3_stderr(x: &[f64]) -> f64 {
    let mut residuals = Vec::new();
    local_mean3_stderr_with(x, &mut residuals)
}

/// [`fc_local_simple_mean3_stderr`] with the residual buffer supplied by the
/// caller.
pub(crate) fn local_mean3_stderr_with(x: &[f64], residuals: &mut Vec<f64>) -> f64 {
    let train_len = 3usize;
    if x.len() <= train_len + 1 {
        return f64::NAN;
    }
    residuals.clear();
    residuals.extend(x.windows(train_len + 1).map(|w| {
        let yest = (w[0] + w[1] + w[2]) / 3.0;
        w[3] - yest
    }));
    dn_spread_std(residuals)
}

/// DN_OutlierInclude with `sign = 1` (positive outliers) or `sign = -1` (negative).
/// Direct port of the catch22 C reference: sweeps thresholds `j * 0.01` for
/// `j = 0 .. floor(max / 0.01)`, and at each threshold records (a) the mean
/// inter-arrival of high indices, (b) the percent of `tot = count(y_work >= 0)`
/// remaining, (c) the centred median index. Trim limit is the smaller of the
/// last `j` with `>2%` density and the first `j` where the inter-arrival mean
/// becomes NaN. Result is the median of the centred-median series up to the
/// trim limit (inclusive).
pub fn dn_outlier_include(x: &[f64], sign: i32) -> f64 {
    let size = x.len();
    if size < 4 {
        return f64::NAN;
    }
    if x.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let sign_f = sign as f64;
    let constant = x.iter().all(|&v| v == x[0]);
    let max_val = x
        .iter()
        .map(|&v| sign_f * v)
        .fold(f64::NEG_INFINITY, |m, yw| if yw > m { yw } else { m });

    // Positions whose signed value is non-negative, weakest first.
    let mut order: Vec<(f64, usize)> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| (sign_f * v, i))
        .filter(|&(yw, _)| yw >= 0.0)
        .collect();
    order.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));

    let mut tree = Vec::new();
    outlier_sweep(
        size,
        constant,
        max_val,
        order.len(),
        order.iter().copied(),
        &mut tree,
    )
}

/// The threshold sweep behind [`dn_outlier_include`].
///
/// `order` yields `(signed value, position)` for every position whose signed
/// value is non-negative, in ascending order of that value, and `tot` is how
/// many it yields. Thresholds rise in steps of 0.01, so the positions that
/// fall below each new threshold are always the next ones in `order`. `tree`
/// is scratch space.
pub(crate) fn outlier_sweep(
    size: usize,
    constant: bool,
    max_val: f64,
    tot: usize,
    order: impl Iterator<Item = (f64, usize)> + Clone,
    tree: &mut Vec<i32>,
) -> f64 {
    let inc = 0.01;
    if constant {
        return 0.0;
    }
    if !max_val.is_finite() || max_val < inc {
        return 0.0;
    }

    let n_thresh = (max_val / inc) as usize + 1;
    let half_size = size as f64 / 2.0;
    let inv_tot = if tot > 0 { 100.0 / tot as f64 } else { 0.0 };

    // Fenwick tree of alive positions: supports removal and select-by-rank
    // in O(log N). Built in O(N) from the 0/1 membership of each position.
    let n = size;
    tree.clear();
    tree.resize(n + 1, 0);
    for (_, pos) in order.clone() {
        tree[pos + 1] = 1;
    }
    for i in 1..=n {
        let parent = i + lowest_set_bit(i);
        if parent <= n {
            tree[parent] += tree[i];
        }
    }
    let mut alive = tot;

    let mut ms_dti1 = vec![0.0; n_thresh];
    let mut ms_dti3 = vec![0.0; n_thresh];
    let mut ms_dti4 = vec![0.0; n_thresh];

    let mut pending = order.peekable();
    for j in 0..n_thresh {
        // A position survives threshold `j` while `value >= j * inc`.
        let thresh = j as f64 * inc;
        while let Some(&(yw, pos)) = pending.peek() {
            if thresh > yw {
                fenwick_add(tree, n, pos, -1);
                alive -= 1;
                pending.next();
            } else {
                break;
            }
        }
        let high_size = alive;

        ms_dti1[j] = if high_size >= 2 {
            let first_pos = fenwick_kth(tree, n, 1) + 1;
            let last_pos = fenwick_kth(tree, n, high_size as i32) + 1;
            (last_pos as f64 - first_pos as f64) / (high_size - 1) as f64
        } else if high_size == 1 {
            f64::NAN
        } else {
            0.0
        };

        ms_dti3[j] = (high_size as f64 - 1.0) * inv_tot;

        ms_dti4[j] = if high_size > 0 {
            let med = if high_size % 2 == 1 {
                (fenwick_kth(tree, n, high_size as i32 / 2 + 1) + 1) as f64
            } else {
                let p1 = fenwick_kth(tree, n, high_size as i32 / 2) + 1;
                let p2 = fenwick_kth(tree, n, high_size as i32 / 2 + 1) + 1;
                (p1 + p2) as f64 / 2.0
            };
            med / half_size - 1.0
        } else {
            0.0
        };
    }

    let trim_thr = 2.0;
    let mj = ms_dti3.iter().rposition(|&v| v > trim_thr).unwrap_or(0);
    let fbi = ms_dti1
        .iter()
        .position(|v| v.is_nan())
        .unwrap_or(n_thresh - 1);

    let trim_limit = mj.min(fbi);
    median_f64(&ms_dti4[..=trim_limit])
}

/// The lowest set bit of a non-zero `i`, which is the span of the Fenwick
/// node at index `i`.
fn lowest_set_bit(i: usize) -> usize {
    1 << i.trailing_zeros()
}

fn fenwick_add(tree: &mut [i32], n: usize, pos: usize, delta: i32) {
    let mut idx = pos + 1;
    while idx <= n {
        tree[idx] += delta;
        idx += lowest_set_bit(idx);
    }
}

/// Zero-based position of the `k`-th alive entry (`k` counts from 1).
fn fenwick_kth(tree: &[i32], n: usize, k: i32) -> usize {
    let mut idx = 0usize;
    let mut acc = 0i32;
    let mut step = 1usize;
    while step * 2 <= n {
        step *= 2;
    }
    while step > 0 {
        let next = idx + step;
        if next <= n && acc + tree[next] < k {
            idx = next;
            acc += tree[next];
        }
        step >>= 1;
    }
    idx
}

/// IN_AutoMutualInfoStats_40_gaussian_fmmi: first local minimum of the
/// Gaussian-AMI series, where AMI(tau) = -0.5 * ln(1 - rho(tau)^2) and rho is
/// the per-lag Pearson autocorrelation. Returns the index (not lag) of the
/// first interior local minimum, or `tau_max` if none.
///
/// Optimized with prefix sums: each lag's mean and variance are O(1) given
/// `psum` and `psumsq`, so only the cross-product sum still costs O(n-lag).
pub fn in_automutualinfostats_40_gaussian_fmmi(x: &[f64]) -> f64 {
    let (psum, psumsq) = ami_prefix_sums(x);
    ami_fmmi_direct(x, &psum, &psumsq)
}

/// The direct route, given the prefix sums of `x` and `x^2`.
fn ami_fmmi_direct(x: &[f64], psum: &[f64], psumsq: &[f64]) -> f64 {
    let size = x.len();
    let tau = match ami_max_lag(size) {
        Ok(tau) => tau,
        Err(early) => return early,
    };
    let ami = gaussian_ami_series(size, tau, psum, psumsq, |lag| {
        x[..size - lag]
            .iter()
            .zip(&x[lag..])
            .fold(0.0, |s_xy, (a, b)| s_xy + a * b)
    });
    for i in 1..tau - 1 {
        if ami[i] < ami[i - 1] && ami[i] < ami[i + 1] {
            return i as f64;
        }
    }
    tau as f64
}

/// Same result as [`in_automutualinfostats_40_gaussian_fmmi`], computed from
/// an autocorrelation the caller already has.
///
/// `acf` must be [`autocorr_fft`] of the same `x`. The lagged product sums
/// that dominate the direct version are read back out of `acf`, so each lag
/// costs O(1) instead of O(n).
///
/// FFT round-off perturbs those sums in the last few digits. The feature is
/// the index of a local minimum, so a comparison between two nearly equal AMI
/// values could flip. Every comparison the answer depends on is therefore
/// checked against a bound on that round-off. This falls back to the direct
/// computation when a comparison is inside the bound, when `x` isn't centred
/// (`|mean| > 1e-6 * std`), or when `acf` isn't usable.
pub fn in_automutualinfostats_40_gaussian_fmmi_with_acf(x: &[f64], acf: &[f64]) -> f64 {
    let (psum, psumsq) = ami_prefix_sums(x);
    ami_fmmi_shared(x, acf, &psum, &psumsq)
}

/// [`in_automutualinfostats_40_gaussian_fmmi_with_acf`] for a caller that
/// already holds the prefix sums of `x` and `x^2` (each of length
/// `x.len() + 1`, starting at zero).
pub(crate) fn ami_fmmi_shared(x: &[f64], acf: &[f64], psum: &[f64], psumsq: &[f64]) -> f64 {
    match ami_fmmi_from_acf(x, acf, psum, psumsq) {
        Some(v) => v,
        None => ami_fmmi_direct(x, psum, psumsq),
    }
}

/// The fast path of [`in_automutualinfostats_40_gaussian_fmmi_with_acf`].
/// `None` means the answer can't be trusted and the caller must use the
/// direct computation.
fn ami_fmmi_from_acf(x: &[f64], acf: &[f64], psum: &[f64], psumsq: &[f64]) -> Option<f64> {
    let size = x.len();
    let tau = match ami_max_lag(size) {
        Ok(tau) => tau,
        Err(early) => return Some(early),
    };
    // `autocorr_fft` returns acf[0] == 1.0 exactly on success and a zero
    // vector when it could not compute anything.
    if acf.len() != size || acf[0] != 1.0 {
        return None;
    }
    let n = size as f64;
    let mean = psum[size] / n;
    // acf[lag] = C(lag) / C(0), with C(lag) the sum of centred lagged
    // products. Undo the normalisation, then undo the centring.
    let c0: f64 = x.iter().map(|v| (v - mean) * (v - mean)).sum();
    if !(c0.is_finite() && c0 > 0.0) {
        return None;
    }
    // The round-off bound assumes `x` is centred, as the z-scored series
    // inside `catch22` is. With a large offset the un-centring step loses
    // digits, so leave those inputs to the direct route.
    if mean * mean * n > AMI_CENTRED_TOL * AMI_CENTRED_TOL * c0 {
        return None;
    }
    let ami = gaussian_ami_series(size, tau, psum, psumsq, |lag| {
        let nl = (size - lag) as f64;
        let head = psum[size - lag];
        let tail = psum[size] - psum[lag];
        acf[lag] * c0 + mean * (head + tail) - nl * mean * mean
    });
    ami_first_min_checked(&ami).map(|idx| idx as f64)
}

/// Largest lag the AMI feature examines, or the value to return right away
/// for inputs too short to have one.
fn ami_max_lag(size: usize) -> Result<usize, f64> {
    if size < 4 {
        return Err(f64::NAN);
    }
    let half = (size as f64 / 2.0).ceil() as usize;
    let tau = 40usize.min(half);
    if tau < 3 {
        return Err(tau as f64);
    }
    Ok(tau)
}

/// Prefix sums of `x` and `x^2`, each of length `x.len() + 1`.
fn ami_prefix_sums(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (mut psum, mut psumsq) = (Vec::new(), Vec::new());
    prefix_sums_into(x, &mut psum, &mut psumsq);
    (psum, psumsq)
}

/// Writes the prefix sums of `x` and `x^2` into the two buffers. Each ends up
/// with `x.len() + 1` entries and starts at zero.
pub(crate) fn prefix_sums_into(x: &[f64], psum: &mut Vec<f64>, psumsq: &mut Vec<f64>) {
    psum.clear();
    psumsq.clear();
    psum.reserve(x.len() + 1);
    psumsq.reserve(x.len() + 1);
    let (mut s, mut s2) = (0.0f64, 0.0f64);
    psum.push(s);
    psumsq.push(s2);
    for &v in x {
        s += v;
        s2 += v * v;
        psum.push(s);
        psumsq.push(s2);
    }
}

/// Gaussian AMI at lags `1..=tau`. `lagged_product(lag)` supplies
/// `sum(x[i] * x[i + lag])`; everything else comes from the prefix sums.
fn gaussian_ami_series(
    size: usize,
    tau: usize,
    psum: &[f64],
    psumsq: &[f64],
    lagged_product: impl Fn(usize) -> f64,
) -> Vec<f64> {
    let mut ami = vec![0.0; tau];
    for (lag_idx, slot) in ami.iter_mut().enumerate() {
        let lag = lag_idx + 1;
        let nl = (size - lag) as f64;
        let mu_x = psum[size - lag] / nl;
        let mu_y = (psum[size] - psum[lag]) / nl;
        let s_xx = psumsq[size - lag];
        let s_yy = psumsq[size] - psumsq[lag];
        let s_xy = lagged_product(lag);
        let denom_x = s_xx - nl * mu_x * mu_x;
        let denom_y = s_yy - nl * mu_y * mu_y;
        let nom = s_xy - nl * mu_x * mu_y;
        let ac = if denom_x > 0.0 && denom_y > 0.0 {
            nom / (denom_x * denom_y).sqrt()
        } else {
            0.0
        };
        *slot = -0.5 * (1.0 - ac * ac).ln();
    }
    ami
}

/// A series counts as centred when `|mean| <= AMI_CENTRED_TOL * std`.
const AMI_CENTRED_TOL: f64 = 1e-6;

/// Bound on the error FFT round-off can put on a per-lag correlation. The
/// expected error is near `1e-14` even at `n = 10^9`, so this leaves about
/// two orders of magnitude of slack.
const AMI_RHO_ERR: f64 = 1e-12;

/// Index of the first interior local minimum of `ami`, or `ami.len()` if
/// there is none. Walks the same comparisons, in the same order, as the
/// direct version. Returns `None` as soon as a comparison it depends on is
/// too close to trust under FFT round-off, or involves a non-finite value.
fn ami_first_min_checked(ami: &[f64]) -> Option<usize> {
    // AMI = -0.5 * ln(1 - rho^2), so an error `e` on rho moves AMI by
    // `e * |rho| / (1 - rho^2)`. Recover both factors from AMI itself.
    let err = |a: f64| -> f64 {
        let one_minus_rho2 = (-2.0 * a).exp();
        let rho = (1.0 - one_minus_rho2).max(0.0).sqrt();
        AMI_RHO_ERR * rho / one_minus_rho2
    };
    let decided = |a: f64, b: f64| -> Option<bool> {
        if !a.is_finite() || !b.is_finite() {
            return None;
        }
        if (a - b).abs() <= err(a) + err(b) {
            return None;
        }
        Some(a < b)
    };
    let tau = ami.len();
    for i in 1..tau - 1 {
        if decided(ami[i], ami[i - 1])? && decided(ami[i], ami[i + 1])? {
            return Some(i);
        }
    }
    Some(tau)
}

/// SB_MotifThree_quantile_hh: sum of row-wise entropies of the length-2 motif
/// distribution under 3-quantile coarse-graining.
pub fn sb_motifthree_quantile_hh(x: &[f64]) -> f64 {
    if x.len() < 3 {
        return f64::NAN;
    }
    let mut sorted = x.to_vec();
    sorted.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let th = coarsegrain_thresholds(sorted.len(), |i| sorted[i], 3);
    motif_three_from_thresholds(x, &th)
}

/// [`sb_motifthree_quantile_hh`] given the four tercile thresholds of `x`
/// from [`coarsegrain_thresholds`]. Counts label-to-label transitions in one
/// pass without materialising the labels.
pub(crate) fn motif_three_from_thresholds(x: &[f64], th: &[f64]) -> f64 {
    let size = x.len();
    if size < 3 {
        return f64::NAN;
    }
    let mut counts = [[0usize; 3]; 3];
    let mut labels = x.iter().map(|&v| coarse_label(v, th));
    let mut from = labels.next().unwrap_or(0);
    for to in labels {
        if from != 0 && to != 0 {
            counts[from - 1][to - 1] += 1;
        }
        from = to;
    }

    let denom = (size - 1) as f64;
    counts
        .iter()
        .flatten()
        .map(|&c| c as f64 / denom)
        .filter(|&p| p > 0.0)
        .fold(0.0, |hh, p| hh + -p * p.ln())
}

/// SB_TransitionMatrix_3ac_sumdiagcov: subsample at tau = first ACF zero,
/// quantile-bin to 3 groups, build transition matrix, return sum of diagonal
/// of column covariance matrix.
pub fn sb_transition_matrix_3ac_sumdiagcov(x: &[f64], tau: usize) -> f64 {
    let size = x.len();
    if size < 3 {
        return f64::NAN;
    }
    if x.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    if x.iter().all(|&v| v == x[0]) {
        return f64::NAN;
    }

    if tau == 0 || tau >= size {
        return f64::NAN;
    }

    let n_down = (size - 1) / tau + 1;
    if n_down < 2 {
        return f64::NAN;
    }
    let y_down: Vec<f64> = x.iter().step_by(tau).copied().collect();
    debug_assert_eq!(y_down.len(), n_down);
    let mut sorted = y_down.clone();
    sorted.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let th = coarsegrain_thresholds(sorted.len(), |i| sorted[i], 3);

    let mut t = [[0.0f64; 3]; 3];
    for w in y_down.windows(2) {
        let (from, to) = (coarse_label(w[0], &th), coarse_label(w[1], &th));
        if from != 0 && to != 0 {
            t[from - 1][to - 1] += 1.0;
        }
    }
    let denom = (n_down - 1) as f64;
    for cell in t.iter_mut().flatten() {
        *cell /= denom;
    }

    // Sum of variances of each column (ddof=1, length-3 columns).
    (0..3)
        .map(|col| {
            let column: [f64; 3] = [t[0][col], t[1][col], t[2][col]];
            let mean: f64 = column.iter().sum::<f64>() / 3.0;
            column.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 2.0
        })
        .fold(0.0, |sum_diag, var| sum_diag + var)
}

/// Detrend `x` with a cubic spline (one interior knot) and return the residuals.
/// Returns `None` if the input is too short or contains NaN. This is split out
/// from `pd_periodicity_wang_th0_01` so the spline fit can run in parallel with
/// the shared autocorr_fft during sequential setup, shrinking PD's
/// parallel-section critical path to just the autocov FFT + peak detection.
pub fn pd_compute_residuals(x: &[f64]) -> Option<Vec<f64>> {
    let mut residuals = Vec::new();
    spline_residuals_into(x, &mut residuals).then_some(residuals)
}

/// Buffered twin of [`pd_compute_residuals`]. Returns `false`, leaving `out`
/// unspecified, where that function returns `None`.
pub(crate) fn spline_residuals_into(x: &[f64], out: &mut Vec<f64>) -> bool {
    let n = x.len();
    if n < 5 || x.iter().any(|v| v.is_nan()) {
        return false;
    }
    let Some(spline) = SplineFit::new(x) else {
        return false;
    };
    out.clear();
    out.extend(x.iter().enumerate().map(|(k, &v)| v - spline.at(k)));
    true
}

/// PD_PeriodicityWang_th0_01: given precomputed spline residuals (`y_sub`),
/// return the first peak in the residuals' autocovariance that (a) follows a
/// trough, (b) exceeds it by at least 0.01, (c) is positive. Returns 0 if no
/// qualifying peak is found, or if the caller passes `None`.
pub fn pd_periodicity_wang_th0_01(y_sub: Option<&[f64]>) -> f64 {
    let y_sub = match y_sub {
        Some(y) => y,
        None => return 0.0,
    };
    // FFT-based autocovariance: O(N log N) instead of O(N²/3) naive.
    let acov_raw = autocov_unnormalized_fft(y_sub);
    periodicity_wang_from_autocov(y_sub.len(), |tau| acov_raw.get(tau).copied().unwrap_or(0.0))
}

/// The peak search behind [`pd_periodicity_wang_th0_01`]. `acov(tau)` is the
/// unnormalised autocovariance of the `size` spline residuals at lag `tau`.
pub(crate) fn periodicity_wang_from_autocov(size: usize, acov: impl Fn(usize) -> f64) -> f64 {
    if size < 5 {
        return 0.0;
    }
    let th = 0.01;

    let acmax = ((size as f64) / 3.0).ceil() as usize;
    if acmax < 3 {
        return 0.0;
    }
    let acf: Vec<f64> = (1..=acmax)
        .map(|tau| acov(tau) / (size - tau) as f64)
        .collect();

    // Walk the interior points in order. A peak qualifies if a trough came
    // before it, it stands at least `th` above the latest such trough, and
    // it is not negative.
    let mut last_trough: Option<f64> = None;
    for (i, w) in acf.windows(3).enumerate() {
        let slope_in = w[1] - w[0];
        let slope_out = w[2] - w[1];
        if slope_in < 0.0 && slope_out > 0.0 {
            last_trough = Some(w[1]);
        } else if slope_in > 0.0 && slope_out < 0.0 {
            let (Some(the_trough), the_peak) = (last_trough, w[1]) else {
                continue;
            };
            if the_peak - the_trough < th {
                continue;
            }
            if the_peak < 0.0 {
                continue;
            }
            return (i + 1) as f64;
        }
    }
    0.0
}

/// Unnormalized linear autocovariance via FFT: r[lag] = sum y[i]*y[i+lag] for
/// lag in 0..n. Assumes y already has zero mean (or that the caller doesn't care).
///
/// `realfft` doesn't scale on inverse (forward + inverse = m * identity), so we
/// divide by the zero-padded FFT length here to land on the same numerator the
/// canonical catch22 C kernel computes by direct summation. Without this, the
/// absolute threshold check inside `pd_periodicity_wang_th0_01` (peak − trough
/// ≥ 0.01) is bypassed by FFT-scaled noise peaks at small lags.
fn autocov_unnormalized_fft(y: &[f64]) -> Vec<f64> {
    let n = y.len();
    if n < 2 {
        return vec![0.0; n.max(1)];
    }
    let m = (2 * n).next_power_of_two().max(2);
    match fft_squared_magnitude_inverse(y, 0.0) {
        Some(out) => {
            let scale = 1.0 / m as f64;
            out[..n].iter().map(|&v| v * scale).collect()
        }
        None => vec![0.0; n],
    }
}

/// Shared FFT helper: pads `x` (after subtracting `offset`) to `2 * n` rounded
/// up to a power of two, takes |FFT|², and inverse-transforms back to the time
/// domain. Returns `None` on FFT failure. Uses a thread-local planner so plans
/// are cached across all callers within a thread.
fn fft_squared_magnitude_inverse(x: &[f64], offset: f64) -> Option<Vec<f64>> {
    let n = x.len();
    if n < 2 {
        return None;
    }
    let m = (2 * n).next_power_of_two().max(2);
    let mut buf: Vec<f64> = vec![0.0; m];
    if offset == 0.0 {
        buf[..n].copy_from_slice(x);
    } else {
        for i in 0..n {
            buf[i] = x[i] - offset;
        }
    }
    FFT_PLANNER.with(|cell| {
        let mut planner = cell.borrow_mut();
        let r2c = planner.plan_fft_forward(m);
        let mut spec = r2c.make_output_vec();
        r2c.process(&mut buf, &mut spec).ok()?;
        for s in spec.iter_mut() {
            let mag2 = s.re * s.re + s.im * s.im;
            s.re = mag2;
            s.im = 0.0;
        }
        let c2r = planner.plan_fft_inverse(m);
        let mut out = c2r.make_output_vec();
        c2r.process(&mut spec, &mut out).ok()?;
        Some(out)
    })
}

/// Least-squares cubic spline with one interior knot at `floor(n/2) - 1`,
/// using the truncated-power basis `[1, t, t^2, t^3, max(0, t-knot)^3]`. Spans
/// the same 5-dimensional cubic spline space as catch22's B-spline construction
/// (same fitted curve under any non-degenerate basis).
struct SplineFit {
    coefs: [f64; 5],
    knot: f64,
    scale: f64,
}

impl SplineFit {
    fn new(y: &[f64]) -> Option<Self> {
        let n = y.len();
        if n < 5 {
            return None;
        }
        let knot_int = (n / 2) as f64 - 1.0;
        let scale = (n - 1) as f64;
        let knot = knot_int / scale;

        // Fuse row construction with ATA/ATb accumulation — avoids the n*5 design
        // matrix allocation (4 MB for n=100k) and improves cache locality.
        let mut ata = [[0.0f64; 5]; 5];
        let mut atb = [0.0f64; 5];
        for (k, &yk) in y.iter().enumerate() {
            let row = Self::basis(k, knot, scale);
            for (i, &ri) in row.iter().enumerate() {
                atb[i] += ri * yk;
                for (cell, &rj) in ata[i].iter_mut().zip(&row) {
                    *cell += ri * rj;
                }
            }
        }

        let coefs = gauss_solve_5(ata, atb)?;
        Some(Self { coefs, knot, scale })
    }

    fn basis(k: usize, knot: f64, scale: f64) -> [f64; 5] {
        let t = k as f64 / scale;
        let t2 = t * t;
        let t3 = t2 * t;
        let truncated = if t > knot { (t - knot).powi(3) } else { 0.0 };
        [1.0, t, t2, t3, truncated]
    }

    /// The fitted curve at integer position `k`.
    fn at(&self, k: usize) -> f64 {
        let [_, t, t2, t3, truncated] = Self::basis(k, self.knot, self.scale);
        let c = &self.coefs;
        c[0] + c[1] * t + c[2] * t2 + c[3] * t3 + c[4] * truncated
    }
}

fn gauss_solve_5(mut a: [[f64; 5]; 5], mut b: [f64; 5]) -> Option<[f64; 5]> {
    const N: usize = 5;
    // Partial pivoting + elimination.
    for i in 0..N {
        let mut pivot = i;
        let mut best = a[i][i].abs();
        for (r, row) in a.iter().enumerate().skip(i + 1) {
            if row[i].abs() > best {
                best = row[i].abs();
                pivot = r;
            }
        }
        if best == 0.0 {
            return None;
        }
        if pivot != i {
            a.swap(i, pivot);
            b.swap(i, pivot);
        }
        for j in (i + 1)..N {
            let factor = a[j][i] / a[i][i];
            b[j] -= factor * b[i];
            for k in i..N {
                a[j][k] -= factor * a[i][k];
            }
        }
    }
    let mut x = [0.0f64; N];
    for i in (0..N).rev() {
        let mut s = b[i];
        for j in (i + 1)..N {
            s -= x[j] * a[i][j];
        }
        x[i] = s / a[i][i];
    }
    Some(x)
}

#[derive(Copy, Clone)]
pub(crate) enum FluctMode {
    Dfa,
    RsRange,
}

/// SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1: detrended fluctuation analysis with
/// stride-2 cumulative sum, log-spaced taus from 5 to size/2.
pub fn sc_fluctanal_2_dfa_50_1_2_logi_prop_r1(x: &[f64]) -> f64 {
    sc_fluctanal_logi_prop(x, 2, FluctMode::Dfa)
}

/// SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1: rs-range fluctuation analysis
/// with stride-1 cumulative sum.
pub fn sc_fluctanal_2_rsrangefit_50_1_logi_prop_r1(x: &[f64]) -> f64 {
    sc_fluctanal_logi_prop(x, 1, FluctMode::RsRange)
}

fn sc_fluctanal_logi_prop(x: &[f64], lag: usize, mode: FluctMode) -> f64 {
    let size = x.len();
    if size < 4 || x.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let tau = match fluct_taus(size) {
        Ok(tau) => tau,
        Err(early) => return early,
    };
    let mut y_cs = Vec::new();
    if !strided_cumsum_into(x, lag, &mut y_cs) {
        return 0.0;
    }
    // Each tau is independent; parallelise so idle workers from the outer
    // catch22 par_iter can be picked up here for the heaviest feature.
    fluct_from_cumsum(&tau, &y_cs, mode, true)
}

/// Window lengths for the fluctuation features: up to 50 log-spaced values
/// from 5 to `size / 2`, duplicates removed. `Err` carries the value to
/// return when the series is too short to give at least 12 of them.
pub(crate) fn fluct_taus(size: usize) -> Result<Vec<usize>, f64> {
    // Use C integer division (size / 2) — not real division — to match the
    // canonical kernel exactly. With real division, the upper end of the
    // tau schedule rounds *up* one unit (e.g. n=5001 → tau[49] = 2501),
    // which gives n_buffer = 0 → F = NaN → NaN poisons every sserr slot
    // → first_min_ind sticks at 0 → wildly wrong result.
    let half_log = ((size / 2) as f64).ln();
    let low_log = 5.0_f64.ln();
    if !half_log.is_finite() || half_log <= low_log {
        return Err(0.0);
    }
    let n_tau_steps = 50usize;
    let tau_step = (half_log - low_log) / (n_tau_steps - 1) as f64;
    let mut tau: Vec<usize> = (0..n_tau_steps)
        .map(|i| (low_log + i as f64 * tau_step).exp().round() as usize)
        .collect();
    tau.dedup();
    if tau.len() < 12 {
        return Err(0.0);
    }
    Ok(tau)
}

/// Cumulative sum of every `lag`-th sample of `x`, written into `y_cs`.
/// Returns `false` if fewer than two samples remain.
pub(crate) fn strided_cumsum_into(x: &[f64], lag: usize, y_cs: &mut Vec<f64>) -> bool {
    let size_cs = x.len() / lag;
    if size_cs < 2 {
        return false;
    }
    y_cs.clear();
    y_cs.extend(
        x.iter()
            .step_by(lag)
            .take(size_cs)
            .scan(None, |acc: &mut Option<f64>, &v| {
                let next = match *acc {
                    None => v,
                    Some(prev) => prev + v,
                };
                *acc = Some(next);
                Some(next)
            }),
    );
    true
}

/// Fluctuation at window length `t`: split `y_cs` into whole windows, remove
/// a straight-line fit from each, and pool what is left.
fn fluct_at(y_cs: &[f64], t: usize, mode: FluctMode) -> f64 {
    let n_buffer = y_cs.len() / t;
    if n_buffer == 0 {
        return 0.0;
    }
    let tf = t as f64;
    let sum_x = tf * (tf + 1.0) / 2.0;
    let sum_x2 = tf * (tf + 1.0) * (2.0 * tf + 1.0) / 6.0;
    let denom = tf * sum_x2 - sum_x * sum_x;
    let denom_ok = denom != 0.0;

    let mut acc = 0.0;
    for chunk in y_cs.chunks_exact(t) {
        let (sum_xy, sum_y) = chunk
            .iter()
            .enumerate()
            .fold((0.0, 0.0), |(sum_xy, sum_y), (k, &kv)| {
                (sum_xy + (k + 1) as f64 * kv, sum_y + kv)
            });
        let (m, b) = if denom_ok {
            let m = (tf * sum_xy - sum_x * sum_y) / denom;
            let b = (sum_y * sum_x2 - sum_x * sum_xy) / denom;
            (m, b)
        } else {
            (0.0, 0.0)
        };
        let residuals = chunk
            .iter()
            .enumerate()
            .map(|(k, &kv)| kv - (m * (k + 1) as f64 + b));

        match mode {
            FluctMode::Dfa => {
                acc += residuals.fold(0.0, |s, r| s + r * r);
            }
            FluctMode::RsRange => {
                let (mn, mx) = residuals.fold((f64::INFINITY, f64::NEG_INFINITY), |(mn, mx), r| {
                    (if r < mn { r } else { mn }, if r > mx { r } else { mx })
                });
                let range = mx - mn;
                acc += range * range;
            }
        }
    }
    match mode {
        FluctMode::Dfa => (acc / (n_buffer as f64 * tf)).sqrt(),
        FluctMode::RsRange => (acc / n_buffer as f64).sqrt(),
    }
}

/// The scaling-regime search shared by both fluctuation features, given the
/// window lengths from [`fluct_taus`] and the cumulative sum to analyse.
/// `parallel` spreads the window lengths across rayon workers.
pub(crate) fn fluct_from_cumsum(
    tau: &[usize],
    y_cs: &[f64],
    mode: FluctMode,
    parallel: bool,
) -> f64 {
    let f_arr: Vec<f64> = if parallel {
        tau.par_iter().map(|&t| fluct_at(y_cs, t, mode)).collect()
    } else {
        tau.iter().map(|&t| fluct_at(y_cs, t, mode)).collect()
    };

    let log_tt: Vec<f64> = tau.iter().map(|&t| (t as f64).ln()).collect();
    let log_ff: Vec<f64> = f_arr.iter().map(|&v| v.ln()).collect();
    let ntt = tau.len();
    let min_points = 6usize;
    if ntt < 2 * min_points {
        return 0.0;
    }

    let fit_error = |xs: &[f64], ys: &[f64]| -> f64 {
        let (m, b) = linreg(xs, ys);
        xs.iter()
            .zip(ys)
            .fold(0.0, |sum_sq, (x, y)| {
                let r = x * m + b - y;
                sum_sq + r * r
            })
            .sqrt()
    };
    let sserr: Vec<f64> = (min_points..=ntt - min_points)
        .map(|i| {
            fit_error(&log_tt[..i], &log_ff[..i]) + fit_error(&log_tt[i - 1..], &log_ff[i - 1..])
        })
        .collect();

    let min_val = sserr
        .iter()
        .copied()
        .fold(f64::INFINITY, |a, b| if a < b { a } else { b });
    let first_min_ind = sserr
        .iter()
        .position(|&v| v == min_val)
        .map_or(0, |i| i + min_points - 1);
    (first_min_ind + 1) as f64 / ntt as f64
}

fn linreg(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let mut sumx = 0.0;
    let mut sumx2 = 0.0;
    let mut sumxy = 0.0;
    let mut sumy = 0.0;
    for (&xi, &yi) in x.iter().zip(y) {
        sumx += xi;
        sumx2 += xi * xi;
        sumxy += xi * yi;
        sumy += yi;
    }
    let denom = n * sumx2 - sumx * sumx;
    if denom == 0.0 {
        return (0.0, 0.0);
    }
    let m = (n * sumxy - sumx * sumy) / denom;
    let b = (sumy * sumx2 - sumx * sumxy) / denom;
    (m, b)
}

/// SP_Summaries_welch_rect_area_5_1: integrated power in the lowest fifth of
/// the Welch (rectangular-window, single-segment) spectrum, in angular units.
pub fn sp_summaries_welch_rect_area_5_1(x: &[f64]) -> f64 {
    let size = x.len();
    if size < 4 || x.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    match welch_rect_angular(x) {
        Some(sw) => welch_area_from(&sw, size),
        None => f64::NAN,
    }
}

/// [`sp_summaries_welch_rect_area_5_1`] given the spectrum of a series of
/// length `size`.
pub(crate) fn welch_area_from(sw: &[f64], size: usize) -> f64 {
    if sw.iter().any(|v| v.is_infinite()) {
        return 0.0;
    }
    let nfft = size.next_power_of_two();
    let dw = 2.0 * std::f64::consts::PI / nfft as f64;
    let limit = sw.len() / 5;
    sw[..limit].iter().sum::<f64>() * dw
}

/// SP_Summaries_welch_rect_centroid: angular frequency at which the cumulative
/// Welch (rectangular) power crosses 50%.
pub fn sp_summaries_welch_rect_centroid(x: &[f64]) -> f64 {
    let size = x.len();
    if size < 4 || x.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    match welch_rect_angular(x) {
        Some(sw) => welch_centroid_from(&sw, size),
        None => f64::NAN,
    }
}

/// [`sp_summaries_welch_rect_centroid`] given the spectrum of a series of
/// length `size`.
pub(crate) fn welch_centroid_from(sw: &[f64], size: usize) -> f64 {
    if sw.iter().any(|v| v.is_infinite()) {
        return 0.0;
    }
    let running = |acc: &mut f64, &v: &f64| {
        *acc += v;
        Some(*acc)
    };
    let total = sw.iter().scan(0.0, running).last().unwrap_or(0.0);
    let thresh = total * 0.5;
    let df = 1.0 / welch_nfft(size) as f64;
    sw.iter()
        .scan(0.0, running)
        .position(|cs| cs > thresh)
        .map_or(0.0, |i| 2.0 * std::f64::consts::PI * (i as f64 * df))
}

/// CO_Embed2_Dist_tau_d_expfit_meandiff: 2D phase-space embedding distances,
/// fit exponential, return mean absolute residual to histogram-normalised pdf.
pub fn co_embed2_dist_tau_d_expfit_meandiff(x: &[f64], first_zero: usize) -> f64 {
    let mut d = Vec::new();
    embed2_dist_with(x, first_zero, &mut d)
}

/// [`co_embed2_dist_tau_d_expfit_meandiff`] with the distance buffer `d`
/// supplied by the caller.
pub(crate) fn embed2_dist_with(x: &[f64], first_zero: usize, d: &mut Vec<f64>) -> f64 {
    let size = x.len();
    if size < 4 || x.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let mut tau = first_zero;
    let cap = (size as f64 / 10.0).floor() as usize;
    if tau as f64 > size as f64 / 10.0 {
        tau = cap;
    }
    if tau == 0 || size <= tau + 1 {
        return f64::NAN;
    }
    let m = size - tau - 1;
    if m < 2 {
        return f64::NAN;
    }
    d.clear();
    d.extend(x.windows(2).zip(x[tau..].windows(2)).take(m).map(|(a, b)| {
        let dx = a[1] - a[0];
        let dy = b[0] - b[1];
        (dx * dx + dy * dy).sqrt()
    }));
    if d.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let d = d.as_slice();

    // Exponential rate (mean of d).
    let l = dn_mean(d);

    // Auto-binned histogram (Scott's rule).
    let n_bins = num_bins_auto(d);
    if n_bins == 0 {
        return 0.0;
    }
    let (counts, edges) = histcounts_uniform(d, n_bins);
    let m_f = m as f64;

    let sum_abs = counts
        .iter()
        .zip(edges.windows(2))
        .fold(0.0, |sum_abs, (&count, edge)| {
            let center = (edge[0] + edge[1]) * 0.5;
            let mut expf = (-center / l).exp() / l;
            if expf < 0.0 {
                expf = 0.0;
            }
            let p = count as f64 / m_f;
            sum_abs + (p - expf).abs()
        });
    sum_abs / n_bins as f64
}

// ---------- helpers ----------

/// catch22-style quantile: linear interpolation with edge-clipping at 0.5/n
/// from each end (returns min/max if quant is in those bands). `sorted(i)`
/// is the `i`-th smallest of `size` values.
fn catch22_quantile(size: usize, sorted: impl Fn(usize) -> f64, quant: f64) -> f64 {
    if size == 0 {
        return f64::NAN;
    }
    let q = 0.5 / size as f64;
    if quant < q {
        return sorted(0);
    }
    if quant > 1.0 - q {
        return sorted(size - 1);
    }
    let quant_idx = size as f64 * quant - 0.5;
    let idx_left = quant_idx.floor() as usize;
    let idx_right = quant_idx.ceil() as usize;
    if idx_left == idx_right {
        return sorted(idx_left);
    }
    sorted(idx_left)
        + (quant_idx - idx_left as f64) * (sorted(idx_right) - sorted(idx_left))
            / (idx_right as f64 - idx_left as f64)
}

/// Edges of catch22's quantile coarse-graining into `num_groups`
/// equal-frequency bins: `num_groups + 1` thresholds, the lowest pulled down
/// by one so the minimum lands in the first bin.
pub(crate) fn coarsegrain_thresholds(
    size: usize,
    sorted: impl Fn(usize) -> f64,
    num_groups: usize,
) -> Vec<f64> {
    let mut th: Vec<f64> = (0..=num_groups)
        .map(|i| catch22_quantile(size, &sorted, i as f64 / num_groups as f64))
        .collect();
    th[0] -= 1.0;
    th
}

/// Coarse-grained label of `v`: `1..=num_groups`, or `0` if it falls in no
/// bin.
fn coarse_label(v: f64, th: &[f64]) -> usize {
    th.windows(2)
        .position(|edge| v > edge[0] && v <= edge[1])
        .map_or(0, |i| i + 1)
}

fn num_bins_auto(y: &[f64]) -> usize {
    let n = y.len();
    if n < 2 {
        return 0;
    }
    let s = dn_spread_std(y);
    if !s.is_finite() || s < 0.001 {
        return 0;
    }
    let (min, max) = match minmax(y) {
        Some(m) => m,
        None => return 0,
    };
    let bin_width = 3.5 * s / (n as f64).powf(1.0 / 3.0);
    if bin_width <= 0.0 {
        return 0;
    }
    ((max - min) / bin_width).ceil() as usize
}

/// Transform length the Welch features use for a series of `size` points.
fn welch_nfft(size: usize) -> usize {
    size.next_power_of_two().max(2)
}

/// One-sided angular-frequency Welch PSD (rectangular window, single segment,
/// zero-padded to next power of two). Returns `Sw = Pxx / (2π)`; bin `i` sits
/// at angular frequency `2π * i / nfft`. Matches catch22's
/// SP_Summaries_welch_rect.
fn welch_rect_angular(x: &[f64]) -> Option<Vec<f64>> {
    let size = x.len();
    if size < 2 {
        return None;
    }
    let nfft = welch_nfft(size);
    let mean = dn_mean(x);

    let mut buf: Vec<f64> = x.iter().map(|v| v - mean).collect();
    buf.resize(nfft, 0.0);
    FFT_PLANNER.with(|cell| -> Option<Vec<f64>> {
        let mut planner = cell.borrow_mut();
        let r2c = planner.plan_fft_forward(nfft);
        let mut spectrum = r2c.make_output_vec();
        r2c.process(&mut buf, &mut spectrum).ok()?;
        let mut sw = Vec::new();
        welch_sw_from_spectrum(&spectrum, size, &mut sw);
        Some(sw)
    })
}

/// Buffered twin of [`welch_rect_angular`]. Writes the spectrum of `x`, whose
/// mean is `mean`, into `sw`. Returns `false` if it could not be computed.
pub(crate) fn welch_rect_angular_into(
    fft: &mut FftScratch,
    x: &[f64],
    mean: f64,
    sw: &mut Vec<f64>,
) -> bool {
    let size = x.len();
    if size < 2 {
        return false;
    }
    match fft.forward(x, mean, welch_nfft(size)) {
        Some(spectrum) => {
            welch_sw_from_spectrum(spectrum, size, sw);
            true
        }
        None => false,
    }
}

/// Turns a one-sided FFT of a length-`size` series into `Sw`.
fn welch_sw_from_spectrum(spectrum: &[Complex<f64>], size: usize, sw: &mut Vec<f64>) {
    let nout = spectrum.len();
    let kmu = size as f64; // single rect window: k * |window|^2 = 1 * size
    let two_pi = 2.0 * std::f64::consts::PI;
    sw.clear();
    sw.extend(spectrum.iter().enumerate().map(|(i, s)| {
        let mut pxx = s.norm_sqr() / kmu;
        if i > 0 && i < nout - 1 {
            pxx *= 2.0;
        }
        pxx / two_pi
    }));
}

fn histcounts_uniform(y: &[f64], n_bins: usize) -> (Vec<usize>, Vec<f64>) {
    let (min, max) = minmax(y).unwrap_or((0.0, 0.0));
    let bin_step = (max - min) / n_bins as f64;
    let mut counts = vec![0usize; n_bins];
    for &v in y {
        if bin_step <= 0.0 {
            counts[0] += 1;
            continue;
        }
        let mut idx = ((v - min) / bin_step).floor() as isize;
        if idx < 0 {
            idx = 0;
        }
        let idx = (idx as usize).min(n_bins - 1);
        counts[idx] += 1;
    }
    let edges: Vec<f64> = (0..=n_bins).map(|i| i as f64 * bin_step + min).collect();
    (counts, edges)
}

fn minmax(x: &[f64]) -> Option<(f64, f64)> {
    let mut iter = x.iter().copied().filter(|v| v.is_finite());
    let first = iter.next()?;
    let mut min = first;
    let mut max = first;
    for v in iter {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
    }
    Some((min, max))
}

pub(crate) fn bin_index(v: f64, lo: f64, bin_width: f64, n_bins: usize) -> usize {
    let mut idx = ((v - lo) / bin_width).floor() as isize;
    if idx < 0 {
        idx = 0;
    }
    let idx = idx as usize;
    if idx >= n_bins {
        n_bins - 1
    } else {
        idx
    }
}

/// Biased autocorrelation via FFT: O(N log N), normalized so `acf[0] = 1`.
/// Returns acf[0..n] (length n).
pub fn autocorr_fft(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n < 2 {
        return vec![1.0; n.max(1)];
    }
    let mean = dn_mean(x);
    if !mean.is_finite() {
        return vec![0.0; n];
    }
    let out = fft_squared_magnitude_inverse(x, mean);
    let out = match out {
        Some(v) => v,
        None => return vec![0.0; n],
    };
    let denom = out[0];
    if denom == 0.0 || !denom.is_finite() {
        return vec![0.0; n];
    }
    out[..n].iter().map(|&v| v / denom).collect()
}

fn median_f64(v: &[f64]) -> f64 {
    let mut sorted: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }
}

#[cfg(test)]
mod ami_acf_tests {
    use super::*;

    /// xorshift64 + Box-Muller, the same generator the benches use.
    fn gauss(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut u = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| {
                let a = u().max(1e-300);
                let b = u();
                (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
            })
            .collect()
    }

    fn zscore(x: &[f64]) -> Vec<f64> {
        let m = dn_mean(x);
        let sd = dn_spread_std(x);
        x.iter().map(|v| (v - m) / sd).collect()
    }

    fn ar1(n: usize, phi: f64, seed: u64) -> Vec<f64> {
        let e = gauss(n, seed);
        let mut y = vec![0.0; n];
        for i in 1..n {
            y[i] = phi * y[i - 1] + e[i];
        }
        y
    }

    fn same(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    /// Runs both routes on `x`. Asserts they agree and reports whether the
    /// fast path produced the answer.
    fn check(label: &str, x: &[f64]) -> bool {
        let acf = autocorr_fft(x);
        let direct = in_automutualinfostats_40_gaussian_fmmi(x);
        let with_acf = in_automutualinfostats_40_gaussian_fmmi_with_acf(x, &acf);
        assert!(
            same(direct, with_acf),
            "{label}: direct = {direct}, with_acf = {with_acf}"
        );
        let (psum, psumsq) = ami_prefix_sums(x);
        match ami_fmmi_from_acf(x, &acf, &psum, &psumsq) {
            Some(fast) => {
                assert!(
                    same(direct, fast),
                    "{label}: direct = {direct}, fast = {fast}"
                );
                true
            }
            None => false,
        }
    }

    #[test]
    fn matches_direct_on_white_noise_and_uses_fast_path() {
        for &n in &[40usize, 79, 80, 81, 200, 1_000, 5_000, 50_000] {
            for seed in 1..=25u64 {
                let x = zscore(&gauss(n, seed * 31 + n as u64));
                assert!(
                    check(&format!("noise n={n} seed={seed}"), &x),
                    "fast path declined ordinary noise at n={n} seed={seed}"
                );
            }
        }
    }

    #[test]
    fn matches_direct_on_short_series() {
        for n in 2..40usize {
            for seed in 1..=10u64 {
                check(
                    &format!("short n={n} seed={seed}"),
                    &zscore(&gauss(n, seed + n as u64)),
                );
            }
        }
    }

    #[test]
    fn matches_direct_on_autocorrelated_series() {
        for &phi in &[0.3, 0.9, 0.99, 0.9999, -0.7] {
            for &n in &[100usize, 1_000, 20_000] {
                for seed in 1..=8u64 {
                    let x = zscore(&ar1(n, phi, seed));
                    check(&format!("ar1 phi={phi} n={n} seed={seed}"), &x);
                }
            }
        }
        // Random walks: correlations sit very close to 1.
        for seed in 1..=8u64 {
            let mut acc = 0.0;
            let walk: Vec<f64> = gauss(5_000, seed)
                .iter()
                .map(|e| {
                    acc += e;
                    acc
                })
                .collect();
            check(&format!("walk seed={seed}"), &zscore(&walk));
        }
    }

    #[test]
    fn matches_direct_on_periodic_and_tied_series() {
        for &period in &[2usize, 3, 4, 7, 10, 12, 25, 50, 100] {
            for &n in &[120usize, 1_000, 4_096] {
                let sine: Vec<f64> = (0..n)
                    .map(|i| (std::f64::consts::TAU * i as f64 / period as f64).sin())
                    .collect();
                check(&format!("sine p={period} n={n}"), &zscore(&sine));

                let square: Vec<f64> = (0..n)
                    .map(|i| {
                        if (i / period.max(1)) % 2 == 0 {
                            1.0
                        } else {
                            -1.0
                        }
                    })
                    .collect();
                check(&format!("square p={period} n={n}"), &zscore(&square));

                let saw: Vec<f64> = (0..n).map(|i| (i % period) as f64).collect();
                check(&format!("saw p={period} n={n}"), &zscore(&saw));

                let noisy: Vec<f64> = sine
                    .iter()
                    .zip(gauss(n, period as u64))
                    .map(|(s, e)| s + 0.05 * e)
                    .collect();
                check(&format!("noisy sine p={period} n={n}"), &zscore(&noisy));
            }
        }
        let ramp: Vec<f64> = (0..500).map(|i| i as f64).collect();
        check("ramp", &zscore(&ramp));
        let quad: Vec<f64> = (0..500).map(|i| (i * i) as f64).collect();
        check("quadratic", &zscore(&quad));
    }

    #[test]
    fn uncentred_and_degenerate_inputs_take_the_direct_route() {
        // A large offset breaks the round-off bound, so the fast path must
        // decline and the public function must still agree with the direct one.
        let shifted: Vec<f64> = gauss(2_000, 7).iter().map(|v| v + 1.0e6).collect();
        assert!(!check("offset 1e6", &shifted));

        let unit_offset: Vec<f64> = gauss(2_000, 8).iter().map(|v| v + 1.0).collect();
        assert!(!check("offset 1", &unit_offset));

        let constant = vec![3.0; 200];
        assert!(!check("constant", &constant));

        // An ACF that doesn't belong to the series is rejected by shape.
        let x = zscore(&gauss(300, 9));
        let direct = in_automutualinfostats_40_gaussian_fmmi(&x);
        let wrong_len = autocorr_fft(&x[..200]);
        assert!(same(
            direct,
            in_automutualinfostats_40_gaussian_fmmi_with_acf(&x, &wrong_len)
        ));
        let zeros = vec![0.0; 300];
        assert!(same(
            direct,
            in_automutualinfostats_40_gaussian_fmmi_with_acf(&x, &zeros)
        ));
    }

    #[test]
    fn near_ties_are_not_decided() {
        // Flat stretch: every comparison is an exact tie.
        assert_eq!(ami_first_min_checked(&[0.5, 0.5, 0.5, 0.5]), None);
        // A gap far below the round-off bound.
        assert_eq!(ami_first_min_checked(&[0.5, 0.5 - 1e-15, 0.6, 0.7]), None);
        // Non-finite values.
        assert_eq!(ami_first_min_checked(&[0.5, f64::NAN, 0.6]), None);
        assert_eq!(ami_first_min_checked(&[0.5, f64::INFINITY, 0.6]), None);
        // Clear minimum and clear absence of one.
        assert_eq!(ami_first_min_checked(&[0.5, 0.2, 0.6, 0.7]), Some(1));
        assert_eq!(ami_first_min_checked(&[0.1, 0.2, 0.3, 0.4]), Some(4));
    }
}
