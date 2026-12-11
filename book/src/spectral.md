# Spectral estimates

A power spectral density (PSD) shows how the variance of a series is
spread across frequencies. A seasonal series has a peak at
`1 / period`. These functions live in `gannet::stats` and need the
`spectral` Cargo feature, which is on by default and pulls in
`realfft`.

Conventions follow `scipy.signal`: one-sided spectra and density
scaling, so the PSD integrates to the variance of the series.

## Periodogram

```rust,no_run
use gannet::stats::periodogram;

let psd = periodogram(&y, 1.0);   // fs = 1: cycles per observation
if let Some((freq, _power)) = psd.peak() {
    println!("strongest cycle: every {:.1} observations", 1.0 / freq);
}
```

`periodogram(y, fs)` removes the mean and runs one FFT. It returns a
`Psd` with `freqs` and `power`, each `n / 2 + 1` long. The second
argument is the sampling rate. With `1.0`, frequencies are in cycles
per observation. With monthly data and `12.0`, they're in cycles per
year.

`Psd::peak` returns the frequency and power of the largest bin,
skipping zero frequency.

The periodogram has the finest frequency resolution you can get, and
it's noisy. More data doesn't calm it down.

## Welch's method

```rust,no_run
use gannet::stats::{welch, Detrend, WelchOpts, Window};

let psd = welch(&y, WelchOpts::new(128));

let psd = welch(
    &y,
    WelchOpts::new(120)
        .with_fs(12.0)
        .with_noverlap(Some(60))
        .with_window(Window::Hamming)
        .with_detrend(Detrend::Linear),
);
```

`welch` cuts the series into overlapping segments, tapers each one,
takes its periodogram, and averages. The result has `nperseg / 2 + 1`
bins. Longer segments separate nearby frequencies better. Shorter ones
leave more segments to average, which gives a steadier curve.

| Option | Default | Meaning |
| --- | --- | --- |
| `fs` | `1.0` | Sampling rate. |
| `nperseg` | `256` | Points per segment, capped at the series length. |
| `noverlap` | `None` | Points shared by neighbours. `None` is half a segment. |
| `window` | `Hann` | `Boxcar`, `Hann`, `Hamming`, or `Blackman`. |
| `detrend` | `Constant` | `None`, `Constant` (subtract the mean), or `Linear`. |

The defaults are `scipy.signal.welch`'s, and the output matches it.
For a series with a trend, use `Detrend::Linear` or difference it
first. A trend otherwise piles power into the lowest bins and hides
everything else.

`welch` panics if `nperseg` is zero or `noverlap` isn't smaller than
`nperseg`.

## FFT helpers

```rust,no_run
use gannet::stats::{irfft, rfft, rfftfreq};

let spec = rfft(&y);                  // n / 2 + 1 complex bins
let freqs = rfftfreq(y.len(), 1.0);   // frequency of each bin
let back = irfft(&spec, y.len());     // round trip
```

These mirror NumPy's `rfft`, `rfftfreq`, and `irfft`. `rfft` returns
only the non-negative frequencies, since the rest of a real series'
spectrum is their mirror image. The bins are `Complex<f64>`, which
`gannet::stats` re-exports. `irfft` needs the original length because
an even and an odd length share a bin count.

`Window::weights(n)` returns the taper weights if you want to build
your own estimate.

### Lengths and speed

`rfft` takes any length. How long it runs depends on the factors of
the length:

- An even length whose prime factors are 2, 3, and 5 is fastest. A
  power of two has no edge here: a million points takes as long as
  2²⁰.
- An odd length costs two to three times as much as an even one of
  about the same size, because it can't use the half-length shortcut
  below.
- A length with a large prime factor is slowest. A prime near a
  million takes about eight times as long as a million.

If you can choose the length, drop or pad a few points to reach an
even one with small factors.

A real series of even length `n` is transformed as `n / 2` complex
numbers, which halves the work. The transform is mixed-radix, with
butterflies for factors of 4, 3, and 5 and a general one for other
odd primes. When a prime factor is large it switches to Bluestein's
algorithm, which rewrites the transform as a convolution of a longer
length with small factors.

The first call at a length builds its tables of sines and cosines.
That costs about half as much as the transform itself. The tables for
the last eight lengths are kept and shared between threads, so repeat
calls skip that step. Lengths above 2²² points aren't kept. `welch`
looks up its tables once and reuses them for every segment.

On aarch64 the butterflies use NEON. On x86_64 the transforms run on
`realfft`, which has AVX kernels. Other targets use plain Rust.
