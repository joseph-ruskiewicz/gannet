//! One-off: push `min_max_scale` out to n = 1e9 doubles for a head-to-
//! head against R's `(x - min(x)) / (max(x) - min(x))`.
//!
//! Memory: each row of the table allocates `n * 8` bytes for the input
//! plus another `n * 8` for the output. At n = 1e9 that's ~16 GB peak —
//! tight on a 16 GB machine, comfortable on 32 GB. The input is dropped
//! between rows so peak resident is single-row, not cumulative.
//!
//! Run with:
//!
//!   cargo run --release --example bench_minmax_huge

use gannet_stats::transforms::min_max_scale;
use std::time::Instant;

// xorshift64 — same RNG style as examples/bench.rs.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// Uniform in [0, 1).
    fn next_f64(&mut self) -> f64 {
        // Top 53 bits / 2^53.
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn make_vec(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push(rng.next_f64());
    }
    v
}

fn main() {
    println!("# gannet-stats — min_max_scale scaling study");
    println!("# pattern: SIMD finite_min_max + affine_into (one pass each)");
    println!();
    println!("{:>13} {:>10} {:>10}", "n", "ms", "ns/elem");

    let sizes: &[usize] = &[
        10_000,
        100_000,
        1_000_000,
        10_000_000,
        100_000_000,
        500_000_000,
        1_000_000_000,
    ];

    for &n in sizes {
        let v = make_vec(n, 0x1234_5678_9abc_def0);
        let t0 = Instant::now();
        let out = min_max_scale(&v);
        let elapsed = t0.elapsed();
        let ms = elapsed.as_secs_f64() * 1e3;
        let ns_per = ms * 1e6 / n as f64;
        println!("{:>13} {:>10.2} {:>10.2}", n, ms, ns_per);
        // Touch the output so LLVM doesn't elide the scale.
        std::hint::black_box(&out);
        drop(out);
        drop(v);
    }
}
