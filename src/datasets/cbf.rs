//! The Cylinder-Bell-Funnel generator.

/// Series with a class label each.
#[derive(Debug, Clone, PartialEq)]
pub struct LabeledDataset {
    /// The series, grouped by class.
    pub x: Vec<Vec<f64>>,
    /// The class of each series, an index into `class_names`.
    pub y: Vec<usize>,
    /// The name of each class.
    pub class_names: Vec<&'static str>,
}

/// The length of every Cylinder-Bell-Funnel series.
const LEN: usize = 128;

/// SplitMix64, so a seed gives the same series on every platform.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    /// Uniform in `(0, 1]`.
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) + 1) as f64 / (1u64 << 53) as f64
    }

    /// A whole number in `low..=high`.
    fn between(&mut self, low: usize, high: usize) -> usize {
        low + (self.next_u64() % (high - low + 1) as u64) as usize
    }

    /// Standard normal, by Box-Muller.
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// The Cylinder-Bell-Funnel set (Saito, 1994): `n_per_class` series of
/// each of three shapes, 128 points long, repeatable from `seed`.
///
/// Each series is noise with one raised stretch. The stretch starts at a
/// random point `a` in `16..=32`, runs for `32..=96` points to `b`, and
/// has height `6 + η`:
///
/// - a **cylinder** holds that height from `a` to `b`,
/// - a **bell** ramps up to it from `a` to `b`,
/// - a **funnel** starts at it and ramps down from `a` to `b`.
///
/// `η` and the noise at every point are standard normal. The classes are
/// 0, 1 and 2 in that order, and the series come grouped by class.
///
/// ```
/// let d = gannet::datasets::cbf(20, 0);
/// assert_eq!(d.x.len(), 60);
/// assert_eq!(d.x[0].len(), 128);
/// assert_eq!(d.class_names[d.y[59]], "funnel");
/// ```
pub fn cbf(n_per_class: usize, seed: u64) -> LabeledDataset {
    let mut rng = Rng(seed);
    let mut x = Vec::with_capacity(3 * n_per_class);
    let mut y = Vec::with_capacity(3 * n_per_class);
    for class in 0..3 {
        for _ in 0..n_per_class {
            let a = rng.between(16, 32);
            let b = a + rng.between(32, 96);
            let height = 6.0 + rng.normal();
            let series = (0..LEN)
                .map(|t| {
                    let along = (t as f64 - a as f64) / (b - a) as f64;
                    let shape = if !(a..=b).contains(&t) {
                        0.0
                    } else {
                        match class {
                            0 => 1.0,
                            1 => along,
                            _ => 1.0 - along,
                        }
                    };
                    height * shape + rng.normal()
                })
                .collect();
            x.push(series);
            y.push(class);
        }
    }
    LabeledDataset {
        x,
        y,
        class_names: vec!["cylinder", "bell", "funnel"],
    }
}
