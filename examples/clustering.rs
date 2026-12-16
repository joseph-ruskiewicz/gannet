//! Time-series clustering: k-means (Euclidean, DTW, soft-DTW), k-Shape,
//! and k-medoids on synthetic series with known classes.
//!
//! Three shapes (a bump, one sine cycle, and a dip) are drawn at a
//! random position, slightly stretched, with noise. Each model is scored
//! against the true classes with the adjusted Rand index (1 is a perfect
//! match, 0 is chance). Then the silhouette picks `k` without looking at
//! the classes, a fitted model labels new series, and DBA averages one
//! class.
//!
//! Run with:
//!
//!   cargo run --release --example clustering

use gannet::models::clustering::{
    BarycenterOpts, adjusted_rand_index, dba, euclidean_barycenter, kmedoids_precomputed,
    silhouette_score,
};
use gannet::stats::{Metric, pairwise_distances};
use gannet::{KMeansOpts, KMedoidsOpts, KShapeOpts, kmeans, kmedoids, kshape};

/// xorshift64, mapped to [0, 1).
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `per` series of each of three shapes, length `len`. Returns the series
/// and their true classes.
fn shapes(per: usize, len: usize, rng: &mut Rng) -> (Vec<Vec<f64>>, Vec<usize>) {
    let pi = std::f64::consts::PI;
    let mut series = Vec::new();
    let mut classes = Vec::new();
    for class in 0..3 {
        for _ in 0..per {
            let start = len as f64 / 3.0 + (rng.uniform() - 0.5) * len as f64 / 4.0;
            let width = len as f64 / 3.0 * (1.0 + 0.2 * (rng.uniform() - 0.5));
            let s: Vec<f64> = (0..len)
                .map(|t| {
                    let u = (t as f64 - start) / width;
                    let shape = if (0.0..1.0).contains(&u) {
                        match class {
                            0 => (pi * u).sin(),
                            1 => (2.0 * pi * u).sin(),
                            _ => -(pi * u).sin(),
                        }
                    } else {
                        0.0
                    };
                    shape + 0.1 * (rng.uniform() - 0.5)
                })
                .collect();
            series.push(s);
            classes.push(class);
        }
    }
    (series, classes)
}

/// DTW with a Sakoe-Chiba radius of 12 steps, wide enough for the shifts above.
const DTW: Metric = Metric::Dtw { window: Some(12) };

fn main() {
    let mut rng = Rng(0x5EED);
    let (series, classes) = shapes(15, 60, &mut rng);
    println!("{} series of length 60, 3 true classes\n", series.len());

    // ── 1. k-means under three distances. ───────────────────────────
    //    Euclidean compares point by point, so shifted bumps look far
    //    apart. DTW lines them up first. Soft-DTW is a smooth DTW.
    println!("k-means, k = 3:");
    for (name, metric) in [
        ("euclidean", Metric::Euclidean),
        ("dtw, window 12", DTW),
        ("soft-dtw, gamma 0.1", Metric::SoftDtw { gamma: 0.1 }),
    ] {
        let fit = kmeans(
            &series,
            KMeansOpts::new(3)
                .with_metric(metric)
                .with_n_init(3)
                .with_seed(7),
        )
        .unwrap();
        let ari = adjusted_rand_index(&fit.labels, &classes).unwrap();
        println!(
            "  {:<20} ARI {:5.3}  inertia {:9.3}  iterations {:>2}  converged {}",
            name, ari, fit.inertia, fit.n_iter, fit.converged
        );
    }

    let fit = kmeans(
        &series,
        KMeansOpts::new(3)
            .with_metric(DTW)
            .with_n_init(3)
            .with_seed(7),
    )
    .unwrap();
    println!("  dtw labels: {:?}", fit.labels);

    // ── 2. k-Shape. Ignores shift, scale, and level. ────────────────
    //    Rescale and lift every series. k-Shape standardises them
    //    itself, so the answer doesn't change.
    let rescaled: Vec<Vec<f64>> = series
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let scale = 1.0 + (i % 4) as f64;
            let level = 10.0 * (i % 3) as f64;
            s.iter().map(|v| scale * v + level).collect()
        })
        .collect();
    let ks = kshape(&rescaled, KShapeOpts::new(3).with_n_init(3).with_seed(7)).unwrap();
    println!(
        "\nk-Shape on rescaled, lifted series: ARI {:.3}, inertia {:.3}",
        adjusted_rand_index(&ks.labels, &classes).unwrap(),
        ks.inertia
    );

    // ── 3. k-medoids: centres are real series. ──────────────────────
    let km = kmedoids(&series, KMedoidsOpts::new(3).with_metric(DTW)).unwrap();
    println!(
        "\nk-medoids (DTW, window 12): ARI {:.3}, medoids are series {:?}",
        adjusted_rand_index(&km.labels, &classes).unwrap(),
        km.medoid_indices
    );

    // ── 4. Choosing k with the silhouette. ──────────────────────────
    //    One distance matrix, reused for every k.
    let dist = pairwise_distances(&series, DTW).unwrap();
    println!("\nsilhouette by k (DTW, window 12):");
    for k in 2..=6 {
        let means = kmeans(
            &series,
            KMeansOpts::new(k)
                .with_metric(DTW)
                .with_n_init(3)
                .with_seed(7),
        )
        .unwrap();
        let medoids = kmedoids_precomputed(&dist, KMedoidsOpts::new(k)).unwrap();
        println!(
            "  k = {}: k-means {:.3}   k-medoids {:.3}",
            k,
            silhouette_score(&dist, &means.labels).unwrap(),
            silhouette_score(&dist, &medoids.labels).unwrap(),
        );
    }

    // ── 5. Labelling new series. ────────────────────────────────────
    let (fresh, fresh_classes) = shapes(2, 60, &mut rng);
    let predicted = fit.predict(&fresh).unwrap();
    println!("\npredict on 6 new series:");
    println!("  true classes  {fresh_classes:?}");
    println!("  predicted     {predicted:?}");

    // ── 6. Unequal lengths under DTW. ───────────────────────────────
    let ragged: Vec<Vec<f64>> = series
        .iter()
        .enumerate()
        .map(|(i, s)| s[..60 - 2 * (i % 5)].to_vec())
        .collect();
    let rag = kmeans(
        &ragged,
        KMeansOpts::new(3)
            .with_metric(Metric::dtw())
            .with_n_init(3)
            .with_seed(7),
    )
    .unwrap();
    let lens: Vec<usize> = rag.centroids.iter().map(|c| c.len()).collect();
    println!(
        "\nk-means (DTW) on lengths 52 to 60: ARI {:.3}, centroid lengths {:?}",
        adjusted_rand_index(&rag.labels, &classes).unwrap(),
        lens
    );

    // ── 7. Averaging one class: DBA against the pointwise mean. ─────
    let bumps: Vec<&Vec<f64>> = series
        .iter()
        .zip(&classes)
        .filter(|&(_, &c)| c == 0)
        .map(|(s, _)| s)
        .collect();
    let mean = euclidean_barycenter(&bumps).unwrap();
    let center = dba(&bumps, BarycenterOpts::new().with_window(Some(10))).unwrap();
    let peak = |v: &[f64]| v.iter().cloned().fold(f64::MIN, f64::max);
    println!("\naveraging the 15 bump series:");
    println!("  pointwise mean peak {:.3}", peak(&mean));
    println!("  DBA peak            {:.3}", peak(&center));
}
