//! Time-series clustering: k-means (Euclidean, DTW, soft-DTW), k-Shape,
//! and k-medoids on synthetic series with known classes.
//!
//! The Cylinder–Bell–Funnel generator draws five signals per shape.
//! Each model is scored
//! against the true classes with the adjusted Rand index (1 is a perfect
//! match, 0 is chance). Then the silhouette picks `k` without looking at
//! the classes, a fitted model labels new series, and DBA averages one
//! class.
//!
//! Run with:
//!
//!   cargo run --release --features datasets --example clustering

use gannet::models::clustering::{
    BarycenterOpts, adjusted_rand_index, dba, euclidean_barycenter, kmedoids_precomputed,
    silhouette_score,
};
use gannet::stats::{Metric, pairwise_distances};
use gannet::{KMeansOpts, KMedoidsOpts, KShapeOpts, kmeans, kmedoids, kshape};

/// DTW with a Sakoe-Chiba radius of 12 samples.
const DTW: Metric = Metric::Dtw { window: Some(12) };

fn main() {
    let data = gannet::datasets::cbf(5, 13);
    let (series, classes) = (data.x, data.y);
    println!(
        "{} series of length {}, 3 true classes\n",
        series.len(),
        series[0].len()
    );

    // ── 1. k-means under three distances. ───────────────────────────
    //    Euclidean compares point by point, so shifted signals look far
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
    let km = kmedoids(&series, KMedoidsOpts::new(3)).unwrap();
    println!(
        "\nk-medoids (DTW): ARI {:.3}",
        adjusted_rand_index(&km.labels, &classes).unwrap()
    );
    for (group, &medoid) in km.medoid_indices.iter().enumerate() {
        let members: Vec<_> = km
            .labels
            .iter()
            .enumerate()
            .filter(|&(_, &label)| label == group)
            .map(|(i, _)| format!("S{:02} ({})", i + 1, data.class_names[classes[i]]))
            .collect();
        println!(
            "  Cluster {group}, medoid S{:02}: {}",
            medoid + 1,
            members.join(", ")
        );
    }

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
    let unseen = gannet::datasets::cbf(2, 42);
    let (fresh, fresh_classes) = (unseen.x, unseen.y);
    let predicted = fit.predict(&fresh).unwrap();
    println!("\npredict on 6 new series:");
    println!("  true classes  {fresh_classes:?}");
    println!("  predicted     {predicted:?}");

    // ── 6. Unequal lengths under DTW. ───────────────────────────────
    let ragged: Vec<Vec<f64>> = series
        .iter()
        .enumerate()
        .map(|(i, s)| s[..s.len() - 2 * (i % 5)].to_vec())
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
        "\nk-means (DTW) on lengths 120 to 128: ARI {:.3}, centroid lengths {:?}",
        adjusted_rand_index(&rag.labels, &classes).unwrap(),
        lens
    );

    // ── 7. Averaging one class: DBA against the pointwise mean. ─────
    let cylinders: Vec<&Vec<f64>> = series
        .iter()
        .zip(&classes)
        .filter(|&(_, &c)| c == 0)
        .map(|(s, _)| s)
        .collect();
    let mean = euclidean_barycenter(&cylinders).unwrap();
    let center = dba(&cylinders, BarycenterOpts::new().with_window(Some(10))).unwrap();
    let peak = |v: &[f64]| v.iter().cloned().fold(f64::MIN, f64::max);
    println!("\naveraging the 5 cylinder series:");
    println!("  pointwise mean peak {:.3}", peak(&mean));
    println!("  DBA peak            {:.3}", peak(&center));
}
