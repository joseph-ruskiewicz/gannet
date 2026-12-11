//! Elastic distances between time series: Euclidean, DTW, soft-DTW,
//! the shape-based distance (SBD), and the LB_Keogh lower bound.
//!
//! One bump shape is shifted, stretched, and rescaled, and each distance
//! is asked how far the copies are from the original. Euclidean sees a
//! gap whenever the bump moves. DTW forgives shifts and stretches. SBD
//! forgives shifts and scale but not stretching.
//!
//! Run with:
//!
//!   cargo run --release --example distances

use gannet::stats::{
    dtw, dtw_path, dtw_with_window, euclidean, lb_keogh, pairwise_distances, sbd, sbd_with_shift,
    soft_dtw, soft_dtw_divergence, Metric,
};

/// A smooth bump of the given width and height, starting at `at`, on a
/// flat baseline of length `n`.
fn bump(n: usize, at: usize, width: usize, height: f64) -> Vec<f64> {
    (0..n)
        .map(|t| {
            if t >= at && t < at + width {
                let u = (t - at) as f64 / width as f64;
                height * (std::f64::consts::PI * u).sin()
            } else {
                0.0
            }
        })
        .collect()
}

fn main() {
    let n = 60;
    let original = bump(n, 20, 12, 1.0);
    let shifted = bump(n, 26, 12, 1.0);
    let stretched = bump(n, 20, 18, 1.0);
    let scaled = bump(n, 26, 12, 3.0);

    // ── 1. One shape, three copies, four distances. ─────────────────
    println!("distance from the original bump to:");
    println!(
        "  {:<22} {:>9} {:>9} {:>14} {:>9}",
        "", "euclidean", "dtw", "dtw (window 3)", "sbd"
    );
    for (name, other) in [
        ("shifted by 6", &shifted),
        ("stretched to width 18", &stretched),
        ("shifted, 3x as tall", &scaled),
    ] {
        println!(
            "  {:<22} {:>9.3} {:>9.3} {:>14.3} {:>9.3}",
            name,
            euclidean(&original, other).unwrap(),
            dtw(&original, other).unwrap(),
            dtw_with_window(&original, other, Some(3)).unwrap(),
            sbd(&original, other).unwrap(),
        );
    }

    // ── 2. The DTW alignment. ───────────────────────────────────────
    //    Each pair (i, j) matches x[i] with y[j]. A run of pairs with
    //    the same i is one point of x stretched over several of y.
    let x = [0.0, 1.0, 3.0, 1.0, 0.0];
    let y = [0.0, 0.0, 1.0, 3.0, 3.0, 1.0, 0.0];
    let (d, path) = dtw_path(&x, &y, None).unwrap();
    println!("\ndtw_path of {x:?}\n      and {y:?}");
    println!("  distance {d:.3}, path {path:?}");

    // ── 3. A window on series of different lengths. ─────────────────
    //    The radius is widened to the length difference (2 here), so
    //    Some(0) still finds an alignment.
    let narrow = dtw_with_window(&x, &y, Some(0)).unwrap();
    println!("  dtw_with_window(.., Some(0)) on lengths 5 and 7: {narrow:.3}");

    // ── 4. SBD and the shift that lines the series up. ──────────────
    let (d, shift) = sbd_with_shift(&original, &scaled).unwrap();
    println!("\nsbd_with_shift(original, shifted and scaled): distance {d:.2e}, shift {shift}");
    println!(
        "  (move the second series {} steps left to line it up)",
        -shift
    );

    // SBD does not remove a level. Lifting a series by a constant
    // changes the distance, so standardise first when level is noise.
    let lifted: Vec<f64> = original.iter().map(|v| v + 5.0).collect();
    println!(
        "  sbd(original, original + 5) = {:.3}",
        sbd(&original, &lifted).unwrap()
    );

    // ── 5. Soft-DTW: smooth, unrooted, can be negative. ─────────────
    let hard = dtw(&original, &shifted).unwrap().powi(2);
    println!("\nsoft-DTW of original vs shifted (DTW squared = {hard:.4}):");
    for gamma in [1.0, 0.1, 0.01, 0.001] {
        println!(
            "  gamma {:<6} soft_dtw {:>9.4}  divergence {:>7.4}  self {:>9.4}",
            gamma,
            soft_dtw(&original, &shifted, gamma).unwrap(),
            soft_dtw_divergence(&original, &shifted, gamma).unwrap(),
            soft_dtw(&original, &original, gamma).unwrap(),
        );
    }

    // ── 6. LB_Keogh never exceeds windowed DTW. ─────────────────────
    println!("\nlb_keogh vs dtw_with_window, original vs shifted:");
    for w in [0, 2, 6, 10] {
        println!(
            "  window {:>2}: bound {:.3} <= dtw {:.3}",
            w,
            lb_keogh(&original, &shifted, w).unwrap(),
            dtw_with_window(&original, &shifted, Some(w)).unwrap(),
        );
    }

    // ── 7. A pairwise matrix. ───────────────────────────────────────
    let series = vec![original.clone(), shifted, stretched, scaled];
    let m = pairwise_distances(&series, Metric::Dtw { window: Some(10) }).unwrap();
    println!("\npairwise DTW (window 10):");
    for row in &m {
        let cells: Vec<String> = row.iter().map(|v| format!("{v:6.3}")).collect();
        println!("  {}", cells.join(" "));
    }
}
