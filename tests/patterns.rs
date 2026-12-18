#![cfg(feature = "models")]
use gannet::models::patterns::{MiniRocket, matrix_profile};

#[test]
fn profile_matches_direct_distances() {
    let y: Vec<f64> = (0..80).map(|i| ((i * i) as f64).sin()).collect();
    for w in [3, 8, 17] {
        let p = matrix_profile(&y, w).unwrap();
        let z: Vec<Vec<f64>> = y
            .windows(w)
            .map(|x| {
                let m = x.iter().sum::<f64>() / w as f64;
                let s = (x.iter().map(|a| (a - m).powi(2)).sum::<f64>() / w as f64).sqrt();
                x.iter().map(|a| (a - m) / s).collect()
            })
            .collect();
        for (i, a) in z.iter().enumerate() {
            let cost = |b: &Vec<f64>| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    .sqrt()
            };
            let d = z
                .iter()
                .enumerate()
                .filter(|(j, _)| i.abs_diff(*j) > w.div_ceil(4))
                .map(|(_, b)| cost(b))
                .fold(f64::INFINITY, f64::min);
            assert!((d - p.distances[i]).abs() < 1e-8);
            assert!((d - cost(&z[p.indices[i]])).abs() < 1e-8);
        }
    }
    assert!(matrix_profile(&[0.; 5], 4).is_err());
    assert!(matrix_profile(&[f64::NAN; 12], 3).is_err());
    assert_eq!(matrix_profile(&[1.; 12], 4).unwrap().distances, vec![0.; 9]);
}

#[test]
fn minirocket_training_is_repeatable() {
    let x = vec![vec![0.; 32], (0..32).map(|i| (i as f64).sin()).collect()];
    let model = MiniRocket::fit(&x, 500, 42).unwrap();
    let features = model.transform(&x).unwrap();
    assert_eq!(features[0].len(), 420);
    assert_ne!(features[0], features[1]);
    assert_eq!(
        features,
        MiniRocket::fit(&x, 500, 42).unwrap().transform(&x).unwrap()
    );
    assert!(features.iter().flatten().all(|v| (0.0..=1.).contains(v)));
    assert!(model.transform(&[vec![1.; 9]]).is_err());
    assert!(MiniRocket::fit(&x, 83, 0).is_err());
}

#[test]
fn profile_is_offset_invariant_and_has_exact_repeats() {
    let x: Vec<_> = (0..130).map(|i| ((i * i + 5 * i) % 37) as f64).collect();
    let shifted: Vec<_> = x.iter().map(|v| v + 1e12).collect();
    let p = matrix_profile(&x[..34], 9).unwrap();
    let q = matrix_profile(&shifted[..34], 9).unwrap();
    assert!(
        p.distances
            .iter()
            .zip(q.distances)
            .all(|(a, b)| (a - b).abs() < 1e-10)
    );
    assert!(
        matrix_profile(&x, 9)
            .unwrap()
            .distances
            .iter()
            .all(|v| *v == 0.)
    );
}

#[test]
fn minirocket_first_dilation_matches_explicit_filters() {
    let x = vec![vec![0., 2., 1., 8., 0., -1., -2., 4., 1., 6., 3.]];
    let m = MiniRocket::fit(&x, 84, 1).unwrap();
    let features = m.transform(&x).unwrap();
    let mut idx = 0;
    for a in 0..7 {
        for b in a + 1..8 {
            for c in b + 1..9 {
                let conv: Vec<f64> = (0usize..11)
                    .map(|i| {
                        (0..9)
                            .map(|tap| {
                                let v = (i + tap)
                                    .checked_sub(4usize)
                                    .and_then(|k| x[0].get(k))
                                    .copied()
                                    .unwrap_or(0.);
                                v * if [a, b, c].contains(&tap) { 2. } else { -1. }
                            })
                            .sum()
                    })
                    .collect();
                let mut sorted = conv.clone();
                sorted.sort_by(f64::total_cmp);
                let position = ((idx + 1) as f64 * 1.618033988749895).fract() * 10.;
                let threshold = sorted[position.floor() as usize];
                let valid = if idx % 2 == 0 { &conv[..] } else { &conv[4..7] };
                let ppv =
                    valid.iter().filter(|v| **v > threshold).count() as f64 / valid.len() as f64;
                assert_eq!(features[0][idx], ppv);
                idx += 1;
            }
        }
    }
}
