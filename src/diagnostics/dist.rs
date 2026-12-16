//! Tail probabilities of the reference distributions the tests use.

/// `P[X > x]` for `X ∼ χ²(df)`: the regularized upper incomplete gamma
/// function `Q(df / 2, x / 2)`.
pub(crate) fn chi2_sf(x: f64, df: f64) -> f64 {
    if x.is_nan() || df <= 0.0 || df.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 1.0;
    }
    if x.is_infinite() {
        return 0.0;
    }
    let (a, x) = (df / 2.0, x / 2.0);
    let log_scale = a * x.ln() - x - ln_gamma(a);
    if x < a + 1.0 {
        // Series for the lower tail P(a, x); Q = 1 − P.
        let mut term = 1.0 / a;
        let mut sum = term;
        let mut denom = a;
        for _ in 0..1000 {
            denom += 1.0;
            term *= x / denom;
            sum += term;
            if term.abs() < sum.abs() * 1e-16 {
                break;
            }
        }
        1.0 - sum * log_scale.exp()
    } else {
        // Continued fraction for Q(a, x), by the modified Lentz method.
        const TINY: f64 = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..1000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        h * log_scale.exp()
    }
}

/// `ln Γ(x)` for `x > 0`, by the Lanczos approximation (g = 7, n = 9).
pub(crate) fn ln_gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const COEF: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let x = x - 1.0;
    let mut sum = COEF[0];
    for (i, c) in COEF.iter().enumerate().skip(1) {
        sum += c / (x + i as f64);
    }
    let t = x + G + 0.5;
    0.5 * std::f64::consts::TAU.ln() + (x + 0.5) * t.ln() - t + sum.ln()
}

/// `P[X > f]` for `X ∼ F(d1, d2)`.
pub(crate) fn f_sf(f: f64, d1: f64, d2: f64) -> f64 {
    if f.is_nan() || d1 <= 0.0 || d1.is_nan() || d2 <= 0.0 || d2.is_nan() {
        return f64::NAN;
    }
    if f <= 0.0 {
        return 1.0;
    }
    if f.is_infinite() {
        return 0.0;
    }
    beta_inc(d2 / (d2 + d1 * f), d2 / 2.0, d1 / 2.0)
}

/// Regularized incomplete beta function `I_x(a, b)`, by its continued
/// fraction (modified Lentz method).
fn beta_inc(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let front =
        (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    // The fraction converges fast on one side of the mode; use the
    // symmetry I_x(a, b) = 1 − I_{1−x}(b, a) on the other.
    if x < (a + 1.0) / (a + b + 2.0) {
        front * beta_cf(x, a, b) / a
    } else {
        1.0 - front * beta_cf(1.0 - x, b, a) / b
    }
}

fn beta_cf(x: f64, a: f64, b: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..500 {
        let m = m as f64;
        let m2 = 2.0 * m;
        for numerator in [
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ] {
            d = 1.0 + numerator * d;
            if d.abs() < TINY {
                d = TINY;
            }
            c = 1.0 + numerator / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            h *= d * c;
        }
        if (d * c - 1.0).abs() < 1e-16 {
            break;
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f_sf_matches_scipy() {
        // `scipy.stats.f.sf(x, d1, d2)`.
        for (x, d1, d2, want) in F_REF {
            let got = f_sf(x, d1, d2);
            assert!(
                (got - want).abs() <= 1e-12 * want.max(1e-3),
                "{x} {d1} {d2}: {got} vs {want}"
            );
        }
        assert_eq!(f_sf(0.0, 2.0, 5.0), 1.0);
        assert_eq!(f_sf(f64::INFINITY, 2.0, 5.0), 0.0);
        assert!(f_sf(f64::NAN, 2.0, 5.0).is_nan());
    }

    const F_REF: [(f64, f64, f64, f64); 9] = [
        (0.5, 1.0, 10.0, 0.4956475043831199),
        (3.2, 2.0, 30.0, 0.05499181655615369),
        (1.0, 5.0, 5.0, 0.5000000000000002),
        (10.0, 3.0, 100.0, 8.001257542330507e-06),
        (0.01, 4.0, 8.0, 0.9997549350684933),
        (25.0, 1.0, 3.0, 0.015392438073302294),
        (2.5, 12.0, 140.0, 0.005296396188976305),
        (60.0, 6.0, 200.0, 4.140899877402495e-42),
        (1.7, 40.0, 7.0, 0.23857154616997653),
    ];
}
