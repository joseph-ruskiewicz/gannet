//! Small dense linear algebra shared across the crate.
//!
//! Matrices are flat, row-major slices. These routines are sized for
//! the systems time-series code meets (a handful to a few dozen
//! unknowns), not for general numerical work.

/// Dot product, summed in eight lanes.
///
/// Rust won't reorder a floating-point sum on its own, so a plain
/// `zip().map().sum()` runs one add at a time. Eight independent
/// partial sums let the compiler use SIMD and also round a little
/// better than a single running total. The result can differ from the
/// sequential sum in the last bits.
#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0f64; 8];
    let (ca, a_tail) = a.as_chunks::<8>();
    let (cb, b_tail) = b.as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut tail = 0.0;
    for (x, y) in a_tail.iter().zip(b_tail) {
        tail += x * y;
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

/// `Σ f(a[i], b[i])`, summed in eight lanes like [`dot`].
#[inline]
pub(crate) fn sum_map2(a: &[f64], b: &[f64], f: impl Fn(f64, f64) -> f64) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0f64; 8];
    let (ca, a_tail) = a.as_chunks::<8>();
    let (cb, b_tail) = b.as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += f(x[i], y[i]);
        }
    }
    let mut tail = 0.0;
    for (&x, &y) in a_tail.iter().zip(b_tail) {
        tail += f(x, y);
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

/// `Σ f(a[i], b[i], c[i])`, summed in eight lanes like [`dot`].
#[inline]
pub(crate) fn sum_map3(a: &[f64], b: &[f64], c: &[f64], f: impl Fn(f64, f64, f64) -> f64) -> f64 {
    let n = a.len().min(b.len()).min(c.len());
    let (a, b, c) = (&a[..n], &b[..n], &c[..n]);
    let mut acc = [0.0f64; 8];
    let whole = n - n % 8;
    for start in (0..whole).step_by(8) {
        let (x, y, z) = (
            &a[start..start + 8],
            &b[start..start + 8],
            &c[start..start + 8],
        );
        for i in 0..8 {
            acc[i] += f(x[i], y[i], z[i]);
        }
    }
    let mut tail = 0.0;
    for i in whole..n {
        tail += f(a[i], b[i], c[i]);
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

/// `Σ f(a[i])`, summed in eight lanes like [`dot`].
#[inline]
pub(crate) fn sum_map(a: &[f64], f: impl Fn(f64) -> f64) -> f64 {
    let mut acc = [0.0f64; 8];
    let (chunks, rest) = a.as_chunks::<8>();
    for x in chunks {
        for i in 0..8 {
            acc[i] += f(x[i]);
        }
    }
    let mut tail = 0.0;
    for &x in rest {
        tail += f(x);
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

/// Relative pivot tolerance for callers that want a nearly singular
/// matrix rejected: a Cholesky pivot must exceed this fraction of the
/// largest diagonal entry.
pub(crate) const PIVOT_TOL: f64 = 1e-13;

/// Lower-triangular `L` with `a = L·L'`, for a symmetric `n × n` matrix.
///
/// `None` if `a` isn't positive definite: a pivot is not above
/// `rel_tol` times the largest diagonal entry. Pass [`PIVOT_TOL`] to
/// reject matrices that are singular to working precision, or `0.0` to
/// accept any strictly positive pivot.
pub(crate) fn cholesky(a: &[f64], n: usize, rel_tol: f64) -> Option<Vec<f64>> {
    let scale = (0..n).map(|i| a[i * n + i]).fold(0.0, f64::max);
    // Written as `!(x > y)` so a NaN fails the check too.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if scale <= 0.0 || scale.is_nan() {
        return None;
    }
    let floor = scale * rel_tol;
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                #[allow(clippy::neg_cmp_op_on_partial_ord)]
                if !(s > floor) || !s.is_finite() {
                    return None;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// Inverse of a symmetric positive-definite `n × n` matrix by Cholesky.
/// `None` under the same conditions as [`cholesky`].
pub(crate) fn invert_spd(a: &[f64], n: usize, rel_tol: f64) -> Option<Vec<f64>> {
    let l = cholesky(a, n, rel_tol)?;
    // Solve L·L'·X = I one column at a time.
    let mut inv = vec![0.0; n * n];
    let mut col = vec![0.0; n];
    for c in 0..n {
        for i in 0..n {
            let mut s = if i == c { 1.0 } else { 0.0 };
            for k in 0..i {
                s -= l[i * n + k] * col[k];
            }
            col[i] = s / l[i * n + i];
        }
        for i in (0..n).rev() {
            let mut s = col[i];
            for k in i + 1..n {
                s -= l[k * n + i] * col[k];
            }
            col[i] = s / l[i * n + i];
        }
        for i in 0..n {
            inv[i * n + c] = col[i];
        }
    }
    Some(inv)
}

/// Solve `L·X = B` for the matrix `X`, with `L` lower triangular.
pub(crate) fn solve_lower(l: &[f64], b: &[f64], p: usize) -> Vec<f64> {
    let mut x = vec![0.0; p * p];
    for col in 0..p {
        for i in 0..p {
            let mut s = b[i * p + col];
            for r in 0..i {
                s -= l[i * p + r] * x[r * p + col];
            }
            x[i * p + col] = s / l[i * p + i];
        }
    }
    x
}

/// Solve `L'·x = v` for the vector `x`, with `L` lower triangular.
pub(crate) fn solve_upper_transposed(l: &[f64], v: &[f64], p: usize) -> Vec<f64> {
    let mut x = vec![0.0; p];
    for i in (0..p).rev() {
        let mut s = v[i];
        for r in i + 1..p {
            s -= l[r * p + i] * x[r];
        }
        x[i] = s / l[i * p + i];
    }
    x
}

/// Solve an `n x n` linear system `mat * x = rhs` via Gaussian elimination
/// with partial pivoting. Returns `None` if the matrix is singular.
pub(crate) fn gauss_solve_n(n: usize, mut mat: Vec<f64>, mut rhs: Vec<f64>) -> Option<Vec<f64>> {
    for i in 0..n {
        let mut pivot = i;
        let mut best = mat[i * n + i].abs();
        for r in (i + 1)..n {
            if mat[r * n + i].abs() > best {
                best = mat[r * n + i].abs();
                pivot = r;
            }
        }
        if best < 1e-12 {
            return None;
        }
        if pivot != i {
            for c in i..n {
                mat.swap(i * n + c, pivot * n + c);
            }
            rhs.swap(i, pivot);
        }
        for j in (i + 1)..n {
            let factor = mat[j * n + i] / mat[i * n + i];
            rhs[j] -= factor * rhs[i];
            for c in i..n {
                mat[j * n + c] -= factor * mat[i * n + c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for j in (i + 1)..n {
            s -= mat[i * n + j] * x[j];
        }
        x[i] = s / mat[i * n + i];
    }
    Some(x)
}

/// A least-squares solution, from [`least_squares`].
pub(crate) struct LeastSquares {
    /// Coefficients, one per column.
    pub(crate) beta: Vec<f64>,
    /// Diagonal of `(AᵀA)⁻¹`.
    pub(crate) inv_diag: Vec<f64>,
}

/// Least squares by Householder QR: the `beta` that minimises
/// `‖target − columns·beta‖`.
///
/// `columns` is the design matrix, one vector per column, each as long
/// as `target`. Returns `None` when the columns are linearly dependent
/// to working precision, or there are fewer rows than columns. This is
/// the one least-squares solver in the crate: the regressors, the
/// ARIMA starting values, and the unit-root regressions all use it.
/// QR works on the design matrix itself, so it keeps about twice the
/// digits that forming the normal equations would.
pub(crate) fn least_squares(
    mut columns: Vec<Vec<f64>>,
    mut target: Vec<f64>,
) -> Option<LeastSquares> {
    let k = columns.len();
    let rows = target.len();
    if k == 0 {
        return Some(LeastSquares {
            beta: Vec::new(),
            inv_diag: Vec::new(),
        });
    }
    if rows < k {
        return None;
    }
    // Upper-triangular R, row-major k × k.
    let mut r = vec![0.0; k * k];
    let norms: Vec<f64> = columns.iter().map(|c| dot(c, c).sqrt()).collect();
    for j in 0..k {
        // Reflect column j so that everything below row j becomes zero.
        let tail = dot(&columns[j][j..], &columns[j][j..]).sqrt();
        // What is left of the column after removing the earlier ones is
        // noise relative to its original size: the column is dependent.
        if tail.partial_cmp(&(norms[j] * 1e-11)) != Some(std::cmp::Ordering::Greater)
            || norms[j] == 0.0
        {
            return None;
        }
        let alpha = if columns[j][j] > 0.0 { -tail } else { tail };
        // R already holds the entries we need from this column. Use
        // its remaining rows for the Householder vector in place.
        let (used, remaining) = columns.split_at_mut(j + 1);
        let v = &mut used[j][j..];
        v[0] -= alpha;
        let vtv = dot(v, v);
        r[j * k + j] = alpha;
        if vtv > 0.0 {
            let reflect = |col: &mut [f64]| {
                let scale = 2.0 * dot(v, col) / vtv;
                for (c, a) in col.iter_mut().zip(v.iter()) {
                    *c -= scale * a;
                }
            };
            for later in remaining {
                reflect(&mut later[j..]);
            }
            reflect(&mut target[j..]);
        }
        for (c, column) in columns.iter().enumerate().skip(j + 1) {
            r[j * k + c] = column[j];
        }
    }
    // Back-substitute R·beta = Qᵀy.
    let mut beta = vec![0.0; k];
    for i in (0..k).rev() {
        let mut s = target[i];
        for c in i + 1..k {
            s -= r[i * k + c] * beta[c];
        }
        beta[i] = s / r[i * k + i];
    }
    // (AᵀA)⁻¹ = R⁻¹·R⁻ᵀ, so its diagonal is the squared row norms of R⁻¹.
    let mut inv = vec![0.0; k * k];
    for c in 0..k {
        for i in (0..=c).rev() {
            let mut s = if i == c { 1.0 } else { 0.0 };
            for m in i + 1..=c {
                s -= r[i * k + m] * inv[m * k + c];
            }
            inv[i * k + c] = s / r[i * k + i];
        }
    }
    let inv_diag = (0..k)
        .map(|i| (i..k).map(|c| inv[i * k + c].powi(2)).sum())
        .collect();
    Some(LeastSquares { beta, inv_diag })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A = M·M' + I for a fixed M, so it is symmetric positive definite.
    fn spd(n: usize) -> Vec<f64> {
        let m: Vec<f64> = (0..n * n)
            .map(|i| ((i * 7 + 3) % 11) as f64 / 5.0 - 1.0)
            .collect();
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = (0..n).map(|k| m[i * n + k] * m[j * n + k]).sum::<f64>()
                    + if i == j { 1.0 } else { 0.0 };
            }
        }
        a
    }

    fn matmul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                out[i * n + j] = (0..n).map(|k| a[i * n + k] * b[k * n + j]).sum();
            }
        }
        out
    }

    #[test]
    fn cholesky_factor_multiplies_back() {
        for n in [1, 2, 5, 8] {
            let a = spd(n);
            let l = cholesky(&a, n, PIVOT_TOL).unwrap();
            for i in 0..n {
                for j in 0..n {
                    let llt: f64 = (0..n).map(|k| l[i * n + k] * l[j * n + k]).sum();
                    assert!((llt - a[i * n + j]).abs() < 1e-12, "n={n} ({i},{j})");
                    if j > i {
                        assert_eq!(l[i * n + j], 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn invert_spd_gives_the_inverse() {
        for n in [1, 3, 6] {
            let a = spd(n);
            let inv = invert_spd(&a, n, PIVOT_TOL).unwrap();
            let prod = matmul(&a, &inv, n);
            for i in 0..n {
                for j in 0..n {
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!((prod[i * n + j] - want).abs() < 1e-10, "n={n} ({i},{j})");
                }
            }
        }
    }

    #[test]
    fn rejects_matrices_that_are_not_positive_definite() {
        // Indefinite.
        assert!(cholesky(&[1.0, 2.0, 2.0, 1.0], 2, 0.0).is_none());
        // Zero and negative diagonals.
        assert!(cholesky(&[0.0, 0.0, 0.0, 0.0], 2, 0.0).is_none());
        assert!(invert_spd(&[-1.0], 1, 0.0).is_none());
        // Non-finite entries.
        assert!(cholesky(&[f64::NAN, 0.0, 0.0, 1.0], 2, 0.0).is_none());
        assert!(cholesky(&[f64::INFINITY, 0.0, 0.0, 1.0], 2, 0.0).is_none());
    }

    #[test]
    fn tolerance_decides_the_nearly_singular_case() {
        // Second pivot is 1e-15: positive, but far below 1e-13 of the scale.
        let a = [1.0, 1.0, 1.0, 1.0 + 1e-15];
        assert!(cholesky(&a, 2, PIVOT_TOL).is_none());
        // 1 + 1e-15 rounds to 1 + 2^-52·k; only test the strict case if
        // the pivot survived rounding.
        if a[3] > 1.0 {
            assert!(cholesky(&a, 2, 0.0).is_some());
        }
    }

    #[test]
    fn triangular_solves_undo_the_factor() {
        let n = 4;
        let a = spd(n);
        let l = cholesky(&a, n, PIVOT_TOL).unwrap();
        // L·X = A  ⇒  X = L'.
        let x = solve_lower(&l, &a, n);
        for i in 0..n {
            for j in 0..n {
                assert!((x[i * n + j] - l[j * n + i]).abs() < 1e-12);
            }
        }
        // L'·x = v.
        let v = [1.0, -2.0, 0.5, 3.0];
        let sol = solve_upper_transposed(&l, &v, n);
        for i in 0..n {
            let lhs: f64 = (0..n).map(|k| l[k * n + i] * sol[k]).sum();
            assert!((lhs - v[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn gauss_solves_a_general_system() {
        // Not symmetric, and needs a row swap: the first pivot is zero.
        let mat = vec![0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 3.0, 0.0, -1.0];
        let x_true = [2.0, -1.0, 4.0];
        let rhs: Vec<f64> = (0..3)
            .map(|i| (0..3).map(|j| mat[i * 3 + j] * x_true[j]).sum())
            .collect();
        let x = gauss_solve_n(3, mat, rhs).unwrap();
        for (got, want) in x.iter().zip(x_true) {
            assert!((got - want).abs() < 1e-12);
        }
        // Singular: two equal rows.
        assert!(gauss_solve_n(2, vec![1.0, 2.0, 1.0, 2.0], vec![1.0, 1.0]).is_none());
    }

    #[test]
    fn least_squares_recovers_an_exact_fit() {
        let x1: Vec<f64> = (0..12).map(|i| (i as f64 * 0.7).sin()).collect();
        let x2: Vec<f64> = (0..12).map(|i| (i * i % 7) as f64).collect();
        let ones = vec![1.0; 12];
        let y: Vec<f64> = (0..12).map(|i| 3.0 - 2.0 * x1[i] + 0.5 * x2[i]).collect();
        let fit = least_squares(vec![ones.clone(), x1.clone(), x2.clone()], y).unwrap();
        for (got, want) in fit.beta.iter().zip([3.0, -2.0, 0.5]) {
            assert!((got - want).abs() < 1e-12);
        }
        // inv_diag is the diagonal of (X'X)⁻¹.
        let cols = [ones, x1, x2];
        let mut xtx = vec![0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                xtx[i * 3 + j] = cols[i].iter().zip(&cols[j]).map(|(a, b)| a * b).sum();
            }
        }
        let inv = invert_spd(&xtx, 3, PIVOT_TOL).unwrap();
        for i in 0..3 {
            assert!((fit.inv_diag[i] - inv[i * 3 + i]).abs() < 1e-12 * inv[i * 3 + i].abs());
        }
    }

    #[test]
    fn least_squares_rejects_dependent_columns_and_short_systems() {
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let twice: Vec<f64> = a.iter().map(|v| 2.0 * v).collect();
        assert!(least_squares(vec![a.clone(), twice], vec![1.0; 4]).is_none());
        assert!(least_squares(vec![a.clone(), vec![0.0; 4]], vec![1.0; 4]).is_none());
        assert!(least_squares(vec![vec![1.0], vec![2.0]], vec![1.0]).is_none());
        assert!(
            least_squares(Vec::new(), vec![1.0; 3])
                .unwrap()
                .beta
                .is_empty()
        );
    }

    #[test]
    fn least_squares_survives_a_badly_scaled_design() {
        // A constant next to a column near 1e8: the normal equations
        // lose most of their digits here.
        let x: Vec<f64> = (0..20).map(|i| 1e8 + i as f64).collect();
        let y: Vec<f64> = x.iter().map(|v| 5.0 + 0.25 * (v - 1e8)).collect();
        let fit = least_squares(vec![vec![1.0; 20], x], y).unwrap();
        assert!((fit.beta[1] - 0.25).abs() < 1e-7);
    }

    #[test]
    fn dot_matches_the_sequential_sum() {
        for n in [0, 1, 7, 8, 9, 31, 64, 1001] {
            let a: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
            let b: Vec<f64> = (0..n).map(|i| (i as f64 * 0.11).cos() + 0.5).collect();
            let want: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            assert!(
                (dot(&a, &b) - want).abs() <= 1e-12 * (1.0 + want.abs()),
                "n={n}"
            );
        }
        assert_eq!(dot(&[1.0, 2.0, 3.0], &[4.0, 5.0]), 14.0);
    }

    #[test]
    fn lane_sums_match_sequential_sums() {
        for n in [0, 3, 8, 17, 1000] {
            let a: Vec<f64> = (0..n).map(|i| (i as f64 * 0.9).sin() * 3.0).collect();
            let b: Vec<f64> = (0..n).map(|i| (i as f64 * 0.4).cos()).collect();
            let want1: f64 = a.iter().map(|v| v.abs()).sum();
            let want2: f64 = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum();
            assert!((sum_map(&a, f64::abs) - want1).abs() <= 1e-12 * (1.0 + want1));
            assert!(
                (sum_map2(&a, &b, |x, y| (x - y).abs()) - want2).abs() <= 1e-12 * (1.0 + want2)
            );
        }
        // NaN still poisons the sum.
        assert!(sum_map(&[1.0, f64::NAN, 2.0], |v| v).is_nan());
    }
}
