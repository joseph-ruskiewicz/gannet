"""Reference values for gannet::models::regressors.

OLS from statsmodels (coefficients, standard errors, p-values, R²).
Ridge from scikit-learn's Ridge with the Cholesky solver, and lasso
from its Lasso run to a tight tolerance.
"""
import numpy as np
import statsmodels.api as sm
from sklearn.linear_model import Lasso, Ridge


def lcg(n, seed):
    x = seed; out = []
    for _ in range(n):
        x = (x * 1103515245 + 12345) % 2147483648
        out.append(x / 2147483648.0 - 0.5)
    return np.array(out)


def data(n=40):
    a, b, c, e = lcg(n, 1), lcg(n, 2), lcg(n, 3), lcg(n, 4)
    b = b + 0.6 * a                      # correlated with a
    c = 10.0 * c                         # a different scale
    y = 1.5 + 2.0 * a - 1.0 * b + 0.3 * c + 0.4 * e
    return y, np.column_stack([a, b, c])


def show(name, values):
    print(f"const {name}: &[f64] = &{[float(v) for v in np.atleast_1d(values)]!r};")


if __name__ == "__main__":
    y, x = data()
    for label, intercept in [("OLS", True), ("OLS_NC", False)]:
        design = sm.add_constant(x) if intercept else x
        r = sm.OLS(y, design).fit()
        show(f"{label}_PARAMS", r.params)
        show(f"{label}_BSE", r.bse)
        show(f"{label}_PVALUES", r.pvalues)
        show(f"{label}_SUMMARY", [r.ssr, r.scale, r.rsquared, r.rsquared_adj, r.df_resid])
    for label, lam, intercept in [("RIDGE_1", 1.0, True), ("RIDGE_10", 10.0, True), ("RIDGE_NC", 2.5, False)]:
        r = Ridge(alpha=lam, fit_intercept=intercept, solver="cholesky").fit(x, y)
        show(f"{label}", [r.intercept_, *r.coef_])
    # Two identical columns: ridge splits the effect between them.
    dup = np.column_stack([x[:, 0], x[:, 0]])
    r = Ridge(alpha=0.5, solver="cholesky").fit(dup, y)
    show("RIDGE_DUP", [r.intercept_, *r.coef_])
    for label, lam, intercept in [("LASSO_SMALL", 0.01, True), ("LASSO_MID", 0.1, True), ("LASSO_NC", 0.05, False)]:
        r = Lasso(alpha=lam, fit_intercept=intercept, tol=1e-15, max_iter=1_000_000).fit(x, y)
        show(f"{label}", [r.intercept_, *r.coef_])
    r = Lasso(alpha=0.02, tol=1e-15, max_iter=1_000_000).fit(dup, y)
    show("LASSO_DUP", [r.intercept_, *r.coef_])
