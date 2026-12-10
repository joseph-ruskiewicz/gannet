"""Reference OCSB: a line-by-line reading of R forecast::ocsb.test (master),
using pandas index alignment where R uses ts alignment."""
import numpy as np, pandas as pd, statsmodels.api as sm

def lcg(n, seed):
    x = seed; out = []
    for _ in range(n):
        x = (x * 1103515245 + 12345) % 2147483648
        out.append(x / 2147483648.0 - 0.5)
    return out

def gen_lags(y, k):
    if k == 0:
        return pd.DataFrame({"x": pd.Series(0.0, index=y.index)})
    # R's stats::lag(y, -j): the value at time t is y[t - j].
    return pd.DataFrame({f"lag_{j}": y.set_axis(y.index + j) for j in range(1, k + 1)})

def fit_ocsb(x, m, lag, maxlag):
    x = pd.Series(np.asarray(x, float), index=np.arange(1, len(x) + 1))
    dm = (x - x.shift(m)).dropna()
    dx = (x - x.shift(1)).dropna()
    y = (dm - dm.shift(1)).dropna()
    ylag = gen_lags(y, lag)
    if maxlag > 0:
        y = y.iloc[maxlag:]
    mf = pd.concat([y.rename("y"), ylag], axis=1).dropna()
    cols = [c for c in mf.columns if c != "y"]
    if lag == 0:
        lam = np.zeros(0)
    else:
        lam = sm.OLS(mf["y"].values, mf[cols].values).fit().params
    def filt(s):
        fr = pd.concat([s.rename("y"), gen_lags(s, lag)], axis=1).dropna()
        pred = fr[[c for c in fr.columns if c != "y"]].values @ lam if lag > 0 else 0.0
        return fr["y"] - pred
    z4 = filt(dm); z5 = filt(dx)
    z4 = z4.set_axis(z4.index + 1); z5 = z5.set_axis(z5.index + m)
    parts = [mf["y"]] + ([mf[cols]] if lag > 0 else []) + [z4.rename("Z4"), z5.rename("Z5")]
    data = pd.concat(parts, axis=1).dropna()
    return sm.OLS(data["y"].values, data.drop(columns="y").values).fit()

def ic(fit, method):
    n = fit.nobs; rss = fit.ssr; k = fit.df_model if False else int(np.linalg.matrix_rank(fit.model.exog))
    ll = -n / 2 * (np.log(2 * np.pi) + np.log(rss / n) + 1)
    return -2 * ll + (2 if method == "aic" else np.log(n)) * (k + 1)

def ocsb(x, m, method="aic", maxlag=3):
    if maxlag > 0 and method != "fixed":
        vals = [ic(fit_ocsb(x, m, l, maxlag), method) for l in range(0, maxlag + 1)]
        maxlag = int(np.argmin(vals))
    f = fit_ocsb(x, m, maxlag, maxlag)
    lm = np.log(m)
    crit = -0.2937411 * np.exp(-0.2850853 * (lm - 0.7656451) + (-0.05983644) * ((lm - 0.7656451) ** 2)) - 1.652202
    return float(f.tvalues[-1]), float(crit), maxlag

def series(kind, m, n, seed):
    e = lcg(n, seed); y = [0.0] * n
    for t in range(n):
        if kind == "srw":      # seasonal random walk: needs a seasonal difference
            y[t] = (y[t - m] if t >= m else 0.0) + e[t]
        elif kind == "stable": # fixed seasonal pattern plus AR(1) noise
            y[t] = 3.0 * np.sin(2 * np.pi * t / m) + 0.5 * (y[t - 1] - 3.0 * np.sin(2 * np.pi * (t - 1) / m) if t else 0.0) + e[t]
        elif kind == "srw_trend":
            y[t] = (y[t - m] if t >= m else 0.0) + 0.05 + e[t] + 0.4 * (e[t - 1] if t else 0.0)
    return y

if __name__ == "__main__":
    for kind, m, n, seed in [("srw", 4, 120, 1), ("stable", 4, 120, 2), ("srw_trend", 12, 240, 3), ("stable", 12, 240, 4), ("srw", 7, 90, 5)]:
        y = series(kind, m, n, seed)
        for method, ml in [("aic", 3), ("bic", 3), ("fixed", 0), ("fixed", 2), ("aic", 5)]:
            s, c, l = ocsb(y, m, method, ml)
            print(f'("{kind}", {m}, {n}, {seed}, "{method}", {ml}, {s!r}, {c!r}, {l}),')
