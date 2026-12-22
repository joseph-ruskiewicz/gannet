"""One recipe defines the controls, executable Rust and both displayed APIs.

$key is a typed control. Choice fields supply equivalent Rust/Python literals.
The compiler binds the same arguments in WebAssembly and in the four tabs.
"""

recipes = {}


def field(key, title, default, options, typ="usize", kind="select"):
    return dict(
        key=key, title=title, default=default, options=options, typ=typ, kind=kind
    )


def choice(key, title, default, values):
    return dict(field(key, title, default, list(values), "choice"), literals=values)


def toggle(key, title, default=False):
    return choice(
        key,
        title,
        "On" if default else "Off",
        {"Off": ["false", "False"], "On": ["true", "True"]},
    )


def number(key, title, default, options):
    return field(key, title, default, options, "f64", "range")


def period(typ="usize", default="period"):
    return field("period", "Seasonal period", default, "periods", typ)


def add(
    page,
    label,
    fields,
    rs,
    py,
    note,
    output='json!({"out":result})',
    module="",
    **extras,
):
    key = page + "/" + label
    assert key not in recipes
    recipes[key] = dict(
        fields=fields, rs=rs, py=py, note=note, output=output, module=module, **extras
    )


mode = choice(
    "mode",
    "Seasonal model",
    "Additive",
    {
        "Additive": ["DecomposeMode::Additive", "'additive'"],
        "Multiplicative": ["DecomposeMode::Multiplicative", "'multiplicative'"],
    },
)
robust = choice(
    "robust", "Robust fit", "Off", {"Off": ["0", "False"], "On": ["15", "True"]}
)
# 1. Decomposition
for label in ["Trend", "Seasonal", "Residual"]:
    part = label.lower()
    add(
        "stl",
        label,
        [
            period("u32"),
            field("season", "Seasonal window", 7, [3, 5, 7, 9, 11, 15, 21, 31], "u32"),
            choice(
                "trend",
                "Trend window",
                "Auto",
                {
                    "Auto": ["None", "None"],
                    **{
                        str(n): [f"Some({n})", str(n)]
                        for n in [5, 9, 13, 19, 25, 37, 53, 75, 101, 169, 337, 731]
                    },
                },
            ),
            field("outer", "Robust iterations", 0, [0, 1, 2, 5, 10, 15], "u32"),
            mode,
        ],
        """let opts = StlOpts::new($period)
    .with_seasonal_window(SeasonalWindow::Window($season))
    .with_trend_window($trend)
    .with_outer_iters($outer)
    .with_mode($mode);
let result = stl(&y, opts)?."""
        + part
        + ";",
        """result = gt.stl(y, $period, seasonal_window=$season, trend_window=$trend,
                outer_iters=$outer, mode=$mode)."""
        + part,
        "Longer windows smooth more of the short-term movement. Robust iterations reduce the influence of outliers.",
    )
    add(
        "seasonal_decompose",
        label,
        [period("u32"), mode],
        "let opts = SeasonalDecomposeOpts::new($period).with_mode($mode);\nlet result = seasonal_decompose(&y, opts)?."
        + part
        + ";",
        "result = gt.seasonal_decompose(y, $period, mode=$mode)." + part,
        "Additive seasonality uses a fixed offset. Multiplicative seasonality scales each seasonal effect with the level.",
    )
add(
    "stl",
    "MSTL trend",
    [
        field("short", "Short cycle", "short", "periods", "u32"),
        field("long", "Long cycle", "long", "periods", "u32"),
        field("w1", "Short-cycle window", 11, [5, 7, 9, 11, 15, 21], "u32"),
        field("w2", "Long-cycle window", 15, [5, 7, 9, 11, 15, 21], "u32"),
        field("iterations", "Iterations", 2, [1, 2, 3, 4, 5], "u32"),
        robust,
        mode,
    ],
    """let opts = MstlOpts::new(&[$short, $long])
    .with_windows(&[$w1, $w2])
    .with_iterations($iterations)
    .with_outer_iters($robust)
    .with_mode($mode);
let result = mstl(&y, opts)?.trend;""",
    """result = gt.mstl(y, [$short, $long], windows=[$w1, $w2],
                 iterations=$iterations, robust=$robust, mode=$mode).trend""",
    "Each iteration revisits both seasonal cycles. A larger window lets each seasonal pattern change more slowly.",
)

# 2. Forecasts. ForecastResult takes tail probability in Rust and percent in Python.
steps = field(
    "steps",
    "Forecast horizon",
    12,
    [1, 2, 3, 4, 6, 8, 12, 18, 24, 36, 48, 52, 72],
    "usize",
    "range",
)
level = choice(
    "level",
    "Prediction interval",
    "95%",
    {f"{n}%": [str((100 - n) / 100), str(n)] for n in (80, 90, 95, 99)},
)
interval = 'json!({"out":result.mean,"lower":result.lower,"upper":result.upper})'


def forecast(page, label, fields, fit, py, note, setup="", prep="", module="", **kw):
    add(
        page,
        label,
        fields + [steps, level],
        setup + f"let result = {fit}.forecast_with_intervals($steps, $level);",
        prep + "result = " + py[:-1] + ", level=$level)",
        note,
        interval,
        module,
        forecast=True,
        **kw,
    )


def weight(key, title, default="Auto"):
    opts = (
        [0.8, 0.85, 0.9, 0.95, 0.98, 1.0]
        if key == "phi"
        else [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99]
    )
    return choice(
        key,
        title,
        default,
        {"Auto": ["None", "None"], **{str(n): [f"Some({n})", str(n)] for n in opts}},
    )


optional_period = dict(period("u32", 0), options="optional")
for label in [
    "Seasonal",
    "Holt trend",
    "Simple smoothing",
    "Damped trend",
    "Fixed smoothing weights",
]:
    fixed = label.startswith("Fixed")
    forecast(
        "holt_winters",
        label,
        [
            dict(optional_period, default="period" if label == "Seasonal" else 0),
            toggle("trend", "Trend", label != "Simple smoothing"),
            mode,
            weight("alpha", "Level α", "0.4" if fixed else "Auto"),
            weight("beta", "Trend β", "0.1" if fixed else "Auto"),
            weight("gamma", "Seasonal γ"),
            toggle("damped", "Damping", label == "Damped trend"),
            weight("phi", "Damping factor φ"),
        ],
        "auto_holt_winters(&y, opts)?",
        """gt.holt_winters_forecast(y, $steps, period=$period, trend=$trend,
    seasonal=$mode, alpha=$alpha, beta=$beta, gamma=$gamma,
    damped=$damped, phi=$phi)""",
        "Auto estimates weights from the data. Larger weights respond faster to new observations. Damping slows the trend over longer horizons.",
        """let opts = AutoHoltWintersOpts::holt().with_seasonal_periods($period)
    .with_trend($trend).with_mode($mode)
    .with_alpha($alpha).with_beta($beta).with_gamma($gamma)
    .with_damped($damped).with_phi($phi);
""",
    )
forecast(
    "holt_winters",
    "Automatic ETS",
    [dict(optional_period, default="period", typ="usize")],
    "auto_ets(&y, $period)?",
    "gt.auto_ets_forecast(y, $steps, period=$period)",
    "ETS selects the error, trend and seasonal structure. Set the period to zero to omit seasonal candidates.",
)
for label in ["Theta", "Dynamic Theta"]:
    dynamic = choice(
        "dynamic",
        "Dynamic fit",
        "On" if label.startswith("Dynamic") else "Off",
        {"Off": ["theta", "False"], "On": ["dynamic_theta", "True"]},
    )
    forecast(
        "theta",
        label,
        [
            number("theta_value", "Theta θ", 2, [1, 1.5, 2, 2.5, 3, 4, 5]),
            weight("alpha", "Level α"),
            dynamic,
            optional_period,
            dict(mode, default="Multiplicative"),
        ],
        "$dynamic(&y, opts)?",
        "gt.theta_forecast(y, $steps, theta=$theta_value, alpha=$alpha,\n    dynamic=$dynamic, period=$period, seasonal=$mode)",
        "Dynamic Theta updates the trend as observations arrive. A period of zero skips seasonal adjustment.",
        """let opts = ThetaOpts::new().with_theta($theta_value).with_alpha($alpha)
    .with_seasonal_periods($period).with_mode($mode);
""",
    )
for label in ["Classic", "SBA", "TSB"]:
    variant = choice(
        "variant",
        "Estimator",
        label,
        {
            v: ["CrostonVariant::" + v.capitalize(), repr(v.lower())]
            for v in ["Classic", "SBA", "TSB"]
        },
    )
    add(
        "croston",
        label,
        [
            variant,
            number("size", "Demand weight", 0.1, [0.05, 0.1, 0.2, 0.4, 0.6, 0.8]),
            number(
                "rate",
                "Interval or probability weight",
                0.1,
                [0.05, 0.1, 0.2, 0.4, 0.6, 0.8],
            ),
            steps,
        ],
        """let opts = CrostonOpts::new().with_variant($variant).with_alphas($size, $rate);
let result = croston(&y, opts)?.forecast($steps);""",
        "result = gt.croston_forecast(y, $steps, variant=$variant, alpha=$size, interval_alpha=$rate)",
        "Classic and SBA smooth the time between orders. TSB updates the probability of demand even on days with no orders.",
    )
for label, fn in zip(
    [
        "Naive",
        "Seasonal naive",
        "Drift",
        "Historic average",
        "Fit and forecast",
        "Forecast in one call",
    ],
    ["naive", "seasonal_naive", "drift", "historic_average", "naive", "drift"],
):
    seasonal = fn == "seasonal_naive"
    pycall = fn + "_forecast(y, $steps" + (", period=$period" if seasonal else "") + ")"
    if label == "Fit and forecast":
        pycall = 'fit(y, "naive").forecast($steps)'
    if label == "Forecast in one call":
        pycall = 'forecast(y, $steps, "drift")'
    forecast(
        "baselines",
        label,
        [period("u32")] if seasonal else [],
        fn + "(&y" + (", $period" if seasonal else "") + ")?",
        "gt." + pycall,
        "Compare how far the forecast extends with how wide its prediction interval becomes.",
    )
for name in ["naive", "drift", "theta"]:
    model = choice(
        "model",
        "Forecast model",
        name,
        {
            v: [v if v != "theta" else "|z| theta(z, ThetaOpts::new())", repr(v)]
            for v in ["naive", "drift", "theta"]
        },
    )
    forecast(
        "stl_forecast",
        "STL + " + name,
        [period("u32"), model, robust, mode],
        "stl_forecast(&y, opts, $model)?",
        "gt.stl_forecast(y, $steps, period=$period, model=$model, robust=$robust, seasonal=$mode)",
        "STL removes seasonality, forecasts the adjusted series and restores the seasonal cycle.",
        "let opts = StlOpts::new($period).with_outer_iters($robust).with_mode($mode);\n",
    )


# 3. Descriptive statistics, correlations and spectral analysis.
def stats(page, label, fields, rs, py, note, output='json!({"out":result})', **kw):
    add(
        page,
        label,
        fields,
        "let result = " + rs + ";",
        "result = gt." + py,
        note,
        output,
        "stats",
        **kw,
    )


score = 'json!({"score":result})'
ddof = field("ddof", "Degrees of freedom used", 1, [0, 1, 2, 3])
quantile = number(
    "quantile_level", "Quantile", 0.9, [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1]
)
for label in ["Variance", "Std dev", "Quantile"]:
    f = quantile if label == "Quantile" else ddof
    fn = label.lower().replace(" ", "_")
    stats(
        "descriptive",
        label,
        [f],
        fn + "(&y, $" + f["key"] + ")",
        fn + "(y, $" + f["key"] + ")",
        "A quantile locates a fraction of the way through the sorted data."
        if f == quantile
        else "The divisor is the number of observations minus the selected degrees of freedom.",
        score,
    )
for name in ["mean", "sum", "max", "min", "median", "var", "std", "quantile"]:
    extra = (
        [ddof] if name in ["var", "std"] else [quantile] if name == "quantile" else []
    )
    call = (
        "rolling_"
        + name
        + "(y, $window"
        + (", $" + extra[0]["key"] if extra else "")
        + ")"
    )
    stats(
        "descriptive",
        "Rolling " + name,
        [field("window", "Rolling window", 12, "windows")] + extra,
        call.replace("(y", "(&y"),
        call,
        "A trailing window uses only current and earlier observations. The first window ends after the selected number of samples.",
        rolling=True,
    )
lags = field(
    "lags", "Maximum lag", 24, [1, 2, 4, 6, 8, 12, 16, 24, 36, 48, 52, 72, 96, 168]
)
for label in ["ACF", "PACF", "ACOVF", "ACF_CONFINT"]:
    ci = label == "ACF_CONFINT"
    fn = label.lower()
    conf = choice(
        "confidence",
        "Confidence",
        "95%",
        {f"{n}%": [str((100 - n) / 100)] * 2 for n in (80, 90, 95, 99)},
    )
    stats(
        "stats",
        label,
        [lags] + ([conf] if ci else []),
        fn + "(&y, $lags" + (", $confidence" if ci else "") + ")",
        fn + "(y, $lags" + (", alpha=$confidence" if ci else "") + ")",
        "The chart shows the upper confidence bound."
        if ci
        else "Look for spikes at multiples of the seasonal period. Later lags use fewer paired observations.",
        'json!({"out":result.iter().map(|v|v.1).collect::<Vec<_>>()})'
        if ci
        else 'json!({"out":result})',
    )
stats(
    "stats",
    "Cross-correlation",
    [dict(lags, default=12), field("offset", "Series offset", 12, "windows")],
    "ccf(&y[$offset..], &y[..y.len() - $offset], $lags)",
    "ccf(y[$offset:], y[:-$offset], $lags)",
    "The offset creates two overlapping slices of the same series. A strong peak can reflect that shared data.",
)
fs = field(
    "fs", "Samples per time unit", 1, [0.5, 1, 2, 4, 7, 12, 24, 48, 52, 365], "f64"
)
stats(
    "spectral",
    "Periodogram",
    [fs],
    "periodogram(&y, $fs).power",
    "periodogram(y, fs=$fs).power",
    "Frequency is measured in cycles per time unit. Changing the sample rate rescales the frequency axis.",
)
stats(
    "spectral",
    "Frequency bins",
    [fs],
    "rfftfreq(y.len(), $fs)",
    "rfftfreq(len(y), fs=$fs)",
    "Frequency spacing equals the sampling frequency divided by the observation count.",
)


def enum(key, title, default, typename, mapping):
    return choice(
        key,
        title,
        default,
        {v: [typename + "::" + r, repr(v)] for v, r in mapping.items()},
    )


stats(
    "spectral",
    "Welch",
    [
        fs,
        field("segment", "Segment length", 64, [8, 16, 32, 48, 64, 96, 128, 256, 512]),
        field("overlap", "Overlap", 32, [0, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128]),
        enum(
            "taper",
            "Window",
            "hann",
            "Window",
            {v: v.capitalize() for v in ["hann", "hamming", "blackman", "boxcar"]},
        ),
        enum(
            "detrend_kind",
            "Detrend",
            "constant",
            "Detrend",
            {v: v.capitalize() for v in ["constant", "linear", "none"]},
        ),
    ],
    """welch(&y, WelchOpts::new($segment).with_fs($fs)
    .with_noverlap(Some($overlap)).with_window($taper)
    .with_detrend($detrend_kind)).power""",
    "welch(y, fs=$fs, nperseg=$segment, noverlap=$overlap,\n                  window=$taper, detrend=$detrend_kind).power",
    "Longer segments resolve closer frequencies. Shorter segments give more spectra to average.",
)


# 4. Diagnostics and inference
def diagnostic(
    page,
    label,
    fields,
    rs,
    py,
    note,
    attr="statistic",
    rattr=None,
    rs_setup="",
    py_setup="",
    **kw,
):
    add(
        page,
        label,
        fields,
        rs_setup + "let result = " + rs + ("." + (rattr or attr) if attr else "") + ";",
        py_setup + "result = gt." + py + ("." + attr if attr else ""),
        note,
        score,
        "diagnostics",
        **kw,
    )


lag_count = field("lags", "Lags", 12, [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 36, 48, 52])
maxlag = choice(
    "maxlag",
    "Maximum lag",
    "Auto",
    {
        "Auto": ["None", "None"],
        **{str(i): [f"Some({i})", str(i)] for i in [1, 2, 4, 6, 8, 12, 16, 24]},
    },
)
trend_types = {"c": "Constant", "ct": "ConstantTrend"}
reg = enum("reg", "Regression", "c", "UnitRootRegression", {"n": "None", **trend_types})
selection = enum(
    "selection", "Lag selection", "aic", "LagSelection", {"aic": "Aic", "bic": "Bic"}
)
assumptions = "c includes a constant, ct adds a trend and n omits both. Compare the statistic with critical values for the selected specification."
add(
    "diagnostics",
    "Ljung box",
    [lag_count, field("fitted", "Fitted parameters", 0, [0, 1, 2, 3, 4, 5])],
    "let result = ljung_box(&y, $lags, $fitted);",
    "result = gt.ljung_box(y, $lags, fitted_params=$fitted)",
    "Fitted parameters reduce the degrees of freedom for the p-value. The Q statistic itself is unchanged.",
    'json!({"score":result.q,"df":result.df,"probability":result.p_value})',
    "diagnostics",
)
diagnostic(
    "diagnostics",
    "Kpss",
    [enum("reg", "Regression", "c", "KpssRegression", trend_types)],
    "kpss(&y, $reg)",
    "kpss(y, regression=$reg)",
    "Test stationarity around a constant (c) or a linear trend (ct).",
)
diagnostic(
    "diagnostics",
    "Adf",
    [reg, maxlag, selection],
    "adf(&y, AdfOpts::default().with_regression($reg)\n    .with_max_lag($maxlag).with_lag_selection($selection))",
    "adf(y, regression=$reg, max_lag=$maxlag, lag_selection=$selection)",
    assumptions,
)
diagnostic(
    "diagnostics",
    "Phillips perron",
    [reg, maxlag],
    "phillips_perron(&y, PhillipsPerronOpts::default().with_regression($reg).with_lags($maxlag))",
    "phillips_perron(y, regression=$reg, lags=$maxlag)",
    assumptions,
)
diagnostic(
    "diagnostics",
    "Zivot andrews",
    [
        enum("reg", "Break", "c", "BreakRegression", {**trend_types, "t": "Trend"}),
        maxlag,
        selection,
        number("trim", "Trim fraction", 0.15, [0.05, 0.1, 0.15, 0.2, 0.25]),
    ],
    """zivot_andrews(&y, ZivotAndrewsOpts::default().with_regression($reg)
    .with_trim($trim).with_max_lag($maxlag).with_lag_selection($selection))""",
    "zivot_andrews(y, regression=$reg, trim=$trim,\n                          max_lag=$maxlag, lag_selection=$selection)",
    "Search for a break in the intercept (c), trend (t) or both (ct). Trimming excludes candidate breaks near either end.",
)
for seasonal in [False, True]:
    fn = "nsdiffs" if seasonal else "ndiffs"
    diagnostic(
        "diagnostics",
        fn.capitalize(),
        ([period("u32")] if seasonal else [])
        + [field("limit", "Maximum differences", 2, [1, 2, 3], "u32")],
        fn + "(&y, " + ("$period, " if seasonal else "") + "$limit)",
        fn + "(y, " + ("$period, " if seasonal else "") + "max_d=$limit)",
        "The suggested order is capped at the selected limit. Excess differencing can amplify noise.",
        None,
    )
for flags in [False, True]:
    method = choice(
        "method",
        "Anomaly method",
        "mad",
        {
            "mad": ["AnomalyMethod::Mad", "'mad'"],
            "hampel": ["AnomalyMethod::Hampel($window)", "'hampel'"],
            "zscore": ["AnomalyMethod::ZScore($window)", "'zscore'"],
            "stl": ["AnomalyMethod::Stl($period)", "'stl'"],
        },
    )
    fn = "detect_anomalies" if flags else "anomaly_scores"
    add(
        "diagnostics",
        "Anomaly flags" if flags else "Anomaly scores",
        [
            dict(
                field("window", "Local window", 7, [3, 5, 7, 9, 11, 15, 21, 31, 51]),
                visible=["method", "hampel", "zscore"],
            ),
            dict(period("u32"), visible=["method", "stl"]),
            method,
        ]
        + (
            [
                number(
                    "threshold", "Threshold", 2, [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6]
                )
            ]
            if flags
            else []
        ),
        "let result = "
        + fn
        + "(&y, $method"
        + (
            ", $threshold)?.into_iter().map(u8::from).collect::<Vec<_>>();"
            if flags
            else ")?;"
        ),
        "result = gt."
        + fn
        + "(y, method=$method, window=$window, period=$period"
        + (", threshold=$threshold).astype(int)" if flags else ")"),
        "MAD uses the global median. Hampel and z-scores use local windows. STL scores departures from the seasonal trend.",
    )
add(
    "diagnostics",
    "Change points",
    [
        enum(
            "method",
            "Method",
            "pelt",
            "ChangeMethod",
            {"pelt": "Pelt", "binary": "Binary"},
        ),
        number("penalty", "Penalty", "penalty", "penalties"),
        field("min_size", "Minimum segment", 2, [2, 4, 8, 12, 24, 36, 48, 96]),
    ],
    "let result = change_points(&y, $method, $penalty, $min_size)?;",
    "result = gt.change_points(y, method=$method, penalty=$penalty, min_size=$min_size)",
    "A higher penalty requires a larger improvement to justify a split. Markers show the first observation of each new segment.",
    'json!({"changes":result})',
)
for label in [
    "Qs test",
    "Friedman test",
    "Kruskal wallis test",
    "Canova hansen",
    "Ocsb",
    "Seasonal strength",
]:
    name = label.lower().replace(" ", "_")
    strength = name == "seasonal_strength"
    diagnostic(
        "seasonality_tests",
        label,
        [period("u32" if strength else "usize")],
        name + "(&y, $period" + (", OcsbOpts::new()" if name == "ocsb" else "") + ")",
        name + "(y, $period)",
        "Each seasonal position needs repeated observations. A large test statistic alone does not establish the calendar period.",
        None if strength else "statistic",
    )
for candidate in [True, False]:
    fn = "find_periods" if candidate else "detect_period"
    add(
        "seasonality_tests",
        "Candidate periods" if candidate else "Detect period",
        [
            choice(
                "cap",
                "Longest cycle",
                "Auto",
                {
                    "Auto": ["None", "None"],
                    **{
                        str(i): [f"Some({i})", str(i)]
                        for i in [4, 6, 12, 24, 48, 52, 96, 168, 365]
                    },
                },
            )
        ],
        f"let result = {fn}(&y, $cap);",
        f"result = gt.{fn}(y, max_period=$cap)",
        "The strongest qualifying autocorrelation peak after detrending determines the suggested cycle.",
        'json!({"candidates":result.iter().map(|p|p.period).collect::<Vec<_>>()})'
        if candidate
        else 'json!({"score":result,"empty":result.is_none()})',
        "diagnostics",
    )
intercept = toggle("intercept", "Fit intercept", True)
time_rs = "let t: Vec<f64> = (0..y.len()).map(|i| i as f64).collect();\n"
time_py = "t = np.arange(len(y), dtype=float)\n"
for label in [
    "Shapiro wilk",
    "Jarque bera",
    "Lilliefors",
    "Kolmogorov smirnov",
    "Arch lm",
    "White",
    "Breusch pagan",
]:
    fn = label.lower().replace(" ", "_")
    args = {
        "arch_lm": (", Some($lags)", ", lags=$lags"),
        "white": (", &[&t]", ", t[:, None]"),
        "breusch_pagan": (", &[&t], BreuschPaganForm::Koenker", ", t[:, None]"),
        "kolmogorov_smirnov": (", 0.0, 1.0", ""),
    }.get(fn, ("", ""))
    diagnostic(
        "residual_tests",
        label,
        [intercept] + ([dict(lag_count, default=5)] if fn == "arch_lm" else []),
        fn + "(&resid" + args[0] + ")",
        fn + "(resid" + args[1] + ")",
        "The chart shows residuals from a time trend. Removing the intercept forces the fitted line through zero.",
        rs_setup=time_rs
        + "let resid = linear_regression(&y, &[&t], RegressionOpts::new().with_fit_intercept($intercept))?.residuals;\n",
        py_setup=time_py
        + "resid = gt.linear_regression(y, t[:, None], fit_intercept=$intercept).residuals\n",
    )
    recipes["residual_tests/" + label]["output"] = (
        'json!({"score":result,"out":resid,"predictor":"Regression residuals"})'
    )
causal = "Compare the same aligned observations. Predictive association alone does not establish cause and effect."
diagnostic(
    "causality",
    "Granger F statistic",
    [dict(lag_count, default=4)],
    "granger_causality(&y, &x, $lags)",
    "granger_causality(y, x, $lags)",
    causal,
    "f_statistic",
)
diagnostic(
    "causality",
    "Engle–Granger",
    [reg, maxlag, selection],
    "engle_granger(&y, &[&x], EngleGrangerOpts::default().with_trend($reg)\n    .with_max_lag($maxlag).with_lag_selection($selection))",
    "engle_granger(y, x[:, None], trend=$reg, max_lag=$maxlag, lag_selection=$selection)",
    assumptions,
)
diagnostic(
    "causality",
    "Johansen rank",
    [
        enum(
            "reg",
            "Trend",
            "c",
            "JohansenTrend",
            {"n": "None", "c": "Constant", "ct": "Trend"},
        ),
        dict(lag_count, default=1),
    ],
    'johansen(&[&y, &x], $reg, $lags).ok_or("Too few independent observations for the selected lags")?',
    "johansen(np.column_stack([y, x]), trend=$reg, lags=$lags)",
    assumptions,
    "rank",
)


# 5. Evaluation and backtesting
for label in [
    "MAE",
    "RMSE",
    "MSE",
    "MAPE",
    "SMAPE",
    "R2_SCORE",
    "PINBALL_LOSS",
    "MASE",
    "RMSSE",
    "COVERAGE",
    "WINKLER_SCORE",
]:
    fields = [field("hold", "Holdout length", "period", "windows")]
    rs = """let cut = y.len() - $hold;
let actual = &y[cut..];
let pred = &y[cut - $hold..cut];
"""
    py = """cut = len(y) - $hold
actual, pred = y[cut:], y[cut - $hold:cut]
"""
    a = b = "actual, pred"
    extra = ""
    if label in ["MASE", "RMSSE"]:
        fields.append(period())
        a += ", &y[..cut], $period"
        b += ", y[:cut], period=$period"
    if label == "PINBALL_LOSS":
        fields.append(dict(quantile, default=0.5))
        a += ", $quantile_level"
        b = a
    if label in ["COVERAGE", "WINKLER_SCORE"]:
        fields.append(number("width", "Interval half-width", "width", "widths"))
        rs += "let lower: Vec<_> = pred.iter().map(|v| v - $width).collect();\nlet upper: Vec<_> = pred.iter().map(|v| v + $width).collect();\n"
        py += "lower, upper = pred - $width, pred + $width\n"
        a = "actual, &lower, &upper"
        b = "actual, lower, upper"
        extra = ',"lower":lower,"upper":upper'
        if label == "WINKLER_SCORE":
            fields.append(level)
            a += ", $level"
            b += ", level=$level"
    add(
        "metrics",
        label,
        fields,
        rs + f"let result = {label.lower()}({a});",
        py + f"result = gt.{label.lower()}({b})",
        "Use the block immediately before the holdout as a forecast. Changing the holdout also changes the dates being scored.",
        'json!({"score":result,"out":pred' + extra + "})",
        "metrics",
    )
for label in [
    "Expanding window split",
    "Sliding window split",
    "Backtest MAE",
    "Compare baselines",
    "Search seasonal periods",
]:
    splits = label.endswith("split")
    search = label.startswith("Search")
    fields = [
        choice(
            "scheme",
            "Training window",
            "Sliding" if label.startswith("Sliding") else "Expanding",
            {"Sliding": ["true", "'sliding'"], "Expanding": ["false", "'expanding'"]},
        ),
        field(
            "initial",
            "Initial training size",
            "initial",
            [12, 24, 36, 48, 60, 72, 96, 120, 144, 192, 240],
        ),
        dict(steps, title="Test horizon"),
        field("stride", "Step", 12, [1, 2, 4, 6, 8, 12, 24, 48]),
        field("gap", "Gap", 0, [0, 1, 2, 3, 6, 12, 24, 48]),
    ]
    opts = "($initial, $steps).with_step($stride).with_gap($gap).split(y.len())"
    rs = (
        """let folds = if $scheme {
    gannet::splitters::SlidingWindowSplit::new"""
        + opts
        + """
} else {
    gannet::splitters::ExpandingWindowSplit::new"""
        + opts
        + """
};
"""
    )
    pyargs = (
        "horizon=$steps, initial_train=$initial, step=$stride, gap=$gap, window=$scheme"
    )
    output = 'json!({"out":result})'
    if splits:
        rs += "let result: Vec<_> = folds.iter().map(|s| (s.train.start, s.train.end, s.test.start, s.test.end)).collect();"
        py = "split = gt.sliding_window_split if $scheme == 'sliding' else gt.expanding_window_split\nresult = [(a.start, a.stop, b.start, b.stop) for a,b in split(len(y), $initial, $steps, step=$stride, gap=$gap)]"
        output = 'json!({"folds":result,"out":result.iter().map(|v|v.1-v.0).collect::<Vec<_>>()})'
    elif label == "Backtest MAE":
        rs += "let result = backtest(&y, folds.into_iter(), naive)?.scores(gannet::metrics::mae);"
        py = 'result = gt.backtest(y, "naive", ' + pyargs + ').scores("mae")'
    else:
        if search:
            fields.extend(
                [
                    field("first", "First candidate", "half", "periods", "u32"),
                    period("u32"),
                ]
            )
        candidates = "[$first, $period]" if search else "[false, true]"
        fit = (
            "seasonal_naive(train, *m)"
            if search
            else "if *m { drift(train) } else { naive(train) }"
        )
        rs += (
            "let search = gannet::models::workflow::compare_models(&y, &folds, &"
            + candidates
            + ",\n    |m, train| "
            + fit
            + """.map_err(|e| e.to_string()),
    |_, f| Ok(vec![gannet::metrics::mae(&f.actual, &f.forecast)]), false)?;
let result = search.best.forecast($steps);"""
        )
        py = (
            (
                'search = gt.grid_search(y, "seasonal_naive", {"period": [$first, $period]},'
                if search
                else 'search = gt.compare_models(y, ["naive","drift"],'
            )
            + "\n    "
            + pyargs
            + ', metrics=["mae"])\nresult = search.forecast($steps).mean'
        )
    add(
        "cross_validation",
        label,
        fields,
        rs,
        py,
        "Bars show training observations per fold. Hover to see the train and test boundaries."
        if splits
        else "The gap separates training and test data. A step smaller than the horizon gives overlapping test windows.",
        output,
    )

# 6. Regression, distance measures and signal clustering
for label in ["Linear regression", "Ridge", "Lasso"]:
    fn = label.lower().replace(" ", "_")
    regular = label != "Linear regression"
    add(
        "regression",
        label,
        [intercept]
        + (
            [
                number(
                    "strength",
                    "Penalty",
                    1 if label == "Ridge" else 0.1,
                    [0, 0.01, 0.1, 1, 10, 100, 1000, 10000, 100000, 1000000],
                )
            ]
            if regular
            else []
        ),
        time_rs
        + "let opts = RegressionOpts::new().with_fit_intercept($intercept);\nlet result = "
        + fn
        + "(&y, &[&t], "
        + ("$strength, " if regular else "")
        + "opts)?.fitted;",
        time_py
        + "result = gt."
        + fn
        + "(y, t[:, None], "
        + ("$strength, " if regular else "")
        + "fit_intercept=$intercept).fitted",
        "A larger penalty shrinks the trend coefficient. Omitting the intercept forces the line through zero."
        if regular
        else "Omitting the intercept forces the fitted line through zero.",
    )
start = field("start", "Starting index", 0, [0, 1, 2, 3, 4, 6, 12, 24])
add(
    "regression",
    "Time index",
    [start],
    "let result = linear_trend(y.len(), $start);",
    "result = gt.linear_trend(len(y), start=$start)",
    "The index increases by one at each observation.",
    module="transforms::features",
)
add(
    "regression",
    "Seasonal indicators",
    [period(), start],
    "let result = seasonal_dummies(y.len(), $period, $start)[0].clone();",
    "result = gt.seasonal_dummies(len(y), $period, start=$start)[:, 0]",
    "The first indicator marks the second position in each cycle. The first position is the reference.",
    module="transforms::features",
)
add(
    "regression",
    "Fourier terms",
    [
        period("f64"),
        field("harmonics", "Harmonics", 2, [1, 2, 3, 4, 5, 6, 8, 12, 24]),
        start,
    ],
    "let result = fourier_terms(y.len(), $period, $harmonics, $start).pop().unwrap();",
    "result = gt.fourier_terms(len(y), $period, $harmonics, start=$start)[:, -1]",
    "The last cosine term shows the highest selected frequency. Higher harmonics describe shorter movements within the cycle.",
    module="transforms::features",
)
lag = field("lag", "Lag length", "period", "windows")
add(
    "regression",
    "Lag matrix",
    [lag],
    "let result = lag_matrix(&y, &[$lag])?.columns[0].clone();",
    "result = gt.lag_matrix(y, [$lag]).lags[:, 0]",
    "A lag places past observations alongside later targets.",
    module="transforms::features",
)
for label in [
    "Lag regression",
    "Fit lag regression",
    "Lags with a predictor",
    "Direct forecast",
    "Multi output forecast",
]:
    direct = "forecast" in label
    predictor = label.startswith("Lags")
    fields = [
        lag,
        choice(
            "recent",
            "Also use recent lags",
            "None"
            if label == "Fit lag regression"
            else "1 and 2"
            if label == "Lag regression"
            else "1",
            {
                "None": ["&[$lag][..]", "[$lag]"],
                "1": ["&[1, $lag][..]", "[1, $lag]"],
                "1 and 2": ["&[1, 2, $lag][..]", "[1, 2, $lag]"],
            },
        ),
        number("ridge_weight", "Ridge penalty", 0, [0, 0.01, 0.1, 1, 10, 100, 1000]),
        steps,
        level,
    ]
    rs = "let lags = $recent;\n"
    py = "lags = $recent\n"
    if direct:
        strategy = "Direct" if label.startswith("Direct") else "MultiOutput"
        rs += f"let result = multi_step(&y, lags, $steps, Strategy::{strategy}, $ridge_weight)?\n    .forecast_with_intervals($steps, $level);"
        py += (
            "result = gt."
            + label.lower().replace(" ", "_")
            + "(y, $steps, lags=lags, ridge=$ridge_weight, level=$level)"
        )
    else:
        rs += "let opts = LagRegressionOpts::new(lags).with_ridge($ridge_weight);\n"
        if predictor:
            rs += (
                time_rs
                + """let future: Vec<f64> = (y.len()..y.len()+$steps).map(|i| i as f64).collect();
let result = lag_regression_with_predictors(&y, &[&t], opts)?
    .forecast_intervals_with_predictors(&[&future], $level)?;"""
            )
            py += time_py + "future = np.arange(len(y), len(y)+$steps, dtype=float)\n"
        else:
            rs += "let result = lag_regression(&y, opts)?.forecast_with_intervals($steps, $level)?;"
        py += (
            "result = gt.lag_regression_forecast(y, $steps, lags=lags, ridge=$ridge_weight, level=$level"
            + (
                ",\n    predictors=t[:, None], future_predictors=future[:, None]"
                if predictor
                else ""
            )
            + ")"
        )
    if label == "Fit lag regression":
        py = "lags = $recent\nfit = gt.lag_regression(y, lags=lags, ridge=$ridge_weight)\nresult = fit.forecast($steps, level=$level)"
    add(
        "regression",
        label,
        fields,
        rs,
        py,
        "Longer lags leave fewer training rows. A small ridge penalty can stabilize a fit with correlated predictors.",
        interval,
        forecast=True,
    )
metric = choice(
    "metric",
    "Distance",
    "dtw",
    {
        "dtw": ["gannet::stats::Metric::dtw()", "'dtw'"],
        "euclidean": ["gannet::stats::Metric::Euclidean", "'euclidean'"],
    },
)
band = choice(
    "band",
    "DTW radius",
    "Full",
    {
        "Full": ["None", "None"],
        **{str(i): [f"Some({i})", str(i)] for i in [0, 1, 2, 3, 4, 6, 12, 24]},
    },
)
gamma = number("soft", "Soft-DTW γ", 1, [0.01, 0.1, 0.5, 1, 2, 5, 10, 50, 100])
for label in [
    "dtw",
    "euclidean",
    "sbd",
    "soft dtw",
    "soft dtw divergence",
    "lb keogh",
    "Pairwise distances",
    "Cross distances",
    "Alignment path",
    "Best shift",
]:
    fields = [
        field(
            "length",
            "Block length",
            12,
            [4, 6, 8, 10, 12, 16, 24, 36, 48, 52, 64, 96, 128],
        )
    ]
    if label in ("Pairwise distances", "Cross distances"):
        cross = label.startswith("Cross")
        fn = "cross_distances" if cross else "pairwise_distances"
        add(
            "distances",
            label,
            fields + [metric],
            "let rows: Vec<_> = y.chunks_exact($length).collect();\nlet result = "
            + fn
            + "("
            + ("&rows[..1], " if cross else "")
            + "&rows, $metric)?;",
            "rows = y[:len(y)//$length*$length].reshape(-1, $length)\nresult = gt."
            + fn
            + "("
            + ("rows[:1], " if cross else "")
            + "rows, metric=$metric)",
            "Distances from the first complete block to each block. The incomplete tail is excluded.",
            'json!({"out":result[0],"axis":"block"})',
            "stats",
        )
        continue
    fn = {"Alignment path": "dtw_path", "Best shift": "sbd_with_shift"}.get(
        label, label.replace(" ", "_")
    )
    rfn = "dtw_with_window" if label == "dtw" else fn
    rs = py = ""
    if label in ["dtw", "Alignment path"]:
        fields.append(band)
        rs = ", $band"
        py = ", window=$band"
    elif label.startswith("soft"):
        fields.append(gamma)
        rs = ", $soft"
        py = ", gamma=$soft"
    elif label == "lb keogh":
        fields.append(field("radius", "Envelope radius", 2, [0, 1, 2, 4, 6, 8, 12, 24]))
        rs = py = ", $radius"
    output = (
        'json!({"out":y[$length..2*$length],"score":result'
        + (".1" if label == "Best shift" else "")
        + "})"
    )
    if label == "Alignment path":
        output = 'json!({"out":result.1.iter().map(|v|v.1).collect::<Vec<_>>(),"score":result.0})'
    stats(
        "distances",
        label,
        fields,
        rfn + "(&y[..$length], &y[$length..2*$length]" + rs + ")",
        fn + "(y[:$length], y[$length:2*$length]" + py + ")",
        "The alignment maps each step to an index in the second block. The score is the DTW distance."
        if label == "Alignment path"
        else "Compare the first two equal-length blocks. Changing the block length changes both samples.",
        output,
    )
    recipes["distances/" + label]["rs"] = (
        recipes["distances/" + label]["rs"][:-1] + "?;"
    )


def cluster(label, fields, rs, py, output, note):
    add(
        "clustering",
        label,
        [
            field(
                "size",
                "Samples per signal",
                "size",
                [4, 6, 8, 10, 12, 16, 24, 32, 48, 52, 64, 96, 128],
            )
        ]
        + fields,
        rs,
        py,
        note,
        output,
        "models::clustering",
        cluster=True,
    )


count = field("count", "Clusters", 3, [2, 3, 4, 5, 6, 8, 12, 16])
seed = field("seed", "Random seed", 7, [0, 1, 7, 13, 21, 42, 99], "u64")
init = enum(
    "init",
    "Initialization",
    "build",
    "KMedoidsInit",
    {"build": "Build", "random": "Random"},
)
for name, opts in [
    ("kmedoids", "KMedoidsOpts"),
    ("kmeans", "KMeansOpts"),
    ("kshape", "KShapeOpts"),
]:
    fields = [count, seed]
    rs = f"let fit = {name}(&signals, {opts}::new($count).with_seed($seed)"
    py = f"fit = gt.{name}(signals, $count, seed=$seed"
    if name != "kshape":
        fields.append(
            dict(metric, default="dtw" if name == "kmedoids" else "euclidean")
        )
        rs += "\n    .with_metric($metric)"
        py += ", metric=$metric"
    if name == "kmedoids":
        fields.append(init)
        rs += ".with_init($init)"
        py += ", init=$init"
    cluster(
        name,
        fields,
        rs + ")?;\nlet result = fit.labels;",
        py + ")\nresult = fit.labels",
        'json!({"labels":result,"centers":fit.medoids,"indices":fit.medoid_indices})'
        if name == "kmedoids"
        else 'json!({"labels":result,"centers":fit.centroids})',
        "BUILD is deterministic. Choose random initialization to see how the starting medoids affect the fit."
        if name == "kmedoids"
        else "Changing the seed changes the starting groups. Compare the bold centers with their members.",
    )
for label, fn, arg, extra in [
    ("Euclidean barycenter", "euclidean_barycenter", "", ""),
    ("Shape extraction", "shape_extraction", ", None", ""),
    ("Dba", "dba", ", BarycenterOpts::new().with_window($band)", ", window=$band"),
    (
        "Soft dtw barycenter",
        "soft_dtw_barycenter",
        ", $soft, BarycenterOpts::new()",
        ", gamma=$soft",
    ),
]:
    cluster(
        label,
        [count, metric] + ([band] if fn == "dba" else [gamma] if extra else []),
        """let labels = kmedoids(&signals, KMedoidsOpts::new($count).with_metric($metric))?.labels;
let mut result = Vec::new();
for group in 0..$count {
    let members: Vec<_> = signals.iter().zip(&labels)
        .filter(|(_, label)| **label == group).map(|(row, _)| row).collect();
    result.push("""
        + fn
        + "(&members"
        + arg
        + ")?);\n}",
        "labels = gt.kmedoids(signals, $count, metric=$metric).labels\nresult = [gt."
        + fn
        + "(signals[labels == i]"
        + extra
        + ") for i in range($count)]",
        'json!({"labels":labels,"centers":result})',
        "The distance determines group membership. Each bold line summarizes one group.",
    )
for label, fn in [
    ("Precomputed k-medoids", ""),
    ("Silhouette samples", "silhouette_samples"),
    ("Silhouette score", "silhouette_score"),
    ("Adjusted rand index", "adjusted_rand_index"),
]:
    rs = """let dist = gannet::stats::pairwise_distances(&signals, $metric)?;
let fit = kmedoids_precomputed(&dist, KMedoidsOpts::new($count)
    .with_init($init).with_seed($seed))?;
let labels = fit.labels;
"""
    py = """dist = gt.pairwise_distances(signals, metric=$metric)
labels = gt.kmedoids_precomputed(dist, $count, init=$init, seed=$seed).labels
"""
    v = "truth" if fn == "adjusted_rand_index" else "dist"
    rs += "let result = " + (f"{fn}(&{v}, &labels)?" if fn else "labels.clone()") + ";"
    py += "result = " + (f"gt.{fn}({v}, labels)" if fn else "labels")
    extra = (
        ',"silhouettes":result'
        if fn == "silhouette_samples"
        else ',"score":result'
        if fn
        else ""
    )
    cluster(
        label,
        [count, dict(metric, default="euclidean"), init, seed],
        rs,
        py,
        'json!({"labels":labels,"indices":fit.medoids' + extra + "})",
        "Each medoid is an observed signal. BUILD ignores the seed. Random initialization uses it.",
    )
cluster(
    "DTW nearest neighbor",
    [field("neighbors", "Neighbors", 1, [1, 2, 3, 5, 7, 9, 11, 12, 15]), band],
    """let train = gannet::datasets::cbf(4, 42);
let rows: Vec<_> = train.x.iter().map(Vec::as_slice).collect();
let model = DtwKnn::fit(&rows, &train.y, $neighbors, $band, false)?;
let result = signals.iter().map(|row| model.predict(row)).collect::<Result<Vec<_>, _>>()?;""",
    """train = gd.cbf(4, seed=42)
model = gt.dtw_knn(train.x, train.y, k=$neighbors, window=$band)
result = model.predict(signals)""",
    'json!({"labels":result})',
    "Each prediction uses the majority class among the nearest training signals. A wider radius allows more time warping.",
)

# 7. ARIMA
method = enum(
    "method",
    "Estimation",
    "css",
    "ArimaMethod",
    {"css": "Css", "mle": "Mle", "css-mle": "CssMle"},
)


def orders(auto, seasonal):
    fields = []
    for k, title in zip(
        "pdqPDQ" if seasonal else "pdq",
        [
            "AR",
            "Differences",
            "MA",
            "Seasonal AR",
            "Seasonal differences",
            "Seasonal MA",
        ],
    ):
        fields.append(
            field(
                "order" + k,
                ("Max " if auto else "") + title + " (" + k + ")",
                dict(p=5, d=2, q=5, P=2, D=1, Q=2)[k] if auto else "order" + k,
                list(range(3 if k in "dPDQ" else 6)),
                "u32",
            )
        )
    return fields + ([period("u32")] if seasonal else []) + [method]


for label in [
    "ARIMA(1, 1, 1)",
    "ARIMA(1, 1, 0)",
    "ARIMA(0, 1, 1)",
    "Seasonal ARIMA",
    "ARIMAX",
]:
    seasonal = label == "Seasonal ARIMA"
    fields = orders(False, seasonal)
    opts = (
        "ArimaOpts::"
        + ("seasonal" if seasonal else "new")
        + "($orderp, $orderd, $orderq"
        + (", $orderP, $orderD, $orderQ, $period" if seasonal else "")
        + ").with_method($method)"
    )
    py = (
        "gt.arima_forecast(y, $steps, order=($orderp, $orderd, $orderq), method=$method"
        + (
            ",\n    seasonal_order=($orderP, $orderD, $orderQ, $period)"
            if seasonal
            else ""
        )
    )
    note = "AR terms use past observations. MA terms use past errors. Differencing removes changes in level, but too many differences can amplify noise."
    if label == "ARIMAX":
        add(
            "arima",
            label,
            fields + [steps, level],
            """let t: Vec<_> = (0..y.len()).map(|i| i as f64 / 12.0).collect();
let future: Vec<_> = (y.len()..y.len()+$steps).map(|i| i as f64 / 12.0).collect();
let opts = """
            + opts
            + """;
let result = arima_with_predictors(&y, &[&t], opts)?
    .forecast_intervals_with_predictors(&[&future], $level);""",
            "t = np.arange(len(y)) / 12.0\nfuture = np.arange(len(y), len(y) + $steps) / 12.0\nresult = "
            + py
            + ",\n    predictors=t[:, None], future_predictors=future[:, None], level=$level)",
            "The predictor advances by one every 12 observations. Intervals assume its future values are known.",
            interval,
            forecast=True,
        )
    else:
        forecast(
            "arima",
            label,
            fields,
            "arima(&y, opts)?",
            py + ")",
            note,
            "let opts = " + opts + ";\n",
        )
for seasonal in [False, True]:
    opts = "AutoArimaOpts::" + ("seasonal($period)" if seasonal else "new()")
    args = "period=" + ("$period" if seasonal else "0")
    for k in "pdqPDQ" if seasonal else "pdq":
        opt = "max_" + ("seasonal_" if k.isupper() else "") + k.lower()
        opts += "\n    .with_" + opt + "($order" + k + ")"
        args += f", {opt}=$order{k}"
    forecast(
        "auto_arima",
        "Seasonal search" if seasonal else "Nonseasonal search",
        orders(True, seasonal),
        "auto_arima(&y, opts)?",
        "gt.auto_arima_forecast(y, $steps, method=$method,\n    " + args + ")",
        "These limits bound the search. Wider searches take longer and may favor unnecessarily complex models.",
        "let opts = " + opts + ".with_method($method);\n",
    )
