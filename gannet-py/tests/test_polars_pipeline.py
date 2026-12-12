"""Fit-on-train transforms and backtesting as Polars expressions."""

import datetime as dt

import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose

import gannet_ts as gt
import gannet_ts.polars as gp

CUTOFF = 150


@pytest.fixture(scope="module")
def frame(monthly) -> pl.DataFrame:
    months = pl.date_range(dt.date(2005, 1, 1), dt.date(2021, 8, 1), "1mo", eager=True)
    return pl.DataFrame({"month": months, "y": monthly[:200]}).with_columns(
        train=pl.int_range(pl.len()) < CUTOFF
    )


@pytest.fixture(scope="module")
def shuffled(frame) -> pl.DataFrame:
    return frame.sample(fraction=1.0, shuffle=True, seed=3)


TRAINED = [
    ("standardize", lambda **o: gp.standardize("y", **o), gt.StandardScaler),
    ("min_max_scale", lambda **o: gp.min_max_scale("y", **o), gt.MinMaxScaler),
    ("robust_scale", lambda **o: gp.robust_scale("y", **o), gt.RobustScaler),
    (
        "quantile_transform",
        lambda **o: gp.quantile_transform("y", output="normal", **o),
        lambda: gt.QuantileTransformer(output="normal"),
    ),
    ("box_cox", lambda **o: gp.box_cox("y", **o), gt.BoxCox),
    (
        "box_cox_guerrero",
        lambda **o: gp.box_cox("y", "guerrero", period=12, **o),
        lambda: gt.BoxCox("guerrero", period=12),
    ),
    ("yeo_johnson", lambda **o: gp.yeo_johnson("y", **o), gt.YeoJohnson),
    ("detrend", lambda **o: gp.detrend("y", 2, **o), lambda: gt.Detrender(2)),
    ("deseasonalize", lambda **o: gp.deseasonalize("y", 12, **o), lambda: gt.Deseasonalizer(12)),
]


@pytest.mark.parametrize("name,expr,make", TRAINED, ids=[t[0] for t in TRAINED])
def test_train_rows_set_the_parameters(frame, name, expr, make):
    y = frame["y"].to_numpy()
    want = make().fit(y[:CUTOFF]).transform(y)
    got = frame.select(expr(train="train"))["y"].to_numpy()
    assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    # Fitting on the train rows is not the same as fitting on them all.
    everything = frame.select(expr())["y"].to_numpy()
    assert not np.allclose(got, everything)


ORDERED = [t for t in TRAINED if t[0] in ("box_cox_guerrero", "detrend", "deseasonalize")]


@pytest.mark.parametrize("name,expr,make", ORDERED, ids=[t[0] for t in ORDERED])
def test_by_puts_shuffled_rows_in_order_first(frame, shuffled, name, expr, make):
    want = frame.select("month", expr(train="train")).sort("month")
    got = shuffled.select("month", expr(train="train", by="month")).sort("month")
    assert_allclose(got["y"].to_numpy(), want["y"].to_numpy(), rtol=1e-12)


def test_an_unordered_scaler_ignores_row_order(frame, shuffled):
    want = frame.select("month", gp.standardize("y", train="train")).sort("month")
    got = shuffled.select("month", gp.standardize("y", train="train")).sort("month")
    assert_allclose(got["y"].to_numpy(), want["y"].to_numpy(), rtol=1e-12)


def test_train_works_per_group(frame):
    two = pl.concat(
        [
            frame.with_columns(g=pl.lit("a")),
            frame.with_columns(g=pl.lit("b"), y=pl.col("y") * 3 + 7),
        ]
    )
    out = two.with_columns(z=gp.standardize("y", train="train").over("g"))
    a = out.filter(pl.col("g") == "a")["z"].to_numpy()
    b = out.filter(pl.col("g") == "b")["z"].to_numpy()
    assert_allclose(a, b, rtol=1e-10, atol=1e-10)


def test_train_must_be_usable(frame):
    with pytest.raises(pl.exceptions.ComputeError, match="boolean"):
        frame.select(gp.standardize("y", train="y"))
    with pytest.raises(pl.exceptions.ComputeError, match="selects no rows"):
        frame.select(gp.standardize("y", train=pl.lit(False)))
    with pytest.raises(pl.exceptions.ComputeError, match="earliest rows"):
        frame.select(gp.detrend("y", train=pl.int_range(pl.len()) >= 50))


INVERTED = [
    ("standardize", {}, lambda **o: gp.standardize("y", **o)),
    ("min_max_scale", {}, lambda **o: gp.min_max_scale("y", **o)),
    ("robust_scale", {}, lambda **o: gp.robust_scale("y", **o)),
    ("quantile_transform", {"output": "normal"}, lambda **o: gp.quantile_transform("y", output="normal", **o)),
    ("box_cox", {}, lambda **o: gp.box_cox("y", **o)),
    ("box_cox", {"lmbda": "guerrero", "period": 12}, lambda **o: gp.box_cox("y", "guerrero", period=12, **o)),
    ("yeo_johnson", {"lmbda": 0.3}, lambda **o: gp.yeo_johnson("y", 0.3, **o)),
]


@pytest.mark.parametrize("name,params,forward", INVERTED, ids=[f"{t[0]}{i}" for i, t in enumerate(INVERTED)])
@pytest.mark.parametrize("train", [None, "train"])
def test_inverse_transform_undoes_the_transform(frame, name, params, forward, train):
    options = {} if train is None else {"train": train}
    out = frame.with_columns(z=forward(**options)).with_columns(
        back=gp.inverse_transform("z", name, reference="y", **options, **params)
    )
    # The quantile map is flat outside the training range, so only the
    # training rows come back exactly.
    rows = slice(0, CUTOFF) if name == "quantile_transform" else slice(None)
    # It also interpolates between landmarks, which costs a few digits.
    rtol = 1e-5 if name == "quantile_transform" else 1e-8
    assert_allclose(out["back"].to_numpy()[rows], out["y"].to_numpy()[rows], rtol=rtol)


def test_inverse_transform_brings_a_forecast_back(frame):
    y = frame["y"].to_numpy()
    scaler = gt.StandardScaler().fit(y)
    want = scaler.inverse_transform(gt.forecast(scaler.transform(y), 6, "theta", period=12).mean)
    two = pl.concat([frame.with_columns(g=pl.lit("a")), frame.with_columns(g=pl.lit("b"))])
    scaled = gp.forecast(gp.standardize("y"), "theta", steps=6, period=12).struct.field("mean")
    out = two.group_by("g").agg(
        back=gp.inverse_transform(scaled, "standardize", reference="y")
    )
    for row in out["back"]:
        assert_allclose(row.to_numpy(), want, rtol=1e-10)


def test_inverse_transform_checks_its_arguments():
    with pytest.raises(ValueError, match="does not know"):
        gp.inverse_transform("z", "detrend", reference="y")
    with pytest.raises(ValueError, match="does not take"):
        gp.inverse_transform("z", "standardize", reference="y", period=12)


def unpack(frame: pl.DataFrame, expr: pl.Expr) -> pl.DataFrame:
    return frame.select(expr.alias("bt")).unnest("bt")


@pytest.mark.parametrize("window", ["expanding", "sliding"])
def test_backtest_matches_the_array_backtest(frame, window):
    y = frame["y"].to_numpy()
    settings = dict(horizon=6, initial_train=120, step=12, gap=1, window=window, level=90.0)
    want = gt.backtest(y, "theta", period=12, **settings)
    got = unpack(frame, gp.backtest("y", "theta", period=12, **settings))
    assert got.columns == ["fold", "step", "lead", "actual", "forecast", "lower", "upper"]
    assert got.height == len(want) * 6
    assert got["fold"].to_list() == [i for i in range(len(want)) for _ in range(6)]
    assert got["step"].to_list() == list(range(1, 7)) * len(want)
    assert got["lead"].to_list() == list(range(2, 8)) * len(want)
    for name in ("actual", "forecast", "lower", "upper"):
        assert_allclose(got[name].to_numpy(), getattr(want, name).ravel(), rtol=1e-12)


def test_backtest_dates_its_rows_and_orders_shuffled_input(frame, shuffled):
    settings = dict(horizon=6, initial_train=120, period=12)
    want = gt.backtest(frame["y"].to_numpy(), "holt_winters", **settings)
    got = unpack(shuffled, gp.backtest("y", "holt_winters", by="month", every="1mo", **settings))
    assert got.columns == ["fold", "step", "lead", "month", "actual", "forecast"]
    assert_allclose(got["forecast"].to_numpy(), want.forecast.ravel(), rtol=1e-12)
    assert got["lead"].equals(got["step"])
    months = frame["month"]
    tests = [i for fold in want.folds for i in range(fold.test.start, fold.test.stop)]
    assert got["month"].to_list() == [months[i] for i in tests]


def test_backtest_scores_per_group_and_fold(frame):
    two = pl.concat(
        [frame.with_columns(g=pl.lit("a")), frame.with_columns(g=pl.lit("b"), y=pl.col("y") * 2)]
    )
    want = gt.backtest(frame["y"].to_numpy(), "naive", horizon=12, initial_train=100)
    out = (
        two.group_by("g")
        .agg(bt=gp.backtest("y", "naive", horizon=12, initial_train=100))
        .explode("bt")
        .unnest("bt")
        .group_by("g", "fold")
        .agg(mae=gp.mae("actual", "forecast"))
        .sort("g", "fold")
    )
    a = out.filter(pl.col("g") == "a")["mae"].to_numpy()
    b = out.filter(pl.col("g") == "b")["mae"].to_numpy()
    assert_allclose(a, want.scores("mae"), rtol=1e-12)
    assert_allclose(b, 2 * want.scores("mae"), rtol=1e-12)


def test_backtest_reports_problems(frame):
    with pytest.raises(pl.exceptions.ComputeError, match="too few"):
        frame.select(gp.backtest("y", "naive", horizon=12, initial_train=500))
    with pytest.raises(pl.exceptions.ComputeError, match="no prediction intervals"):
        frame.select(gp.backtest("y", "croston", horizon=3, initial_train=100, level=90.0))
