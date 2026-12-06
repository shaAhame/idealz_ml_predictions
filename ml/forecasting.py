"""Multi-step forecasting shared by training (backtests), the batch job and the API.

Strategy: recursive (one global model, predict day t, feed the prediction back as
history for t+1). Only `cfg.lookback_days()` of history are carried, which keeps
API latency low and is exactly enough to reproduce the training features.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ml.data_loader import SERIES_KEYS
from ml.features import FeatureConfig, add_features, lookback_start

ForecastFn = Callable[[pd.DataFrame, pd.Timestamp, int], pd.DataFrame]


def recursive_forecast(
    pipeline: Pipeline,
    cfg: FeatureConfig,
    history: pd.DataFrame,
    start: dt.date | pd.Timestamp,
    horizon: int,
    events: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Forecast `horizon` days from `start` for every series in `history`.

    `history` is a dense panel [sale_date, *SERIES_KEYS, y] that must end on
    start - 1 day (build it with features.build_panel(end_date=start - 1)).
    Returns [sale_date, *SERIES_KEYS, step, y_pred].
    """
    start = pd.Timestamp(start)
    if history.empty:
        return pd.DataFrame(columns=["sale_date", *SERIES_KEYS, "step", "y_pred"])
    last = history["sale_date"].max()
    if last != start - pd.Timedelta(days=1):
        raise ValueError(f"history must end the day before start ({start.date()}), it ends {last.date()}")

    work = history.loc[history["sale_date"] >= lookback_start(start, cfg), ["sale_date", *SERIES_KEYS, "y"]]
    series = history[SERIES_KEYS].drop_duplicates().reset_index(drop=True)
    cols = cfg.feature_columns()
    outputs: list[pd.DataFrame] = []

    for step in range(horizon):
        day = start + pd.Timedelta(days=step)
        work = pd.concat([work, series.assign(sale_date=day, y=np.nan)], ignore_index=True)
        feats = add_features(work, cfg, events)
        rows = feats.index[feats["sale_date"] == day]
        preds = np.clip(pipeline.predict(feats.loc[rows, cols]), 0.0, None)
        work.loc[rows, "y"] = preds
        outputs.append(feats.loc[rows, ["sale_date", *SERIES_KEYS]].assign(step=step + 1, y_pred=preds))

    return pd.concat(outputs, ignore_index=True)


def model_forecast(
    near: Pipeline,
    cfg: FeatureConfig,
    history: pd.DataFrame,
    start: dt.date | pd.Timestamp,
    horizon: int,
    far: Pipeline | None = None,
    calibration: dict[str, float] | None = None,
    events: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The production forecast: recursive model for every day, days 8-14 replaced by
    the direct model when there is one, then the bias calibration. Same contract as
    recursive_forecast. Extra columns y_pred_near / y_pred_far keep the raw parts."""
    from ml.direct import apply_calibration, direct_forecast  # avoid an import cycle

    fc = recursive_forecast(near, cfg, history, start, horizon, events).rename(columns={"y_pred": "y_pred_near"})
    fc["y_pred_far"] = np.nan
    if far is not None and not fc.empty:
        far_fc = direct_forecast(far, cfg, history, pd.Timestamp(start), horizon, events)
        if not far_fc.empty:
            keys = ["sale_date", *SERIES_KEYS]
            fc = fc.drop(columns="y_pred_far").merge(
                far_fc[[*keys, "y_pred"]].rename(columns={"y_pred": "y_pred_far"}), on=keys, how="left")
    fc["y_pred"] = fc["y_pred_far"].fillna(fc["y_pred_near"])
    return apply_calibration(fc, calibration)


def seasonal_naive_forecast(history: pd.DataFrame, start: dt.date | pd.Timestamp, horizon: int) -> pd.DataFrame:
    """Baseline: repeat the last observed week (same weekday, 7 days earlier)."""
    start = pd.Timestamp(start)
    last_week = history.loc[history["sale_date"] >= start - pd.Timedelta(days=7)]
    out = []
    for step in range(horizon):
        day = start + pd.Timedelta(days=step)
        src = start - pd.Timedelta(days=7) + pd.Timedelta(days=step % 7)
        rows = last_week.loc[last_week["sale_date"] == src, [*SERIES_KEYS, "y"]]
        out.append(rows.assign(sale_date=day, step=step + 1).rename(columns={"y": "y_pred"}))
    known = history[SERIES_KEYS].drop_duplicates()
    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=[*SERIES_KEYS, "y_pred"])
    # series that did not exist a week ago -> 0
    full = known.merge(pd.DataFrame({"sale_date": pd.date_range(start, periods=horizon, freq="D")}), how="cross")
    full["step"] = (full["sale_date"] - start).dt.days + 1
    res = full.merge(res, on=["sale_date", *SERIES_KEYS, "step"], how="left")
    res["y_pred"] = res["y_pred"].fillna(0.0)
    return res[["sale_date", *SERIES_KEYS, "step", "y_pred"]]


def rolling_origin_backtest(
    panel: pd.DataFrame,
    forecast_fn: ForecastFn,
    eval_start: dt.date | pd.Timestamp,
    eval_end: dt.date | pd.Timestamp,
    horizon: int,
    step_days: int,
) -> pd.DataFrame:
    """Simulate production: at each origin, forecast `horizon` days using only data
    before the origin. Returns [sale_date, *SERIES_KEYS, origin, step, y_true, y_pred]
    restricted to dates inside [eval_start, eval_end]."""
    eval_start, eval_end = pd.Timestamp(eval_start), pd.Timestamp(eval_end)
    results: list[pd.DataFrame] = []
    origin = eval_start
    while origin <= eval_end:
        history = panel.loc[panel["sale_date"] < origin]
        h = min(horizon, int((eval_end - origin).days) + 1)
        fc = forecast_fn(history, origin, h)
        actual = panel.loc[(panel["sale_date"] >= origin) & (panel["sale_date"] <= origin + pd.Timedelta(days=h - 1))]
        merged = fc.merge(actual.rename(columns={"y": "y_true"}), on=["sale_date", *SERIES_KEYS], how="inner")
        results.append(merged.assign(origin=origin))
        origin += pd.Timedelta(days=step_days)
    return pd.concat(results, ignore_index=True)


def weekly_origins(cutoff: dt.date | pd.Timestamp, n_weeks: int) -> list[pd.Timestamp]:
    """Origins every 7 days, aligned so the LAST origin is cutoff - 6: every window
    then has at least 7 days of actuals, and a model retrained weekly has its data_end
    exactly one day before an origin (needed for the same-window champion check)."""
    end = pd.Timestamp(cutoff) + pd.Timedelta(days=1)
    return [end - pd.Timedelta(days=7 * k) for k in range(n_weeks, 0, -1)]


def backtest_at_origins(
    panel: pd.DataFrame,
    forecast_fn: ForecastFn,
    origins: list[pd.Timestamp],
    eval_end: dt.date | pd.Timestamp,
    horizon: int,
) -> pd.DataFrame:
    """Like rolling_origin_backtest but for an explicit list of origins."""
    eval_end = pd.Timestamp(eval_end)
    results: list[pd.DataFrame] = []
    for origin in origins:
        history = panel.loc[panel["sale_date"] < origin]
        h = min(horizon, int((eval_end - origin).days) + 1)
        if h < 1 or history.empty:
            continue
        fc = forecast_fn(history, origin, h)
        actual = panel.loc[(panel["sale_date"] >= origin) & (panel["sale_date"] <= origin + pd.Timedelta(days=h - 1))]
        merged = fc.merge(actual.rename(columns={"y": "y_true"}), on=["sale_date", *SERIES_KEYS], how="inner")
        results.append(merged.assign(origin=origin))
    if not results:
        return pd.DataFrame(columns=["sale_date", *SERIES_KEYS, "step", "y_pred", "y_true", "origin"])
    return pd.concat(results, ignore_index=True)
