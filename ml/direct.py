"""Direct model for forecast days 8-14, and bias calibration.

Why a direct model: the recursive model predicts day t+1 from its own prediction for
day t. Small errors (and the Tweedie model's habit of predicting a little low) are fed
back in and pile up, so days 8-14 drift downwards. The direct model predicts each of
days 8-14 straight from data known at the forecast origin, with no feedback.

Leakage rule (tested in tests/test_direct.py): a row for target day t made at origin o
(o = the last day with actuals, t = o + h, 8 <= h <= 14) only reads y at dates <= o:
  * origin features = the normal features of day o+1 (they read y <= o);
  * target features = y at t-14, t-21, t-28, t-35 (t-14 = o + h - 14 <= o) and the
    calendar of day t (known in advance);
  * horizon h.

Calibration: walk-forward forecasts can be consistently low (or high). We measure the
ratio actual/forecast of TOTALS per horizon bucket and multiply future forecasts by it.
In the test each origin only uses errors from days before that origin, so the test
never grades its own homework.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ml.data_loader import SERIES_KEYS
from ml.events import EVENT_FEATURES
from ml.features import CALENDAR_FEATURES, HOLIDAY_FEATURES, FeatureConfig, _calendar, add_features

FAR_FROM, FAR_TO = 8, 14
TARGET_LAGS: tuple[int, ...] = (14, 21, 28, 35)
CAL_MIN, CAL_MAX = 0.8, 1.5         # never move a forecast by more than this
CAL_MIN_POINTS = 30                 # series-days needed before a bucket is calibrated


# ----------------------------------------------------------------------------
# Direct model features
# ----------------------------------------------------------------------------
def origin_columns(cfg: FeatureConfig) -> list[str]:
    cols = [f"lag_{k}" for k in cfg.lags]
    for w in cfg.rolling_windows:
        cols += [f"roll_mean_{w}", f"roll_std_{w}"]
    return [*cols, "same_dow_mean_4w", "zero_share_28"]


def target_calendar_columns(cfg: FeatureConfig) -> list[str]:
    allowed = set(cfg.feature_columns())
    cal = [c for c in CALENDAR_FEATURES if c in allowed]
    return cal + ([c for c in HOLIDAY_FEATURES if c in allowed] if cfg.holiday_country else [])


def target_event_columns(cfg: FeatureConfig) -> list[str]:
    return list(EVENT_FEATURES) if cfg.events else []


def far_feature_columns(cfg: FeatureConfig) -> list[str]:
    return [*SERIES_KEYS, "horizon",
            *[f"o_{c}" for c in origin_columns(cfg)],
            *[f"t_lag_{k}" for k in TARGET_LAGS], "t_same_dow_mean_4w",
            *[f"t_{c}" for c in target_calendar_columns(cfg)],
            *[f"t_{c}" for c in target_event_columns(cfg)]]


def far_frame(feats: pd.DataFrame, cfg: FeatureConfig, horizons: Iterable[int] = range(FAR_FROM, FAR_TO + 1)
              ) -> pd.DataFrame:
    """Rows [sale_date (= target day t), *SERIES_KEYS, horizon, y, far features].

    `feats` = add_features(panel) of a DENSE panel (one row per series per day), so a
    shift of k rows within a series is a shift of k days. `y` may be NaN for future days.
    """
    df = feats.sort_values([*SERIES_KEYS, "sale_date"]).reset_index(drop=True)
    keys = [df[k] for k in SERIES_KEYS]
    y = df["y"].astype(float)
    g = y.groupby(keys, sort=False)
    t_lags = {f"t_lag_{k}": g.shift(k) for k in TARGET_LAGS}
    t_block = pd.DataFrame(t_lags)
    t_block["t_same_dow_mean_4w"] = t_block.mean(axis=1, skipna=True)
    cal = _calendar(df["sale_date"], cfg)[target_calendar_columns(cfg)].add_prefix("t_")
    if cfg.events:  # the target day's own event flags (add_features put them on the row)
        cal = pd.concat([cal, df[target_event_columns(cfg)].add_prefix("t_")], axis=1)
    ocols = origin_columns(cfg)
    o_grouped = df[ocols].groupby(keys, sort=False)

    parts = []
    for h in horizons:
        # origin row d = o + 1 = t - (h - 1): shift the origin features forward by h-1 days
        o_block = o_grouped.shift(h - 1).add_prefix("o_")
        part = pd.concat([df[["sale_date", *SERIES_KEYS, "y"]], o_block, t_block, cal], axis=1)
        part["horizon"] = h
        parts.append(part.loc[part["o_lag_1"].notna()])
    out = pd.concat(parts, ignore_index=True)
    return out[["sale_date", "y", *far_feature_columns(cfg)]]  # feature columns include SERIES_KEYS


def far_xy(frame: pd.DataFrame, cfg: FeatureConfig) -> tuple[pd.DataFrame, pd.Series]:
    return frame.loc[:, far_feature_columns(cfg)], frame["y"]


def direct_forecast(pipeline: Pipeline, cfg: FeatureConfig, history: pd.DataFrame, start: pd.Timestamp,
                    horizon: int, events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Predict steps FAR_FROM..min(horizon, FAR_TO) from `history` (dense panel ending
    the day before `start`). Returns [sale_date, *SERIES_KEYS, step, y_pred]."""
    start = pd.Timestamp(start)
    last_step = min(horizon, FAR_TO)
    if last_step < FAR_FROM or history.empty:
        return pd.DataFrame(columns=["sale_date", *SERIES_KEYS, "step", "y_pred"])
    keep_from = start - pd.Timedelta(days=cfg.lookback_days() + max(TARGET_LAGS))
    work = history.loc[history["sale_date"] >= keep_from, ["sale_date", *SERIES_KEYS, "y"]]
    series = history[SERIES_KEYS].drop_duplicates()
    future = series.merge(pd.DataFrame({"sale_date": pd.date_range(start, periods=last_step, freq="D")}),
                          how="cross").assign(y=np.nan)
    feats = add_features(pd.concat([work, future], ignore_index=True), cfg, events)
    frame = far_frame(feats, cfg, horizons=range(FAR_FROM, last_step + 1))
    frame = frame.loc[frame["sale_date"] == start + pd.to_timedelta(frame["horizon"] - 1, unit="D")]
    preds = np.clip(pipeline.predict(far_xy(frame, cfg)[0]), 0.0, None)
    return frame[["sale_date", *SERIES_KEYS]].assign(step=frame["horizon"].to_numpy(), y_pred=preds)


# ----------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------
def bucket_of(step: int | pd.Series) -> Any:
    if isinstance(step, pd.Series):
        return np.where(step <= FAR_FROM - 1, "d1_7", "d8_14")
    return "d1_7" if step <= FAR_FROM - 1 else "d8_14"


def calibration_factors(rows: pd.DataFrame, pred_col: str = "y_pred") -> dict[str, float]:
    """actual/forecast ratio of totals per horizon bucket, clipped to [CAL_MIN, CAL_MAX]."""
    out: dict[str, float] = {}
    if rows.empty:
        return out
    b = bucket_of(rows["step"])
    for name in ("d1_7", "d8_14"):
        sub = rows.loc[b == name]
        pred = float(sub[pred_col].sum())
        if len(sub) < CAL_MIN_POINTS or pred <= 0:
            continue
        out[name] = float(np.clip(sub["y_true"].sum() / pred, CAL_MIN, CAL_MAX))
    return out


def apply_calibration(fc: pd.DataFrame, factors: dict[str, float] | None, pred_col: str = "y_pred") -> pd.DataFrame:
    if not factors:
        return fc
    f = pd.Series(bucket_of(fc["step"]), index=fc.index).map(factors).fillna(1.0)
    return fc.assign(**{pred_col: fc[pred_col] * f})


def calibrate_walk_forward(bt: pd.DataFrame, pred_col: str = "y_pred") -> tuple[pd.Series, dict[str, float]]:
    """Out-of-sample calibration of a walk-forward backtest.

    Each origin gets factors from backtest rows whose day is BEFORE that origin (the
    actuals a real forecast at that origin could have known). Returns the calibrated
    predictions (aligned to bt.index) and the factors from all rows (for serving)."""
    out = bt[pred_col].astype(float).copy()
    for origin in sorted(bt["origin"].unique()):
        known = bt.loc[bt["sale_date"] < origin]
        factors = calibration_factors(known, pred_col)
        idx = bt.index[bt["origin"] == origin]
        out.loc[idx] = apply_calibration(bt.loc[idx], factors, pred_col)[pred_col]
    return out, calibration_factors(bt, pred_col)
