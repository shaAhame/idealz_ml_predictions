from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.direct import (
    CAL_MAX,
    FAR_FROM,
    FAR_TO,
    apply_calibration,
    calibrate_walk_forward,
    calibration_factors,
    direct_forecast,
    far_feature_columns,
    far_frame,
)
from ml.features import FeatureConfig, add_features

CFG = FeatureConfig(holiday_country="LK", yearly_calendar=False)


def _panel(days: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=days, freq="D")
    return pd.concat([pd.DataFrame({"sale_date": dates, "location": loc, "category": "X",
                                    "y": rng.gamma(2.0, 50.0, days).round(0)}) for loc in ("A", "B")],
                     ignore_index=True)


def test_far_rows_only_read_data_up_to_the_origin() -> None:
    panel = _panel()
    frame = far_frame(add_features(panel, CFG), CFG)
    target, h = pd.Timestamp("2026-03-20"), 10
    origin = target - pd.Timedelta(days=h)
    cols = far_feature_columns(CFG)
    row = frame.loc[(frame["sale_date"] == target) & (frame["horizon"] == h) & (frame["location"] == "A"), cols]

    changed = panel.copy()
    changed.loc[changed["sale_date"] > origin, "y"] = 1e9  # everything after the origin is "unknown"
    frame2 = far_frame(add_features(changed, CFG), CFG)
    row2 = frame2.loc[(frame2["sale_date"] == target) & (frame2["horizon"] == h) & (frame2["location"] == "A"), cols]
    pd.testing.assert_frame_equal(row.reset_index(drop=True), row2.reset_index(drop=True))


def test_far_frame_aligns_origin_and_target() -> None:
    panel = _panel()
    frame = far_frame(add_features(panel, CFG), CFG)
    r = frame.loc[(frame["sale_date"] == "2026-03-20") & (frame["horizon"] == 8) & (frame["location"] == "B")].iloc[0]
    y = panel.loc[panel["location"] == "B"].set_index("sale_date")["y"]
    assert r["o_lag_1"] == y[pd.Timestamp("2026-03-12")]   # origin = target - 8 days
    assert r["t_lag_14"] == y[pd.Timestamp("2026-03-06")]
    assert r["y"] == y[pd.Timestamp("2026-03-20")]
    assert set(frame["horizon"]) == set(range(FAR_FROM, FAR_TO + 1))


def test_direct_forecast_contract() -> None:
    from ml.direct import far_xy
    from ml.model import fit_fixed

    panel = _panel()
    frame = far_frame(add_features(panel, CFG), CFG)
    X, y = far_xy(frame, CFG)
    model = fit_fixed(X, y, ["location", "category"], 30)
    start = panel["sale_date"].max() + pd.Timedelta(days=1)
    fc = direct_forecast(model, CFG, panel, start, 14)
    assert sorted(fc["step"].unique()) == list(range(FAR_FROM, FAR_TO + 1))
    assert len(fc) == 2 * 7 and (fc["y_pred"] >= 0).all()
    assert (fc["sale_date"] == start + pd.to_timedelta(fc["step"] - 1, unit="D")).all()
    assert direct_forecast(model, CFG, panel, start, 7).empty


def test_calibration_factors_are_clipped_and_out_of_sample() -> None:
    days = pd.date_range("2026-01-01", periods=28, freq="D")
    rows = []
    for k, origin in enumerate(days[::7]):
        for s in range(14):
            d = origin + pd.Timedelta(days=s)
            rows += [{"origin": origin, "sale_date": d, "step": s + 1, "location": loc, "category": "X",
                      "y_true": 100.0 * (k + 1), "y_pred": 50.0} for loc in "ABCDE"]
    bt = pd.DataFrame(rows)
    cal, final = calibrate_walk_forward(bt)
    first = bt["origin"] == days[0]
    assert (cal[first] == 50.0).all()                 # nothing known before the first origin
    assert final["d1_7"] == pytest.approx(CAL_MAX)    # ratio 2-8x, clipped
    second = bt.index[(bt["origin"] == days[7]) & (bt["step"] <= 7)]
    assert cal[second].tolist() == pytest.approx([50.0 * CAL_MAX] * len(second))
    assert calibration_factors(bt.head(5)) == {}      # too few points


def test_apply_calibration_by_bucket() -> None:
    fc = pd.DataFrame({"step": [1, 7, 8, 14, 20], "y_pred": [10.0] * 5})
    out = apply_calibration(fc, {"d1_7": 1.1, "d8_14": 1.2})
    assert out["y_pred"].tolist() == pytest.approx([11, 11, 12, 12, 12])
    assert apply_calibration(fc, None) is fc


def test_old_bundles_without_far_model_still_forecast(trained) -> None:
    from ml.registry import load_bundle

    b = load_bundle(trained.artifact_dir / "model.joblib")
    b.__dict__.pop("far_pipeline", None)   # what a bundle pickled before this change looks like
    b.__dict__.pop("calibration", None)
    dates = pd.date_range("2026-01-01", periods=90, freq="D")
    hist = pd.DataFrame({"sale_date": dates, "location": "ISEVEN", "category": "ACCESSORIES",
                         "y": np.full(90, 50000.0)})
    fc = b.forecast(hist, dates[-1] + pd.Timedelta(days=1), 14)
    assert list(fc.columns) == ["sale_date", "location", "category", "step", "y_pred"]
    assert len(fc) == 14
    assert "pipeline" not in b.metadata() and "far_pipeline" not in b.metadata()


def test_choose_variant_prefers_simpler_on_ties() -> None:
    from ml.train import choose_variant

    s = {"recursive": {"wape": 0.4005}, "recursive+calibration": {"wape": 0.4000},
         "direct_8_14": {"wape": 0.38}, "direct_8_14+calibration": {"wape": 0.3795}}
    assert choose_variant(s) == "direct_8_14"
    assert choose_variant({"recursive": {"wape": 0.4}, "recursive+calibration": {"wape": 0.3995}}) == "recursive"
