from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml import brands
from ml.config import Settings

S = Settings(_env_file=None)


def _tx(rows: list[tuple[str, str, str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["sale_date", "location", "category", "item", "model"])


def test_spellings_are_merged_and_look_alikes_reported() -> None:
    tx = _tx([("2026-11-01", "Marino ", "device", "Apple", "iPhone 15 Pro"),
              ("2026-11-01", "MARINO", "DEVICE", "APPLE", "IPHONE15PRO"),
              ("2026-11-02", "MARINO", "DEVICE", " apple", "iphone-15 pro"),
              ("2026-11-02", "MARINO", "DEVICE", "SAMSUNG", "S24"),
              ("2026-11-02", "MARINO", "DEVICE", "SAMSUMG", "S24"),
              ("2026-11-03", "MARINO", "ACCESSORIES", "", "")])
    lines, rep = brands.lines_from_transactions(tx)
    apple = lines.loc[lines["brand_key"] == "APPLE"]
    assert apple["n"].sum() == 3 and apple["model_key"].unique().tolist() == ["IPHONE15PRO"]
    assert set(apple["brand"]) == {"APPLE"}                       # one display name per key
    assert ["SAMSUMG", "SAMSUNG"] in rep["look_alike"]
    assert any("APPLE" in m for m in rep["merged"]) is False      # "Apple"/"APPLE" clean to the same text
    assert any(len(m) == 3 for m in rep["merged"])                # three model spellings merged
    assert lines.loc[lines["category"] == "ACCESSORIES", "brand_key"].tolist() == [brands.UNKNOWN]
    assert set(lines["location"]) == {"MARINO"}


def _lines(days: int = 70) -> pd.DataFrame:
    rows = []
    for d in pd.date_range("2026-09-01", periods=days, freq="D"):
        for loc in ("A", "B"):
            rows += [(d, loc, "DEVICE", "APPLE", "APPLE", "IP15", "IP15", 6),
                     (d, loc, "DEVICE", "SAMSUNG", "SAMSUNG", "S24", "S24", 3),
                     (d, loc, "DEVICE", "NOKIA", "NOKIA", "", "", 1 if d.day % 5 == 0 else 0),
                     (d, loc, "ACCESSORIES", "CASE", "CASE", "", "", 10)]
    df = pd.DataFrame(rows, columns=brands.LINE_COLUMNS)
    return df.loc[df["n"] > 0].reset_index(drop=True)


def test_shares_sum_to_one_and_small_brands_go_to_other() -> None:
    lines = _lines()
    end = pd.Timestamp("2026-11-01")
    sh = brands.shares(lines, ["location", "category"], ["brand_key"], end, S)
    assert sh.groupby(["location", "category"])["share"].sum().to_numpy() == pytest.approx(1.0)
    grp = pd.DataFrame({"location": ["A", "A"], "category": ["DEVICE", "ACCESSORIES"], "pred": [90.0, 70.0]})
    split = brands.split_brands(grp, lines, end, S)
    assert split.groupby("category")["pred"].sum().to_dict() == pytest.approx({"DEVICE": 90.0, "ACCESSORIES": 70.0})
    dev = split.loc[split["category"] == "DEVICE"].set_index("brand_key")["pred"]
    assert set(dev.index) == {"APPLE", "SAMSUNG", brands.OTHER}   # NOKIA share < 3%
    assert dev["APPLE"] == pytest.approx(2 * dev["SAMSUNG"], rel=0.05)


def test_recent_weeks_weigh_more() -> None:
    lines = _lines()
    end = pd.Timestamp("2026-11-01")
    lines.loc[(lines["brand_key"] == "SAMSUNG") & (lines["sale_date"] >= end - pd.Timedelta(days=7)), "n"] = 30
    sh = brands.shares(lines, ["location", "category"], ["brand_key"], end, S)
    flat = brands.shares(lines, ["location", "category"], ["brand_key"], end, S.model_copy(
        update={"brand_half_life_days": 0}))
    def pick(d: pd.DataFrame) -> float:
        return d.loc[(d["location"] == "A") & (d["brand_key"] == "SAMSUNG"), "share"].item()

    assert pick(sh) > pick(flat)


def test_split_only_uses_days_before_the_origin() -> None:
    lines = _lines()
    origin = pd.Timestamp("2026-10-20")
    grp = pd.DataFrame({"location": ["A"], "category": ["DEVICE"], "pred": [70.0]})
    before = brands.split_brands(grp, lines, origin, S)
    future = lines.copy()
    future.loc[future["sale_date"] >= origin, "n"] *= 50
    pd.testing.assert_frame_equal(before, brands.split_brands(grp, future, origin, S))
    tm = brands.top_models(lines, origin, S)
    pd.testing.assert_frame_equal(tm, brands.top_models(future, origin, S))


def test_top_models_share_of_whole_category() -> None:
    tm = brands.top_models(_lines(), pd.Timestamp("2026-11-01"), S)
    dev = tm.loc[tm["category"] == "DEVICE"].set_index("model_key")["share"]
    assert list(dev.index) == ["IP15", "S24"] and dev.sum() < 1.0   # NOKIA lines have no model
    assert "ACCESSORIES" not in set(tm["category"])


def test_backtest_scores_against_simple_guesses() -> None:
    lines = _lines(days=100)                       # 1 Sep - 9 Dec: a full 8-week window before every origin
    origins = pd.date_range("2026-10-27", periods=4, freq="7D")
    rows = []
    for o in origins:
        for step in range(1, 8):
            for loc in ("A", "B"):
                rows += [{"origin": o, "sale_date": o + pd.Timedelta(days=step - 1), "step": step, "location": loc,
                          "category": "DEVICE", "y_true": 0, "y_pred": 9.0 + (step % 2) * 0.4},
                         {"origin": o, "sale_date": o + pd.Timedelta(days=step - 1), "step": step, "location": loc,
                          "category": "ACCESSORIES", "y_true": 0, "y_pred": 10.0}]
    res = brands.backtest(lines, pd.DataFrame(rows), S.model_copy(update={"interval_low": 0.1}))
    assert res["brand"]["origins"] == 4
    assert res["brand"]["wape"] < 0.1 and res["brand"]["avg8_wape"] < 0.1    # stable shares: all methods close
    assert res["model"]["wape"] is not None
    assert np.isfinite(res["brand"]["all_shops_wape"])
