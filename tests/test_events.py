from __future__ import annotations

import pandas as pd
import pytest

from ml.events import EVENT_FEATURES, event_flags, known_at, normalise
from ml.features import FeatureConfig, add_features


def _keys(dates: list[str], locs: list[str]) -> pd.DataFrame:
    return pd.DataFrame([(pd.Timestamp(d), loc) for d in dates for loc in locs], columns=["sale_date", "location"])


def test_flags_for_shop_and_all_with_ranges() -> None:
    ev = pd.DataFrame([
        {"event_date": "2026-12-10", "end_date": None, "location": "ALL", "event_type": "PROMOTION"},
        {"event_date": "2026-12-05", "end_date": "2026-12-06", "location": "marino",
         "event_type": "new stock / launch"},
        {"event_date": "2026-12-07", "end_date": None, "location": "PRIME", "event_type": "CLOSED"},
        {"event_date": "2026-12-08", "end_date": None, "location": "PRIME", "event_type": "OTHER"},     # notes only
        {"event_date": "2026-12-08", "end_date": None, "location": "NOWHERE", "event_type": "BULK ORDER"},
    ])
    keys = _keys(["2026-12-05", "2026-12-06", "2026-12-07", "2026-12-10", "2026-12-12", "2026-12-13"],
                 ["MARINO", "PRIME"])
    f = pd.concat([keys, event_flags(ev, keys)], axis=1).set_index(["sale_date", "location"])
    assert f.loc[("2026-12-10", "MARINO"), "ev_promotion"] == 1 and f.loc[("2026-12-10", "PRIME"), "ev_promotion"] == 1
    assert f.loc[("2026-12-06", "MARINO"), "ev_launch"] == 1 and f.loc[("2026-12-06", "PRIME"), "ev_launch"] == 0
    assert f.loc[("2026-12-12", "MARINO"), "ev_launch_recent"] == 1      # 6 days after the end date
    assert f.loc[("2026-12-13", "MARINO"), "ev_launch_recent"] == 0
    assert f.loc[("2026-12-07", "PRIME"), "ev_closed"] == 1
    assert f["ev_bulk"].sum() == 0                                        # unknown shop name: no effect
    assert list(event_flags(None, keys).columns) == EVENT_FEATURES and event_flags(None, keys).to_numpy().sum() == 0


def test_bulk_orders_are_only_known_after_they_happen() -> None:
    ev = pd.DataFrame([{"event_date": "2026-12-01", "location": "ALL", "event_type": "BULK ORDER"},
                       {"event_date": "2026-12-09", "location": "ALL", "event_type": "BULK ORDER"},
                       {"event_date": "2026-12-09", "location": "ALL", "event_type": "PROMOTION"}])
    seen = known_at(ev, pd.Timestamp("2026-12-05"))
    assert sorted(seen["event_type"] + " " + seen["event_date"].dt.strftime("%d")) == [
        "BULK ORDER 01", "PROMOTION 09"]


def test_long_ranges_are_capped_and_bad_rows_dropped() -> None:
    ev = normalise(pd.DataFrame([
        {"event_date": "2026-01-01", "end_date": "2026-12-31", "location": "", "event_type": "PROMOTION"},
        {"event_date": None, "end_date": None, "location": "A", "event_type": "PROMOTION"},
        {"event_date": "2026-01-05", "end_date": "2026-01-01", "location": "A", "event_type": "CLOSED"},
    ]))
    assert len(ev) == 2 and ev.iloc[0]["location"] == "ALL"
    assert (ev.iloc[0]["end_date"] - ev.iloc[0]["event_date"]).days == 61
    assert ev.iloc[1]["end_date"] == ev.iloc[1]["event_date"]             # end before start -> one day


def test_feature_columns_and_old_configs() -> None:
    assert not set(EVENT_FEATURES) & set(FeatureConfig().feature_columns())
    assert set(EVENT_FEATURES) <= set(FeatureConfig(events=True).feature_columns())
    old = FeatureConfig().to_dict()
    old.pop("events")
    assert FeatureConfig.from_dict(old).events is False


def test_add_features_puts_flags_on_rows() -> None:
    dates = pd.date_range("2026-11-01", periods=40, freq="D")
    panel = pd.concat([pd.DataFrame({"sale_date": dates, "location": loc, "category": "DEVICE", "y": 5.0})
                       for loc in ("MARINO", "PRIME")], ignore_index=True)
    ev = pd.DataFrame([{"event_date": "2026-11-20", "location": "PRIME", "event_type": "PROMOTION"}])
    cfg = FeatureConfig(events=True, yearly_calendar=False)
    f = add_features(panel, cfg, ev)
    hit = f.loc[f["ev_promotion"] == 1, ["sale_date", "location"]]
    assert hit.values.tolist() == [[pd.Timestamp("2026-11-20"), "PRIME"]]
    assert add_features(panel, cfg, None)[EVENT_FEATURES].to_numpy().sum() == 0
    with pytest.raises(KeyError):
        _ = add_features(panel, FeatureConfig(yearly_calendar=False), ev)["ev_promotion"]
