"""Shop events (the sheet's "events" tab -> `sales_events`) as model features.

Each day of a shop gets 0/1 flags:
  ev_promotion       a promotion runs that day
  ev_launch          new stock / a launch arrives that day
  ev_launch_recent   a launch arrived in the 6 days before
  ev_bulk            a bulk / corporate order that day
  ev_closed          the shop is closed that day
An event for "ALL" applies to every shop. "OTHER" events are kept in the sheet for
notes but are not used as a feature.

Honest testing: bulk orders are usually only known when they happen, so in the
walk-forward test a bulk order is only visible for days before the forecast origin
(`known_at`). Promotions, launches and closures are treated as planned in advance.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ml.supabase_client import SupabaseClient, SupabaseError

log = logging.getLogger("ml.events")

EVENT_FEATURES: list[str] = ["ev_promotion", "ev_launch", "ev_launch_recent", "ev_bulk", "ev_closed"]
TYPE_TO_FEATURE = {"PROMOTION": "ev_promotion", "NEW STOCK / LAUNCH": "ev_launch", "BULK ORDER": "ev_bulk",
                   "CLOSED": "ev_closed"}
EVENT_COLUMNS = ["event_date", "end_date", "location", "event_type"]
LAUNCH_EFFECT_DAYS = 6
MAX_EVENT_DAYS = 62  # a typo'd end date must not flag a whole year


def normalise(events: pd.DataFrame | None) -> pd.DataFrame:
    if events is None or len(events) == 0:
        return pd.DataFrame({"event_date": pd.Series(dtype="datetime64[ns]"),
                             "end_date": pd.Series(dtype="datetime64[ns]"),
                             "location": pd.Series(dtype=object), "event_type": pd.Series(dtype=object)})
    ev = pd.DataFrame({c: events.get(c) for c in EVENT_COLUMNS}, index=events.index)
    ev["event_date"] = pd.to_datetime(ev["event_date"], errors="coerce").astype("datetime64[ns]")
    ev["end_date"] = pd.to_datetime(ev["end_date"], errors="coerce").astype("datetime64[ns]")
    end = ev["end_date"].where(ev["end_date"] >= ev["event_date"], ev["event_date"])  # empty / before start
    limit = ev["event_date"] + pd.Timedelta(days=MAX_EVENT_DAYS - 1)
    ev["end_date"] = end.where(end <= limit, limit)
    ev["location"] = ev["location"].fillna("ALL").astype(str).str.replace(r"\s+", " ", regex=True).str.strip() \
        .str.upper().replace("", "ALL")
    ev["event_type"] = ev["event_type"].fillna("").astype(str).str.strip().str.upper()
    return ev.loc[ev["event_date"].notna() & ev["event_type"].isin(list(TYPE_TO_FEATURE))].reset_index(drop=True)


def known_at(events: pd.DataFrame | None, origin: pd.Timestamp) -> pd.DataFrame:
    """Events a forecast made at `origin` could have known: bulk orders only before it."""
    ev = normalise(events)
    late_bulk = (ev["event_type"] == "BULK ORDER") & (ev["end_date"] >= pd.Timestamp(origin))
    return ev.loc[~late_bulk]


def _expand(ev: pd.DataFrame) -> pd.DataFrame:
    """One row per (day, location, feature)."""
    if ev.empty:
        return pd.DataFrame(columns=["sale_date", "location", "feature"])
    rows = []
    for r in ev.itertuples(index=False):
        feat = TYPE_TO_FEATURE[r.event_type]
        days = pd.date_range(r.event_date, r.end_date, freq="D")
        rows.append(pd.DataFrame({"sale_date": days, "location": r.location, "feature": feat}))
        if feat == "ev_launch":
            after = pd.date_range(r.event_date + pd.Timedelta(days=1),
                                  r.end_date + pd.Timedelta(days=LAUNCH_EFFECT_DAYS), freq="D")
            rows.append(pd.DataFrame({"sale_date": after, "location": r.location, "feature": "ev_launch_recent"}))
    out = pd.concat(rows, ignore_index=True).drop_duplicates()
    out["sale_date"] = out["sale_date"].astype("datetime64[ns]")
    return out


def event_flags(events: pd.DataFrame | None, keys: pd.DataFrame) -> pd.DataFrame:
    """0/1 EVENT_FEATURES for each row of `keys` [sale_date, location] (same index)."""
    out = pd.DataFrame(0, index=keys.index, columns=EVENT_FEATURES, dtype="int8")
    x = _expand(normalise(events))
    if x.empty or keys.empty:
        return out
    k = pd.DataFrame({"sale_date": keys["sale_date"].astype("datetime64[ns]").to_numpy(),
                      "location": keys["location"].astype(str).str.upper().to_numpy()})
    shop = x.loc[x["location"] != "ALL"].assign(v=1)
    every = x.loc[x["location"] == "ALL"].assign(v=1)
    flags = np.zeros((len(k), len(EVENT_FEATURES)), dtype="int8")
    if not shop.empty:
        p = shop.pivot_table(index=["sale_date", "location"], columns="feature", values="v", aggfunc="max")
        m = k.merge(p.reset_index(), how="left", on=["sale_date", "location"])
        flags = np.maximum(flags, m.reindex(columns=EVENT_FEATURES).fillna(0).to_numpy(dtype="int8"))
    if not every.empty:
        p = every.pivot_table(index="sale_date", columns="feature", values="v", aggfunc="max")
        m = k[["sale_date"]].merge(p.reset_index(), how="left", on="sale_date")
        flags = np.maximum(flags, m.reindex(columns=EVENT_FEATURES).fillna(0).to_numpy(dtype="int8"))
    out.loc[:, EVENT_FEATURES] = flags
    return out


def load_events(settings: Any, client: SupabaseClient | None) -> pd.DataFrame | None:
    """All logged events, or None when there is no events table / no events yet."""
    if settings.data_source == "csv":
        path = getattr(settings, "local_events_path", None)
        return normalise(pd.read_csv(path)) if path else None
    if client is None:
        return None
    try:
        rows = client.select_all("sales_events", select=",".join(EVENT_COLUMNS), order="id.asc")
    except SupabaseError as exc:
        if exc.status == 404:
            log.info("no sales_events table yet: run the latest supabase/schema.sql to use events")
            return None
        raise
    ev = normalise(pd.DataFrame(rows, columns=EVENT_COLUMNS))
    return ev if not ev.empty else None
