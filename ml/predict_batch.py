"""Generate forecasts for the next FORECAST_HORIZON days and upsert them into
`sales_forecasts` (idempotent: re-running the same model on the same day
overwrites, it never duplicates).

    python -m ml.predict_batch                    # production model -> Supabase
    python -m ml.predict_batch --dry-run --out forecasts.csv
    MODEL_SOURCE=local MODEL_PATH=artifacts/latest/model.joblib python -m ml.predict_batch --dry-run

Exit codes: 0 ok, 2 data problem (stale/missing), 3 no usable model for TARGET_METRIC.

Forecasts start TODAY (business timezone): today's sales are still incomplete,
so history ends yesterday and today is forecast step 1.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
import uuid
from pathlib import Path

import pandas as pd

from ml import brands
from ml.config import Settings, get_settings
from ml.data_loader import SERIES_KEYS, DataError, check_freshness, load_daily_sales
from ml.events import load_events
from ml.features import build_panel
from ml.intervals import apply_range, combo_key
from ml.logging_utils import configure_logging
from ml.registry import ModelBundle, ModelLoadError, load_serving_bundle, utc_now
from ml.supabase_client import SupabaseClient, SupabaseError, client_from_settings

log = logging.getLogger("ml.predict_batch")
FORECAST_TABLE = "sales_forecasts"
FORECAST_CONFLICT = "model_version,target_metric,location,category,forecast_date"
SNAPSHOT_TABLE = "forecast_snapshots"
SNAPSHOT_CONFLICT = "issue_date,target_metric,location,category,forecast_date"


def active_history(panel: pd.DataFrame, cutoff: dt.date, inactive_days: int) -> pd.DataFrame:
    """Keep series with at least one sale in the last `inactive_days` days."""
    recent = panel.loc[panel["sale_date"] > pd.Timestamp(cutoff) - pd.Timedelta(days=inactive_days)]
    active = recent.loc[recent["y"] > 0, SERIES_KEYS].drop_duplicates()
    return panel.merge(active, on=SERIES_KEYS, how="inner")


def history_window_start(settings: Settings, bundle: ModelBundle, cutoff: dt.date) -> dt.date:
    """Enough history for the features plus the activity check."""
    return cutoff - dt.timedelta(days=max(bundle.fcfg.lookback_days(), settings.inactive_series_days) + 7)


def generate_forecasts(
    settings: Settings,
    bundle: ModelBundle,
    daily: pd.DataFrame,
    *,
    as_of: dt.date | None = None,
    horizon: int | None = None,
    window_start: dt.date | None = None,
    events: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """`window_start`: first date of `daily` when only a recent window was loaded.
    `events`: logged shop events (only used by models trained with them)."""
    yesterday = settings.cutoff_date(as_of)
    newest = check_freshness(daily, yesterday, settings.stale_data_days)
    # If the latest days are not in the sheet yet, forecast from the first missing day
    # instead of treating those days as zero sales; still cover through today + horizon.
    cutoff = min(yesterday, newest)
    panel = build_panel(daily, bundle.target_metric, cutoff, start_date=window_start)
    history = active_history(panel, cutoff, settings.inactive_series_days)
    if history.empty:
        raise DataError(f"No active series in the last {settings.inactive_series_days} days.")
    start = cutoff + dt.timedelta(days=1)
    lag = (yesterday - cutoff).days
    fc = bundle.forecast(history, start, (horizon or settings.forecast_horizon) + lag, events=events)
    return fc


def to_rows(fc: pd.DataFrame, bundle: ModelBundle, run_id: str) -> list[dict[str, object]]:
    generated_at = utc_now().isoformat()
    return [
        {
            "forecast_date": r.sale_date.date().isoformat(),
            "location": r.location,
            "category": r.category,
            "target_metric": bundle.target_metric,
            "predicted_value": round(float(r.y_pred), 2),
            "model_version": bundle.model_version,
            "run_id": run_id,
            "generated_at": generated_at,
        }
        for r in fc.itertuples(index=False)
    ]


def to_snapshot_rows(fc: pd.DataFrame, bundle: ModelBundle) -> list[dict[str, object]]:
    """A dated copy of today's forecast (issue_date = first forecast day) with its 80%
    range, kept forever so live accuracy can be measured by how far ahead it was made."""
    intervals = (bundle.metrics or {}).get("intervals") or {}
    combos = intervals.get("combos", {})
    issue = fc["sale_date"].min().date().isoformat() if len(fc) else None
    rows = []
    for r in fc.itertuples(index=False):
        q = combos.get(combo_key(r.location, r.category), {}).get("d1_7" if r.step <= 7 else "d8_14")
        low, high = apply_range(float(r.y_pred), q)
        rows.append({
            "issue_date": issue, "forecast_date": r.sale_date.date().isoformat(),
            "location": r.location, "category": r.category, "target_metric": bundle.target_metric,
            "predicted_value": round(float(r.y_pred), 2),
            "predicted_lower": None if low is None else round(low, 2),
            "predicted_upper": None if high is None else round(high, 2),
            "model_version": bundle.model_version,
        })
    return rows


def write_snapshots(client: SupabaseClient, rows: list[dict[str, object]]) -> bool:
    """Upsert snapshots; tolerate a database that has not been migrated yet."""
    try:
        client.upsert(SNAPSHOT_TABLE, rows, on_conflict=SNAPSHOT_CONFLICT)
        return True
    except SupabaseError as exc:
        if exc.status == 404:
            log.warning("forecast_snapshots table missing: run the latest supabase/schema.sql to enable "
                        "live accuracy tracking", extra={"error": str(exc)[:200]})
            return False
        raise


BRAND_TABLE = "brand_forecasts"


def brand_payload(settings: Settings, bundle: ModelBundle, fc: pd.DataFrame, as_of: dt.date | None,
                  client: SupabaseClient | None) -> dict[str, object] | None:
    """Items-sold forecast for the next 7 days split by brand and top model, or None."""
    test = (bundle.metrics or {}).get("brand")
    if bundle.target_metric != "units" or not settings.brand_forecast or not test or fc.empty:
        return None
    start = fc["sale_date"].min()                      # first day without actuals
    today = pd.Timestamp(settings.cutoff_date(as_of) + dt.timedelta(days=1))
    s = brands.settings_for(settings, test)            # sales-mix window chosen by the weekly test
    lines, _ = brands.load_lines(s, (start - pd.Timedelta(days=max(s.brand_window_days, 56))).date(),
                                 (start - pd.Timedelta(days=1)).date(), client)
    return brands.payload(fc, lines, test, s, first_day=max(today, start), shares_end=start,
                          model_version=bundle.model_version)


def write_brands(client: SupabaseClient, issue_date: str, payload: dict[str, object]) -> bool:
    try:
        client.upsert(BRAND_TABLE, [{"issue_date": issue_date, "payload": payload}], on_conflict="issue_date")
        return True
    except SupabaseError as exc:
        if exc.status == 404:
            log.warning("brand_forecasts table missing: run the latest supabase/schema.sql to show brands "
                        "on the dashboard", extra={"error": str(exc)[:200]})
            return False
        raise


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--as-of", type=dt.date.fromisoformat, help="pretend today is this date")
    p.add_argument("--horizon", type=int, help="override FORECAST_HORIZON")
    p.add_argument("--dry-run", action="store_true", help="do not write to Supabase")
    p.add_argument("--out", type=Path, help="also write forecasts to this CSV")
    args = p.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)
    run_id = str(uuid.uuid4())
    try:
        bundle = load_serving_bundle(settings)
    except ModelLoadError as exc:
        log.error("batch forecast aborted: %s", exc)
        return 3  # no usable model (e.g. none promoted yet for this target)
    try:
        cutoff = settings.cutoff_date(args.as_of)
        start = history_window_start(settings, bundle, cutoff)
        daily = load_daily_sales(settings, start=start, end=cutoff)
        events = None
        if bundle.fcfg.events:
            if settings.data_source == "supabase":
                with client_from_settings(settings) as c:
                    events = load_events(settings, c)
            else:
                events = load_events(settings, None)
        fc = generate_forecasts(settings, bundle, daily, as_of=args.as_of, horizon=args.horizon, window_start=start,
                                events=events)
    except DataError as exc:
        log.error("batch forecast aborted: %s", exc)
        return 2

    rows = to_rows(fc, bundle, run_id)
    if args.out:
        pd.DataFrame(rows).to_csv(args.out, index=False)
    snapshots_written = brands_written = False
    if not args.dry_run:
        with client_from_settings(settings) as client:
            client.upsert(FORECAST_TABLE, rows, on_conflict=FORECAST_CONFLICT)
            snapshots_written = write_snapshots(client, to_snapshot_rows(fc, bundle))
            try:
                bp = brand_payload(settings, bundle, fc, args.as_of, client)
            except Exception as exc:
                log.warning("brand forecast failed", extra={"error": str(exc)[:300]})
                bp = None
            if bp:
                brands_written = write_brands(client, str(bp["first_day"]), bp)
                models = bp.get("models") or []
                log.info("brand forecast written", extra={   # names only: the repo and its logs are public
                    "brand_rows": len(bp.get("brands") or []), "models": len(models),
                    "models_with_storage": sum(1 for m in models if m.get("storage")),
                    "models_with_colour": sum(1 for m in models if m.get("colour")),
                    "top_models": [f'{m["category"]} | {m["brand"]} | {m["name"]} | storage: '
                                   + ", ".join(v["name"] for v in m.get("storage") or [])
                                   + " | colour: " + ", ".join(v["name"] for v in m.get("colour") or [])
                                   for m in models]})
    log.info("batch forecast finished", extra={
        "run_id": run_id, "model_version": bundle.model_version, "rows": len(rows),
        "series": int(fc.groupby(SERIES_KEYS).ngroups), "first_date": rows[0]["forecast_date"],
        "last_date": rows[-1]["forecast_date"], "written_to_supabase": not args.dry_run,
        "snapshots_written": snapshots_written, "brands_written": brands_written})
    return 0


if __name__ == "__main__":
    sys.exit(main())
