"""In-memory emulation of the slice of Supabase (PostgREST + Storage) this project
uses, exposed as an httpx.MockTransport. Lets the full pipeline
(train -> registry -> batch forecast -> API) run offline in tests."""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import parse_qsl

import httpx
import pandas as pd


class FakeSupabase:
    def __init__(self, daily: pd.DataFrame | None = None, page_cap: int = 1000,
                 transactions: pd.DataFrame | None = None) -> None:
        self.daily: list[dict[str, Any]] = []
        if daily is not None:
            d = daily.copy()
            d["sale_date"] = d["sale_date"].dt.date.astype(str)
            self.daily = d.to_dict("records")
        self.transactions: list[dict[str, Any]] = []
        if transactions is not None:
            cols = [c for c in ("sale_date", "location", "category", "item", "model", "capacity", "colour")
                    if c in transactions]
            t = transactions.loc[:, cols].copy()
            t["sale_date"] = pd.to_datetime(t["sale_date"]).dt.date.astype(str)
            t["id"] = range(1, len(t) + 1)
            t["deleted_at"] = None
            self.transactions = t.to_dict("records")
        self.events: list[dict[str, Any]] | None = None   # None = table not created yet (404)
        self.name_fixes: dict[tuple[str, str], dict[str, Any]] = {}
        self.name_rules: list[dict[str, Any]] | None = None   # None = table not created yet (404)
        self.brand_forecasts: dict[str, dict[str, Any]] = {}
        self.brands_missing = False
        self.registry: dict[str, dict[str, Any]] = {}
        self.forecasts: dict[tuple[str, ...], dict[str, Any]] = {}
        self.storage: dict[str, bytes] = {}
        self.requests: list[httpx.Request] = []
        self.page_cap = page_cap  # emulates PostgREST max-rows
        self.fail_next: list[int] = []
        self.snapshots: dict[tuple[str, ...], dict[str, Any]] = {}
        self.snapshots_missing = False  # emulate a database without the new table
        self.today: str | None = None   # v_forecast_accuracy shows only days before this

    # ------------------------------------------------------------------
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.fail_next:
            return httpx.Response(self.fail_next.pop(0), text='{"message":"injected failure"}')
        if "apikey" not in request.headers:
            return httpx.Response(401, json={"message": "no apikey"})
        path = request.url.path
        params = parse_qsl(request.url.query.decode(), keep_blank_values=True)
        if path.startswith("/storage/v1/object/"):
            key = path.removeprefix("/storage/v1/object/")
            if request.method == "POST":
                if key in self.storage and request.headers.get("x-upsert") != "true":
                    return httpx.Response(409, json={"message": "exists"})
                self.storage[key] = request.content
                return httpx.Response(200, json={"Key": key})
            if key not in self.storage:
                return httpx.Response(404, json={"message": "not found"})
            return httpx.Response(200, content=self.storage[key])
        if path == "/rest/v1/v_daily_sales" and request.method == "GET":
            return self._select(self.daily, params)
        if path == "/rest/v1/sales_transactions" and request.method == "GET":
            return self._select(self.transactions, params)
        if path == "/rest/v1/sales_events" and request.method == "GET":
            if self.events is None:
                return httpx.Response(404, json={"code": "PGRST205", "message": "Could not find the table"})
            return self._select([{**e, "id": i + 1} for i, e in enumerate(self.events)], params)
        if path == "/rest/v1/name_rules" and request.method == "GET":
            if self.name_rules is None:
                return httpx.Response(404, json={"code": "PGRST205", "message": "Could not find the table"})
            return self._select([{"active": True, "priority": 100, **r} for r in self.name_rules], params)
        if path == "/rest/v1/name_fixes" and request.method == "GET":
            return self._select(list(self.name_fixes.values()), params)
        if path == "/rest/v1/name_fixes" and request.method == "DELETE":
            return self._delete_name_fixes(list(request.url.params.multi_items()))
        if path == "/rest/v1/name_fixes" and request.method == "POST":
            ignore = "ignore-duplicates" in request.headers.get("prefer", "")
            for row in json.loads(request.content):
                key = (row["field"], row["wrong_key"])
                if key in self.name_fixes and ignore:
                    continue
                self.name_fixes[key] = {**self.name_fixes.get(key, {"apply": False}), **row}
            return httpx.Response(201)
        if path == "/rest/v1/brand_forecasts" and request.method == "POST":
            if self.brands_missing:
                return httpx.Response(404, json={"code": "PGRST205", "message": "Could not find the table"})
            for row in json.loads(request.content):
                self.brand_forecasts[row["issue_date"]] = row
            return httpx.Response(201)
        if path == "/rest/v1/model_registry":
            if request.method == "POST":
                row = json.loads(request.content)
                if row["model_version"] in self.registry:
                    return httpx.Response(409, json={"message": "duplicate key"})
                self.registry[row["model_version"]] = {**row, "promoted_at": None}
                return httpx.Response(201)
            return self._select(list(self.registry.values()), params)
        if path == "/rest/v1/rpc/promote_model":
            v = json.loads(request.content)["p_model_version"]
            target = self.registry[v]["target_metric"]
            for r in self.registry.values():
                if r["target_metric"] == target and r["status"] == "production":
                    r["status"] = "archived"
            self.registry[v].update(status="production", promoted_at=pd.Timestamp.now(tz="UTC").isoformat())
            return httpx.Response(204)
        if path == "/rest/v1/forecast_snapshots" and request.method == "POST":
            if self.snapshots_missing:
                return httpx.Response(404, json={"code": "PGRST205", "message": "Could not find the table"})
            conflict = dict(params)["on_conflict"].split(",")
            for row in json.loads(request.content):
                self.snapshots[tuple(str(row[c]) for c in conflict)] = row
            return httpx.Response(201)
        if path == "/rest/v1/v_forecast_accuracy" and request.method == "GET":
            if self.snapshots_missing:
                return httpx.Response(404, json={"code": "PGRST205", "message": "Could not find the table"})
            return self._select(self._accuracy_rows(), params)
        if path == "/rest/v1/sales_forecasts" and request.method == "POST":
            assert "merge-duplicates" in request.headers["prefer"]
            conflict = dict(params)["on_conflict"].split(",")
            for row in json.loads(request.content):
                self.forecasts[tuple(str(row[c]) for c in conflict)] = row
            return httpx.Response(201)
        return httpx.Response(404, json={"message": f"no route {request.method} {path}"})

    def _accuracy_rows(self) -> list[dict[str, Any]]:
        actual = {(d["sale_date"], d["location"], d["category"]): d for d in self.daily}
        today = self.today or pd.Timestamp.now(tz="Asia/Colombo").date().isoformat()
        last_sale = max((d["sale_date"] for d in self.daily), default="")
        out = []
        for r in self.snapshots.values():
            if r["forecast_date"] >= today or r["forecast_date"] > last_sale:
                continue
            a = actual.get((r["forecast_date"], r["location"], r["category"]), {})
            horizon = (pd.Timestamp(r["forecast_date"]) - pd.Timestamp(r["issue_date"])).days + 1
            out.append({**r, "horizon_days": horizon, "actual_value": float(a.get(r["target_metric"], 0.0))})
        return out

    # ------------------------------------------------------------------
    def _delete_name_fixes(self, params: list[tuple[str, str]]) -> httpx.Response:
        assert params, "DELETE without a filter"
        for key, row in list(self.name_fixes.items()):
            if all(_match(row, k, v) for k, v in params):
                del self.name_fixes[key]
        return httpx.Response(204)

    def _select(self, rows: list[dict[str, Any]], params: list[tuple[str, str]]) -> httpx.Response:
        out = rows
        limit, offset, order = None, 0, None
        cols = None
        for k, v in params:
            if k == "select":
                cols = None if v == "*" else v.split(",")
            elif k == "limit":
                limit = int(v)
            elif k == "offset":
                offset = int(v)
            elif k == "order":
                order = v
            else:
                out = [r for r in out if _match(r, k, v)]
        if order:
            for part in reversed(order.split(",")):
                col, direction = [*part.split("."), "asc"][:2]
                out = sorted(out, key=lambda r: (r.get(col) is None, str(r.get(col))), reverse=direction == "desc")
        limit = min(limit or self.page_cap, self.page_cap)
        page = out[offset : offset + limit]
        if cols:
            page = [{c: r.get(c) for c in cols} for r in page]
        return httpx.Response(200, json=page)


def _match(row: dict[str, Any], col: str, expr: str) -> bool:
    """PostgREST filter subset: eq, gte, lte, is (null/true/false), in.(a,b)."""
    op, val = expr.split(".", 1)
    a = row.get(col)
    if op == "eq":
        return str(a) == val
    if op == "gte":
        return str(a) >= val
    if op == "lte":
        return str(a) <= val
    if op == "is":
        return {"null": a is None, "true": a is True, "false": a is False}.get(val, False)
    if op == "in":
        return str(a) in val.strip("()").split(",")
    raise AssertionError(f"filter not emulated: {col}={expr}")
