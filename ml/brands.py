"""Items-sold forecast split by brand/item and by top model.

Method ("top-down shares"): the items-sold model forecasts each shop x category. Each
brand gets that forecast x its recent share of the group's line items (last
`window_days`, recent weeks weighted more with a `half_life_days` half-life). Top models
get their share of the category total over all shops. The split always adds up to the
shop x category forecast, so the numbers stay consistent with the rest of the dashboard.

Tested walk-forward on the same weekly origins as the main model: shares only use days
before each origin, and the group forecast is the main model's own walk-forward
forecast. Compared with two simple guesses (last week; average of the last 8 weeks).

Privacy: the repository is public, so logs only carry names and percentages, never
sales counts per brand or model.
"""

from __future__ import annotations

import datetime as dt
import difflib
import logging
import math
import re
from typing import Any

import numpy as np
import pandas as pd

from ml.config import Settings
from ml.data_loader import DataError, load_transactions_csv
from ml.intervals import apply_range
from ml.metrics import regression_metrics
from ml.supabase_client import SupabaseClient, SupabaseError

log = logging.getLogger("ml.brands")

OTHER = "OTHER"
ALL = "*"
UNKNOWN = "UNKNOWN"
LINE_COLUMNS = ["sale_date", "location", "category", "brand_key", "brand", "model_key", "model",
                "cap_key", "cap", "col_key", "col", "n"]
# Splits of each top model: attribute -> (key column, display column, how many to show)
VARIANTS: dict[str, tuple[str, str, int]] = {"storage": ("cap_key", "cap", 5), "colour": ("col_key", "col", 8)}


# ----------------------------------------------------------------------------
# Names
# ----------------------------------------------------------------------------
def norm_key(value: Any) -> str:
    """"iPhone 15 Pro", "IPHONE15PRO" and " iphone-15 pro " -> "IPHONE15PRO"."""
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


_EMPTY = {"", "NAN", "NONE", "NULL", "N/A", "NA", "-", "--", "0"}


def _clean(value: Any) -> str:
    """Upper-case, single spaces; empty cells (None, NaN, "nan", "-", ...) -> ""."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    s = re.sub(r"\s+", " ", str(value)).strip().upper()
    return "" if s in _EMPTY else s


_REGION = re.compile(r"\s*\([^)]*\)|\b(?:[A-Z]{1,3}/AA?|GLOBAL VERSION|ESIM|E-SIM|GPS|CELLULAR)\b\.?")
# Words typed after the colour that describe the stock, not the colour: region codes,
# TRC approval, distributor, activation, SIM type, Wi-Fi, warranty, bundles.
_NOT_COLOUR = re.compile(
    r"\s*\+.*$|\b(?:HNA|ZAA|ZPA|XA|JA|HN|AE|AH|ZA|TRCSL|TRC|GENXT|GENEXT|GNEXT|ACTIVE|ACTIVATED|ACT|NON|"
    r"PHYSICAL|DUAL|SIM|E ?SIM|WI ?FI|WIFI|CELLULAR|\d+ ?YEARS?|WARRANTY|DISK ?VERSION|VERSION)\b")
# Text typed in the colour column that is not a colour at all.
_NOT_A_COLOUR = re.compile(r"DAYS|BATTERY|REPLAC|WARRANTY|AIRPODS|IPHONE|APPLE|^ANC$|^C$|^DST$")
_SIZE = re.compile(r"^\d+\s*(?:GB|TB|MM|W)$|^\d+\s*GB\s*/\s*\d+\s*(?:GB|TB)$")


def clean_colour(value: Any) -> str:
    """"APPLE IPHONE 17 256GB - BLACK (HN/A)" -> "BLACK"; "SILVER (X/A)" -> "SILVER";
    sizes typed in the colour column ("128GB") -> "" (not a colour)."""
    s = _clean(value)
    if " - " in s:
        s = s.rsplit(" - ", 1)[1]
    s = _REGION.sub(" ", s)
    s = _NOT_COLOUR.sub(" ", s)
    s = re.sub(r"\bAWSOME\b", "AWESOME", s)
    s = re.sub(r"\s+", " ", s).strip(" .-/")
    return "" if (_SIZE.match(s) or _NOT_A_COLOUR.search(s) or len(s) < 2) else s


# name_fixes.field -> (key column, raw column) in lines_from_transactions
FIX_FIELDS: dict[str, tuple[str, str]] = {"item": ("brand_key", "brand_raw"), "model": ("model_key", "model_raw"),
                                          "capacity": ("cap_key", "cap_raw"), "colour": ("col_key", "col_raw")}


def apply_fixes(df: pd.DataFrame, fixes: pd.DataFrame | None) -> pd.DataFrame:
    """Approved spelling fixes: rows whose key is a known misspelling get the correct
    name (and key). `fixes` = [field, wrong_key, correct_name] with apply = true."""
    if fixes is None or fixes.empty:
        return df
    df = df.copy()
    for field, (key, raw) in FIX_FIELDS.items():
        f = fixes.loc[fixes["field"] == field]
        if f.empty:
            continue
        clean = {"colour": clean_colour, "capacity": clean_capacity, "model": clean_model}.get(field, _clean)
        names = dict(zip(f["wrong_key"], f["correct_name"].map(clean), strict=True))
        hit = df[key].isin(list(names))
        if hit.any():
            df.loc[hit, raw] = df.loc[hit, key].map(names)
            df.loc[hit, key] = df.loc[hit, raw].map(norm_key)
    return df


_RAM_STORAGE = re.compile(r"\b(\d{1,2})\s*(?:GGB|GB|G)?\s*/\s*(\d{2,4}|[12])\s*(GGB|GB|G|TB|T)?\b")
_ONE_SIZE = re.compile(r"\b(16|32|64|128|256|512)\s*(?:GGB|GB|G)\b|\b([124])\s*(?:TB|T)\b")
_WATCH_SIZE = re.compile(r"\b(3[89]|4[0-9])\s*M{1,2}\b")
_BARE_SIZE = re.compile(r"^(16|32|64|128|256|512)$")


def clean_capacity(value: Any) -> str:
    """Storage as one tidy value: "256GB ZA/A" -> "256GB", "16/256" -> "16GB/256GB",
    "5G 8/256 GB (EU)" -> "5G 8GB/256GB", "256GGB" -> "256GB", "44M" -> "44MM",
    "APPLE IPHONE 17 256GB - BLUE XA" -> "256GB". Region codes do not matter for
    ordering storage, so they are dropped. Text without a size is kept only when short."""
    s = _clean(value)
    if not s:
        return ""
    s = re.sub(r"\s+", " ", _REGION.sub(" ", s)).strip(" .-/")
    m = _RAM_STORAGE.search(s)
    if m:
        unit = "TB" if (m.group(3) or "").startswith("T") or (m.group(3) is None and m.group(2) in ("1", "2")) \
            else "GB"
        size = f"{int(m.group(1))}GB/{int(m.group(2))}{unit}"
    elif (m := _ONE_SIZE.search(s)) is not None:
        size = f"{m.group(1)}GB" if m.group(1) else f"{m.group(2)}TB"
    elif (m := _WATCH_SIZE.search(s)) is not None:
        size = f"{m.group(1)}MM"
    elif _BARE_SIZE.match(s):
        return f"{s}GB"
    else:
        return "" if (" - " in s or len(s) > 20) else s
    rest = s[:m.start()] + " " + s[m.end():]
    return ("5G " if re.search(r"\b5G\b(?!\s*/)", rest) else "") + size


_COLOUR_WORDS = {
    "BLACK", "WHITE", "SILVER", "GOLD", "BLUE", "GREEN", "PINK", "PURPLE", "RED", "YELLOW", "ORANGE", "GREY",
    "GRAY", "MIDNIGHT", "STARLIGHT", "TITANIUM", "NATURAL", "DESERT", "DESSERT", "COSMIC", "LAVENDER", "SAGE",
    "MIST", "ULTRAMARINE", "TEAL", "GRAPHITE", "SPACE", "DEEP", "LIGHT", "DARK", "JET", "MINT", "CREAM", "CORAL",
    "BURGUNDY", "GLACIER", "ICY", "NAVY", "VIOLET", "SKY", "CLOUD", "LIME", "OLIVE", "AWESOME", "PHANTOM", "ONYX",
}
_SAMSUNG_SHORT = re.compile(r"^(?:[AMSF]\d{1,3}[A-Z]?|Z ?(?:FOLD|FLIP) ?\d*|NOTE ?\d+)\b")


def clean_model(value: Any) -> str:
    """Just the model: "APPLE IPHONE 17 PRO MAX 256GB - SILVER (ZA/A)" -> "IPHONE 17 PRO MAX",
    "SAMSUNG A16 4/128 BLACK" -> "GALAXY A16", "I PHONE 15" -> "IPHONE 15", "PRO MAC" -> "PRO MAX".
    The 5G marker stays (GALAXY A16 5G is its own model)."""
    s = _clean(value)
    if not s:
        return ""
    s = s.split(" - ", 1)[0]
    s = _REGION.sub(" ", s)
    s = _RAM_STORAGE.sub(" ", s)
    s = _ONE_SIZE.sub(" ", s)
    s = re.sub(r"^(?:APPLE|SAMSUNG|XIAOMI)\s+", "", re.sub(r"\s+", " ", s).strip())
    s = re.sub(r"\bI ?PHONE\b", "IPHONE", s)
    s = re.sub(r"\bPRO ?MAC\b", "PRO MAX", s)
    s = re.sub(r"\b(\d+)\s*(?:ST|ND|RD|TH)(?:\s*GEN(?:ERATION)?)?\b", r"\1", s)   # 3RD GEN -> 3
    s = _WATCH_SIZE.sub(" ", s)                                                    # size is the "storage"
    s = re.sub(r"\b(?:WI ?-?FI|INCH)\b", " ", s)
    s = re.sub(r"\s*\+", " PLUS ", s)                                              # A9+ -> A9 PLUS
    words = re.sub(r"\s+", " ", s).split()
    while len(words) > 1 and words[-1] in _COLOUR_WORDS:
        words.pop()
    return " ".join(words).strip(" .-/")


_XIAOMI_BRANDS = {"MI", "REDMI", "XIAOMI", "POCO"}


def brand_model(brand_key: str, model: str) -> str:
    """Model names that need the brand to read right: Samsung "A16" -> "GALAXY A16",
    Xiaomi/Redmi "15C" or "NOTE 15" -> "REDMI 15C" / "REDMI NOTE 15", Apple "15" -> "IPHONE 15"."""
    if not model:
        return model
    if brand_key == "SAMSUNG" and _SAMSUNG_SHORT.match(model):
        return "GALAXY " + model
    if brand_key in _XIAOMI_BRANDS and not re.match(r"^(?:REDMI|POCO|XIAOMI|MI)\b", model):
        return ("POCO " if brand_key == "POCO" else "REDMI ") + model
    if brand_key == "APPLE" and re.match(r"^1\d(?:\s|$)", model):
        return "IPHONE " + model
    return model


# ----------------------------------------------------------------------------
# Owner's name rules (name_rules table): "if the name contains X, it is always Y"
# ----------------------------------------------------------------------------
RULE_COLUMNS = ["field", "contains", "replace_with", "priority"]


def _term_in(key: str, term: str) -> bool:
    """`term` inside `key` (both without spaces/punctuation); a number must not be part
    of a bigger number: "20W" matches "APPLE20WADAPTOR" but not "120WCHARGER"."""
    start = key.find(term)
    while start >= 0:
        end = start + len(term)
        ok_left = not (term[0].isdigit() and start > 0 and key[start - 1].isdigit())
        ok_right = not (term[-1].isdigit() and end < len(key) and key[end].isdigit())
        if ok_left and ok_right:
            return True
        start = key.find(term, start + 1)
    return False


def apply_rules(df: pd.DataFrame, rules: pd.DataFrame | None) -> pd.DataFrame:
    """Replace whole names by the owner's rules (first matching rule by priority).
    A rule's `contains` may list several words joined by "+" (all must appear)."""
    if rules is None or rules.empty:
        return df
    df = df.copy()
    for field, (_, raw) in FIX_FIELDS.items():
        r = rules.loc[rules["field"] == field].sort_values(["priority", "contains"])
        if r.empty:
            continue
        clean = {"colour": clean_colour, "capacity": clean_capacity, "model": clean_model}.get(field, _clean)
        compiled = [([norm_key(t) for t in str(c).split("+") if norm_key(t)], clean(w))
                    for c, w in zip(r["contains"], r["replace_with"], strict=True)]
        mapping = {}
        for name in df[raw].dropna().unique():
            key = norm_key(name)
            for terms, target in compiled:
                if terms and target and all(_term_in(key, t) for t in terms):
                    if target != name:
                        mapping[name] = target
                    break
        if mapping:
            df[raw] = df[raw].replace(mapping)
    return df


# Built-in rules (the owner's rules of 15 Dec 2026 plus common typos in the data).
# A row in the name_rules table with the same field + contains overrides one of
# these; set its `active` to false to switch it off.
DEFAULT_RULES = pd.DataFrame([
    # owner's rules
    ("colour", "DESERT", "DESERT TITANIUM", 10), ("colour", "DESSERT", "DESERT TITANIUM", 10),
    ("colour", "MIDNIGHT", "MIDNIGHT BLACK", 10), ("colour", "MIDNIGT", "MIDNIGHT BLACK", 10),
    ("colour", "MIDNITE", "MIDNIGHT BLACK", 10),
    ("item", "OEM+LIGHT+1M", "APPLE C-C TO LIGHTNING CABLE 1M", 5), ("item", "EARPOD", "APPLE EARPODS", 10),
    ("item", "EAR+POD", "APPLE EARPODS", 10), ("item", "PENCIL+TIP", "APPLE PENCIL TIPS TYPE C", 10),
    ("item", "GREEN+4IN1", "GREEN 4 IN 1 PACK", 10), ("item", "20W", "APPLE 20W ADAPTOR", 20),
    ("item", "30W", "APPLE 30W ADAPTOR", 20), ("item", "40W", "APPLE 40W ADAPTOR", 20),
    ("item", "CASE", "BACKCASE", 50),
    # colour typos seen in the data
    ("colour", "DEERT", "DESERT TITANIUM", 10), ("colour", "BURG", "BURGUNDY", 20),
    ("colour", "BURUG", "BURGUNDY", 20), ("colour", "BURHUN", "BURGUNDY", 20),
    ("colour", "COBLAT", "COBALT VIOLET", 20), ("colour", "COBLET", "COBALT VIOLET", 20),
    ("colour", "COBALT", "COBALT VIOLET", 30), ("colour", "DEEEP", "DEEP BLUE", 20),
    ("colour", "COSMIC", "COSMIC ORANGE", 20), ("colour", "GALCIER", "GLACIER BLUE", 20),
    ("colour", "GLACIER", "GLACIER BLUE", 20),                       # owner 15 Dec: same colour
    ("colour", "BUE", "BLUE", 90), ("colour", "BLC", "BLACK", 90),
    # same model, different wording
    ("model", "IPAD+A16", "IPAD A16", 20), ("model", "PENCIL+USB", "PENCIL USB-C", 20),
    ("model", "PENCIL+TYPEC", "PENCIL USB-C", 20), ("model", "IPHONE+AIR", "IPHONE AIR", 20),
    ("model", "PEAK+50", "PEAK 5.0", 20),
], columns=RULE_COLUMNS)


# Short colour names that mean a specific colour on one model only (owner, 15 Dec 2026):
# (model, colour as typed, colour it means). Exact matches, after all other clean-up.
MODEL_COLOURS: list[tuple[str, str, str]] = [
    ("IPHONE 17 PRO", "BLUE", "DEEP BLUE"), ("IPHONE 17 PRO MAX", "BLUE", "DEEP BLUE"),
    ("IPHONE 17 PRO", "ORANGE", "COSMIC ORANGE"), ("IPHONE 17 PRO MAX", "ORANGE", "COSMIC ORANGE"),
    ("IPHONE 17", "BLUE", "MIST BLUE"),
]


def apply_model_colours(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    lookup = {(norm_key(m), norm_key(c)): target for m, c, target in MODEL_COLOURS}
    mk = df["model_raw"].map(norm_key)
    ck = df["col_raw"].map(norm_key)
    new = [lookup.get((m, c), cur) for m, c, cur in zip(mk, ck, df["col_raw"], strict=True)]
    return df.assign(col_raw=new)


def merge_rules(table: pd.DataFrame | None) -> pd.DataFrame:
    """Built-in rules + the name_rules table (a table row overrides the built-in rule
    with the same field + contains; inactive table rows switch rules off)."""
    if table is None or table.empty:
        return DEFAULT_RULES.copy()
    t = table.assign(_k=table["field"] + "|" + table["contains"].map(norm_key))
    d = DEFAULT_RULES.assign(_k=DEFAULT_RULES["field"] + "|" + DEFAULT_RULES["contains"].map(norm_key))
    keep_t = t.loc[t["active"].fillna(True).astype(bool)] if "active" in t else t
    out = pd.concat([d.loc[~d["_k"].isin(t["_k"])], keep_t], ignore_index=True)
    return out[RULE_COLUMNS].reset_index(drop=True)


def load_rules(client: SupabaseClient) -> pd.DataFrame:
    try:
        rows = client.select_all("name_rules", select=",".join([*RULE_COLUMNS, "active"]),
                                 order="field.asc,priority.asc")
    except SupabaseError as exc:
        if exc.status == 404:
            log.info("no name_rules table yet: using the built-in name rules only")
            return merge_rules(None)
        raise
    log.info("name rules", extra={"table_rows": len(rows), "built_in": len(DEFAULT_RULES)})
    return merge_rules(pd.DataFrame(rows, columns=[*RULE_COLUMNS, "active"]) if rows else None)


def lines_from_transactions(tx: pd.DataFrame, fixes: pd.DataFrame | None = None,
                            rules: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Daily line-item counts per shop, category, brand/item and model, plus a report
    of spellings that were merged and names that look alike (names only)."""
    if tx.empty:
        return pd.DataFrame(columns=LINE_COLUMNS), {"brands": 0, "models": 0, "merged": [], "look_alike": []}
    df = pd.DataFrame({
        "sale_date": pd.to_datetime(tx["sale_date"]).dt.normalize().astype("datetime64[ns]"),
        "location": tx["location"].map(_clean),
        "category": tx["category"].map(_clean),
        "brand_raw": tx.get("item", pd.Series("", index=tx.index)).map(_clean),
        "model_raw": tx.get("model", pd.Series("", index=tx.index)).map(clean_model),
        "cap_raw": tx.get("capacity", pd.Series("", index=tx.index)).map(clean_capacity),
        "col_raw": tx.get("colour", pd.Series("", index=tx.index)).map(clean_colour),
    })
    df = apply_rules(df, rules)
    df["model_raw"] = [brand_model(norm_key(b), m) for b, m in zip(df["brand_raw"], df["model_raw"], strict=True)]
    if rules is not None and not rules.empty:   # model rules again, now that brand prefixes are in
        df = apply_rules(df, rules.loc[rules["field"] == "model"])
        df = apply_model_colours(df)
    df["brand_raw"] = df["brand_raw"].replace("", UNKNOWN)
    df["brand_key"] = df["brand_raw"].map(norm_key).replace("", UNKNOWN)
    df["model_key"] = df["model_raw"].map(norm_key)
    df["cap_key"] = df["cap_raw"].map(norm_key)
    df["col_key"] = df["col_raw"].map(norm_key)
    df = apply_fixes(df, fixes)

    def display(key_col: str, raw_col: str) -> pd.Series:
        top = df.groupby([key_col, raw_col]).size().reset_index(name="c")
        top = top.sort_values(["c", raw_col], ascending=[False, True]).drop_duplicates(key_col)
        return top.set_index(key_col)[raw_col]

    brand_name = display("brand_key", "brand_raw")
    model_name = display("model_key", "model_raw")
    df["brand"] = df["brand_key"].map(brand_name)
    df["model"] = df["model_key"].map(model_name)
    df["cap"] = df["cap_key"].map(display("cap_key", "cap_raw"))
    df["col"] = df["col_key"].map(display("col_key", "col_raw"))

    lines = (df.groupby(LINE_COLUMNS[:-1], observed=True).size().reset_index(name="n"))
    report = name_report(df)
    # names only (no counts: the repo's logs are public), most sold first, for reviewing models
    mod = lines.loc[lines["model_key"] != ""].groupby(["category", "model"])["n"].sum().sort_values(ascending=False)
    report["top_models"] = [f"{c} | {m}" for c, m in mod.index[:150]]
    return lines[LINE_COLUMNS], report


def name_report(df: pd.DataFrame, limit: int = 25) -> dict[str, Any]:
    merged = []
    for col, raw in (("brand_key", "brand_raw"), ("model_key", "model_raw"), ("cap_key", "cap_raw"),
                     ("col_key", "col_raw")):
        spellings = df.loc[df[col] != ""].groupby(col)[raw].unique()
        merged += [sorted(v) for v in spellings if len(v) > 1]
    keys = sorted(k for k in df["brand_key"].unique() if k and k != UNKNOWN)
    colours = sorted(k for k in df["col_key"].unique() if k)
    look_alike = []
    for names in (keys, colours):
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if min(len(a), len(b)) >= 4 and abs(len(a) - len(b)) <= 2 \
                        and difflib.SequenceMatcher(None, a, b).ratio() >= 0.84:
                    look_alike.append([a, b])
    return {"brands": len(keys), "models": int(df.loc[df["model_key"] != "", "model_key"].nunique()),
            "capacities": int(df.loc[df["cap_key"] != "", "cap_key"].nunique()), "colours": len(colours),
            "colours_list": [df.loc[df["col_key"] == k, "col"].iloc[0] for k in colours][:60],
            "merged": merged[:limit], "merged_total": len(merged),
            "look_alike": look_alike[:limit], "look_alike_total": len(look_alike)}


def load_lines(settings: Settings, start: dt.date | None, end: dt.date,
               client: SupabaseClient | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    if settings.data_source == "csv":
        tx = load_transactions_csv(settings.local_data_path)
        d = pd.to_datetime(tx["sale_date"])
        keep = d <= pd.Timestamp(end)
        if start:
            keep &= d >= pd.Timestamp(start)
        return lines_from_transactions(tx.loc[keep], rules=merge_rules(None))
    if client is None:
        raise DataError("load_lines needs a Supabase client")
    fixes = load_fixes(client)
    rules = load_rules(client)
    filters = [("deleted_at", "is.null"), ("sale_date", f"lte.{end.isoformat()}")]
    if start:
        filters.append(("sale_date", f"gte.{start.isoformat()}"))
    cols = ["sale_date", "location", "category", "item", "model", "capacity", "colour"]
    rows = client.select_all("sales_transactions", select=",".join(cols), filters=filters, order="id.asc")
    return lines_from_transactions(pd.DataFrame(rows, columns=cols), fixes, rules)


def load_fixes(client: SupabaseClient) -> pd.DataFrame | None:
    """Spelling fixes the owner approved (apply = true) in the name_fixes table."""
    try:
        rows = client.select_all("name_fixes", select="field,wrong_key,correct_name",
                                 filters=[("apply", "is.true")], order="field.asc,wrong_key.asc")
    except SupabaseError as exc:
        if exc.status == 404:
            return None
        raise
    return pd.DataFrame(rows, columns=["field", "wrong_key", "correct_name"]) if rows else None


def _digits(key: str) -> str:
    return "".join(re.findall(r"\d+", key))


def suggest_fixes(lines: pd.DataFrame, min_ratio: float = 0.84, limit: int = 500) -> pd.DataFrame:
    """Look-alike spellings of the same name: the rarer spelling -> the more common one.
    Names whose numbers differ (20W/30W, iPhone 16/17, 2X PACK/PACK) are different
    products and never suggested. The owner approves each fix (apply = true)."""
    out = []
    for field, (key, _) in FIX_FIELDS.items():
        name_col = {"brand_key": "brand", "model_key": "model", "cap_key": "cap", "col_key": "col"}[key]
        sub_ = lines.loc[(lines[key] != "") & (lines[key] != UNKNOWN)]
        if sub_.empty:
            continue
        counts = sub_.groupby(key)["n"].sum()
        names = sub_.drop_duplicates(key).set_index(key)[name_col]
        short = field in ("colour", "capacity")
        min_len = 3 if short else 4
        by_digits: dict[str, list[str]] = {}
        for k in counts.index:
            if len(k) >= min_len and not (short and len(str(names[k])) > 20):  # whole product names: not a fix
                by_digits.setdefault(_digits(k), []).append(k)
        for group in by_digits.values():
            keys = sorted(group, key=len)
            for i, a in enumerate(keys):
                for b in keys[i + 1:]:
                    if len(b) - len(a) > 2:
                        break
                    ratio = difflib.SequenceMatcher(None, a, b).ratio()
                    if ratio < min_ratio:
                        continue
                    wrong, right = (a, b) if counts[a] < counts[b] or (counts[a] == counts[b] and a > b) else (b, a)
                    out.append({"field": field, "wrong_key": wrong, "wrong_name": str(names[wrong]),
                                "correct_name": str(names[right]), "wrong_count": int(counts[wrong]),
                                "correct_count": int(counts[right]), "similarity": round(ratio, 3)})
    df = pd.DataFrame(out, columns=["field", "wrong_key", "wrong_name", "correct_name", "wrong_count",
                                    "correct_count", "similarity"])
    if df.empty:
        return df
    # a spelling close to several others: keep the suggestion towards the most common one
    df = df.sort_values(["correct_count", "similarity"], ascending=False).drop_duplicates(["field", "wrong_key"])
    return df.sort_values("wrong_count", ascending=False).head(limit).reset_index(drop=True)


def save_suggestions(client: SupabaseClient, suggestions: pd.DataFrame) -> int:
    """Add NEW suggestions to name_fixes; rows already there (and the owner's ticks or
    edits) are left as they are."""
    try:
        if not suggestions.empty:
            client.upsert("name_fixes", suggestions.to_dict("records"), on_conflict="field,wrong_key",
                          ignore_duplicates=True)
        _remove_stale(client, suggestions)
    except SupabaseError as exc:
        if exc.status == 404:
            log.warning("name_fixes table missing: run the latest supabase/schema.sql")
            return 0
        raise
    return len(suggestions)


def _remove_stale(client: SupabaseClient, suggestions: pd.DataFrame) -> int:
    """Delete UNTICKED suggestions that no longer apply (the spelling is gone or is now
    cleaned automatically). Ticked rows and the owner's edits are never touched."""
    rows = client.select_all("name_fixes", select="field,wrong_key", filters=[("apply", "is.false")],
                             order="field.asc,wrong_key.asc")
    current = set(zip(suggestions.get("field", []), suggestions.get("wrong_key", []), strict=False))
    stale: dict[str, list[str]] = {}
    for r in rows:
        if (r["field"], r["wrong_key"]) not in current:
            stale.setdefault(r["field"], []).append(r["wrong_key"])
    n = 0
    for field, keys in stale.items():
        for i in range(0, len(keys), 100):
            part = keys[i:i + 100]          # keys are A-Z/0-9 only (norm_key), safe inside in.(...)
            client.delete("name_fixes", [("field", f"eq.{field}"), ("apply", "is.false"),
                                         ("wrong_key", f"in.({','.join(part)})")])
            n += len(part)
    if n:
        log.info("removed suggestions that no longer apply", extra={"removed": n})
    return n


# ----------------------------------------------------------------------------
# Shares and split
# ----------------------------------------------------------------------------
def _window(lines: pd.DataFrame, end: pd.Timestamp, s: Settings) -> pd.DataFrame:
    """Lines of the `brand_window_days` before `end`, with recency weight `wn`."""
    end = pd.Timestamp(end)
    w = lines.loc[(lines["sale_date"] < end) & (lines["sale_date"] >= end - pd.Timedelta(days=s.brand_window_days))]
    age = (end - w["sale_date"]).dt.days.to_numpy()
    weight = 0.5 ** (age / s.brand_half_life_days) if s.brand_half_life_days else 1.0
    return w.assign(wn=w["n"].to_numpy() * weight)


def shares(lines: pd.DataFrame, level: list[str], item: list[str], end: pd.Timestamp, s: Settings) -> pd.DataFrame:
    """Share of each `item` within its `level` group over the window before `end`."""
    w = _window(lines, end, s)
    if w.empty:
        return pd.DataFrame(columns=[*level, *item, "share"])
    it = w.groupby([*level, *item], observed=True)["wn"].sum().reset_index()
    tot = w.groupby(level, observed=True)["wn"].sum().rename("tot").reset_index()
    out = it.merge(tot, on=level)
    out["share"] = out["wn"] / out["tot"]
    return out.loc[out["share"] > 0, [*level, *item, "share"]]


def _keep_brands(sh: pd.DataFrame, min_share: float, top_n: int) -> pd.DataFrame:
    """Per shop x category: brands with share >= min_share (top_n at most); the rest -> OTHER."""
    sh = sh.sort_values("share", ascending=False)
    rank = sh.groupby(["location", "category"]).cumcount()
    keep = (sh["share"] >= min_share) & (rank < top_n) & (sh["brand_key"] != UNKNOWN)
    return sh.assign(group=np.where(keep, sh["brand_key"], OTHER))


def _bucket(df: pd.DataFrame, kept: pd.DataFrame) -> pd.Series:
    """Brand bucket for rows of `df` given the kept brands of each shop x category."""
    k = kept.loc[kept["group"] != OTHER, ["location", "category", "brand_key"]].assign(_k=True)
    m = df[["location", "category", "brand_key"]].merge(k, how="left", on=["location", "category", "brand_key"])
    return pd.Series(np.where(m["_k"].fillna(False).to_numpy(dtype=bool), df["brand_key"].to_numpy(), OTHER),
                     index=df.index)


def split_brands(group_pred: pd.DataFrame, lines: pd.DataFrame, end: pd.Timestamp, s: Settings) -> pd.DataFrame:
    """group_pred: [location, category, pred] (items over the period) -> per brand bucket."""
    sh = shares(lines, ["location", "category"], ["brand_key"], end, s)
    sh = _keep_brands(sh, s.brand_min_share, s.brand_top_n)
    by = sh.groupby(["location", "category", "group"], observed=True)["share"].sum().reset_index()
    out = by.merge(group_pred, on=["location", "category"])
    return out.assign(pred=out["share"] * out["pred"]).rename(columns={"group": "brand_key"})


def top_models(lines: pd.DataFrame, end: pd.Timestamp, s: Settings) -> pd.DataFrame:
    """[category, brand_key, model_key, share] of the top models per category (all shops).
    The share is of the WHOLE category, so lines without a model still count in the total."""
    sh = shares(lines, ["category"], ["brand_key", "model_key"], end, s)
    if sh.empty:
        return pd.DataFrame(columns=["category", "brand_key", "model_key", "share"])
    sh = sh.loc[sh["model_key"] != ""].sort_values(["share", "model_key"], ascending=[False, True])
    return sh.loc[sh.groupby("category").cumcount() < s.top_models].reset_index(drop=True)


def variant_shares(lines: pd.DataFrame, end: pd.Timestamp, s: Settings, attr: str) -> pd.DataFrame:
    """[category, brand_key, model_key, <attr key>, share]: each storage size / colour as a
    share of its model's line items (lines where it was left blank count in the total)."""
    key = VARIANTS[attr][0]
    lv = ["category", "brand_key", "model_key"]
    sh = shares(lines.loc[lines["model_key"] != ""], lv, [key], end, s)
    return sh.loc[sh[key] != ""] if not sh.empty else pd.DataFrame(columns=[*lv, key, "share"])


# ----------------------------------------------------------------------------
# Walk-forward test
# ----------------------------------------------------------------------------
def _week_actuals(lines: pd.DataFrame, origin: pd.Timestamp, keys: list[str]) -> pd.DataFrame:
    w = lines.loc[(lines["sale_date"] >= origin) & (lines["sale_date"] < origin + pd.Timedelta(days=7))]
    return w.groupby(keys, observed=True)["n"].sum().rename("actual").reset_index()


def _log_err(actual: pd.Series, pred: pd.Series) -> pd.Series:
    return np.log1p(actual.clip(lower=0)) - np.log1p(pred.clip(lower=0))


def _q(err: pd.Series, s: Settings) -> dict[str, float] | None:
    err = err.dropna()
    if len(err) < 30:
        return None
    return {"lo": round(float(np.quantile(err, s.interval_low)), 4),
            "hi": round(float(np.quantile(err, s.interval_high)), 4), "n": len(err)}


def _wape(df: pd.DataFrame, col: str) -> float | None:
    if df.empty or df["actual"].sum() <= 0:
        return None
    return round(regression_metrics(df["actual"], df[col])["wape"], 4)


# (window_days, half_life_days) tried in the walk-forward test; 0 = no recency weighting.
GRID: tuple[tuple[int, float], ...] = ((7, 0), (14, 0), (28, 7), (28, 14), (56, 14), (56, 28))


def backtest(lines: pd.DataFrame, bt: pd.DataFrame, s: Settings) -> dict[str, Any]:
    """Try each sales-mix window in GRID on the same weeks; keep the one with the lowest
    brand error. The result records the chosen window, used later for serving."""
    tried: dict[str, Any] = {}
    best: dict[str, Any] | None = None
    for window, half_life in GRID:
        cfg = s.model_copy(update={"brand_window_days": window, "brand_half_life_days": half_life})
        res = _backtest_one(lines, bt, cfg)
        w = (res.get("brand") or {}).get("wape")
        tried[f"{window}d/hl{half_life:g}"] = {"brand": w, "model": (res.get("model") or {}).get("wape")}
        if w is not None and (best is None or w < best["brand"]["wape"]):
            best = res
    if best is None:
        return {"tried": tried}
    return {**best, "tried": tried}


def settings_for(s: Settings, test: dict[str, Any] | None) -> Settings:
    """Settings with the sales-mix window chosen by the test (defaults if none)."""
    if not test or "window_days" not in test:
        return s
    return s.model_copy(update={"brand_window_days": int(test["window_days"]),
                                "brand_half_life_days": float(test["half_life_days"])})


def _backtest_one(lines: pd.DataFrame, bt: pd.DataFrame, s: Settings) -> dict[str, Any]:
    """Score brand and top-model weekly forecasts at the main model's walk-forward origins."""
    first = bt.loc[bt["step"] <= 7]
    grp = first.groupby(["origin", "location", "category"], observed=True).agg(
        pred=("y_pred", "sum"), days=("step", "size")).reset_index()
    grp = grp.loc[grp["days"] == 7]
    brand_rows, model_rows = [], []
    variant_rows: dict[str, list[pd.DataFrame]] = {}
    for origin_value, g in grp.groupby("origin"):
        origin = pd.Timestamp(origin_value)
        cut = shares(lines, ["location", "category"], ["brand_key"], origin, s)
        if cut.empty:
            continue
        kept = _keep_brands(cut, s.brand_min_share, s.brand_top_n)
        fc = split_brands(g[["location", "category", "pred"]], lines, origin, s)
        hist = lines.loc[(lines["sale_date"] < origin)
                         & (lines["sale_date"] >= origin - pd.Timedelta(days=56))]
        hist = hist.assign(brand_key=_bucket(hist, kept))
        last = hist.loc[hist["sale_date"] >= origin - pd.Timedelta(days=7)]
        naive = last.groupby(["location", "category", "brand_key"])["n"].sum().rename("naive")
        avg = (hist.groupby(["location", "category", "brand_key"])["n"].sum() / 8).rename("avg8")
        wk = lines.loc[(lines["sale_date"] >= origin) & (lines["sale_date"] < origin + pd.Timedelta(days=7))]
        wk = wk.assign(brand_key=_bucket(wk, kept))
        act = wk.groupby(["location", "category", "brand_key"])["n"].sum().rename("actual")
        cells = (fc.set_index(["location", "category", "brand_key"])[["pred"]]
                 .join([act, naive, avg], how="outer").fillna(0.0).reset_index())
        cells = cells.merge(g[["location", "category"]], on=["location", "category"])  # groups that were forecast
        brand_rows.append(cells.assign(origin=origin))

        tm = top_models(lines, origin, s)
        if tm.empty:
            continue
        cat_pred = g.groupby("category")["pred"].sum()
        tm = tm.assign(pred=tm["share"] * tm["category"].map(cat_pred).fillna(0.0))
        keys = ["category", "brand_key", "model_key"]
        a = _week_actuals(lines, origin, keys)
        hn = hist.loc[hist["model_key"] != ""]
        nv = hn.loc[hn["sale_date"] >= origin - pd.Timedelta(days=7)].groupby(keys)["n"].sum().rename("naive")
        av = (hn.groupby(keys)["n"].sum() / 8).rename("avg8")
        m = tm.merge(a, on=keys, how="left").merge(nv.reset_index(), on=keys, how="left") \
              .merge(av.reset_index(), on=keys, how="left").fillna({"actual": 0.0, "naive": 0.0, "avg8": 0.0})
        model_rows.append(m.assign(origin=origin))
        for attr, (key, _, _) in VARIANTS.items():
            vs = variant_shares(lines, origin, s, attr).merge(tm[[*keys, "pred"]], on=keys)
            if vs.empty:
                continue
            vs = vs.assign(pred=vs["share"] * vs["pred"])
            vk = [*keys, key]
            top = tm[keys]
            wa = _week_actuals(lines.loc[lines[key] != ""], origin, vk).merge(top, on=keys)
            hv = hn.loc[(hn[key] != "") & (hn["sale_date"] >= origin - pd.Timedelta(days=7))]
            nvv = hv.groupby(vk)["n"].sum().rename("naive").reset_index().merge(top, on=keys)
            cells = (vs[[*vk, "pred"]].merge(wa, on=vk, how="outer").merge(nvv, on=vk, how="outer")
                     .fillna({"pred": 0.0, "actual": 0.0, "naive": 0.0}))
            variant_rows.setdefault(attr, []).append(cells.assign(origin=origin))

    out: dict[str, Any] = {"window_days": s.brand_window_days, "half_life_days": s.brand_half_life_days,
                           "min_share": s.brand_min_share, "top_n": s.brand_top_n, "top_models": s.top_models}
    if brand_rows:
        b = pd.concat(brand_rows, ignore_index=True)
        named = b.loc[b["brand_key"] != OTHER]
        allshops = named.groupby(["origin", "category", "brand_key"])[["pred", "actual", "naive", "avg8"]].sum() \
                        .reset_index()
        out["brand"] = {
            "origins": int(b["origin"].nunique()),
            "wape": _wape(named, "pred"), "naive_wape": _wape(named, "naive"), "avg8_wape": _wape(named, "avg8"),
            "all_shops_wape": _wape(allshops, "pred"), "all_shops_naive_wape": _wape(allshops, "naive"),
            "all_shops_avg8_wape": _wape(allshops, "avg8"),
            "by_category": {str(c): {"wape": _wape(g, "pred"), "naive_wape": _wape(g, "naive")}
                            for c, g in named.groupby("category")},
            "q": _q(_log_err(named["actual"], named["pred"]), s),
            "q_all_shops": _q(_log_err(allshops["actual"], allshops["pred"]), s),
        }
    if model_rows:
        m = pd.concat(model_rows, ignore_index=True)
        out["model"] = {
            "origins": int(m["origin"].nunique()),
            "wape": _wape(m, "pred"), "naive_wape": _wape(m, "naive"), "avg8_wape": _wape(m, "avg8"),
            "q": _q(_log_err(m["actual"], m["pred"]), s),
        }
    for attr, parts in variant_rows.items():
        v = pd.concat(parts, ignore_index=True)
        out[attr] = {"origins": int(v["origin"].nunique()), "wape": _wape(v, "pred"),
                     "naive_wape": _wape(v, "naive"), "q": _q(_log_err(v["actual"], v["pred"]), s)}
    return out


# ----------------------------------------------------------------------------
# Daily output for the dashboard
# ----------------------------------------------------------------------------
def _ranged(units: float, q: dict[str, float] | None) -> dict[str, float | None]:
    lo, hi = apply_range(units, q)
    return {"units": round(float(units), 1), "lo": None if lo is None else round(lo, 1),
            "hi": None if hi is None else round(hi, 1)}


def payload(fc: pd.DataFrame, lines: pd.DataFrame, test: dict[str, Any], s: Settings,
            first_day: pd.Timestamp, shares_end: pd.Timestamp, model_version: str) -> dict[str, Any]:
    """Brand rows for every filter combination the dashboard offers, plus top models."""
    first_day = pd.Timestamp(first_day)
    days = fc.loc[(fc["sale_date"] >= first_day) & (fc["sale_date"] < first_day + pd.Timedelta(days=7))]
    grp = days.groupby(["location", "category"])["y_pred"].sum().rename("pred").reset_index()
    split = split_brands(grp, lines, shares_end, s)
    names = lines.drop_duplicates("brand_key").set_index("brand_key")["brand"]
    q_cell = (test.get("brand") or {}).get("q")
    q_all = (test.get("brand") or {}).get("q_all_shops") or q_cell
    brands: list[dict[str, Any]] = []
    for loc_all in (False, True):
        for cat_all in (False, True):
            keys = [k for k, on in (("location", not loc_all), ("category", not cat_all)) if on]
            agg = split.groupby([*keys, "brand_key"])["pred"].sum().reset_index()
            for r in agg.itertuples(index=False):
                d = r._asdict()
                brands.append({
                    "location": d.get("location", ALL), "category": d.get("category", ALL),
                    "key": d["brand_key"], "name": "Other" if d["brand_key"] == OTHER else names.get(d["brand_key"],
                                                                                                    d["brand_key"]),
                    **_ranged(d["pred"], q_cell if not loc_all else q_all)})
    models: list[dict[str, Any]] = []
    tm = top_models(lines, shares_end, s)
    if not tm.empty:
        cat_pred = grp.groupby("category")["pred"].sum()
        mnames = lines.drop_duplicates(["brand_key", "model_key"]).set_index(["brand_key", "model_key"])["model"]
        q_m = (test.get("model") or {}).get("q")
        splits = {attr: variant_shares(lines, shares_end, s, attr) for attr in VARIANTS}
        for r in tm.itertuples(index=False):
            units = r.share * float(cat_pred.get(r.category, 0.0))
            row: dict[str, Any] = {"category": r.category, "brand": names.get(r.brand_key, r.brand_key),
                                   "name": mnames.get((r.brand_key, r.model_key), r.model_key), **_ranged(units, q_m)}
            for attr, (key, disp, k) in VARIANTS.items():
                vs = splits[attr]
                vs = vs.loc[(vs["category"] == r.category) & (vs["brand_key"] == r.brand_key)
                            & (vs["model_key"] == r.model_key)].sort_values("share", ascending=False).head(k)
                vnames = lines.drop_duplicates(key).set_index(key)[disp]
                q_v = (test.get(attr) or {}).get("q")
                row[attr] = [{"name": vnames.get(v[key], v[key]), **_ranged(v["share"] * units, q_v)}
                             for _, v in vs.iterrows()]
            models.append(row)
    return {
        "first_day": first_day.date().isoformat(),
        "last_day": (first_day + pd.Timedelta(days=6)).date().isoformat(),
        "model_version": model_version,
        "test": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("q")} if isinstance(v, dict) else v
                 for k, v in test.items() if k != "tried"},
        "brands": brands,
        "models": models,
    }
