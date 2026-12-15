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
            rows += [(d, loc, "DEVICE", "APPLE", "APPLE", "IP15", "IP15", "128GB", "128GB", "BLACK", "BLACK", 4),
                     (d, loc, "DEVICE", "APPLE", "APPLE", "IP15", "IP15", "256GB", "256GB", "BLUE", "BLUE", 2),
                     (d, loc, "DEVICE", "SAMSUNG", "SAMSUNG", "S24", "S24", "", "", "", "", 3),
                     (d, loc, "DEVICE", "NOKIA", "NOKIA", "", "", "", "", "", "", 1 if d.day % 5 == 0 else 0),
                     (d, loc, "ACCESSORIES", "CASE", "CASE", "", "", "", "", "", "", 10)]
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


def test_storage_and_colour_split_each_top_model() -> None:
    lines = _lines()
    end = pd.Timestamp("2026-11-01")
    st = brands.variant_shares(lines, end, S, "storage")
    ip = st.loc[st["model_key"] == "IP15"].set_index("cap_key")["share"]
    assert ip.to_dict() == pytest.approx({"128GB": 4 / 6, "256GB": 2 / 6})
    assert st.loc[st["model_key"] == "S24"].empty            # storage never entered for S24

    grp = pd.DataFrame({"sale_date": pd.date_range(end, periods=7), "location": "A", "category": "DEVICE",
                        "y_pred": 10.0})
    p = brands.payload(grp, lines, {}, S, first_day=end, shares_end=end, model_version="v")
    ip15 = next(m for m in p["models"] if m["name"] == "IP15")
    assert [v["name"] for v in ip15["storage"]] == ["128GB", "256GB"]
    assert sum(v["units"] for v in ip15["colour"]) == pytest.approx(ip15["units"], rel=0.02)
    s24 = next(m for m in p["models"] if m["name"] == "S24")
    assert s24["storage"] == [] and s24["colour"] == []


def test_backtest_scores_storage_and_colour() -> None:
    lines = _lines(days=100)
    origins = pd.date_range("2026-10-27", periods=4, freq="7D")
    rows = [{"origin": o, "sale_date": o + pd.Timedelta(days=k), "step": k + 1, "location": loc, "category": cat,
             "y_true": 0, "y_pred": v} for o in origins for k in range(7) for loc in ("A", "B")
            for cat, v in (("DEVICE", 9.2), ("ACCESSORIES", 10.0))]
    res = brands._backtest_one(lines, pd.DataFrame(rows), S)
    assert res["storage"]["origins"] == 4 and res["storage"]["wape"] < 0.1
    assert res["colour"]["wape"] < 0.1


@pytest.mark.parametrize(("raw", "clean"), [
    ("APPLE IPHONE 17 256GB - BLACK (HN/A)", "BLACK"),
    ("APPLE IPHONE 17 PRO MAX 256GB - COSMIC ORANGE ( J/A )", "COSMIC ORANGE"),
    ("SILVER (X/A)", "SILVER"), ("BLACK GLOBAL VERSION.", "BLACK"), ("awesome  lilac", "AWESOME LILAC"),
    ("128GB", ""), ("12GB/256GB", ""), ("46MM", ""), ("", ""),
    ("BLACK TRCSL", "BLACK"), ("BLUE GENXT", "BLUE"), ("BLUE + SMART WATCH", "BLUE"), ("BLUE E SIM", "BLUE"),
    ("BURGUNDY 2 YEARS", "BURGUNDY"), ("BLACK HNA", "BLACK"), ("BLUE WI FI", "BLUE"), ("BLUE BLACK", "BLUE BLACK"),
    ("AWESOME LILAC ACTIVE", "AWESOME LILAC"), ("BLACK TITANIUM", "BLACK TITANIUM"),
])
def test_clean_colour(raw: str, clean: str) -> None:
    assert brands.clean_colour(raw) == clean


def test_empty_cells_are_not_names() -> None:
    nan = float("nan")
    tx = _tx([("2026-11-01", "MARINO", "ACCESSORIES", "BACK CASE", nan),
              ("2026-11-01", "MARINO", "ACCESSORIES", "BACK CASE", "nan"),
              ("2026-11-01", "MARINO", "DEVICE", "APPLE", "IPHONE 16")]).assign(capacity=[None, "-", "128GB"],
                                                                                 colour=["NaN", "", "BLACK"])
    lines, _ = brands.lines_from_transactions(tx)
    acc = lines.loc[lines["category"] == "ACCESSORIES"]
    assert set(acc["model_key"]) == {""} and set(acc["cap_key"]) == {""} and set(acc["col_key"]) == {""}
    tm = brands.top_models(lines, pd.Timestamp("2026-11-02"), S)
    assert tm["category"].tolist() == ["DEVICE"]


def test_spelling_suggestions_never_mix_up_numbers() -> None:
    rows = []
    for item, n in (("APPLE 20W ADAPTER", 30), ("APPLE 20W ADAPTOR", 3), ("APPLE 30W ADAPTER", 9),
                    ("GREEN PACK", 5), ("2X GREEN PACK", 4)):
        rows += [("2026-11-01", "MARINO", "ACCESSORIES", item, "", "", "")] * n
    for model, colour, n in (("IPHONE 16", "GLACIER", 20), ("IPHONE 16", "GALCIER", 2), ("IPHONE 17", "BLUE", 6),
                             ("IPHONE 17", "BUE", 1)):
        rows += [("2026-11-01", "MARINO", "DEVICE", "APPLE", model, "256GB", colour)] * n
    tx = pd.DataFrame(rows, columns=["sale_date", "location", "category", "item", "model", "capacity", "colour"])
    lines, _ = brands.lines_from_transactions(tx)
    sug = brands.suggest_fixes(lines)
    got = {(r.field, r.wrong_name, r.correct_name) for r in sug.itertuples()}
    assert ("item", "APPLE 20W ADAPTOR", "APPLE 20W ADAPTER") in got
    assert ("colour", "GALCIER", "GLACIER") in got and ("colour", "BUE", "BLUE") in got
    assert not any("30W" in w or "30W" in c for _, w, c in got)          # 20W vs 30W: different products
    assert not any(f == "model" for f, _, _ in got)                      # IPHONE 16 vs 17
    assert not any("GREEN PACK" in w for _, w, _ in got)                 # 2X pack vs single

    fixes = sug.loc[sug["wrong_name"].isin(["GALCIER", "APPLE 20W ADAPTOR"]), ["field", "wrong_key", "correct_name"]]
    fixed, _ = brands.lines_from_transactions(tx, fixes)
    assert "GALCIER" not in set(fixed["col"]) and fixed.loc[fixed["col"] == "GLACIER", "n"].sum() == 22
    assert fixed.loc[fixed["brand"] == "APPLE 20W ADAPTER", "n"].sum() == 33
    assert "BUE" in set(fixed["col"])                                     # not approved: unchanged


@pytest.mark.parametrize(("raw", "clean"), [
    ("256GB ZA/A", "256GB"), ("256GB AE/A", "256GB"), ("256GB H/A", "256GB"), ("256GB", "256GB"),
    ("256GGB", "256GB"), ("256", "256GB"), ("1TB", "1TB"), ("2 TB", "2TB"),
    ("12GB/256G", "12GB/256GB"), ("16/256GB", "16GB/256GB"), ("16GB/256", "16GB/256GB"),
    ("4G/128GB", "4GB/128GB"), ("8GB/256GGB", "8GB/256GB"), ("6GB/128GB", "6GB/128GB"),
    ("5G 12/256GB", "5G 12GB/256GB"), ("5G 6GB/128GB (EU)", "5G 6GB/128GB"), ("5G 8/256 GB", "5G 8GB/256GB"),
    ("44M", "44MM"), ("46MM", "46MM"), ("GPS 42MM", "42MM"),
    ("APPLE IPHONE 17 256GB - BLUE XA", "256GB"), ("APPLE IPHONE 17 PRO MAX - SILVER", ""),
    ("WIFI", "WIFI"), ("", ""), (None, ""),
])
def test_clean_capacity(raw: str | None, clean: str) -> None:
    assert brands.clean_capacity(raw) == clean


def test_no_suggestions_for_whole_product_names_in_short_fields() -> None:
    rows = [("2026-11-01", "MARINO", "DEVICE", "APPLE", "IPHONE 17", "", c) for c in
            ["APPLE IPHONE 17 256GB - BLUE (XA)"] * 3 + ["APPLE IPHONE 17 256GB - BLUE(HN)"]]
    tx = pd.DataFrame(rows, columns=["sale_date", "location", "category", "item", "model", "capacity", "colour"])
    lines, _ = brands.lines_from_transactions(tx)
    assert brands.suggest_fixes(lines).empty


@pytest.mark.parametrize(("raw", "clean"), [
    ("APPLE IPHONE 17 PRO MAX 256GB - SILVER (ZA/A)", "IPHONE 17 PRO MAX"),
    ("APPLE IPHONE 17 PRO MAC", "IPHONE 17 PRO MAX"), ("I PHONE 15", "IPHONE 15"), ("iphone 16 pro", "IPHONE 16 PRO"),
    ("IPHONE 16 PRO MAX DESERT TITANIUM", "IPHONE 16 PRO MAX"), ("IPHONE 15 128GB BLACK", "IPHONE 15"),
    ("SAMSUNG A16 4/128 BLACK", "A16"), ("A16 5G", "A16 5G"), ("GALAXY A16", "GALAXY A16"),
    ("S24 ULTRA", "S24 ULTRA"), ("SAMSUNG GALAXY Z FOLD 6", "GALAXY Z FOLD 6"),
    ("AIRPODS PRO 3RD GEN", "AIRPODS PRO 3"), ("AIRPODS 4TH GEN ANC", "AIRPODS 4 ANC"),
    ("WATCH SERIES 11 46MM", "WATCH SERIES 11"), ("WATCH SE 3RD GEN 40MM", "WATCH SE 3"),
    ("GALAXY TAB A9+", "GALAXY TAB A9 PLUS"), ("IPAD WI FI", "IPAD"),
    ("REDMI NOTE 13", "REDMI NOTE 13"), ("XIAOMI REDMI 13C", "REDMI 13C"), ("AIRPODS PRO 3", "AIRPODS PRO 3"),
    ("", ""), (None, ""),
])
def test_clean_model(raw: str | None, clean: str) -> None:
    assert brands.clean_model(raw) == clean


RULES = pd.DataFrame([
    ("colour", "DESERT", "DESERT TITANIUM", 10), ("colour", "DESSERT", "DESERT TITANIUM", 10),
    ("colour", "MIDNIGHT", "MIDNIGHT BLACK", 10),
    ("item", "OEM+LIGHT+1M", "APPLE C-C TO LIGHTNING CABLE 1M", 5), ("item", "EARPOD", "APPLE EARPODS", 10),
    ("item", "EAR+POD", "APPLE EARPODS", 10), ("item", "PENCIL+TIP", "APPLE PENCIL TIPS TYPE C", 10),
    ("item", "GREEN+4IN1", "GREEN 4 IN 1 PACK", 10), ("item", "20W", "APPLE 20W ADAPTOR", 20),
    ("item", "30W", "APPLE 30W ADAPTOR", 20), ("item", "40W", "APPLE 40W ADAPTOR", 20),
    ("item", "CASE", "BACKCASE", 50),
], columns=brands.RULE_COLUMNS)


@pytest.mark.parametrize(("field", "raw", "out"), [
    ("colour", "DESERT", "DESERT TITANIUM"), ("colour", "DESSERT TITANIUM", "DESERT TITANIUM"),
    ("colour", "MIDNIGHT", "MIDNIGHT BLACK"), ("colour", "BLACK", "BLACK"),
    ("item", "OEM LIGHTING 1M CABLE", "APPLE C-C TO LIGHTNING CABLE 1M"),
    ("item", "OEM LIGHTNING CABLE 2M", "OEM LIGHTNING CABLE 2M"),          # 2M: the 1M rule does not apply
    ("item", "APLLE EAR PODS", "APPLE EARPODS"), ("item", "EARPODS TYPE C", "APPLE EARPODS"),
    ("item", "APPLE PENCIL TIP", "APPLE PENCIL TIPS TYPE C"), ("item", "GREEN 4 IN 1", "GREEN 4 IN 1 PACK"),
    ("item", "GREEN 4IN1 PACK", "GREEN 4 IN 1 PACK"),
    ("item", "20W ADAPTER", "APPLE 20W ADAPTOR"), ("item", "APPLE 30 W", "APPLE 30W ADAPTOR"),
    ("item", "40W", "APPLE 40W ADAPTOR"), ("item", "120W CHARGER", "120W CHARGER"),   # 120W is not 20W
    ("item", "SILICON CASE", "BACKCASE"), ("item", "CLEAR CASE IPHONE 15", "BACKCASE"),
    ("item", "TEMPERED", "TEMPERED"),
])
def test_owner_name_rules(field: str, raw: str, out: str) -> None:
    tx = pd.DataFrame([{"sale_date": "2026-12-01", "location": "MARINO", "category": "X",
                        "item": raw if field == "item" else "APPLE", "model": "IPHONE 16",
                        "capacity": "", "colour": raw if field == "colour" else ""}])
    lines, _ = brands.lines_from_transactions(tx, rules=RULES)
    got = lines.iloc[0]["brand" if field == "item" else "col"]
    assert got == out



@pytest.mark.parametrize(("brand", "model", "out"), [
    ("SAMSUNG", "A16", "GALAXY A16"), ("SAMSUNG", "S24 ULTRA", "GALAXY S24 ULTRA"), ("SAMSUNG", "A07", "GALAXY A07"),
    ("SAMSUNG", "GALAXY A56 5G", "GALAXY A56 5G"),
    ("MI", "NOTE 15", "REDMI NOTE 15"), ("REDMI", "A7 PRO", "REDMI A7 PRO"), ("MI", "15C 5G", "REDMI 15C 5G"),
    ("MI", "REDMI 15", "REDMI 15"), ("POCO", "X7 PRO", "POCO X7 PRO"),
    ("APPLE", "15", "IPHONE 15"), ("APPLE", "16 PRO MAX", "IPHONE 16 PRO MAX"), ("APPLE", "IPHONE 15", "IPHONE 15"),
    ("APPLE", "AIRPODS 4", "AIRPODS 4"), ("JBL", "A16", "A16"),
])
def test_brand_aware_model_names(brand: str, model: str, out: str) -> None:
    assert brands.brand_model(brand, model) == out


def test_default_rules_cover_seen_typos_and_table_overrides() -> None:
    tx = pd.DataFrame([
        {"sale_date": "2026-12-01", "location": "A", "category": "DEVICE", "item": "APPLE", "model": m,
         "capacity": "", "colour": c}
        for m, c in [("IPHONE 17 PRO MAX", "BURGANDY"), ("IPHONE 17 PRO MAX", "BURHUNDY"), ("IPHONE 17 PRO", "COSMIC"),
                     ("IPHONE 17 AIR", "DEERT TITANIUM"), ("PENCILE USB-C", "365 DAYS"), ("IPAD 11TH GEN A16", "Z/AA"),
                     ("IPHONE 16", "COBLAT VIOLET"), ("IPHONE 16", "AWSOME LILAC"), ("IPHONE 16", "BATTERY REPLACMENT")]
    ])
    lines, _ = brands.lines_from_transactions(tx, rules=brands.merge_rules(None))
    assert set(lines["col"]) - {""} == {"BURGUNDY", "COSMIC ORANGE", "DESERT TITANIUM", "COBALT VIOLET",
                                        "AWESOME LILAC"}
    assert set(lines["model"]) == {"IPHONE 17 PRO MAX", "IPHONE 17 PRO", "IPHONE AIR", "PENCIL USB-C", "IPAD A16",
                                   "IPHONE 16"}
    # a table row switches a built-in rule off, another adds one
    table = pd.DataFrame([("colour", "COSMIC", "COSMIC ORANGE", 20, False), ("colour", "LILAC", "PURPLE", 5, True)],
                         columns=[*brands.RULE_COLUMNS, "active"])
    lines, _ = brands.lines_from_transactions(tx, rules=brands.merge_rules(table))
    assert "COSMIC" in set(lines["col"]) and "PURPLE" in set(lines["col"])


def test_redmi_and_samsung_models_from_the_brand_column() -> None:
    tx = pd.DataFrame([
        {"sale_date": "2026-12-01", "location": "A", "category": "DEVICE", "item": b, "model": m, "capacity": "",
         "colour": ""}
        for b, m in [("MI", "NOTE 15"), ("MI", "15C"), ("REDMI", "A7 PRO"), ("SAMSUNG", "A16"), ("SAMSUNG", "A16 5G")]
    ])
    lines, _ = brands.lines_from_transactions(tx, rules=brands.merge_rules(None))
    assert set(lines["model"]) == {"REDMI NOTE 15", "REDMI 15C", "REDMI A7 PRO", "GALAXY A16", "GALAXY A16 5G"}


def test_glacier_and_model_specific_colours() -> None:
    rows = [("IPHONE 18 PRO MAX", "GLACIER"), ("IPHONE 18 PRO", "GALCIER"), ("IPHONE 18 PRO", "GLACIER BLUE"),
            ("IPHONE 17 PRO", "BLUE"), ("IPHONE 17 PRO MAX", "ORANGE"),
            ("APPLE IPHONE 17 PRO MAX 256GB - BLUE", "BLUE"),
            ("IPHONE 17", "BLUE"), ("IPHONE 16", "BLUE"), ("IPHONE 17 PRO", "SILVER")]
    tx = pd.DataFrame([{"sale_date": "2026-12-01", "location": "A", "category": "DEVICE", "item": "APPLE",
                        "model": m, "capacity": "", "colour": c} for m, c in rows])
    lines, _ = brands.lines_from_transactions(tx, rules=brands.merge_rules(None))
    got = lines.groupby("model")["col"].apply(lambda s: sorted(set(s))).to_dict()
    assert got == {"IPHONE 18 PRO MAX": ["GLACIER BLUE"], "IPHONE 18 PRO": ["GLACIER BLUE"],
                   "IPHONE 17 PRO": ["DEEP BLUE", "SILVER"], "IPHONE 17 PRO MAX": ["COSMIC ORANGE", "DEEP BLUE"],
                   "IPHONE 17": ["MIST BLUE"], "IPHONE 16": ["BLUE"]}
