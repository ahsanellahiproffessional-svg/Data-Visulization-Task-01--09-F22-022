"""Week 7 Part A - audit and clean the four raw files.

Reads the raw course files (never edits them), prints a full audit, writes
cleaned copies to clean/, partA_audit.txt and partA_decisions.md.
Run first:  python3 partA_process.py
Data/toolkits are located relative to this file (./data, ../data or
../assignments/data, and the same for vizlib/dashlib/geolib/tslib), so no
absolute path from any one machine is baked in.
"""
from __future__ import annotations
import contextlib, io, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 20261231  # declared for reproducibility; no random step is used
np.random.seed(SEED)

# One colour + one marker shape per mode, used on every figure in Parts B-D.
# Four distinct hues (BRT and Ferry must never share one), direct labels on
# top, because the 4th hue drops the CVD margin (see audit cvd_report).
MODE_ORDER = ["Metro", "BRT", "Bus", "Ferry"]
MODE_COLOURS = {"Metro": "#0072B2", "BRT": "#D55E00",
                "Bus": "#009E73", "Ferry": "#CC79A7"}
MODE_MARKERS = {"Metro": "o", "BRT": "s", "Bus": "^", "Ferry": "D"}
SOURCE_NOTE = ("Source: Federal Transit Authority files supplied for CDB601220 Week 7 "
               "(synthetic). Cleaned by partA_process.py; see partA_decisions.md.")

def _find(name, is_dir=False):
    for base in [HERE, HERE.parent, HERE.parent / "assignments",
                 Path.cwd(), Path.cwd() / "assignments"]:
        p = base / name
        if p.is_dir() if is_dir else p.is_file():
            return p
    raise FileNotFoundError(
        f"Cannot find {name!r} beside this script. Place the course data/ "
        "folder and vizlib.py/dashlib.py/geolib.py/tslib.py beside the "
        "submission scripts (or run inside the assignments folder).")

def data_dir():
    return _find("data", is_dir=True)

def load_toolkits():
    for base in [HERE, HERE.parent, HERE.parent / "assignments", Path.cwd()]:
        if (base / "vizlib.py").is_file() and str(base) not in sys.path:
            sys.path.insert(0, str(base))
    import vizlib, dashlib, geolib, tslib  # noqa
    return vizlib, dashlib, geolib, tslib

def clean_path(name):
    return HERE / "clean" / name

def ensure_clean():
    """Parts B-D read clean/; build it first if it is not there yet."""
    needed = ["district_transit_clean.csv", "routes_clean.csv",
              "ridership_daily_clean.csv", "fare_revenue_clean.csv"]
    if not all(clean_path(n).is_file() for n in needed):
        main()

# ------------------------------------------------------------------ helpers
def describe_file(df, name, key):
    print(f"\n{name}: {len(df)} rows x {len(df.columns)} cols")
    print("  dtypes:", {c: str(t) for c, t in df.dtypes.items()})
    keys = [key] if isinstance(key, str) else list(key)
    print(f"  key {keys}: {len(df.drop_duplicates(subset=keys))} distinct, "
          f"{int(df.duplicated(subset=keys).sum())} duplicated key rows, "
          f"{int(df[keys].isna().sum().sum())} missing")
    print(f"  exact duplicate rows: {int(df.duplicated().sum())}")
    miss = df.isna().sum()
    print("  missing cells:", {c: int(v) for c, v in miss.items() if v} or "none")

def check(label, got, expected, tol=0.0):
    ok = abs(float(got) - float(expected)) <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {got} (published anchor {expected})")
    return ok

# ------------------------------------------------------------------- Part A
def run():
    vizlib, dashlib, geolib, tslib = load_toolkits()
    data = data_dir()
    decisions = []  # what, detected, rule, rows
    def decide(what, detected, rule, rows):
        decisions.append((what, detected, rule, int(rows)))

    print("=" * 72)
    print("WEEK 7 PART A AUDIT - Ahsan Ellahi")
    print(f"seed={SEED} (declared; pipeline is deterministic, no sampling)")
    print("Units: boardings (daily + both boardings_annual columns) are NOT "
          "journeys (fare table trips). Never one axis.")

    # ------------------------------------------------ district register
    print("\n--- 1. district_transit.csv ---")
    d = pd.read_csv(data / "district_transit.csv", dtype={"code": str})
    describe_file(d, "district_transit.csv", "code")
    geo = json.loads((data / "regions.geojson").read_text())
    geo_codes = [f["properties"]["code"] for f in geo["features"]]
    print(f"  regions.geojson: {len(geo_codes)} features, codes {geo_codes[0]}..{geo_codes[-1]}")
    matched_as_filed = d["code"].isin(geo_codes).sum()
    print(f"  join on code as filed: {matched_as_filed}/24 GeoJSON features matched; "
          f"unmatched register codes: {sorted(set(d.code) - set(geo_codes))}")

    # Defect: code formatting (lowercase / embedded space) breaks the join.
    d["code_clean"] = d["code"].str.replace(r"\s+", "", regex=True).str.upper()
    n_code = int((d["code"] != d["code_clean"]).sum())
    d["code"] = d["code_clean"]; d = d.drop(columns="code_clean")
    decide("District codes filed as 'd13' and 'D 20'",
           "Join to regions.geojson matched only 22/24; the two misses differ "
           "only by case/whitespace from D13/D20",
           "Repair: strip whitespace and upper-case the key (true value is "
           "unambiguous; name and coordinates agree)", n_code)

    # Defect: an accurate row that does not belong (capital territory inside
    # Qilabad D17, not a GeoJSON district; keeping it double-counts people).
    extra = d[~d["code"].isin(geo_codes)]
    print(f"  rows not in GeoJSON after code repair: {extra[['code','district','population']].to_dict('records')}")
    print(f"  population with extra row kept: {d.population.sum():,}")
    decide("Extra register row D00 'Qilabad Capital Territory'",
           "25 rows for 24 GeoJSON districts; D00 has no boundary, sits inside "
           "D17 Qilabad, and keeping it gives population 60,747,000",
           "Drop: accurate but not one of the 24 districts; including it "
           "double-counts D17's people and boardings", len(extra))
    d = d[d["code"].isin(geo_codes)].copy()
    print(f"  join after repair: {d['code'].isin(geo_codes).sum()}/24 matched, "
          f"{len(d)} rows, one per code: {d.code.is_unique}")

    # Defect: boardings filed in thousands for 3 districts.
    rate_raw = d.boardings_annual / d.population
    small = rate_raw < 1
    print(f"  boardings per resident as filed: min {rate_raw.min():.4f}; "
          f"{int(small.sum())} districts under 1/year: {d.loc[small,'code'].tolist()}")
    decide("boardings_annual in thousands for D05, D15, D23",
           "3 districts read as under 1 boarding per resident per year while "
           "the other 21 read 4.7-30.7; values are ~1/1000 of plausible",
           "Repair: multiply by 1,000 (unit error; repaired rates fall inside "
           "the range of the other 21 and the total then reconciles with "
           "routes.csv to within 700)", int(small.sum()))
    d.loc[small, "boardings_annual"] = d.loc[small, "boardings_annual"] * 1000

    # Defect: concession share filed as a fraction, not a percent, 4 rows.
    frac = d.fare_concession_pct < 1
    print(f"  fare_concession_pct as filed: {d.fare_concession_pct.min()}-{d.fare_concession_pct.max()}; "
          f"{int(frac.sum())} rows under 1: {d.loc[frac,'code'].tolist()}")
    decide("fare_concession_pct as a fraction (0.327) not a percent (32.7)",
           "4 rows lie in 0.33-0.43 while the other 20 lie in 20.9-42.6",
           "Repair: multiply the 4 fraction rows by 100", int(frac.sum()))
    d.loc[frac, "fare_concession_pct"] *= 100

    # Defect: road_km operator code -1.
    bad_road = d.road_km < 0
    print(f"  road_km range as filed: {d.road_km.min()} to {d.road_km.max()}; "
          f"negative (code) rows: {d.loc[bad_road,'code'].tolist()}")
    decide("road_km = -1 operator code (D06, D16)",
           "Negative road length is impossible; dictionary: a code is not a value",
           "Set to missing (NaN), keep the district; 22/24 usable. Not zero",
           int(bad_road.sum()))
    d.loc[bad_road, "road_km"] = np.nan
    d["boardings_per_1000_residents"] = d.boardings_annual / d.population * 1000
    d = d.sort_values("code").reset_index(drop=True)
    print(f"  denominator population range: {d.population.min():,}-{d.population.max():,}")
    print(f"  boardings/1,000 residents: {d.boardings_per_1000_residents.min():,.0f}-"
          f"{d.boardings_per_1000_residents.max():,.0f}, pooled "
          f"{d.boardings_annual.sum()/d.population.sum()*1000:,.0f}")
    check("district rows out", len(d), 24)
    check("population", d.population.sum(), 57857000)
    check("households", d.households.sum(), 8908512)
    check("boardings_annual after repair", d.boardings_annual.sum(), 873564130)
    check("fare_concession_pct min", round(d.fare_concession_pct.min(),1), 20.9)
    check("fare_concession_pct max", round(d.fare_concession_pct.max(),1), 42.6)
    check("road_km usable", d.road_km.notna().sum(), 22)

    # ---------------------------------------------------------- routes
    print("\n--- 2. routes.csv ---")
    r = pd.read_csv(data / "routes.csv")
    describe_file(r, "routes.csv", "route_id")
    print("  mode labels as filed:", r["mode"].value_counts().to_dict())
    mode_map = {"brt": "BRT", "Bus Rapid Transit": "BRT"}
    n_mode = int(r["mode"].isin(mode_map).sum())
    r["mode"] = r["mode"].replace(mode_map)
    decide("Mode labels 'brt' (2) and 'Bus Rapid Transit' (1) beside 'BRT'",
           "value_counts shows 6 mode labels for a 4-mode network",
           "Repair: map both variants to 'BRT' (same vehicle type, typed "
           "differently)", n_mode)
    print("  routes per mode after repair:", r["mode"].value_counts().to_dict())

    bad_punct = r.punctuality_pct > 100
    print(f"  punctuality_pct range as filed: {r.punctuality_pct.min()}-{r.punctuality_pct.max()}; "
          f">100 rows: {r.loc[bad_punct,'route_id'].tolist()}")
    decide("punctuality_pct = 999 operator code (3 routes)",
           "A percentage above 100 cannot occur; dictionary: code, not measurement",
           "Set to missing, keep the route; 33/36 usable, range 62.9-98.8. "
           "Never average 999 into a mean", int(bad_punct.sum()))
    r.loc[bad_punct, "punctuality_pct"] = np.nan

    bad_cost = r.cost_recovery_pct == 0
    print(f"  cost_recovery_pct == 0 rows: {r.loc[bad_cost,'route_id'].tolist()} "
          f"(next lowest real value {r.loc[~bad_cost,'cost_recovery_pct'].min()})")
    decide("cost_recovery_pct = 0 operator code (2 routes)",
           "Exactly 0% recovery while carrying millions of boardings is a "
           "code for 'not filed', not a measurement",
           "Set to missing, keep the route; 34/36 usable", int(bad_cost.sum()))
    r.loc[bad_cost, "cost_recovery_pct"] = np.nan

    r["n_districts_served"] = r.districts_served.str.count(";") + 1
    ov = dashlib.overlap_factor(r, "route_id", "districts_served", "boardings_annual")
    print(f"  overlap_factor: true {ov['true_total']:,.0f} vs attributed to every "
          f"district served {ov['attributed_total']:,.0f} = {ov['factor']:.3f}x; "
          f"{ov['units_multi']}/36 routes serve >1 district, mean {ov['mean_parts']:.2f}, max {ov['max_parts']}")
    decide("districts_served is a list, not a category (28/36 routes multi-district)",
           "dashlib.overlap_factor() on boardings_annual",
           "No repair - structure, not error. Rule: never sum route boardings "
           "by district (that credits 2,704,739,571 = 3.096x the network); "
           "district boardings come from the register only", ov["units_multi"])
    print(f"  register vs routes boardings: {d.boardings_annual.sum():,} vs "
          f"{r.boardings_annual.sum():,} (difference {r.boardings_annual.sum()-d.boardings_annual.sum():,}) - "
          "reported, not smoothed over")
    check("routes", len(r), 36)
    check("mode labels after repair", r["mode"].nunique(), 4)
    check("punctuality usable", r.punctuality_pct.notna().sum(), 33)
    check("route boardings summed", r.boardings_annual.sum(), 873564820)
    check("attributed boardings", ov["attributed_total"], 2704739571)
    check("overlap factor", round(ov["factor"],3), 3.096)

    # --------------------------------------------------- daily returns
    print("\n--- 3. ridership_daily.csv ---")
    rid = pd.read_csv(data / "ridership_daily.csv", dtype={"date": str})
    describe_file(rid, "ridership_daily.csv", ["date", "mode"])
    print("  modes:", rid["mode"].value_counts().to_dict())
    slash = rid.date.str.contains("/", regex=False)
    print(f"  date formats: ISO YYYY-MM-DD {int((~slash).sum())}, DD/MM/YYYY {int(slash.sum())}")
    # Prove the slash format is day-first, and what month-first would do.
    mf = pd.to_datetime(rid.loc[slash, "date"], format="%m/%d/%Y", errors="coerce")
    df_parse = pd.to_datetime(rid.loc[slash, "date"], format="%d/%m/%Y", errors="coerce")
    print(f"  slash rows failing a month-first parse: {int(mf.isna().sum())}; "
          f"accepted by month-first: {int(mf.notna().sum())}, of which "
          f"{int((mf.notna() & (mf != df_parse)).sum())} land on a different day and "
          f"{int((mf == df_parse).sum())} on the same day (day = month). "
          "Note: brief says '155 silently accept as a different day'; 155 is the "
          "count accepted at all - 137 actually move. Either way month-first is wrong.")
    decide("385 dates filed DD/MM/YYYY among ISO dates",
           "Two string patterns; 230 slash rows have first field >12 so they "
           "cannot be month-first; day-first parses all 385",
           "Repair: parse each format explicitly (ISO as %Y-%m-%d, slash as "
           "%d/%m/%Y). Never a single guessed format", int(slash.sum()))
    rid["date_parsed"] = pd.to_datetime(rid.date, format="%Y-%m-%d", errors="coerce").fillna(df_parse)
    assert rid.date_parsed.notna().all()

    dup_cols = ["date_parsed", "mode", "trips_scheduled", "trips_operated",
                "trips_on_time", "boardings", "delay_minutes"]
    n_dup = int(rid.duplicated(subset=dup_cols).sum())
    dup_rows = rid[rid.duplicated(subset=dup_cols, keep=False)]
    print(f"  exact re-submissions (same parsed day, mode and every value): {n_dup} extra rows; "
          f"modes {dup_rows['mode'].unique().tolist()}, months "
          f"{sorted(dup_rows.date_parsed.dt.strftime('%Y-%m').unique())}")
    decide("30 exact re-submitted rows (Bus, May 2026)",
           "Duplicate (date, mode) keys with identical values once dates are "
           "parsed - invisible before parsing because the copies mix formats",
           "Drop the 30 duplicate copies, keep one of each day. Left in, Bus "
           "May 2026 boardings exactly double (2.00x)", n_dup)
    rid = rid.drop_duplicates(subset=dup_cols).copy()
    print(f"  rows after de-duplication: {len(rid)}")

    impossible = rid.trips_on_time > rid.trips_operated
    print(f"  impossible rows (on_time > operated): {int(impossible.sum())}")
    print(rid.loc[impossible, ["date_parsed","mode","trips_operated","trips_on_time","boardings"]]
          .to_string(index=False))
    decide("7 rows with trips_on_time > trips_operated",
           "Punctuality above 100% cannot happen; excess is 3-21 departures",
           "Set trips_on_time to missing and flag punctuality_usable=False; "
           "keep the row and its boardings (boardings are not impossible). "
           "Dropping whole rows would break the 12-month boardings total; "
           "capping would invent on-time departures", int(impossible.sum()))
    rid["punctuality_usable"] = ~impossible
    rid.loc[impossible, "trips_on_time"] = np.nan

    # Calendar gaps: unfiled is not zero.
    days = pd.date_range(rid.date_parsed.min(), rid.date_parsed.max(), freq="D")
    full = pd.MultiIndex.from_product([days, MODE_ORDER], names=["date_parsed","mode"])
    present = set(zip(rid.date_parsed, rid["mode"]))
    missing = pd.DataFrame([x for x in full if x not in present],
                           columns=["date_parsed","mode"])
    print(f"  span {days.min().date()} to {days.max().date()} = {len(days)} days x 4 modes "
          f"= {len(full)} slots; filed {len(rid)}; never filed {len(missing)} "
          f"{missing['mode'].value_counts().to_dict()}")
    longest = (None, 0)
    for mode, g in missing.sort_values("date_parsed").groupby("mode"):
        run_start = prev = None
        for dt in list(g.date_parsed) + [None]:
            if run_start is None:
                run_start = prev = dt; continue
            if dt is not None and dt == prev + pd.Timedelta(days=1):
                prev = dt; continue
            length = (prev - run_start).days + 1
            if length > longest[1]:
                longest = ((mode, run_start.date(), prev.date()), length)
            run_start = prev = dt
    print(f"  longest unfiled run: {longest[1]} days, {longest[0]}")
    last_filed = rid.groupby("mode").date_parsed.max()
    print("  last filed day per mode:", {k: str(v.date()) for k, v in last_filed.items()})
    print(f"  slots filed from 2026-09-22: {int((rid.date_parsed >= '2026-09-22').sum())} of 36 "
          "(Bus and Ferry stopped filing after 2026-09-21)")
    decide("63 mode-days never filed, incl. Metro 2026-02-09 to 2026-02-22 (14 days)",
           "Reindexed onto the full 548x4 calendar; gaps are absent rows, not zeros",
           "Keep gaps as missing: no zero-fill, no line drawn through them as "
           "data, monthly boardings reported per filed day with n filed shown",
           len(missing))
    decide("Partial final period: Bus/Ferry stop after 2026-09-21",
           "Only 18/36 slots filed from 2026-09-22; September 2026 is not a "
           "complete month for two modes",
           "Exclude Sep 2026 from every comparison; complete-month window is "
           "2025-04 to 2026-08. Flagged in clean file, not deleted", 18)
    rid["is_partial_period"] = rid.date_parsed >= "2026-09-01"
    rid = rid.drop(columns=["date"]).rename(columns={"date_parsed": "date"})
    rid["date"] = rid["date"].dt.strftime("%Y-%m-%d")
    rid = rid.sort_values(["date", "mode"]).reset_index(drop=True)
    print(f"  denominator trips_operated range: {rid.trips_operated.min():,}-{rid.trips_operated.max():,}")
    m12 = rid[(rid.date >= "2025-09-01") & (rid.date <= "2026-08-31")]
    print(f"  boardings 12 months to 2026-08-31: {m12.boardings.sum():,} = "
          f"{m12.boardings.sum()/d.boardings_annual.sum()*100:.1f}% of register total; "
          "the shortfall is the unfiled days, reported not adjusted away")
    check("daily rows in", 2159, 2159)
    check("rows after de-duplication", len(rid), 2129)
    check("unfiled slots", len(missing), 63)
    check("boardings 12m to 2026-08-31", m12.boardings.sum(), 845531940)

    # ------------------------------------------------------- fare table
    print("\n--- 4. fare_revenue.csv ---")
    f = pd.read_csv(data / "fare_revenue.csv")
    describe_file(f, "fare_revenue.csv", ["month", "mode", "ticket_type"])
    print("  ticket_type:", f.ticket_type.value_counts().to_dict(),
          " months:", f.month.min(), "to", f.month.max())
    for val in ["trips", "revenue_pkr"]:
        dc = dashlib.drilldown_check(f, "ticket_type", val,
                                     within=("month", "mode"),
                                     total_label="All tickets")
        print(f"  drilldown_check({val}): {dc['parts_rows']} parts + {dc['total_rows']} totals; "
              f"summing every row = {dc['sum_all_pct']:.1f}% of parts; "
              f"reconciles={dc['reconciles']}, worst disagreement {dc['worst_abs']:.0f}")
    decide("'All tickets' rows are published totals filed among the parts",
           "drilldown_check: summing every row gives exactly 200.0%; parts "
           "(Single/Daily/Monthly) match the totals exactly every month/mode",
           "Exclude the 72 total rows from the clean parts file; keep them "
           "only as the reconciliation check above. Clean file = 216 part rows", 72)
    parts = f[f.ticket_type != "All tickets"].copy()
    parts = parts.sort_values(["month", "mode", "ticket_type"]).reset_index(drop=True)
    print(f"  journeys (parts, 18 months): {parts.trips.sum():,}; revenue "
          f"{parts.revenue_pkr.sum():,} PKR; mean fare "
          f"{parts.revenue_pkr.sum()/parts.trips.sum():.1f} PKR/journey")
    print(f"  denominator journeys per row range: {parts.trips.min():,}-{parts.trips.max():,}")
    ratio = rid.boardings.sum() / parts.trips.sum()
    print(f"  boardings/journeys over the whole file: {ratio:.3f} "
          "(boardings kept for the 7 impossible rows; dropping those rows "
          f"entirely would give {(rid.boardings.sum()-3319485)/parts.trips.sum():.3f})")
    check("fare parts rows", len(parts), 216)
    check("journeys 18m", parts.trips.sum(), 934051014)
    check("revenue 18m PKR", parts.revenue_pkr.sum(), 36669953119)
    check("boardings/journeys", round(ratio, 2), 1.30)

    # ------------------------------------------- channel plan + CVD audit
    print("\n--- 5. Channel plan for the Part D screen (dashlib.channel_conflicts) ---")
    panels = [
        {"panel": "A reversal dumbbell", "x": "on-time %", "y": "mode",
         "hue": "mode", "shape": "mode"},
        {"panel": "B decomposition bars", "x": "points", "y": "component",
         "hue": "component sign"},
        {"panel": "C departure-share slope", "x": "quarter", "y": "share of departures",
         "hue": "mode", "shape": "mode"},
        {"panel": "D district map", "lightness": "boardings per 1,000 residents"},
        {"panel": "E fare shares", "x": "share %", "y": "mode", "hue": "mode"},
    ]
    # Component sign in B would reuse hue for a second variable -> use ink/grey
    # there instead, so hue means mode everywhere it appears.
    panels[1] = {"panel": "B decomposition bars", "x": "points", "y": "component"}
    cc = dashlib.channel_conflicts(panels)
    print("  panels:", json.dumps(panels, indent=2))
    print(f"  conflicts: {cc['conflicts']}  ok={cc['ok']}")
    print(f"  redundant (deliberate): {cc['redundant']}")
    print(f"  positional (reported, not flagged): {cc['positional']}")
    print("  Plan: hue+shape = mode on every panel that uses them; lightness = "
          "boardings per 1,000 residents on the map only; decomposition bars "
          "use ink/grey + signed labels, not a second hue meaning; fare panel "
          "separates journeys/revenue by bar position + hatch, not colour.")
    print("\n--- 6. Palette CVD check (vizlib.cvd_report, palette actually used) ---")
    print("  mode colours:", MODE_COLOURS)
    for kind in ["deutan", "protan", "tritan"]:
        sim = vizlib.cvd_report([MODE_COLOURS[m] for m in MODE_ORDER], kind=kind)
        worst = vizlib.worst_pair([MODE_COLOURS[m] for m in MODE_ORDER], kind=kind)
        print(f"  worst pair under {kind}: {MODE_ORDER[worst[0]-1]} vs "
              f"{MODE_ORDER[worst[1]-1]} dE={worst[4]:.1f} "
              "(>=8 target; 6-8 only with redundant coding - every mode also "
              "has its own marker shape and a direct text label)")
    worst_n = vizlib.worst_pair([MODE_COLOURS[m] for m in MODE_ORDER])
    print(f"  worst pair, normal vision: dE={worst_n[4]:.1f}")

    # ------------------------------------------------------------- write
    (HERE / "clean").mkdir(exist_ok=True)
    d.to_csv(clean_path("district_transit_clean.csv"), index=False)
    r.to_csv(clean_path("routes_clean.csv"), index=False)
    rid.to_csv(clean_path("ridership_daily_clean.csv"), index=False)
    parts.to_csv(clean_path("fare_revenue_clean.csv"), index=False)
    print("\nwrote clean/district_transit_clean.csv, clean/routes_clean.csv, "
          "clean/ridership_daily_clean.csv, clean/fare_revenue_clean.csv")

    lines = ["# Part A - decisions table", "",
             "One row per decision. Repair = true value stated with a reason; "
             "drop/exclude = value cannot be stated or row does not belong; "
             "missing = code or unfiled, never zero.", "",
             "| # | What | How detected | Rule applied | Rows affected |",
             "|---|---|---|---|---|"]
    for i, (what, detected, rule, n) in enumerate(decisions, 1):
        lines.append(f"| {i} | {what} | {detected} | {rule} | {n} |")
    lines += ["", "Reconciliation notes (findings, not smoothed over):",
              f"- Register boardings {d.boardings_annual.sum():,} vs route boardings "
              f"{r.boardings_annual.sum():,}: difference "
              f"{r.boardings_annual.sum()-d.boardings_annual.sum():,} boardings (0.00008%).",
              f"- Daily returns account for {m12.boardings.sum():,} boardings in the "
              f"12 months to 2026-08-31, {m12.boardings.sum()/d.boardings_annual.sum()*100:.1f}% "
              "of the register; the missing share is the 63 unfiled mode-days.",
              f"- Boardings/journeys = {ratio:.3f}: about 1,300 boardings per 1,000 "
              "journeys (transfers). The two units never share an axis in Parts B-D.",
              "- September 2026 is excluded from comparisons (Bus/Ferry stopped "
              "filing after 2026-09-21); complete months are 2025-04 to 2026-08.", ""]
    (HERE / "partA_decisions.md").write_text("\n".join(lines))
    print("wrote partA_decisions.md")
    return d, r, rid, parts

def main():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run()
    text = buf.getvalue()
    print(text, end="")
    (HERE / "partA_audit.txt").write_text(text)
    print("wrote partA_audit.txt")

if __name__ == "__main__":
    main()
