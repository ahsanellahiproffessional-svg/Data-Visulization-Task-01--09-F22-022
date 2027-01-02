"""Week 6, Task A: audit the three raw files and the GeoJSON, fix what the
audit finds, and write cleaned copies to clean/.

Run from this folder after placing the provided data/ folder and the three
provided toolkits (vizlib.py, tslib.py, geolib.py) beside this script:
    python3 partA_process.py
Writes clean/district_grid_clean.csv, clean/grid_daily_clean.csv,
clean/generation_mix_clean.csv, partA_audit.txt and partA_decisions.md.
No hand-edited CSV is involved; every fix below is a stated rule with a count.
Seed: 42 (declared; no sampling or jitter is used anywhere in Week 6).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import geolib
import tslib

SEED = 42
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CLEAN = HERE / "clean"

lines = []


def log(text=""):
    print(text)
    lines.append(str(text))


def rule(title):
    log()
    log("=" * 72)
    log(title)
    log("=" * 72)


# ------------------------------------------------------------------ district
def process_district():
    rule("district_grid.csv")
    raw = pd.read_csv(DATA / "district_grid.csv", dtype=str, keep_default_na=False)
    log(f"shape {raw.shape}; columns {list(raw.columns)}")
    log("dtypes as read (all text, deliberately, so nothing is silently coerced):")
    log(raw.dtypes.to_string())
    log(f"key `code`: {raw['code'].nunique()} unique in {len(raw)} rows; "
        f"duplicated codes: {sorted(raw.loc[raw['code'].duplicated(keep=False), 'code'].unique())}")
    log(f"zones present: {sorted(raw['zone'].unique())}")
    for col in raw.columns:
        blank = int((raw[col] == "").sum())
        if blank:
            log(f"blank cells in {col}: {blank} "
                f"(codes {sorted(raw.loc[raw[col] == '', 'code'])})")

    df = raw.copy()
    for col in ["population", "households", "area_km2", "lon", "lat",
                "income_pc_usd", "solar_kw_installed", "outages", "outage_minutes"]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    decisions = []

    # D1: duplicate register row for one district.
    dup = df[df["code"].duplicated(keep=False)].sort_values("code")
    log("duplicate-key rows:")
    log(dup[["code", "district", "population", "households",
             "solar_kw_installed", "outages", "outage_minutes"]].to_string(index=False))
    geo_names = {f["properties"]["code"]: f["properties"]["name"]
                 for f in json.loads((DATA / "regions.geojson").read_text())["features"]}
    keep_mask = ~df["code"].duplicated(keep="first")
    dropped = df.loc[~keep_mask]
    df = df.loc[keep_mask].copy()
    decisions.append((
        "Duplicate district row dropped (repair by selection, not averaging)",
        "Key audit: 25 rows, 24 unique codes; D11 appears twice as 'Kotla' and "
        "'Kotla City' with near-identical numbers",
        "Keep the first-filed row, whose name 'Kotla' matches the GeoJSON "
        f"name for D11 ({geo_names.get('D11')!r}); drop the second. Averaging "
        "two register entries would invent a district that was never filed",
        f"{len(dropped)} row dropped; {len(df)} districts remain"))

    # D2: electrification stored partly as text with a % sign.
    pct_text = df["electrification_pct"].astype(str).str.contains("%", regex=False)
    log(f"electrification_pct values carrying a '%' sign: {int(pct_text.sum())} "
        f"(codes {sorted(df.loc[pct_text, 'code'])}); "
        f"blank: {int((df['electrification_pct'] == '').sum())}")
    df["electrification_pct"] = pd.to_numeric(
        df["electrification_pct"].astype(str).str.rstrip("%").replace("", np.nan),
        errors="raise")
    decisions.append((
        "electrification_pct parsed to a number; blanks left missing",
        "Column read as text; 2 values carry a trailing '%' (D04, D18) and "
        "3 are blank (D06, D14, D23)",
        "Strip the '%' suffix and convert to float. Blanks stay NaN: missing "
        "is not zero, and no value is imputed",
        f"{int(pct_text.sum())} values repaired; "
        f"{int(df['electrification_pct'].isna().sum())} genuinely missing"))

    # D3: households truncated by a factor of 1,000 for one district.
    df["persons_per_household"] = df["population"] / df["households"]
    log("persons per household before repair, extremes:")
    log(df.nsmallest(2, "persons_per_household")[["code", "population", "households",
                                                  "persons_per_household"]].to_string(index=False))
    log(df.nlargest(2, "persons_per_household")[["code", "population", "households",
                                                 "persons_per_household"]].to_string(index=False))
    bad = df["persons_per_household"] > 20  # no district is near this; next highest is 7.36
    for idx in df.index[bad]:
        old = int(df.at[idx, "households"])
        df.at[idx, "households"] = old * 1000
        log(f"repaired {df.at[idx, 'code']}: households {old} -> {old * 1000} "
            f"(persons per household {df.at[idx, 'population'] / (old * 1000):.2f})")
    df["persons_per_household"] = df["population"] / df["households"]
    decisions.append((
        "Truncated households value repaired (x1,000)",
        "Denominator range check: D21 Ushkan has 1,081,000 people and 182 "
        "households = 5,939.6 persons per household; every other district is "
        "5.70-7.36. 182 is the thousands figure with its scale dropped",
        "Multiply by 1,000, giving 182,000 households and 5.94 persons per "
        "household, inside the range of the other 23. Repair is justified "
        "because the true value is stated by the scale error itself; dropping "
        "D21 would delete a whole district from the budget split",
        f"{int(bad.sum())} row repaired"))

    # D4: operator not-available code in outage_minutes.
    sentinel = df["outage_minutes"] == -1
    log(f"outage_minutes == -1 (operator code, not a duration): {int(sentinel.sum())} "
        f"(codes {sorted(df.loc[sentinel, 'code'])})")
    df.loc[sentinel, "outage_minutes"] = np.nan
    decisions.append((
        "outage_minutes operator code set to missing",
        "Range check: total interruption minutes of -1 in D09 and D20; a "
        "duration cannot be negative and -1 is the operator's not-available code",
        "Replace -1 with NaN. The districts stay in the register (their "
        "interruption counts are usable); only the duration is missing, so "
        "mean interruption length is computed over 22 districts, not 24",
        f"{int(sentinel.sum())} values set to NaN; 0 rows dropped"))

    df["outages_per_1000_households"] = df["outages"] / df["households"] * 1000
    df["mean_outage_minutes"] = df["outage_minutes"] / df["outages"]
    df["solar_kw_per_household"] = df["solar_kw_installed"] / df["households"]
    df = df.sort_values("code").reset_index(drop=True)

    log(f"cleaned register: {len(df)} rows, codes unique: {df['code'].is_unique}")
    log(f"population total {df['population'].sum():,}; households total "
        f"{df['households'].sum():,}; interruptions total {df['outages'].sum():,}")
    log(f"persons per household range {df['persons_per_household'].min():.2f}-"
        f"{df['persons_per_household'].max():.2f}")
    log(f"electrification_pct range {df['electrification_pct'].min():.1f}-"
        f"{df['electrification_pct'].max():.1f}, missing "
        f"{int(df['electrification_pct'].isna().sum())}")
    log(f"usable outage_minutes: {int(df['outage_minutes'].notna().sum())} of 24; "
        f"mean interruption length range {df['mean_outage_minutes'].min():.1f}-"
        f"{df['mean_outage_minutes'].max():.1f} minutes")
    log("denominator ranges (anything later divided by): "
        f"households {df['households'].min():,}-{df['households'].max():,}; "
        f"population {df['population'].min():,}-{df['population'].max():,}; "
        f"area_km2 {df['area_km2'].min():,.1f}-{df['area_km2'].max():,.1f}")
    log(f"r(outages, households) = {df['outages'].corr(df['households']):+.3f}; "
        f"r(outages per 1,000 households, households) = "
        f"{df['outages_per_1000_households'].corr(df['households']):+.3f}")
    log(f"national pooled rate = {df['outages'].sum() / df['households'].sum() * 1000:.1f} "
        "interruptions per 1,000 households")
    log("top 3 by count: " + ", ".join(df.nlargest(3, "outages")["code"]))
    log("top 3 by rate per 1,000 households: "
        + ", ".join(df.nlargest(3, "outages_per_1000_households")["code"]))
    top5 = df.nlargest(5, "population")
    log(f"5 most populous districts ({', '.join(top5['code'])}): "
        f"{top5['area_km2'].sum() / df['area_km2'].sum() * 100:.1f}% of land, "
        f"{top5['population'].sum() / df['population'].sum() * 100:.1f}% of people")
    return df, decisions


# --------------------------------------------------------------------- daily
def process_daily():
    rule("grid_daily.csv")
    raw = pd.read_csv(DATA / "grid_daily.csv", dtype=str, keep_default_na=False)
    log(f"shape {raw.shape}; columns {list(raw.columns)}")
    log("dtypes as read (all text, deliberately):")
    log(raw.dtypes.to_string())
    log(f"zones: {raw['zone'].value_counts().sort_index().to_dict()}")
    log(f"rows in file order are shuffled: first dates {list(raw['date'][:5])}")

    decisions = []
    df = raw.copy()
    for col in ["cumulative_mwh", "peak_load_mw", "outage_minutes"]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    # G1: two date formats; November 2025 was filed day-first with slashes.
    slash = df["date"].str.contains("/", regex=False)
    log(f"date formats: ISO YYYY-MM-DD {int((~slash).sum())} rows; "
        f"slash DD/MM/YYYY {int(slash.sum())} rows, all in "
        f"{sorted(df.loc[slash, 'date'].str.slice(3, 10).unique())}; "
        f"first field exceeds 12 in "
        f"{int((df.loc[slash, 'date'].str.slice(0, 2).astype(int) > 12).sum())} of them, "
        "so the slash format is day-first, not month-first")
    df["date"] = pd.to_datetime(df["date"], format="mixed", dayfirst=True)
    assert df["date"].notna().all()
    decisions.append((
        "Mixed date formats parsed explicitly, day-first for slash dates",
        "174 rows use DD/MM/YYYY (all of November 2025) against 2,887 ISO "
        "rows; in 103 slash rows the first field exceeds 12, which only "
        "day-first reading survives. Month-first reading would move those "
        "returns to January-November and invent duplicate zone-days",
        "Parse with dayfirst=True after checking the format of every row; "
        "store ISO dates. Dates are never sorted or plotted as text",
        f"{int(slash.sum())} rows re-parsed; 0 rows dropped"))

    # G2: duplicate zone-days.
    dup_mask = df.duplicated(["zone", "date"], keep=False)
    exact = int(df.duplicated(keep="first").sum())
    extra = int(df.duplicated(["zone", "date"], keep="first").sum())
    log(f"duplicate (zone, date) keys: {extra} surplus rows over "
        f"{int(dup_mask.sum())} rows involved; {exact} are exact copies of an "
        f"earlier row and {extra - exact} agree on the meter reading but "
        "disagree on peak load / outage minutes:")
    log(df.loc[dup_mask].sort_values(["zone", "date"]).to_string(index=False))
    df = (df.drop_duplicates(["zone", "date"], keep="first")
            .sort_values(["zone", "date"]).reset_index(drop=True))
    decisions.append((
        "Duplicate zone-days reduced to one row each",
        f"(zone, date) key audit after date parsing: {extra} surplus rows "
        f"({exact} exact copies; {extra - exact} with the same cumulative "
        "meter reading but different peak/outage values)",
        "Keep the first-filed row for each zone-day and drop the surplus. "
        "The meter reading agrees in every conflicting pair, so energy "
        "differencing is unaffected either way; the choice is deterministic "
        "and declared rather than an average of two filings",
        f"{extra} rows dropped; {len(df):,} zone-days kept"))

    # Calendar audit per zone, using the Week 4 toolkit.
    full = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    log(f"reporting span {full.min().date()} to {full.max().date()} = "
        f"{len(full)} days x 6 zones = {len(full) * 6:,} slots")
    missing_by_zone = {}
    for zone, sub in df.groupby("zone"):
        audit = tslib.audit_index(sub.set_index("date"), "D")
        missing_by_zone[zone] = audit["n_missing"]
        log(f"  {zone}: kept {len(sub)}, never reported {audit['n_missing']}, "
            f"duplicated {audit['n_duplicated']}, monotonic {audit['monotonic']}")
    log(f"zone-days never reported: {sum(missing_by_zone.values())} of "
        f"{len(full) * 6:,}, unevenly spread {missing_by_zone} "
        "(P5 alone loses 19-27 Dec 2025, nine consecutive days)")
    decisions.append((
        "Unreported zone-days left missing, never filled with zero",
        "Calendar audit against the full 529-day span for each zone "
        f"(tslib.audit_index): {sum(missing_by_zone.values())} of "
        f"{len(full) * 6:,} slots were never reported, from "
        f"{min(missing_by_zone.values())} in P1 to {max(missing_by_zone.values())} in P5",
        "Keep only reported zone-days in the cleaned file. Missing days are "
        "reinserted as NaN only inside charts, so lines break across gaps "
        "instead of vanishing; no outage or load value is imputed",
        f"{sum(missing_by_zone.values())} zone-days absent; 0 rows invented"))

    # G3: operator code in peak load.
    sentinel = df["peak_load_mw"] == -1
    log(f"peak_load_mw == -1 (SCADA not-available code): {int(sentinel.sum())} rows; "
        f"next smallest genuine reading is {df.loc[~sentinel, 'peak_load_mw'].min():,.1f} MW")
    df.loc[sentinel, "peak_load_mw"] = np.nan
    decisions.append((
        "peak_load_mw operator code set to missing",
        "Range check: 46 readings of exactly -1 MW against a genuine range "
        "of roughly 914-9,918 MW; the dictionary states the failed-SCADA "
        "field carries a numeric not-available code",
        "Replace -1 with NaN and keep the row: its meter reading and outage "
        "minutes are still usable. Peak-load averages state their own n",
        f"{int(sentinel.sum())} values set to NaN; 0 rows dropped"))

    # G4 + G5: the cumulative meter is a counter; one zone's meter resets.
    df["gap_days"] = df.groupby("zone")["date"].diff().dt.days
    df["energy_mwh"] = df.groupby("zone")["cumulative_mwh"].diff()
    falls = df[df["energy_mwh"] < 0]
    log(f"zone-days where the meter reading falls: {len(falls)}")
    log(falls[["date", "zone", "cumulative_mwh", "energy_mwh"]].to_string(index=False))
    nxt = df[(df["zone"] == "P4") & (df["date"] >= "2026-02-15") & (df["date"] <= "2026-02-20")]
    log("P4 around the fall:")
    log(nxt[["date", "cumulative_mwh", "peak_load_mw", "outage_minutes"]].to_string(index=False))
    df.loc[df["energy_mwh"] < 0, "energy_mwh"] = np.nan
    df["energy_mwh_per_day"] = df["energy_mwh"] / df["gap_days"]
    decisions.append((
        "Cumulative meter differenced, never summed",
        "Dictionary: cumulative_mwh is the reading on a meter that counts up "
        "from installation, i.e. a level/counter, not a daily quantity. "
        "Summing zone P1's June 2026 readings gives 574,845,315 MWh",
        "Energy delivered is the change in the reading: energy_mwh = diff() "
        "within zone after sorting by date. A difference spanning an "
        "unreported day covers gap_days days, so energy_mwh_per_day divides "
        "by the gap; the first reading of each zone has no predecessor and "
        "its energy is NaN",
        f"{int(df['energy_mwh'].notna().sum()):,} interval energies derived; "
        "0 rows dropped"))
    decisions.append((
        "Meter reset in P4: that day's energy set to missing",
        "Exactly 1 zone-day where the reading falls: P4 on 2026-02-17 drops "
        "from about 21.44 million MWh to 1,180 MWh and then climbs from "
        "there (43,381; 83,964; ...), the signature of a replaced/reset meter",
        "Keep the row (peak load and outage minutes are valid) but set that "
        "interval's energy to NaN: the energy delivered across a meter "
        "change is not recoverable from the two readings. Later differences "
        "use the new meter and are valid",
        "1 interval energy set to NaN; 0 rows dropped"))

    # Partial final month, declared rather than hidden.
    tail = df[df["date"] >= "2026-09-01"]
    log(f"final month is partial: September 2026 contributes "
        f"{tail['date'].nunique()} days ({tail['date'].min().date()} to "
        f"{tail['date'].max().date()}), {len(tail)} zone-days; it is never "
        "drawn at the same weight as a complete month")
    decisions.append((
        "Partial final month flagged, excluded from monthly aggregates",
        "Span ends 2026-09-11, so September 2026 holds 11 days per zone "
        "against 28-31 for every earlier month",
        "Daily charts may show those days as days; any monthly total or mean "
        "either excludes September 2026 or labels it partial on the figure",
        f"{len(tail)} zone-days flagged by date; 0 rows dropped"))

    p1 = df[df["zone"] == "P1"].set_index("date")
    june_sum = p1.loc["2026-06-01":"2026-06-30", "cumulative_mwh"].sum()
    june_diff_end = (p1.loc["2026-06-30", "cumulative_mwh"]
                     - p1.loc["2026-05-31", "cumulative_mwh"])
    june_diff_start = (p1.loc["2026-07-01", "cumulative_mwh"]
                       - p1.loc["2026-06-01", "cumulative_mwh"])
    log(f"P1 June 2026: summing the meter readings = {june_sum:,.0f} MWh; "
        f"differencing end-of-day readings (30 Jun minus 31 May) = "
        f"{june_diff_end:,.0f} MWh, a factor of {june_sum / june_diff_end:.0f}x. "
        f"Reading the interval as 1 Jun to 1 Jul instead gives "
        f"{june_diff_start:,.0f} MWh; the 1,032 MWh gap between the two "
        "conventions is one boundary day, and either way the summed counter "
        "is about 479x the energy actually delivered")
    log(f"cleaned daily file: {len(df):,} zone-days; peak load usable on "
        f"{int(df['peak_load_mw'].notna().sum()):,}; outage_minutes range "
        f"{df['outage_minutes'].min()}-{df['outage_minutes'].max()} "
        f"({int((df['outage_minutes'] == 0).sum())} genuine zeros, kept as zeros)")
    log("denominator ranges: gap_days "
        f"{int(df['gap_days'].min())}-{int(df['gap_days'].max())} "
        "(energy per day divides by this)")
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df, decisions


# ---------------------------------------------------------------- generation
def process_generation():
    rule("generation_mix.csv")
    raw = pd.read_csv(DATA / "generation_mix.csv")
    log(f"shape {raw.shape}; columns {list(raw.columns)}")
    log(raw.dtypes.to_string())
    log(f"months {raw['month'].min()} to {raw['month'].max()} "
        f"({raw['month'].nunique()} months); rows per month "
        f"{sorted(raw.groupby('month').size().unique())}")
    log("source / subsource combinations:")
    log(raw.groupby(["source", "subsource"]).size().to_string())
    log(f"duplicate (month, source, subsource) keys: "
        f"{int(raw.duplicated(['month', 'source', 'subsource']).sum())}")

    totals = raw[raw["source"] == "All sources"].set_index("month")["mwh"]
    parts = raw[raw["source"] != "All sources"].copy()
    parts_sum = parts.groupby("month")["mwh"].sum()
    all_sum = raw.groupby("month")["mwh"].sum()
    log(f"parts rows: {len(parts)} = {parts['month'].nunique()} months x "
        f"{parts.groupby('month').size().iloc[0]} categories")
    log(f"parts summed minus published total, by month: "
        f"min {int((parts_sum - totals).min())} MWh, "
        f"max {int((parts_sum - totals).max())} MWh (rounding only)")
    log(f"every row summed / published total: "
        f"{sorted((all_sum / totals).round(4).unique())} in every month, i.e. "
        "the file as published sums to exactly 200.0% of the energy generated")

    decisions = [(
        "Published total row removed from the parts",
        "Exclusivity check (Week 4): 9 rows per month are 8 generation "
        "categories plus an 'All sources / Total' row; the 8 parts already "
        "sum to the published total within 2 MWh every month, so summing "
        "all 9 rows double-counts to exactly 200.0%",
        "Keep the 144 part rows as the cleaned file and carry the published "
        "total only as the denominator for shares. No chart stacks parts "
        "and their own total as one whole",
        f"{len(totals)} total rows removed from the parts file; "
        f"{len(parts)} part rows kept")]

    parts["month_start"] = pd.to_datetime(parts["month"] + "-01")
    parts["share_of_month_pct"] = (parts["mwh"]
                                   / parts["month"].map(totals) * 100)
    parts = parts.sort_values(["month", "source", "subsource"]).reset_index(drop=True)
    solar = parts[parts["subsource"] == "Solar"].set_index("month")
    first, last = "2025-04", "2026-09"
    log(f"generation {first} -> {last}: {totals[first]:,} -> {totals[last]:,} MWh "
        f"({(totals[last] / totals[first] - 1) * 100:+.1f}%)")
    log(f"solar {first} -> {last}: {solar.loc[first, 'mwh']:,} -> "
        f"{solar.loc[last, 'mwh']:,} MWh "
        f"({(solar.loc[last, 'mwh'] / solar.loc[first, 'mwh'] - 1) * 100:+.1f}%), "
        f"{solar.loc[first, 'share_of_month_pct']:.1f}% -> "
        f"{solar.loc[last, 'share_of_month_pct']:.1f}% of the mix")
    log("denominator: published monthly total, "
        f"{totals.min():,}-{totals.max():,} MWh")
    parts["month_start"] = parts["month_start"].dt.strftime("%Y-%m-%d")
    return parts, decisions


# -------------------------------------------------------------------- geojson
def audit_geojson(districts):
    rule("regions.geojson")
    feats = geolib.read_geojson(DATA / "regions.geojson")
    geo_codes = [f["code"] for f in feats]
    log(f"features: {len(feats)}; codes unique: {len(set(geo_codes)) == len(geo_codes)}")
    matched = sorted(set(geo_codes) & set(districts["code"]))
    log(f"join to cleaned register: {len(matched)} matched, "
        f"{len(set(geo_codes) - set(districts['code']))} GeoJSON codes unmatched, "
        f"{len(set(districts['code']) - set(geo_codes))} register codes unmatched")
    areas = {f["code"]: geolib.polygon_area_km2(f["ring"]) for f in feats}
    reg = districts.set_index("code")
    worst = max(abs(areas[c] - reg.loc[c, "area_km2"]) / reg.loc[c, "area_km2"]
                for c in matched)
    log(f"polygon areas computed on the sphere (geolib.polygon_area_km2, not "
        f"in degrees) sum to {sum(areas.values()):,.0f} km2 against "
        f"{reg['area_km2'].sum():,.0f} km2 in the register; worst district "
        f"disagreement {worst * 100:.2f}%")
    name_mismatch = [f["code"] for f in feats
                     if f["name"] != reg.loc[f["code"], "district"]]
    log(f"name mismatches between GeoJSON and register: {name_mismatch or 'none'}")
    return [(
        "GeoJSON join counted, not assumed",
        "24 features against 24 cleaned register codes",
        "Join on `code`; report matched and unmatched counts (24 / 0 / 0) "
        "and check register areas against spherical polygon areas before "
        "any density or choropleth uses them",
        "0 rows dropped")]


def main():
    CLEAN.mkdir(exist_ok=True)
    districts, d_dec = process_district()
    daily, g_dec = process_daily()
    generation, gen_dec = process_generation()
    geo_dec = audit_geojson(districts)

    districts.to_csv(CLEAN / "district_grid_clean.csv", index=False)
    daily.to_csv(CLEAN / "grid_daily_clean.csv", index=False)
    generation.to_csv(CLEAN / "generation_mix_clean.csv", index=False)

    rule("outputs")
    log(f"clean/district_grid_clean.csv   {len(districts)} rows")
    log(f"clean/grid_daily_clean.csv      {len(daily):,} rows")
    log(f"clean/generation_mix_clean.csv  {len(generation)} rows")

    decisions = d_dec + g_dec + gen_dec + geo_dec
    md = ["# Week 6, Task A — decisions table",
          "",
          "One row per decision. Repair means the true value can be stated and "
          "why; drop means it cannot. Missing is never recoded as zero, and an "
          "operator code is never treated as a value.",
          "",
          "| What | How it was detected | Rule applied | Rows affected |",
          "|---|---|---|---|"]
    for what, detected, rule_text, rows in decisions:
        md.append(f"| {what} | {detected} | {rule_text} | {rows} |")
    md += ["",
           "Eleven defect kinds in total: four in the district register "
           "(duplicate row, %-text, truncated households, -1 code), six in the "
           "daily returns (mixed date formats, duplicate zone-days, unreported "
           "zone-days, -1 peak code, cumulative counter, meter reset), and one "
           "in the generation file (the published total filed among its own "
           "parts). The partial final month and the GeoJSON join are declared "
           "handling decisions on top of those eleven.",
           ""]
    (HERE / "partA_decisions.md").write_text("\n".join(md))
    (HERE / "partA_audit.txt").write_text("\n".join(lines) + "\n")
    print("\nwrote partA_audit.txt and partA_decisions.md")


if __name__ == "__main__":
    main()
