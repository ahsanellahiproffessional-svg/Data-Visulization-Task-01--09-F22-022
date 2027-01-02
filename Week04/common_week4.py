"""Shared, audited cleaning for Week 4 Parts B and D.

All paths are relative to this file. Data are synthetic course data for
CDB601220 (see data/DATA_DICTIONARY.md in the course folder).
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def load_sessions():
    """Return (hourly_df, daily_series, audit_dict).

    Faults found and rules applied, in order:
    1. Two timestamp formats. ISO rows parse as %Y-%m-%d %H:%M:%S; slash rows
       parse as %d/%m/%Y %H:%M. Day-first is proved, not guessed: in slash
       rows the first component reaches 31 (2,151 rows > 12) while the second
       never exceeds 12. A single mixed parse would silently move dates.
    2. Device labels differ only by case/trailing space -> strip + title.
    3. Exact duplicate instants (same parsed time and measures, sometimes
       written in the other format) -> keep one.
    4. sessions == -1 is a sentinel, not a count -> set to NaN (the hour is
       missing for sessions; the row's orders/revenue are untouched).
    5. Rows arrive shuffled -> sort by parsed time.
    6. Missing hours / whole missing days -> counted on the hourly index
       before resampling; daily sums use min_count=1 so a wholly missing
       day is NaN and breaks the line instead of plotting as zero.
    7. The extract ends 2025-09-11: September 2025 is a partial month
       (11 days). It is flagged, never compared as a complete month.
    """
    raw = pd.read_csv(DATA / "sessions_hourly.csv")
    audit = {"rows_raw": len(raw)}
    iso = pd.to_datetime(raw["ts"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    slash = pd.to_datetime(raw["ts"], format="%d/%m/%Y %H:%M", errors="coerce")
    audit["rows_iso_format"] = int(iso.notna().sum())
    audit["rows_slash_format"] = int(slash.notna().sum())
    df = raw.copy()
    df["dt"] = iso.fillna(slash)
    assert df["dt"].notna().all(), "unparsed timestamp remains"
    df["device"] = df["device"].astype(str).str.strip().str.title()
    audit["device_values_after_normalising"] = sorted(df["device"].unique())

    before = len(df)
    df = df.drop_duplicates(
        subset=["dt", "sessions", "orders", "revenue_pkr", "device"]
    ).sort_values("dt").reset_index(drop=True)
    audit["duplicate_rows_removed"] = before - len(df)

    audit["sentinel_sessions_minus1"] = int((df["sessions"] == -1).sum())
    df.loc[df["sessions"] == -1, "sessions"] = np.nan

    # Hourly audit BEFORE resampling (resample would hide the gaps).
    full_hours = pd.date_range(df["dt"].min(), df["dt"].max(), freq="h")
    valid_hours = df.loc[df["sessions"].notna(), "dt"]
    audit["span_start"] = str(df["dt"].min())
    audit["span_end"] = str(df["dt"].max())
    audit["expected_hours"] = len(full_hours)
    audit["valid_session_hours"] = int(df["sessions"].notna().sum())
    audit["missing_session_hours"] = len(full_hours) - len(valid_hours)
    audit["unrecorded_hours"] = (
        audit["missing_session_hours"] - audit["sentinel_sessions_minus1"]
    )

    hourly = df.set_index("dt")
    daily = hourly["sessions"].resample("D").sum(min_count=1)
    daily.name = "sessions_per_day_sum"
    valid_per_day = hourly["sessions"].resample("D").count()
    audit["calendar_days"] = len(daily)
    audit["wholly_missing_days"] = int(daily.isna().sum())
    audit["missing_day_dates"] = [str(d.date()) for d in daily[daily.isna()].index]
    audit["days_with_fewer_than_24_valid_hours"] = int((valid_per_day < 24).sum())
    audit["partial_final_month"] = "2025-09 (11 of 30 days, to 2025-09-11)"
    return hourly, daily, valid_per_day, audit


def load_catalogue():
    """Return (clean_df, subcategory_table, audit_dict).

    Faults: one SKU (SKU-0127, AUDI-04) appears twice under two parents
    (Audio and Wearables) with identical measures; the Wearables copy is
    removed, keeping the Audio row whose sku_name matches its parent.
    Seven SKUs have negative net revenue (returns exceed gross). They stay
    in their subcategory totals -- they are real money -- but are listed
    separately and never drawn as area; every subcategory total is positive.
    """
    raw = pd.read_csv(DATA / "revenue_catalogue.csv")
    audit = {"rows_raw": len(raw)}
    dup = raw[raw.duplicated("sku", keep=False)].sort_values("sku")
    audit["duplicated_skus"] = sorted(dup["sku"].unique())
    df = raw.drop_duplicates(subset=["sku"], keep="first").copy()
    audit["duplicate_sku_rows_removed"] = len(raw) - len(df)
    neg = df[df["net_revenue_pkr_m"] < 0]
    audit["negative_net_skus"] = int(len(neg))
    audit["negative_net_total_pkr_m"] = round(float(neg["net_revenue_pkr_m"].sum()), 4)
    audit["negative_sku_list"] = [
        f"{r.sku} ({r.subcategory}, {r.net_revenue_pkr_m:.4f})"
        for r in neg.itertuples()
    ]
    table = (
        df.groupby(["category", "subcategory"], as_index=False)["net_revenue_pkr_m"]
        .sum()
        .sort_values("net_revenue_pkr_m", ascending=False)
        .reset_index(drop=True)
    )
    table["share_pct"] = table["net_revenue_pkr_m"] / table["net_revenue_pkr_m"].sum() * 100
    assert abs(table["share_pct"].sum() - 100) < 1e-6
    audit["skus_after_dedupe"] = len(df)
    audit["total_net_pkr_m"] = round(float(table["net_revenue_pkr_m"].sum()), 2)
    return df, table, audit
