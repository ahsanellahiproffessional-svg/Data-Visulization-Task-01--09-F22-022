"""Week 8 Part A - audit and clean the three screening files.

Reads the raw files from a data/ folder (see README.md; override with the
WEEK8_DATA_DIR environment variable), prints a full audit, applies only the
stated rules in partA_decisions.md, and writes clean/ copies.  No raw file
is modified and no cleaned value is edited by hand.

Random seed: 42 (stated for reproducibility; Part A itself is deterministic).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

import edalib

SEED = 42
HERE = Path(__file__).resolve().parent


def find_data_dir() -> Path:
    candidates = []
    if os.environ.get("WEEK8_DATA_DIR"):
        candidates.append(Path(os.environ["WEEK8_DATA_DIR"]))
    candidates += [HERE / "data", HERE.parent / "data", Path.cwd() / "data"]
    for cand in candidates:
        if (cand / "screening_panel.csv").exists():
            return cand
    raise FileNotFoundError(
        "screening_panel.csv not found; put the raw files in data/ beside "
        "this script or set WEEK8_DATA_DIR to the folder containing them."
    )


def parse_visit_dates(s: pd.Series) -> pd.Series:
    """Parse the two filed formats explicitly; never guess month-first."""
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    iso = s.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    slash = s.str.fullmatch(r"\d{2}/\d{2}/\d{4}")
    if not (iso | slash).all():
        raise ValueError(f"unrecognised visit_date formats: {s[~(iso | slash)].unique()}")
    out.loc[iso] = pd.to_datetime(s.loc[iso], format="%Y-%m-%d")
    out.loc[slash] = pd.to_datetime(s.loc[slash], format="%d/%m/%Y")  # dd/mm/yyyy
    return out


def band_of(age: float) -> str:
    if pd.isna(age):
        return np.nan
    return "18-29" if age < 30 else "30-44" if age < 45 else "45-59" if age < 60 else "60+"


def main() -> None:
    np.random.seed(SEED)
    data = find_data_dir()
    lines: list[str] = []

    def log(text: str = "") -> None:
        print(text)
        lines.append(str(text))

    # ------------------------------------------------------------- raw read
    panel_raw_text = pd.read_csv(data / "screening_panel.csv",
                                 keep_default_na=False, dtype=str)
    panel = pd.read_csv(data / "screening_panel.csv")
    lab = pd.read_csv(data / "lab_batches.csv")
    district = pd.read_csv(data / "district_health.csv")
    with open(data / "regions.geojson") as fh:
        geo = json.load(fh)
    geo_codes = sorted(f["properties"]["code"] for f in geo["features"])

    log("WEEK 8 PART A AUDIT (raw files as filed, before any fix)")
    log(f"seed={SEED}; data folder resolved relatively (no absolute paths in code)")
    log("")
    log("== screening_panel.csv ==")
    log(f"shape: {panel.shape[0]} rows x {panel.shape[1]} columns")
    text_cols = [c for c in panel.columns if panel[c].dtype == object]
    log(f"columns read as text ({len(text_cols)}): {text_cols}")
    log(f"columns read as numeric: {panel.shape[1] - len(text_cols)}")
    log("dtypes:")
    log(panel.dtypes.to_string())
    log("")
    log("audit_frame (dtype, blanks, distinct, range, flags):")
    log(edalib.audit_frame(panel, key="patient_id").to_string())
    log("")
    dup = edalib.duplicate_report(panel, "patient_id")
    log(f"duplicate_report: {dup}")
    log(f"distinct patient_id: {panel['patient_id'].nunique()}")
    log("")
    log("operator codes (code_scan; never averaged):")
    log(edalib.code_scan(panel).to_string(index=False))
    log(f"age_years == 0: {(panel['age_years'] == 0).sum()}; "
        f"sbp_mmhg == 0: {(panel['sbp_mmhg'] == 0).sum()}")
    log(f"insurance cells read as NaN: {panel['insurance'].isna().sum()}, of which "
        f"the file literally writes 'N/A' in "
        f"{(panel_raw_text['insurance'] == 'N/A').sum()} and leaves "
        f"{(panel_raw_text['insurance'] == '').sum()} empty")
    log(f"hba1c_pct blank {(panel['hba1c_pct'].isna()).sum()} + coded -1 "
        f"{(panel['hba1c_pct'] == -1).sum()} = unusable "
        f"{panel['hba1c_pct'].isna().sum() + (panel['hba1c_pct'] == -1).sum()} "
        f"({100 * (panel['hba1c_pct'].isna().sum() + (panel['hba1c_pct'] == -1).sum()) / len(panel):.1f}% of rows)")
    log("")
    log("category spellings as filed:")
    for col in ["sex", "smoking", "diet_quality", "district_code", "district_name"]:
        log(f"  {col}: {panel[col].nunique()} distinct spellings")
    log(f"  assay_counts_raw is text because of thousands commas, e.g. "
        f"{panel['assay_counts_raw'].iloc[0]!r} (the one text column that "
        f"should be numeric)")
    log("")
    iso = panel["visit_date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    slash_dates = panel.loc[~iso, "visit_date"]
    day = slash_dates.str.slice(0, 2).astype(int)
    month = slash_dates.str.slice(3, 5).astype(int)
    log(f"visit_date formats: yyyy-mm-dd {iso.sum()}, dd/mm/yyyy {(~iso).sum()}; "
        f"a month-first parse would fail on {(day > 12).sum()} of the slash "
        f"dates and silently misread {((day <= 12) & (day != month)).sum()} "
        f"as a different day")
    log("")
    log("impossible / inconsistent values as filed:")
    log(f"  dbp_mmhg >= sbp_mmhg: {(panel['dbp_mmhg'] >= panel['sbp_mmhg']).sum()} rows "
        f"(including {(panel['sbp_mmhg'] == 0).sum()} with sbp_mmhg == 0)")
    log(f"  bmi outside 12-70: {((panel['bmi'] < 12) | (panel['bmi'] > 70)).sum()} rows")
    usable_age = ~panel["age_years"].isin([0, 999])
    recomputed = panel.loc[usable_age, "age_years"].map(band_of)
    log(f"  age_band disagrees with age_years: "
        f"{(recomputed != panel.loc[usable_age, 'age_band']).sum()} of "
        f"{usable_age.sum()} rows with a usable age")
    log(f"  small below-zero assay readings that are not sentinel codes: "
        f"vitd_ngml {(panel['vitd_ngml'] < 0).sum()} rows, "
        f"hdl_mgdl {(panel['hdl_mgdl'] < 0).sum()} row (retained, flagged; "
        f"see decisions table)")
    log(f"  panel_version distinct values: {panel['panel_version'].nunique()} "
        f"({panel['panel_version'].iloc[0]}); consent_flag == 0: "
        f"{(panel['consent_flag'] == 0).sum()} rows")
    log("")
    log("blanks with their mechanism (missingness_report, as filed):")
    log(edalib.missingness_report(panel).to_string(index=False))
    log("")
    log("near-constant columns (constant_columns, scale-free):")
    cc = edalib.constant_columns(panel)
    log(cc[cc["near_constant"]].to_string(index=False))
    log("")
    # twin/dependent check needs assay numeric and codes removed, on filed rows
    probe = panel.copy()
    probe["assay_counts_raw"] = (probe["assay_counts_raw"].astype(str)
                                 .str.replace(",", "", regex=False).astype(float))
    for col, code in [("hba1c_pct", -1), ("vitd_ngml", 9999), ("ferritin_ngml", -9)]:
        probe.loc[probe[col] == code, col] = np.nan
    cols31 = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg",
              "pulse_bpm", "glucose_mgdl", "glucose_mmol", "hba1c_pct",
              "chol_total_mgdl", "hdl_mgdl", "trig_mgdl", "ldl_calc_mgdl",
              "creatinine_mgdl", "egfr", "hb_gdl", "wbc_k", "platelets_k",
              "alt_u", "ast_u", "tsh_miu", "crp_mgl", "vitd_ngml",
              "ferritin_ngml", "albumin_gdl", "sodium_mmol", "potassium_mmol",
              "plate_well_noise", "machine_drift_units", "assay_counts_raw",
              "income_household_pkr"]
    twins = edalib.twin_columns(probe, cols31)
    log(f"derived/twin columns among the 31 numeric panel columns: "
        f"pairs |r| > 0.95: {twins['pairs']}")
    log(f"  exactly dependent columns ({twins['n_dependent']}): "
        f"{[c for c, _ in twins['dependent']]}")
    log(f"  r(glucose_mgdl, glucose_mmol) = "
        f"{probe['glucose_mgdl'].corr(probe['glucose_mmol']):.6f}; "
        f"max |ldl_calc - (chol - hdl - trig/5)| = "
        f"{(probe['ldl_calc_mgdl'] - (probe['chol_total_mgdl'] - probe['hdl_mgdl'] - probe['trig_mgdl'] / 5)).abs().max():.2f}")
    log("  data dictionary kinds: glucose_mmol, ldl_calc_mgdl, egfr and "
        "age_band are derived; meds_dispensed is recorded after diagnosis; "
        "questionnaire_arm is randomised admin.")
    log("")
    log("joins as filed:")
    unknown_batch = ~panel["batch_id"].isin(lab["batch_id"])
    log(f"  batch_id not in lab_batches.csv: {unknown_batch.sum()} rows, "
        f"{panel.loc[unknown_batch, 'batch_id'].nunique()} distinct unknown ids "
        f"{sorted(panel.loc[unknown_batch, 'batch_id'].unique())}")
    log(f"  district_code matching district_health.csv as filed: "
        f"{panel['district_code'].isin(district['code']).sum()} of {len(panel)}")
    log(f"  regions.geojson: {len(geo_codes)} features, codes {geo_codes[0]}..{geo_codes[-1]}")
    log("")
    log("== lab_batches.csv ==")
    log(f"shape: {lab.shape[0]} rows x {lab.shape[1]} columns; "
        f"distinct batch_id {lab['batch_id'].nunique()}; "
        f"exact duplicate rows {lab.duplicated().sum()}")
    log(f"machine labels as filed ({lab['machine'].nunique()}): "
        f"{sorted(lab['machine'].unique())}")
    visit_max = parse_visit_dates(panel["visit_date"]).max()
    calib = pd.to_datetime(lab["calibration_date"], format="%Y-%m-%d")
    log(f"calibration_date after the last visit ({visit_max.date()}): "
        f"{(calib > visit_max).sum()} row(s): "
        f"{lab.loc[calib > visit_max, 'batch_id'].tolist()} "
        f"{lab.loc[calib > visit_max, 'calibration_date'].tolist()}")
    log(lab.dtypes.to_string())
    log("")
    log("== district_health.csv ==")
    log(f"shape: {district.shape[0]} rows x {district.shape[1]} columns")
    log(f"codes as filed: {district['code'].tolist()}")
    log(f"population summed over all rows: {district['population'].sum():,}; "
        f"the D00 'Qilabad Capital Territory' row is not one of the 24 "
        f"GeoJSON districts")
    log("ranges of anything later divided by (24 districts, D00 excluded):")
    d24 = district[district["code"].str.replace(" ", "", regex=False)
                   .str.upper() != "D00"]
    for col in ["population", "screened", "diagnosed", "households", "area_km2"]:
        log(f"  {col}: min {d24[col].min():,} max {d24[col].max():,} "
            f"sum {d24[col].sum():,}" if col != "area_km2" else
            f"  {col}: min {d24[col].min():,.1f} max {d24[col].max():,.1f}")
    log(f"  screened/diagnosed are programme totals; the panel is a sample "
        f"and its district counts must not be compared with these directly.")
    log("")

    # ------------------------------------------------------------ cleaning
    df = panel.copy()
    df["visit_date_parsed"] = parse_visit_dates(df["visit_date"])
    df["sex"] = (df["sex"].str.strip().str.lower()
                 .map({"f": "F", "female": "F", "m": "M", "male": "M"}))
    df["smoking"] = (df["smoking"].str.strip().str.lower().map(
        {"never": "never", "non-smoker": "never", "current": "current",
         "smoker": "current", "former": "former", "ex-smoker": "former"}))
    df["diet_quality"] = df["diet_quality"].str.strip().str.lower()
    df["district_code"] = (df["district_code"].str.replace(" ", "", regex=False)
                           .str.upper())

    district_clean = district.copy()
    district_clean["code"] = (district_clean["code"]
                              .str.replace(" ", "", regex=False).str.upper())
    district_clean = (district_clean[district_clean["code"] != "D00"]
                      .sort_values("code").reset_index(drop=True))
    name_map = dict(zip(district_clean["code"], district_clean["district"]))
    # verify the filed name agrees with the code once spelling is normalised
    def norm_name(x: str) -> str:
        return re.sub(r"[^a-z]", "", str(x).lower())
    mismatched = sum(norm_name(n) != norm_name(name_map[c])
                     for n, c in zip(df["district_name"], df["district_code"]))
    df["district_name"] = df["district_code"].map(name_map)

    df["insurance"] = panel_raw_text["insurance"].replace({"N/A": np.nan})
    df["assay_counts_raw"] = (df["assay_counts_raw"].astype(str)
                              .str.replace(",", "", regex=False).astype(float))

    # sentinel codes and impossible values -> missing (never averaged, rows kept)
    df.loc[df["age_years"].isin([0, 999]), "age_years"] = np.nan
    df.loc[df["hba1c_pct"] == -1, "hba1c_pct"] = np.nan
    df.loc[df["vitd_ngml"] == 9999, "vitd_ngml"] = np.nan
    df.loc[df["ferritin_ngml"] == -9, "ferritin_ngml"] = np.nan
    df.loc[df["sbp_mmhg"] == 0, "sbp_mmhg"] = np.nan
    bp_conflict = df["dbp_mmhg"] >= df["sbp_mmhg"]
    df.loc[bp_conflict, ["sbp_mmhg", "dbp_mmhg"]] = np.nan
    df.loc[(df["bmi"] < 12) | (df["bmi"] > 70), "bmi"] = np.nan

    # one row per patient: keep the latest visit (exact re-submissions are
    # identical, so the tie rule does not change them)
    df = (df.sort_values(["patient_id", "visit_date_parsed"])
            .drop_duplicates("patient_id", keep="last")
            .sort_values("patient_id").reset_index(drop=True))
    df["visit_date"] = df["visit_date_parsed"].dt.strftime("%Y-%m-%d")
    df = df.drop(columns=["visit_date_parsed"])

    lab_clean = lab.drop_duplicates().copy()
    lab_clean["machine"] = (lab_clean["machine"].str.strip().str.lower()
                            .str.replace(" ", "-", regex=False)
                            .map({"cobas-c702": "Cobas-c702",
                                  "cobas-c501": "Cobas-c501",
                                  "architect-ci4100": "Architect-ci4100",
                                  "alinity-ci": "Alinity-ci"}))
    calib_clean = pd.to_datetime(lab_clean["calibration_date"], format="%Y-%m-%d")
    lab_clean.loc[calib_clean > visit_max, "calibration_date"] = np.nan
    lab_clean = lab_clean.sort_values("batch_id").reset_index(drop=True)

    log("== after the clean pass ==")
    log(f"panel: {len(df)} rows, one per patient "
        f"({df['patient_id'].nunique()} distinct patient_id), "
        f"{df.shape[1]} columns")
    log(f"district name/code mismatches after spelling normalisation: {mismatched}")
    log(f"distinct district_code {df['district_code'].nunique()}, "
        f"district_name {df['district_name'].nunique()}; join to repaired "
        f"register {df['district_code'].isin(district_clean['code']).sum()} "
        f"of {len(df)}; join to GeoJSON codes "
        f"{df['district_code'].isin(geo_codes).sum()} of {len(df)}")
    log(f"sex: {df['sex'].value_counts().to_dict()}")
    log(f"smoking: {df['smoking'].value_counts().to_dict()}")
    log(f"diagnosis prevalence: {df['diagnosis'].mean():.4f} "
        f"({int(df['diagnosis'].sum())} of {len(df)}); as filed with "
        f"duplicates {panel['diagnosis'].mean():.4f}")
    log(f"cohort: {df['cohort'].value_counts().to_dict()}; pilot "
        f"questionnaire_arm {df[df['cohort'] == 'pilot']['questionnaire_arm'].value_counts().sort_index().to_dict()}")
    log(f"batch_id still unknown after repair: "
        f"{(~df['batch_id'].isin(lab_clean['batch_id'])).sum()} rows "
        f"(retained and flagged, not invented)")
    log(f"consent_flag == 0 retained and flagged: "
        f"{(df['consent_flag'] == 0).sum()} rows (see decisions table)")
    log("missing values remaining in clean panel:")
    log(df.isna().sum()[df.isna().sum() > 0].to_string())
    log(f"lab_batches clean: {len(lab_clean)} rows, "
        f"{lab_clean['machine'].nunique()} machine labels, "
        f"calibration_date blank {lab_clean['calibration_date'].isna().sum()}")
    log(f"district_health clean: {len(district_clean)} rows, population "
        f"{district_clean['population'].sum():,}, screened "
        f"{district_clean['screened'].sum():,}, diagnosed "
        f"{district_clean['diagnosed'].sum():,}")

    clean_dir = HERE / "clean"
    clean_dir.mkdir(exist_ok=True)
    df.to_csv(clean_dir / "screening_panel.csv", index=False)
    lab_clean.to_csv(clean_dir / "lab_batches.csv", index=False)
    district_clean.to_csv(clean_dir / "district_health.csv", index=False)
    log("")
    log("wrote clean/screening_panel.csv, clean/lab_batches.csv, "
        "clean/district_health.csv")
    (HERE / "partA_audit.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
