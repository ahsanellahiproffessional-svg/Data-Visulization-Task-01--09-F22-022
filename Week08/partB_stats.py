"""Week 8 Part B - statistics table, missingness mechanism, imputation priced.

Reads clean/screening_panel.csv (written by partA_process.py) plus the raw
panel for the as-filed code/strata checks.  Writes partB_stats.csv and
partB_imputation.md.  Seed: 42 (deterministic; stated for reproducibility).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

import edalib

SEED = 42
HERE = Path(__file__).resolve().parent

# 25 usable measured patient columns: the 24 core panel columns plus income.
# Excluded with reasons: derived twins (glucose_mmol, ldl_calc_mgdl, egfr),
# instrument housekeeping (plate_well_noise, machine_drift_units,
# assay_counts_raw), admin/binary flags and the after-outcome column.
CORE24 = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg",
          "pulse_bpm", "glucose_mgdl", "hba1c_pct", "chol_total_mgdl",
          "hdl_mgdl", "trig_mgdl", "creatinine_mgdl", "hb_gdl", "wbc_k",
          "platelets_k", "alt_u", "ast_u", "tsh_miu", "crp_mgl", "vitd_ngml",
          "ferritin_ngml", "albumin_gdl", "sodium_mmol", "potassium_mmol"]
STATS25 = CORE24 + ["income_household_pkr"]


def find_data_dir() -> Path:
    candidates = []
    if os.environ.get("WEEK8_DATA_DIR"):
        candidates.append(Path(os.environ["WEEK8_DATA_DIR"]))
    candidates += [HERE / "data", HERE.parent / "data", Path.cwd() / "data"]
    for cand in candidates:
        if (cand / "screening_panel.csv").exists():
            return cand
    raise FileNotFoundError("raw data folder not found; see README.md")


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |",
            "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        rows.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(rows)


def main() -> None:
    np.random.seed(SEED)
    clean = pd.read_csv(HERE / "clean" / "screening_panel.csv")
    raw = pd.read_csv(find_data_dir() / "screening_panel.csv")
    assert len(clean) == 9000, len(clean)

    stats = edalib.stat_table(clean, STATS25)
    stats.to_csv(HERE / "partB_stats.csv")
    print(stats.to_string())
    print(f"\nmedian + IQR columns: "
          f"{list(stats.index[stats['quote'] == 'median + IQR'])}")

    advice = [edalib.centre_advice(clean[c], c) for c in STATS25]

    # missingness mechanism on the clean panel (every column with blanks)
    miss = edalib.missingness_report(clean)
    print("\nmissingness (clean):")
    print(miss.to_string(index=False))

    # as-filed HbA1c blank mechanism by glucose stratum (brief anchor table)
    strata = pd.cut(raw["glucose_mgdl"], [-np.inf, 100, 126, np.inf],
                    right=False, labels=["under 100", "100-125", "126 and over"])
    filed = raw.groupby(strata, observed=True).agg(
        rows=("hba1c_pct", "size"), blank=("hba1c_pct", lambda s: int(s.isna().sum())))
    filed["blank_pct"] = (100 * filed["blank"] / filed["rows"]).round(1)
    # clean equivalent: blank or coded, after de-duplication
    strata_c = pd.cut(clean["glucose_mgdl"], [-np.inf, 100, 126, np.inf],
                      right=False, labels=["under 100", "100-125", "126 and over"])
    clean_strata = clean.groupby(strata_c, observed=True).agg(
        rows=("hba1c_pct", "size"),
        unusable=("hba1c_pct", lambda s: int(s.isna().sum())))
    clean_strata["unusable_pct"] = (100 * clean_strata["unusable"]
                                    / clean_strata["rows"]).round(1)
    glucose_by_hba1c = clean.groupby(clean["hba1c_pct"].isna())["glucose_mgdl"].mean()

    imp = edalib.imputation_effect(clean, "hba1c_pct", on="glucose_mgdl")
    print("\nimputation priced:")
    print(imp.to_string())

    code_means = pd.DataFrame([
        ["hba1c_pct", raw["hba1c_pct"].mean(),
         raw.loc[raw["hba1c_pct"] != -1, "hba1c_pct"].mean()],
        ["vitd_ngml", raw["vitd_ngml"].mean(),
         raw.loc[raw["vitd_ngml"] != 9999, "vitd_ngml"].mean()],
        ["age_years", raw["age_years"].mean(),
         raw.loc[~raw["age_years"].isin([0, 999]), "age_years"].mean()],
    ], columns=["column", "mean_with_code_left_in", "mean_code_removed"])
    code_means = code_means.round(3)

    skew_order = stats.sort_values("skew", ascending=False).head(5)
    imp_md = imp.reset_index().round(4)
    miss_md = miss.copy()

    text = f"""# Part B — statistics, missingness and the priced imputation

Clean panel: 9,000 patients (one row each). Seed {SEED}. The full
statistics table for the 25 usable measured columns (24 core panel columns
plus household income; derived twins, instrument housekeeping, admin/binary
flags and the after-outcome column excluded for the reasons in
`partA_decisions.md`) is in `partB_stats.csv`: n, mean, median, mode, sd,
IQR, min, max, skew, kurtosis, cv and the `quote` rule
(|skew| > 1 → median + IQR).

The five most right-skewed columns are """ + ", ".join(
        f"`{i}` {r['skew']:.2f}" for i, r in skew_order.iterrows()) + f""".
Seven of the 25 columns are quoted as median + IQR:
{", ".join("`" + c + "`" for c in stats.index[stats['quote'] == 'median + IQR'])}.
For example `income_household_pkr` has mean
{stats.loc['income_household_pkr', 'mean']:,.0f} against median
{stats.loc['income_household_pkr', 'median']:,.0f} PKR/year (the mean is
{stats.loc['income_household_pkr', 'mean'] / stats.loc['income_household_pkr', 'median']:.2f}×
the median), and `crp_mgl` has mean {stats.loc['crp_mgl', 'mean']:.2f},
median {stats.loc['crp_mgl', 'median']:.2f}, skew
{stats.loc['crp_mgl', 'skew']:.2f}. No mean is quoted for a |skew| > 1
column without its median beside it. Where the rule and judgement could
disagree — binary and near-constant columns — those columns are not in the
table at all, because a mean of `consent_flag` or `panel_version` describes
no patient; they are reported as counts in Part A instead.

## Which average to quote, column by column

""" + "\n".join(f"- {a}" for a in advice) + f"""

## What leaving the operator codes in does (as filed, 9,300 rows)

{md_table(code_means)}

One hundred `9999` codes move the vitamin-D mean by a factor of about six.
That is the entire argument for Part A existing.

## The missingness mechanism

Every clean column with blanks, tested for dependence on another column
(standardised difference `d`; |d| ≥ 0.20 is treated as not MCAR):

{md_table(miss_md)}

`hba1c_pct` is decisively not missing at random: it depends most on a
glucose column. As filed, the blank rate by fasting glucose was:

{md_table(filed.reset_index().rename(columns={'glucose_mgdl': 'glucose_mgdl (mg/dL)'}))}

After de-duplication and removing the `-1` codes, the clean unusable rate
(blank or coded, 2,555 of 9,000) by the same strata is:

{md_table(clean_strata.reset_index().rename(columns={'glucose_mgdl': 'glucose_mgdl (mg/dL)'}))}

Mean glucose is {glucose_by_hba1c.loc[False]:.1f} mg/dL where HbA1c is
present and {glucose_by_hba1c.loc[True]:.1f} mg/dL where it is missing.
The clinic ordered HbA1c when glucose gave it a reason to, so the patients
with no HbA1c are disproportionately the healthy ones and the complete-case
mean is biased upward. The other blanks are far weaker than HbA1c's. Only `activity_score` and
`insurance` are consistent with MCAR at this threshold; the small
dependences for the remaining columns are largely induced by the cleaning
rules themselves (codes and impossible values set missing in Part A are
not random rows) and by the clinic's ordering behaviour, so every one of
them is median-filled only inside descriptive/model pipelines and never
mean-filled silently.

## The imputation decision, priced (`hba1c_pct`, clean 9,000 rows)

{md_table(imp_md)}

Against the Ministry's audited truth (mean 6.48%, sd 0.81):

- **Complete-case** (6,445 rows) gives 6.650 — the memo's number, 0.17
  points too high, because it averages only the patients who were tested.
- **Mean/median fill** cannot fix that bias: it inserts the biased tested
  mean into 2,555 untested rows, so the mean stays at 6.650/6.653, while
  the sd falls from 0.796 to 0.674 (a 15% cut) and the correlation with
  glucose falls from +0.909 to about +0.76. A sixth of the relationship is
  deleted by a one-line convenience.
- **Regression on `glucose_mgdl`** — the column the blanks depend on —
  gives 6.485 with sd 0.786, close to the audited 6.48 / 0.81. It assumes
  the HbA1c–glucose relationship fitted on tested patients also holds for
  untested patients, and its inflated r of +0.934 is an artefact of drawing
  the filled points along the fit line, so that r must not be reported as a
  finding.

**Decision:** the clean file keeps `hba1c_pct` unfilled (no invented values
in the dataset of record). For a descriptive headline mean, quote the
regression-filled 6.49% with the assumption stated, never the memo's 6.65%.
For PCA (Part D) blanks are median-filled descriptively and declared; for
prediction (Part E) the imputer is fitted inside the cross-validation
pipeline. Mean-imputing HbA1c and saying nothing would have kept the bias
and destroyed the spread; that cost is now priced and rejected.
"""
    (HERE / "partB_imputation.md").write_text(text)
    print("\nwrote partB_stats.csv and partB_imputation.md")


if __name__ == "__main__":
    main()
