# Part B — statistics, missingness and the priced imputation

Clean panel: 9,000 patients (one row each). Seed 42. The full
statistics table for the 25 usable measured columns (24 core panel columns
plus household income; derived twins, instrument housekeeping, admin/binary
flags and the after-outcome column excluded for the reasons in
`partA_decisions.md`) is in `partB_stats.csv`: n, mean, median, mode, sd,
IQR, min, max, skew, kurtosis, cv and the `quote` rule
(|skew| > 1 → median + IQR).

The five most right-skewed columns are `crp_mgl` 3.36, `income_household_pkr` 2.83, `ferritin_ngml` 2.23, `alt_u` 1.56, `tsh_miu` 1.55.
Seven of the 25 columns are quoted as median + IQR:
`trig_mgdl`, `alt_u`, `ast_u`, `tsh_miu`, `crp_mgl`, `ferritin_ngml`, `income_household_pkr`.
For example `income_household_pkr` has mean
828,022 against median
622,250 PKR/year (the mean is
1.33×
the median), and `crp_mgl` has mean 3.08,
median 2.28, skew
3.36. No mean is quoted for a |skew| > 1
column without its median beside it. Where the rule and judgement could
disagree — binary and near-constant columns — those columns are not in the
table at all, because a mean of `consent_flag` or `panel_version` describes
no patient; they are reported as counts in Part A instead.

## Which average to quote, column by column

- age_years: skew +0.20, so the mean (44.2) and the median (44) agree — quote the mean with its sd (14.5).
- activity_score: skew +0.00, so the mean (50) and the median (50.1) agree — quote the mean with its sd (19.6).
- bmi: skew +0.01, so the mean (27.1) and the median (27.1) agree — quote the mean with its sd (5.13).
- sbp_mmhg: skew +0.01, so the mean (126) and the median (126) agree — quote the mean with its sd (18.2).
- dbp_mmhg: skew -0.01, so the mean (79.2) and the median (79) agree — quote the mean with its sd (15.2).
- pulse_bpm: skew +0.03, so the mean (75.9) and the median (76) agree — quote the mean with its sd (11.2).
- glucose_mgdl: skew +0.18, so the mean (104) and the median (104) agree — quote the mean with its sd (25.1).
- hba1c_pct: skew -0.02, so the mean (6.65) and the median (6.66) agree — quote the mean with its sd (0.796).
- chol_total_mgdl: skew -0.01, so the mean (193) and the median (193) agree — quote the mean with its sd (41.1).
- hdl_mgdl: skew +0.00, so the mean (45.9) and the median (45.8) agree — quote the mean with its sd (12).
- trig_mgdl: skew +1.38 (right-skewed), so the mean (142) sits 0.19 sd from the median (131) — quote the median with its IQR (75).
- creatinine_mgdl: skew +0.63, so the mean (0.994) and the median (0.97) agree — quote the mean with its sd (0.217).
- hb_gdl: skew +0.02, so the mean (14.2) and the median (14.2) agree — quote the mean with its sd (1.58).
- wbc_k: skew +0.79, so the mean (7.32) and the median (7.1) agree — quote the mean with its sd (1.87).
- platelets_k: skew -0.03, so the mean (257) and the median (257) agree — quote the mean with its sd (62.2).
- alt_u: skew +1.56 (right-skewed), so the mean (28.2) sits 0.20 sd from the median (25.5) — quote the median with its IQR (16.4).
- ast_u: skew +1.21 (right-skewed), so the mean (26.2) sits 0.17 sd from the median (24.4) — quote the median with its IQR (12.3).
- tsh_miu: skew +1.55 (right-skewed), so the mean (2.32) sits 0.19 sd from the median (2.11) — quote the median with its IQR (1.3).
- crp_mgl: skew +3.36 (right-skewed), so the mean (3.08) sits 0.28 sd from the median (2.28) — quote the median with its IQR (2.58).
- vitd_ngml: skew +0.00, so the mean (20.9) and the median (20.9) agree — quote the mean with its sd (7.37).
- ferritin_ngml: skew +2.23 (right-skewed), so the mean (93.7) sits 0.25 sd from the median (77.4) — quote the median with its IQR (66.3).
- albumin_gdl: skew -0.02, so the mean (4.24) and the median (4.24) agree — quote the mean with its sd (0.36).
- sodium_mmol: skew -0.02, so the mean (140) and the median (140) agree — quote the mean with its sd (2.61).
- potassium_mmol: skew -0.02, so the mean (4.15) and the median (4.15) agree — quote the mean with its sd (0.38).
- income_household_pkr: skew +2.83 (right-skewed), so the mean (8.28e+05) sits 0.29 sd from the median (6.22e+05) — quote the median with its IQR (6.48e+05).

## What leaving the operator codes in does (as filed, 9,300 rows)

| column | mean_with_code_left_in | mean_code_removed |
|---|---|---|
| hba1c_pct | 6.358 | 6.651 |
| vitd_ngml | 128.234 | 20.943 |
| age_years | 48.482 | 44.242 |

One hundred `9999` codes move the vitamin-D mean by a factor of about six.
That is the entire argument for Part A existing.

## The missingness mechanism

Every clean column with blanks, tested for dependence on another column
(standardised difference `d`; |d| ≥ 0.20 is treated as not MCAR):

| column | missing | missing_pct | depends_most_on | d | mechanism |
|---|---|---|---|---|---|
| hba1c_pct | 2555 | 28.39 | glucose_mgdl | -0.884 | not MCAR |
| activity_score | 430 | 4.78 | crp_mgl | 0.122 | consistent with MCAR |
| insurance | 320 | 3.56 | platelets_k | 0.159 | consistent with MCAR |
| bmi | 253 | 2.81 | hdl_mgdl | 0.238 | not MCAR |
| albumin_gdl | 150 | 1.67 | creatinine_mgdl | -0.221 | not MCAR |
| vitd_ngml | 95 | 1.06 | potassium_mmol | 0.245 | not MCAR |
| ferritin_ngml | 70 | 0.78 | chol_total_mgdl | 0.256 | not MCAR |
| sbp_mmhg | 60 | 0.67 | hb_gdl | -0.325 | not MCAR |
| age_years | 57 | 0.63 | crp_mgl | 0.306 | not MCAR |
| dbp_mmhg | 48 | 0.53 | hb_gdl | -0.409 | not MCAR |

`hba1c_pct` is decisively not missing at random: it depends most on a
glucose column. As filed, the blank rate by fasting glucose was:

| glucose_mgdl (mg/dL) | rows | blank | blank_pct |
|---|---|---|---|
| under 100 | 4088 | 1896 | 46.4 |
| 100-125 | 3385 | 428 | 12.6 |
| 126 and over | 1827 | 57 | 3.1 |

After de-duplication and removing the `-1` codes, the clean unusable rate
(blank or coded, 2,555 of 9,000) by the same strata is:

| glucose_mgdl (mg/dL) | rows | unusable | unusable_pct |
|---|---|---|---|
| under 100 | 3959 | 1951 | 49.3 |
| 100-125 | 3269 | 496 | 15.2 |
| 126 and over | 1772 | 108 | 6.1 |

Mean glucose is 110.1 mg/dL where HbA1c is
present and 90.3 mg/dL where it is missing.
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

| strategy | n_used | mean | sd | r | sd_vs_complete | r_vs_complete |
|---|---|---|---|---|---|---|
| complete-case | 6445 | 6.6501 | 0.7964 | 0.9085 | 1.0 | 1.0 |
| mean | 9000 | 6.6501 | 0.6739 | 0.7576 | 0.8462 | 0.8339 |
| median | 9000 | 6.6529 | 0.6739 | 0.7552 | 0.8462 | 0.8313 |
| regression | 9000 | 6.4854 | 0.7864 | 0.9337 | 0.9874 | 1.0277 |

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
