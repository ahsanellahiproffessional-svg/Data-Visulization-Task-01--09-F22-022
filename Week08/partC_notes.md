# Part C notes — captions, parameters and the numbers behind the figures

Palette: Okabe-Ito series ['#0072B2', '#D55E00', '#009E73'] (checked with
`vizlib.cvd_report` for deuteranopia in the script output); the three
urbanicity groups also carry different marker shapes and direct labels, so
identity is never by colour alone and no two categories share a colour.
All figures are 300 dpi, use `ax` methods, have no second y-axis, no
rainbow colormap, and carry a source note with n and exclusions.

- **partC_1.png (distribution).** CRP, n = 9,000, no fill. Both bin
  widths drawn because a histogram hides its bin width; box plot beneath
  because it hides everything except quartiles. Skew 3.36;
  IQR fence flags 520, z rule 161,
  both 161, IQR-only 359, z-only
  0. Quote median + IQR.
- **partC_2.png (relationship / reversal).** Activity vs cholesterol,
  n = 8,570 of 9,000 (430 activity blanks declared on the figure).
  Pooled r = +0.2518; within-group r: Peri-urban -0.7510 (n=2,840), Rural -0.7419 (n=2,846), Urban -0.7264 (n=2,884); n-weighted within
  r = -0.7397; reversal = True. Group
  means on the plotted rows: Urban activity 67.6, cholesterol 231.2 mg/dL; Peri-urban activity 50.2, cholesterol 192.2 mg/dL; Rural activity 32.1, cholesterol 154.2 mg/dL. (The brief's table gives Rural cholesterol
  as 153.9 mg/dL; that is the mean over all 2,986 Rural patients, whereas
  the plotted activity-present Rural subset of 2,846 has mean 154.2 mg/dL.
  The figure labels the plotted subset.) Calibration in this file:
  r(diagnosis, meds_dispensed) = +0.9204
  (the after-outcome column; they disagree on
  283 of 9,000 rows)
  against r(diagnosis, questionnaire_arm) =
  -0.0008 (randomised).
- **partC_3.png (correlation structure).** 24 core measured columns,
  pairwise-complete and un-imputed; derived `glucose_mmol`,
  `ldl_calc_mgdl` and `egfr` excluded so no measurement is counted twice.
  Core pairs above |r| = 0.80: [('sbp_mmhg', 'dbp_mmhg', 0.9232), ('glucose_mgdl', 'hba1c_pct', 0.9085)]. On all 31 numeric columns the
  pairs above 0.95 are glucose_mgdl/glucose_mmol (r ≈ 1.000, one
  measurement in two units) and chol_total_mgdl/ldl_calc_mgdl
  (r = +0.9655, Friedewald) — derived against parent, not two instruments
  agreeing. r(sbp, dbp) = +0.9232;
  r(glucose, HbA1c) = +0.9085
  un-imputed (median-filling HbA1c would report about +0.76 instead).
- **partC_4.png (map).** Denominator named in words: positive screens per
  100 people screened in each district. Pooled rate 25.93%
  (diagnosed ÷ screened over 24 districts — not the mean of the 24 rates,
  which is 26.18%); district range
  18.40–35.16%.
  Jenks class breaks are printed in the legend. Top three by count:
  D17, D09, D24; top three by rate:
  D04, D07, D01; overlap 0 districts.
  r(diagnosed, population) =
  +0.9766;
  r(positive rate, population) =
  -0.0592.

Prevalence of `diagnosis` by filed `age_band` (clean 9,000 patients;
the band disagreements flagged in Part A are retained as filed here):

| age_band | n | positives | prevalence |
|---|---:|---:|---:|
| 18-29 | 1,530 | 195 | 0.1275 |
| 30-44 | 3,135 | 626 | 0.1997 |
| 45-59 | 2,954 | 909 | 0.3077 |
| 60+ | 1,381 | 601 | 0.4352 |
