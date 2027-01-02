# Part D — PCA loadings, the memo's claim, and the choice of k

## D2: the memo's third claim, reproduced and refuted

On the 31 numeric panel columns (9,000 cleaned rows, blanks median-filled
so no row is dropped), PCA with mean-centring only gives PC1 =
99.997% of total variance, k = 1
for 95%, and PC1's largest loading is `income_household_pkr` at
+1.000. That column alone is
99.9968% of the raw
total variance; the ratio of largest to smallest raw variance is about
1.09e+13
(`income_household_pkr` / `creatinine_mgdl`). Standardising the same 31
columns gives PC1/PC2/PC3 = 17.15% / 11.43% /
10.80%, with k = 15/20/23 for 80/90/95%, and PC1's largest
loadings [('glucose_mgdl', 0.381), ('glucose_mmol', 0.381), ('bmi', 0.343)] — note `glucose_mgdl` and `glucose_mmol` voting twice for
one measurement. The memo's "single factor" is a true fact about the units
of the spreadsheet (rupees against a creatinine sd of about 0.22) and
contains no information about any patient. PCA on unstandardised columns
in different units is not reported anywhere else in this submission.

## D3: PCA on the panel, done properly

Columns in: 31 numeric panel columns. Dropped, with reasons: the three
derived twins (`glucose_mmol`, `ldl_calc_mgdl`, `egfr` — arithmetic on
their parents, so they would vote twice) and the four nuisance columns
(`plate_well_noise`, `machine_drift_units`, `assay_counts_raw` — the
analyser, not the patient — and `income_household_pkr`, whose scale and
subject are not part of the lab panel). Kept: the 24 core measured columns
['age_years', 'activity_score', 'bmi', 'sbp_mmhg', 'dbp_mmhg', 'pulse_bpm', 'glucose_mgdl', 'hba1c_pct', 'chol_total_mgdl', 'hdl_mgdl', 'trig_mgdl', 'creatinine_mgdl', 'hb_gdl', 'wbc_k', 'platelets_k', 'alt_u', 'ast_u', 'tsh_miu', 'crp_mgl', 'vitd_ngml', 'ferritin_ngml', 'albumin_gdl', 'sodium_mmol', 'potassium_mmol']. Standardised; blanks median-filled descriptively for this
unsupervised description and declared on every figure (Part E refits the
imputer inside cross-validation for prediction). Component signs are
flipped where needed so each largest loading is positive; an axis and its
negative are the same axis.

Scree, PC1–PC10 (% of variance): 17.9, 14.0, 12.2, 8.6, 4.9, 4.3, 3.7, 3.6, 3.3, 2.9.
Cumulative PC1–PC5: 17.9, 31.9, 44.1, 52.7, 57.7.
k for 80/90/95% = 12/17/19 of 24. First differences
of the first six components (%): 4.0, 1.8, 3.6, 3.7, 0.6, 0.6,
so the elbow is at k = 4.

**Chosen k = 4 (elbow rule), stated on `partD_scree.png`.** It keeps
52.7% of the variance in four nameable components. The 95%
rule would give k = 19, keeping 95% but discarding only five of 24 columns
— not a reduction, and nineteen axes nobody can name. For description the
elbow is the better buy; Part E then measures which k a model wanted
(k = 4 already reaches about 98% of the full-model accuracy, and LDA does
it in one component).

| Component | % variance | Five largest loadings | Five-word name |
|---|---:|---|---|
| PC1 | 17.9 | glucose_mgdl +0.41, bmi +0.38, trig_mgdl +0.36, hdl_mgdl -0.35, hba1c_pct +0.35 | Metabolic load, HDL opposing |
| PC2 | 14.0 | vitd_ngml +0.44, hb_gdl +0.43, platelets_k +0.42, ferritin_ngml +0.42, albumin_gdl +0.37 | Blood and nutrition reserve |
| PC3 | 12.2 | creatinine_mgdl +0.47, ast_u +0.46, alt_u +0.38, potassium_mmol +0.27, wbc_k +0.27 | Kidney and liver enzymes |
| PC4 | 8.6 | dbp_mmhg +0.59, sbp_mmhg +0.56, pulse_bpm +0.40, age_years +0.24, trig_mgdl -0.15 | Blood pressure and pulse |

Four clinically coherent groups emerge although PCA was never told the
columns were related. PC1 is metabolic load — glucose, BMI, triglycerides
and HbA1c together — with `hdl_mgdl` loading the other way, so the name
accounts for the one column that disagrees rather than calling it simply
"the metabolic component" and ignoring the sign. PC2 groups vitamin D,
haemoglobin, platelets, ferritin and albumin (blood and nutrition
reserve); PC3 groups creatinine with liver enzymes; PC4 is blood pressure
and pulse. The PC1–PC2 score scatter (`partD_scores.png`) keeps only about
32% of the variance and the diagnosis groups
overlap heavily: it must not be read as a classifier or as clusters.
