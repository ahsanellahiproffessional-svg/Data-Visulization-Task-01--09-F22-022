# Part E — reduce, select, and report an honest number

Clean panel: 9,000 patients. Majority-class baseline accuracy =
**0.7410**; every accuracy below sits beside that baseline.
Models are logistic regression, 5-fold stratified CV (shuffle,
random_state=0). In the headline columns the median imputer, scaler and
any selector/PCA/LDA are fitted inside each training fold. The reference
columns repeat the brief's median-filled-once configuration; they differ
by at most 0.0003, and the inside-pipeline number is the one to report.
Seed 42.

## E1: the column that must not be there

`meds_dispensed` is recorded after the screening decision (the pharmacy
dispensed medication at the end of the visit). Alone it scores
**0.9686** accuracy against the 0.7410 baseline, beating
the entire 24-column lab panel (0.8707);
added to the panel it reaches **0.9753** accuracy with AUC
0.9938. A single 0/1 column beating the whole panel is the
signature of a column caused by the outcome. The model is for screening —
deciding, before the clinician's decision, who needs attention — so a
column that only exists after that decision cannot be an input. Its AUC
near 0.994 makes it the most dangerous column in the file, not the best:
it would report a near-perfect "screening model" that is only restating
that the pharmacy and the clinician agreed, and it would fail silently
the first time it was used before dispensing. It is removed from every
predictive model in this submission and retained in the clean file only
as a flagged after-outcome column.

## E2: selection against extraction

Descriptive selection diagnostics (fitted on all rows and labelled as
such; predictive scores below refit inside folds):

- `VarianceThreshold(0.01)` on standardised columns drops
  0 columns — every standardised variance is 1, so it can
  never drop anything. On raw columns (the 31 panel columns plus
  `consent_flag`) it drops ['consent_flag'], whose raw variance is
  0.000666. It is a unit trap: on raw data it
  drops whichever column happens to be written in small numbers. Use the
  scale-free `edalib.constant_columns()` or state the threshold's units.
- Correlation filter at |r| > 0.95 on the 31 columns leaves partners
  ['chol_total_mgdl', 'glucose_mgdl', 'glucose_mmol', 'ldl_calc_mgdl'] — the two derived-against-parent pairs.
- `SelectKBest(f_classif, k=10)` on the 31 columns keeps ['age_years', 'bmi', 'sbp_mmhg', 'dbp_mmhg', 'glucose_mgdl', 'glucose_mmol', 'hba1c_pct', 'hdl_mgdl', 'trig_mgdl', 'crp_mgl']. It
  happily keeps both glucose columns, because it scores each column alone
  and they score identically: a filter cannot see redundancy. That is the
  one job selection cannot do and extraction can.

Scores on the 24 core columns (same folds for every row):

| Model | Accuracy (honest pipeline) | AUC | Accuracy (brief reference) | AUC (reference) |
|---|---:|---:|---:|---:|
| All 24 core columns | 0.8707 | 0.9260 | 0.8707 | 0.9260 |
| SelectKBest(k=10) on core 24 | 0.8708 | 0.9264 | 0.8708 | 0.9264 |
| LDA, 1 component | 0.8702 | 0.9242 | 0.8701 | 0.9242 |
| PCA, k=2 | 0.8363 | 0.8855 | 0.8360 | 0.8854 |
| PCA, k=4 | 0.8539 | 0.9053 | 0.8537 | 0.9053 |
| PCA, k=6 | 0.8614 | 0.9178 | 0.8613 | 0.9178 |
| PCA, k=10 | 0.8656 | 0.9183 | 0.8656 | 0.9183 |
| PCA, k=19 | 0.8683 | 0.9226 | 0.8686 | 0.9226 |
| PCA, k=24 | 0.8707 | 0.9260 | 0.8708 | 0.9260 |

Four findings drive the recommendation. First, the 95% rule is not free
and not best: PCA k=19 scores 0.8683, below
SelectKBest's ten real columns (0.8708),
having thrown away interpretability for nineteen unnameable axes. Second,
the elbow was the better buy: PCA k=4 scores 0.8539,
about 98% of the full-model accuracy from four numbers instead of 24.
Third, LDA gets there in one component (0.8702,
within about 0.001 of all 24 columns), because two classes allow exactly
one discriminant and LDA asks where the classes separate rather than where
the data spreads. Fourth, selection won on this file — and that is not a
general result: it won because 24 interpretable clinical columns are what
the Ministry can act on and the structure is nearly linear. Extraction
would win instead if the signal were spread thinly across many correlated
measurements, if no single column were actionable, or if the goal were
compression/visualisation rather than a clinical rule.

**Recommendation to the Ministry:** deploy the ten selected measured
columns (or all 24 — the difference is noise), never `meds_dispensed`,
and report accuracy beside the 0.7410 baseline. No t-SNE plot is
included: PCA 2-D distance fidelity here is Spearman
+0.687 (distances are partly preserved — do not read gaps), and a t-SNE picture
would need its four warnings with a fidelity number before any distance
or cluster size could even be discussed; distances and cluster sizes are
not read off embeddings in this submission.

## E3: the memo's fourth claim, refuted with a measurement

Pilot cohort after cleaning: 200 rows, questionnaire arm
105 / 95,
so chance (majority rate) is 0.5250. Specified
configuration: 31 numeric columns median-filled from the clean panel,
expanded to 496 pairwise products, SelectKBest k=10,
logistic regression, StratifiedKFold(5, shuffle=True) averaged over
random_state 0–9.

- **Honest** (scaler and selector inside the pipeline):
  0.5275 (sd 0.0372)
- **Leaked** (scaled and selected on all 200 rows first):
  0.6610 (sd 0.0195)
- **Gap: +0.1335**
- Without the interaction expansion (k=8): honest
  0.4845, leaked
  0.5580, gap +0.0735.

The honest number is chance to three decimal places, which is the correct
answer for a randomised arm (r(diagnosis, questionnaire_arm) =
-0.0008); the
randomisation was not shown to be uneven.

1. **Where the 13 points came from.** Nothing in those 200 patients
   predicts the arm. Shown all 200 labels, `SelectKBest` searched 496
   noise features and kept the 10 whose accidental correlation with the
   arm was largest *in these rows*; cross-validating afterwards cannot
   undo that, because every test fold's labels already helped choose the
   features. Picking the best 10 of 496 noise columns guarantees a score
   above chance on the rows they were picked from — the maximum of 496
   noise draws is not noise-sized any more.
2. **Why the gap shrinks as the data grows.** The same configuration on
   all 9,000 rows gives honest 0.4951, leaked
   0.5158, gap +0.0207 — about a
   sixth of the pilot gap, not zero. With more rows, accidental
   correlations shrink toward their true value of zero, so the best of
   496 is less extreme and selection has less to overfit. The
   uncomfortable part: leakage is largest exactly when the sample is
   smallest, which is exactly when you most want to believe your number.
3. **Catching it by reading the code.** The leaked version is shorter and
   reads better — scale, select, then cross-validate the tidy remainder.
   In a colleague's script I would look for any `fit`/`fit_transform`
   (imputer, scaler, selector, PCA) executed on the full frame before the
   split, and for feature lists chosen by looking at the whole dataset.
   The structural habit that makes the mistake impossible rather than
   merely unlikely is to put every learned step inside a single
   `Pipeline` and cross-validate the pipeline object itself, so there is
   no code path that can see a test row during fitting.

**An honest paragraph on my own Parts B–D.** Every fill, scale, drop,
selection and PCA fit in Parts B–D was fitted on all 9,000 rows: the
HbA1c regression and median fills in Part B, the pairwise correlations in
Part C, and the median fill, standardisation and PCA axes in Part D. If
the Ministry asked me to predict `diagnosis` tomorrow, the imputer,
scaler, any selector and any PCA/LDA would all have to move inside the
cross-validation pipeline (as they do in the headline Part E scores), and
the column drops would need to be fixed in advance from the data
dictionary rather than re-chosen by looking at outcomes. The Part B–D
uses are fine as they are only because they were descriptive — pricing an
imputation, drawing a reversal, naming components — and no predictive
score was reported from them. The distinction is not whether a step was
fitted on all rows; it is whether a number claiming to generalise was
then read off it.
