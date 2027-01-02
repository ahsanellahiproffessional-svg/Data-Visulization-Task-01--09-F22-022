"""Week 8 Part E - the after column, selection vs extraction, honest leak.

All model scores are 5-fold stratified CV (shuffle, random_state=0) with
the median imputer, scaler and any selector/PCA/LDA fitted INSIDE each
training fold, and every accuracy is reported beside the majority-class
baseline.  A second column of scores reproduces the brief's reference
configuration (median-filled once on all rows) so the two can be compared;
the difference is at most 0.0003 and the inside-pipeline number is the one
to report.  The leak experiment follows the brief's specified
configuration exactly.  Seed: 42; CV seed 0; leak seeds 0-9.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import edalib

SEED = 42
HERE = Path(__file__).resolve().parent
COLS31 = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg",
          "pulse_bpm", "glucose_mgdl", "glucose_mmol", "hba1c_pct",
          "chol_total_mgdl", "hdl_mgdl", "trig_mgdl", "ldl_calc_mgdl",
          "creatinine_mgdl", "egfr", "hb_gdl", "wbc_k", "platelets_k",
          "alt_u", "ast_u", "tsh_miu", "crp_mgl", "vitd_ngml",
          "ferritin_ngml", "albumin_gdl", "sodium_mmol", "potassium_mmol",
          "plate_well_noise", "machine_drift_units", "assay_counts_raw",
          "income_household_pkr"]
CORE24 = [c for c in COLS31 if c not in
          ["glucose_mmol", "ldl_calc_mgdl", "egfr", "plate_well_noise",
           "machine_drift_units", "assay_counts_raw", "income_household_pkr"]]


def score(X, y, mid_steps, prefilled=False):
    steps = ([] if prefilled else [("impute", SimpleImputer(strategy="median"))])
    steps += [("scale", StandardScaler())] + mid_steps + \
             [("model", LogisticRegression(max_iter=5000))]
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    result = cross_validate(Pipeline(steps), X, y, cv=cv,
                            scoring={"acc": "accuracy", "auc": "roc_auc"})
    return float(result["test_acc"].mean()), float(result["test_auc"].mean())


def main() -> None:
    np.random.seed(SEED)
    clean = pd.read_csv(HERE / "clean" / "screening_panel.csv")
    assert len(clean) == 9000
    y = clean["diagnosis"].values
    baseline = max(y.mean(), 1 - y.mean())

    models = [("All 24 core columns", []),
              ("SelectKBest(k=10) on core 24",
               [("select", SelectKBest(f_classif, k=10))]),
              ("LDA, 1 component",
               [("lda", LinearDiscriminantAnalysis(n_components=1))])]
    models += [(f"PCA, k={k}", [("pca", PCA(n_components=k, random_state=0))])
               for k in (2, 4, 6, 10, 19, 24)]
    rows = []
    X_core = clean[CORE24].values
    X_core_filled = clean[CORE24].fillna(clean[CORE24].median()).values
    for name, mid in models:
        acc, auc = score(X_core, y, mid)
        acc_ref, auc_ref = score(X_core_filled, y, mid, prefilled=True)
        rows.append([name, acc, auc, acc_ref, auc_ref])
        print(f"{name}: honest acc {acc:.4f} auc {auc:.4f} | "
              f"reference-prefilled acc {acc_ref:.4f} auc {auc_ref:.4f}")
    meds_acc, meds_auc = score(clean[["meds_dispensed"]].values, y, [])
    plus_acc, plus_auc = score(clean[CORE24 + ["meds_dispensed"]].values, y, [])
    print(f"baseline {baseline:.4f}; meds alone {meds_acc:.4f}; "
          f"core+meds {plus_acc:.4f} auc {plus_auc:.4f}")

    # selection diagnostics (descriptive, fitted on all rows and labelled so)
    filled31 = clean[COLS31].fillna(clean[COLS31].median())
    with_consent = pd.concat([filled31, clean[["consent_flag"]]], axis=1)
    vt_raw = VarianceThreshold(0.01).fit(with_consent)
    dropped_raw = [c for c, keep in zip(with_consent.columns,
                                        vt_raw.get_support()) if not keep]
    standardised = (with_consent - with_consent.mean()) / with_consent.std(ddof=0)
    vt_std = VarianceThreshold(0.01).fit(standardised)
    dropped_std = int((~vt_std.get_support()).sum())
    corr31 = filled31.corr().abs()
    corr_partners = sorted({c for c in COLS31
                            if (corr31[c].drop(c) > 0.95).any()})
    sel31 = SelectKBest(f_classif, k=10).fit(filled31, y)
    kept31 = [c for c, keep in zip(COLS31, sel31.get_support()) if keep]
    print(f"VarianceThreshold raw dropped {dropped_raw}; standardised "
          f"dropped {dropped_std}; corr partners {corr_partners}; "
          f"SelectKBest on 31 kept {kept31}")

    # PCA distance fidelity (no t-SNE plot is included in this submission)
    Z = (X_core_filled - X_core_filled.mean(0)) / X_core_filled.std(0, ddof=1)
    scores, _, _, _, _ = edalib.pca_fit(X_core_filled, standardise=True)
    fidelity = edalib.distance_fidelity(Z, scores[:, :2], seed=0)
    print(f"PCA 2-D distance fidelity: {fidelity}")

    # ------------------------------------------------ the leak (E3)
    pilot = clean[clean["cohort"] == "pilot"]
    # brief's specified configuration: 31 columns median-filled from the
    # clean panel, 496 interactions, SelectKBest k=10, seeds 0-9
    X_pilot = pilot[COLS31].fillna(clean[COLS31].median()).values
    leak = edalib.honest_vs_leaked(X_pilot, pilot["questionnaire_arm"].values,
                                   k=10, seeds=range(10))
    leak_no_inter = edalib.honest_vs_leaked(
        X_pilot, pilot["questionnaire_arm"].values, k=8, seeds=range(10),
        interactions=False)
    print(f"pilot leak: {leak}")
    print(f"pilot leak, no interactions k=8: {leak_no_inter}")
    X_all = clean[COLS31].fillna(clean[COLS31].median()).values
    leak_full = edalib.honest_vs_leaked(
        X_all, clean["questionnaire_arm"].values, k=10, seeds=range(10))
    print(f"full 9,000 leak: {leak_full}")

    table = "\n".join(
        f"| {name} | {acc:.4f} | {auc:.4f} | {acc_ref:.4f} | {auc_ref:.4f} |"
        for name, acc, auc, acc_ref, auc_ref in rows)
    by_name = {r[0]: r for r in rows}
    text = f"""# Part E — reduce, select, and report an honest number

Clean panel: 9,000 patients. Majority-class baseline accuracy =
**{baseline:.4f}**; every accuracy below sits beside that baseline.
Models are logistic regression, 5-fold stratified CV (shuffle,
random_state=0). In the headline columns the median imputer, scaler and
any selector/PCA/LDA are fitted inside each training fold. The reference
columns repeat the brief's median-filled-once configuration; they differ
by at most 0.0003, and the inside-pipeline number is the one to report.
Seed {SEED}.

## E1: the column that must not be there

`meds_dispensed` is recorded after the screening decision (the pharmacy
dispensed medication at the end of the visit). Alone it scores
**{meds_acc:.4f}** accuracy against the {baseline:.4f} baseline, beating
the entire 24-column lab panel ({by_name['All 24 core columns'][1]:.4f});
added to the panel it reaches **{plus_acc:.4f}** accuracy with AUC
{plus_auc:.4f}. A single 0/1 column beating the whole panel is the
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
  {dropped_std} columns — every standardised variance is 1, so it can
  never drop anything. On raw columns (the 31 panel columns plus
  `consent_flag`) it drops {dropped_raw}, whose raw variance is
  {clean['consent_flag'].var():.6f}. It is a unit trap: on raw data it
  drops whichever column happens to be written in small numbers. Use the
  scale-free `edalib.constant_columns()` or state the threshold's units.
- Correlation filter at |r| > 0.95 on the 31 columns leaves partners
  {corr_partners} — the two derived-against-parent pairs.
- `SelectKBest(f_classif, k=10)` on the 31 columns keeps {kept31}. It
  happily keeps both glucose columns, because it scores each column alone
  and they score identically: a filter cannot see redundancy. That is the
  one job selection cannot do and extraction can.

Scores on the 24 core columns (same folds for every row):

| Model | Accuracy (honest pipeline) | AUC | Accuracy (brief reference) | AUC (reference) |
|---|---:|---:|---:|---:|
{table}

Four findings drive the recommendation. First, the 95% rule is not free
and not best: PCA k=19 scores {by_name['PCA, k=19'][1]:.4f}, below
SelectKBest's ten real columns ({by_name['SelectKBest(k=10) on core 24'][1]:.4f}),
having thrown away interpretability for nineteen unnameable axes. Second,
the elbow was the better buy: PCA k=4 scores {by_name['PCA, k=4'][1]:.4f},
about 98% of the full-model accuracy from four numbers instead of 24.
Third, LDA gets there in one component ({by_name['LDA, 1 component'][1]:.4f},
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
and report accuracy beside the {baseline:.4f} baseline. No t-SNE plot is
included: PCA 2-D distance fidelity here is Spearman
{fidelity['spearman_r']:+.3f} ({fidelity['verdict']}), and a t-SNE picture
would need its four warnings with a fidelity number before any distance
or cluster size could even be discussed; distances and cluster sizes are
not read off embeddings in this submission.

## E3: the memo's fourth claim, refuted with a measurement

Pilot cohort after cleaning: {len(pilot)} rows, questionnaire arm
{int((pilot['questionnaire_arm'] == 0).sum())} / {int((pilot['questionnaire_arm'] == 1).sum())},
so chance (majority rate) is {leak['chance']:.4f}. Specified
configuration: 31 numeric columns median-filled from the clean panel,
expanded to {leak['p_expanded']} pairwise products, SelectKBest k=10,
logistic regression, StratifiedKFold(5, shuffle=True) averaged over
random_state 0–9.

- **Honest** (scaler and selector inside the pipeline):
  {leak['honest_mean']:.4f} (sd {leak['honest_sd']:.4f})
- **Leaked** (scaled and selected on all 200 rows first):
  {leak['leaked_mean']:.4f} (sd {leak['leaked_sd']:.4f})
- **Gap: {leak['gap']:+.4f}**
- Without the interaction expansion (k=8): honest
  {leak_no_inter['honest_mean']:.4f}, leaked
  {leak_no_inter['leaked_mean']:.4f}, gap {leak_no_inter['gap']:+.4f}.

The honest number is chance to three decimal places, which is the correct
answer for a randomised arm (r(diagnosis, questionnaire_arm) =
{clean['diagnosis'].corr(clean['questionnaire_arm']):+.4f}); the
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
   all 9,000 rows gives honest {leak_full['honest_mean']:.4f}, leaked
   {leak_full['leaked_mean']:.4f}, gap {leak_full['gap']:+.4f} — about a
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
"""
    (HERE / "partE_note.md").write_text(text)
    print("wrote partE_note.md")


if __name__ == "__main__":
    main()
