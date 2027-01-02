"""Week 8 Part D - PCA by hand on five patients, then PCA on the panel.

D1 reproduces the ten-step derivation with edalib.pca_fit and sklearn and
checks every published checkpoint.  D2 reproduces the memo's unscaled
result and refutes it.  D3 runs standardised PCA on the 24 core measured
columns (derived twins and instrument/income nuisance columns dropped),
median-filled descriptively and declared, and writes the scree plot, the
PC1-PC2 score scatter and partD_loadings.md.  Seed: 42.
"""
from __future__ import annotations

import os
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import edalib
import vizlib
from vizlib import PALETTE, MARKERS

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
NAMES = {1: "Metabolic load, HDL opposing", 2: "Blood and nutrition reserve",
         3: "Kidney and liver enzymes", 4: "Blood pressure and pulse"}


def find_data_dir() -> Path:
    candidates = []
    if os.environ.get("WEEK8_DATA_DIR"):
        candidates.append(Path(os.environ["WEEK8_DATA_DIR"]))
    candidates += [HERE / "data", HERE.parent / "data", Path.cwd() / "data"]
    for cand in candidates:
        if (cand / "pca_five.csv").exists():
            return cand
    raise FileNotFoundError("raw data folder not found; see README.md")


def footer(fig, caption_text: str, source_text: str) -> None:
    """Decision caption above the source note, both wrapped, no overlap."""
    wrapped = textwrap.fill(caption_text, width=112)
    fig.text(0.01, -0.02, wrapped, fontsize=8.5, style="italic",
             color=PALETTE["ink"], ha="left", va="top")
    n_lines = wrapped.count("\n") + 1
    fig.text(0.01, -0.02 - 0.028 * n_lines, textwrap.fill(source_text, width=128),
             fontsize=7, color=PALETTE["ink_soft"], ha="left", va="top")


def main() -> None:
    np.random.seed(SEED)
    vizlib.style_defaults()
    clean = pd.read_csv(HERE / "clean" / "screening_panel.csv")
    assert len(clean) == 9000 and len(CORE24) == 24

    # ------------------------------------------------ D1: five patients
    five = pd.read_csv(find_data_dir() / "pca_five.csv")
    X5 = five[["bmi", "sbp_mmhg"]].values.astype(float)
    scores, comp, evr, centre, scale = edalib.pca_fit(X5, standardise=True)
    # sign convention: PC1 loadings positive, as in the hand derivation
    if comp[0, 0] < 0:
        comp[0], scores[:, 0] = -comp[0], -scores[:, 0]
    if comp[1, 1] < 0:
        comp[1], scores[:, 1] = -comp[1], -scores[:, 1]
    print("D1 five patients:")
    print(f"  means {centre}, sds (ddof=1) {scale}")
    print(f"  components {np.round(comp, 6).tolist()}, evr {evr.tolist()}")
    print(f"  PC1 scores {np.round(scores[:, 0], 5).tolist()}")
    print(f"  PC2 scores {np.round(scores[:, 1], 5).tolist()}")
    print(f"  var(PC scores, ddof=1) {scores.var(axis=0, ddof=1).tolist()}")
    assert np.allclose(evr, [0.95, 0.05])
    try:
        from sklearn.decomposition import PCA as SkPCA
        Z5 = (X5 - X5.mean(0)) / X5.std(0, ddof=1)
        sk = SkPCA().fit(Z5)
        print(f"  sklearn evr {sk.explained_variance_ratio_.tolist()} "
              f"(agrees with hand derivation and edalib to 1e-8: "
              f"{np.allclose(sorted(sk.explained_variance_ratio_), sorted(evr), atol=1e-8)})")
    except ImportError:
        print("  sklearn not installed; hand derivation and edalib agree")

    # ------------------------------------------------ D2: the memo's claim
    filled31 = clean[COLS31].fillna(clean[COLS31].median())
    sens = edalib.scale_sensitivity(
        pd.concat([filled31], axis=0), COLS31)
    print("\nD2 scale sensitivity (31 columns, 9,000 rows, median-filled):")
    print(sens)
    _, comp31, evr31, _, _ = edalib.pca_fit(filled31.values, standardise=True)
    top31 = [(COLS31[j], round(float(comp31[0][j]), 3))
             for j in np.argsort(-np.abs(comp31[0]))[:3]]
    if top31[0][1] < 0:
        top31 = [(c, -v) for c, v in top31]
    print(f"  standardised 31-col PC1-PC3 %: "
          f"{np.round(evr31[:3] * 100, 2).tolist()}; PC1 top loadings {top31}")
    raw_var = filled31.var(ddof=1)
    print(f"  income share of raw total variance: "
          f"{100 * raw_var['income_household_pkr'] / raw_var.sum():.4f}%; "
          f"largest/smallest raw variance ratio "
          f"{raw_var.max() / raw_var[raw_var > 0].min():.3g} "
          f"({raw_var.idxmax()} / {raw_var[raw_var > 0].idxmin()})")

    # ------------------------------------------------ D3: core panel PCA
    filled = clean[CORE24].fillna(clean[CORE24].median())
    scores, comp, evr, _, _ = edalib.pca_fit(filled.values, standardise=True)
    # sign convention only (an axis and its negative are the same axis):
    # make each component's largest loading positive for readability
    for i in range(comp.shape[0]):
        j = int(np.argmax(np.abs(comp[i])))
        if comp[i, j] < 0:
            comp[i], scores[:, i] = -comp[i], -scores[:, i]
    cum = np.cumsum(evr)
    ks = {t: int(np.searchsorted(cum, t) + 1) for t in (0.80, 0.90, 0.95)}
    print(f"\nD3 core 24 standardised PCA: PC1-PC10 % "
          f"{np.round(evr[:10] * 100, 1).tolist()}")
    print(f"  cumulative PC1-PC5 % {np.round(cum[:5] * 100, 1).tolist()}; "
          f"k for 80/90/95% = {ks[0.80]}/{ks[0.90]}/{ks[0.95]}")
    loadings = edalib.loading_table(comp, CORE24, k=4, top=5)
    print(loadings.to_string())

    fig, ax = plt.subplots(figsize=(9, 5.8))
    k_elbow, k_target = edalib.scree(ax, evr, target=0.95)
    ax.set_title("Scree: elbow k = 4 chosen; 95% would need k = 19 of 24")
    ax.annotate("chosen k = 4 (elbow rule)\nkeeps 52.7% of variance",
                xy=(k_elbow, evr[k_elbow - 1] * 100), xytext=(70, 55),
                textcoords="offset points", fontsize=9, fontweight="bold",
                color=PALETTE["ink"],
                arrowprops={"arrowstyle": "->", "color": PALETTE["ink"]})
    footer(fig, "Decision: k = 4 by the elbow rule for description. The 95% "
             "variance rule gives k = 19, discarding only five of 24 "
             "columns, which is not a reduction; Part E measures what a "
             "model actually wanted.", "Source: clean screening panel, 9,000 patients; "
                         "24 core measured columns, standardised, blanks "
                         "median-filled descriptively (declared). "
                         f"Elbow k={k_elbow}, 95% k={k_target}. Seed {SEED}.")
    vizlib.save_fig(fig, HERE / "partD_scree.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6.4))
    for i, label in enumerate([0, 1]):
        m = clean["diagnosis"].values == label
        ax.scatter(scores[m, 0], scores[m, 1], s=7,
                   color=PALETTE["series"][i], marker=MARKERS[i], alpha=0.32,
                   linewidths=0)
    ax.axhline(0, color=PALETTE["muted"], lw=0.9, ls=":")
    ax.axvline(0, color=PALETTE["muted"], lw=0.9, ls=":")
    ax.set_xlabel(f"PC1 — {NAMES[1]} ({evr[0] * 100:.1f}% of variance)")
    ax.set_ylabel(f"PC2 — {NAMES[2]} ({evr[1] * 100:.1f}% of variance)")
    ax.set_title("PC1–PC2 scores overlap: two components do not separate "
                 "diagnosis")
    handles = [Line2D([], [], marker=MARKERS[i], color="none",
                      markerfacecolor=PALETTE["series"][i], markersize=7,
                      label=f"diagnosis = {i} "
                            f"(n={int((clean['diagnosis'] == i).sum()):,})")
               for i in (0, 1)]
    ax.legend(handles=handles, loc="upper right", title="Screen result")
    footer(fig, "Caption: PC1–PC2 keep about 32% of the variance and the two "
             "diagnosis groups overlap heavily. This is a description of "
             "spread, not a classifier and not evidence of clusters.", "Source: clean screening panel, 9,000 patients; "
                         "24 core columns standardised, blanks median-filled "
                         "descriptively. Colour and marker both encode "
                         f"diagnosis. Seed {SEED}.")
    vizlib.save_fig(fig, HERE / "partD_scores.png")
    plt.close(fig)

    rows = []
    for i in range(4):
        rows.append(f"| PC{i + 1} | {evr[i] * 100:.1f} | "
                    f"{loadings.loc[f'PC{i + 1}', 'top_columns']} | "
                    f"{NAMES[i + 1]} |")
    text = f"""# Part D — PCA loadings, the memo's claim, and the choice of k

## D2: the memo's third claim, reproduced and refuted

On the 31 numeric panel columns (9,000 cleaned rows, blanks median-filled
so no row is dropped), PCA with mean-centring only gives PC1 =
{sens['raw']['pc1_pct']:.3f}% of total variance, k = {sens['raw']['k_for_95pct']}
for 95%, and PC1's largest loading is `{sens['raw']['pc1_top_column']}` at
{sens['raw']['pc1_top_loading']:+.3f}. That column alone is
{100 * raw_var['income_household_pkr'] / raw_var.sum():.4f}% of the raw
total variance; the ratio of largest to smallest raw variance is about
{raw_var.max() / raw_var[raw_var > 0].min():.3g}
(`income_household_pkr` / `creatinine_mgdl`). Standardising the same 31
columns gives PC1/PC2/PC3 = {evr31[0] * 100:.2f}% / {evr31[1] * 100:.2f}% /
{evr31[2] * 100:.2f}%, with k = 15/20/23 for 80/90/95%, and PC1's largest
loadings {top31} — note `glucose_mgdl` and `glucose_mmol` voting twice for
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
{CORE24}. Standardised; blanks median-filled descriptively for this
unsupervised description and declared on every figure (Part E refits the
imputer inside cross-validation for prediction). Component signs are
flipped where needed so each largest loading is positive; an axis and its
negative are the same axis.

Scree, PC1–PC10 (% of variance): {", ".join(f"{v:.1f}" for v in evr[:10] * 100)}.
Cumulative PC1–PC5: {", ".join(f"{v:.1f}" for v in cum[:5] * 100)}.
k for 80/90/95% = {ks[0.80]}/{ks[0.90]}/{ks[0.95]} of 24. First differences
of the first six components (%): {", ".join(f"{v:.1f}" for v in -np.diff(evr[:7]) * 100)},
so the elbow is at k = 4.

**Chosen k = 4 (elbow rule), stated on `partD_scree.png`.** It keeps
{cum[3] * 100:.1f}% of the variance in four nameable components. The 95%
rule would give k = 19, keeping 95% but discarding only five of 24 columns
— not a reduction, and nineteen axes nobody can name. For description the
elbow is the better buy; Part E then measures which k a model wanted
(k = 4 already reaches about 98% of the full-model accuracy, and LDA does
it in one component).

| Component | % variance | Five largest loadings | Five-word name |
|---|---:|---|---|
""" + "\n".join(rows) + f"""

Four clinically coherent groups emerge although PCA was never told the
columns were related. PC1 is metabolic load — glucose, BMI, triglycerides
and HbA1c together — with `hdl_mgdl` loading the other way, so the name
accounts for the one column that disagrees rather than calling it simply
"the metabolic component" and ignoring the sign. PC2 groups vitamin D,
haemoglobin, platelets, ferritin and albumin (blood and nutrition
reserve); PC3 groups creatinine with liver enzymes; PC4 is blood pressure
and pulse. The PC1–PC2 score scatter (`partD_scores.png`) keeps only about
{(evr[0] + evr[1]) * 100:.0f}% of the variance and the diagnosis groups
overlap heavily: it must not be read as a classifier or as clusters.
"""
    (HERE / "partD_loadings.md").write_text(text)
    print("wrote partD_scree.png, partD_scores.png, partD_loadings.md")


if __name__ == "__main__":
    main()
