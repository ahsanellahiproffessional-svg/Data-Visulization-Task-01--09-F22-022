"""Week 8 Part F (bonus, F3) - the leak as a curve.

honest_vs_leaked() at n = 100, 200, 400, 800, 1,600, 3,200 and 9,000 for
the randomised questionnaire_arm (no signal) and for diagnosis (real
signal), same configuration as Part E3: 31 numeric columns median-filled
from the clean panel, 496 pairwise products, SelectKBest k=10, logistic
regression.  Subsamples are nested draws from one seed-42 permutation;
each point averages StratifiedKFold(5, shuffle=True) over seeds 0-4.
Writes partF_leak_curve.png and partF_bonus.md.  Seed: 42.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
NS = [100, 200, 400, 800, 1600, 3200, 9000]


def footer(fig, caption_text: str, source_text: str) -> None:
    """Decision caption above the source note, both wrapped, no overlap."""
    wrapped = textwrap.fill(caption_text, width=112)
    fig.text(0.01, -0.02, wrapped, fontsize=8.5, style="italic",
             color=PALETTE["ink"], ha="left", va="top")
    n_lines = wrapped.count("\n") + 1
    fig.text(0.01, -0.02 - 0.028 * n_lines, textwrap.fill(source_text, width=128),
             fontsize=7, color=PALETTE["ink_soft"], ha="left", va="top")


def main() -> None:
    rng = np.random.default_rng(SEED)
    vizlib.style_defaults()
    clean = pd.read_csv(HERE / "clean" / "screening_panel.csv")
    assert len(clean) == 9000
    X = clean[COLS31].fillna(clean[COLS31].median()).values
    order = rng.permutation(len(clean))

    rows = []
    for target in ["questionnaire_arm", "diagnosis"]:
        y = clean[target].values
        for n in NS:
            idx = order[:n]
            result = edalib.honest_vs_leaked(X[idx], y[idx], k=10,
                                             seeds=range(5))
            rows.append({"target": target, "n": n, **result})
            print(target, n, result)
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "partF_leak_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    styles = {"questionnaire_arm": (PALETTE["series"][0], MARKERS[0],
                                     "questionnaire arm (randomised, no signal)"),
              "diagnosis": (PALETTE["series"][1], MARKERS[1],
                            "diagnosis (real signal)")}
    for target, (colour, marker, label) in styles.items():
        sub = table[table["target"] == target]
        ax.plot(sub["n"], sub["honest_mean"], color=colour, marker=marker,
                lw=2.2, label=f"{label} — honest")
        ax.plot(sub["n"], sub["leaked_mean"], color=colour, marker=marker,
                lw=2.2, ls="--", markerfacecolor="none",
                label=f"{label} — leaked")
        ax.fill_between(sub["n"], sub["honest_mean"], sub["leaked_mean"],
                        color=colour, alpha=0.16)
    ax.set_xscale("log")
    ax.set_xticks(NS, [f"{n:,}" for n in NS])
    ax.set_xlabel("patients in the analysis (log scale)")
    ax.set_ylabel("cross-validated accuracy")
    ax.set_title("The leak collapses with n where there is no signal — "
                 "and was never large where there is")
    ax.legend(loc="center right", fontsize=8.5)
    footer(fig, "Decision: never read a small-study accuracy without asking "
             "where feature selection was fitted. Shaded bands are the "
             "leak gap for each target.", "Source: clean screening panel; 31 columns, 496 "
                         "interactions, SelectKBest k=10; nested seed-42 "
                         "subsamples; each point averages CV seeds 0-4. "
                         "Solid = honest pipeline, dashed = selection on "
                         "all rows first. Seed 42.")
    vizlib.save_fig(fig, HERE / "partF_leak_curve.png")
    plt.close(fig)

    def cell(target, n, key):
        return float(table[(table["target"] == target)
                           & (table["n"] == n)][key].iloc[0])

    lines = ["| target | n | chance | honest | leaked | gap |",
             "|---|---:|---:|---:|---:|---:|"]
    for _, r in table.iterrows():
        lines.append(f"| {r['target']} | {int(r['n']):,} | {r['chance']:.4f} "
                     f"| {r['honest_mean']:.4f} | {r['leaked_mean']:.4f} "
                     f"| {r['gap']:+.4f} |")
    text = f"""# Part F (bonus, F3) — the leak, as a curve

Configuration identical to Part E3 (31 numeric columns median-filled from
the clean panel, expanded to 496 pairwise products, `SelectKBest(k=10)`,
logistic regression), run at n = 100, 200, 400, 800, 1,600, 3,200 and
9,000 for both targets. Subsamples are nested draws from one seed-{SEED}
permutation of the 9,000 clean patients; each point averages
`StratifiedKFold(5, shuffle=True)` over seeds 0–4. The figure is
`partF_leak_curve.png`; the numbers are in `partF_leak_curve.csv`.

""" + "\n".join(lines) + f"""

For the randomised `questionnaire_arm` there is no signal at any n, so the
honest curve sits at chance (about {cell('questionnaire_arm', 9000, 'honest_mean'):.3f}
at n = 9,000 against a majority rate of
{cell('questionnaire_arm', 9000, 'chance'):.3f}) while the leaked curve
starts far above it — gap {cell('questionnaire_arm', 100, 'gap'):+.3f} at
n = 100 and {cell('questionnaire_arm', 200, 'gap'):+.3f} at n = 200 — and
collapses toward it as n grows, reaching
{cell('questionnaire_arm', 9000, 'gap'):+.3f} at n = 9,000: smaller, but
not zero. The mechanism is selection overfitting noise: the best 10 of 496
accidental correlations are extreme when each correlation is estimated
from few rows, and they shrink toward their true value of zero as the
rows accumulate, leaving the selector less and less to exploit. For
`diagnosis`, where the panel carries real signal, the honest curve is
already far above its majority baseline at every n and the gap was never
large ({cell('diagnosis', 200, 'gap'):+.3f} at n = 200,
{cell('diagnosis', 9000, 'gap'):+.3f} at n = 9,000), because the selected
features are mostly genuinely predictive in every fold, so seeing the
test labels during selection adds little. Together the two curves say
that a published accuracy from a small study is uninterpretable without
knowing where every learned step was fitted: at small n, leakage alone
can manufacture a publishable-looking effect from pure noise, and it does
so most powerfully exactly where the sample is too small to check it —
while a large honest gap over baseline, sustained as n grows, is what
real signal looks like.
"""
    (HERE / "partF_bonus.md").write_text(text)
    print("wrote partF_leak_curve.png, partF_leak_curve.csv, partF_bonus.md")


if __name__ == "__main__":
    main()
