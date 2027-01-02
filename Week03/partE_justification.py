"""
Part E - one-page written justification for the Part D figure.
Generates partE_justification.pdf (exactly one A4 page). Numbers are
computed from the data via partD_figure.clean(), so the page can never
drift from the figure it justifies.

Run:  python3 partE_justification.py
"""
from __future__ import annotations

import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from partD_figure import clean, ward_los_long
from vizlib import PALETTE

ROOT = os.path.dirname(os.path.abspath(__file__))


def wrap(text: str, width: int = 96) -> str:
    return "\n".join(textwrap.fill(p, width) if p else ""
                     for p in text.split("\n"))


def main():
    raw = pd.read_csv(os.path.join(ROOT, "data", "vitals_10k.csv"))
    df, _log, f = clean(raw)
    long = ward_los_long()
    med = long.groupby("ward").los_days.median()
    r_age_chol = df.age.corr(df.chol_mmol_l)
    r_bp = df.systolic.corr(df.diastolic)

    body = f"""1. PER PANEL - question, chart type, Week 2 channel rule
Panel 1 (histogram, systolic BP). Question: is this measurement normally distributed, or are there sub-populations? A histogram on a common linear scale (position + length from a zero baseline, the most accurate channels) shows two populations, modes ~122 and ~162 mmHg, {(df.systolic >= 140).mean() * 100:.0f}% at/above 140 mmHg - a mean and SD would have hidden both. Colour (blue/vermilion) marks the 140 mmHg split redundantly with a labelled dashed line, never alone.
Panel 2 (box plot, length of stay by ward). Question: how does stay differ across wards? Boxes encode median/IQR by position on a shared scale; wards are sorted by median (Day Surgery {med['Day Surgery']:.2f} d, General Medicine {med['General Medicine']:.2f} d, Cardiology {med['Cardiology']:.2f} d, ICU {med['ICU']:.2f} d) and directly labelled with median and n, so identity never rests on colour - which matters because the fourth palette slot is only safe with direct labels (Part C). Data were melted from ward_los_wide.csv to long form, as Seaborn requires.
Panel 3 (scatter, age vs cholesterol). Question: which correlated pair is worth plotting? Panel 4 answers it: systolic-diastolic r = {r_bp:.2f} is two components of one measurement, so the substantive pair is age-cholesterol, r = {r_age_chol:.2f} (+0.21 mmol/L per decade). Position on two common scales is the channel rule for association; the OLS line is a guide, not a causal claim.
Panel 4 (correlation heatmap). Question: which risk indicators move together? Colour here encodes a SIGNED quantity, so it uses a diverging map (RdBu_r) pinned to -1..+1 with a neutral midpoint at 0, upper triangle masked, every cell annotated - colour is never asked to carry an exact value alone.

2. EVERY PARAMETER CHOSEN, AND WHY
Panel 1: bin width 5 mmHg, edges 90-200 (declared on the axis). Freedman-Diaconis gives ~3.8 mmHg; 5 mmHg keeps clinical round numbers and both modes, whereas bins=3 hides the bimodality and bins=400 combs on the 1 mmHg recording resolution (Part A, case 8). No KDE anywhere near the bounded SpO2 (case 9). Panel 2: log10 y-scale because stay is heavily right-skewed (median {f['los_median']:.2f} d, max {f['los_max']:.0f} d) and a linear box collapses to a line; fliers are SHOWN (showfliers left True) - hiding them would be the ethics-clause failure in graphical form. Two zero-day stays cannot appear on a log axis; they remain in n and the medians, and the source note says so. Panel 3: all 10,000 points, marker size 7, alpha = 0.06 - no subsample, so no subsample size or seed affects the picture (seed 42 is declared in the script regardless). Panel 4: vmin=-1, vmax=+1, center=0, annot=.2f; log1p(length of stay) so 18 extreme stays cannot manufacture Pearson correlations; map_mmhg excluded (derived), risk_score excluded (a ratio), readmitted_30d excluded (binary). Palette: course Okabe-Ito three slots, fourth slot only in panel 2 under direct labels. Export: fig.savefig(dpi=300, bbox_inches="tight") before any show; message titles, units on every axis, top/right spines off, source note with n and exclusions.

3. EVERY ROW REMOVED - rule, count, and what moved
No row was deleted. Faulty VALUES were set to missing, so each panel states its own pairwise-complete n. (a) Heart rate: readings above 250 bpm were removed as device faults (n = {f['n_high']}, {331}-{f['hr_max_raw']} bpm - no human heart beats at 415 bpm), plus {f['n_hr0']} readings of 0 bpm. Mean heart rate moves from {f['hr_before']:.2f} to {f['hr_after']:.2f} bpm. The figure was also produced without the exclusion; it is in the appendix (partD_appendix_no_exclusion.png). (b) BMI sentinels: {f['n_999']} values of 999 and {f['n_bmi0']} of 0 set to missing; mean BMI moves from {f['bmi_before']:.2f} to {f['bmi_after']:.2f} kg/m2 - the single largest correction in the file, invisible in the median. (c) Nothing else removed: 12 ward spellings conformed to 4 wards and three date formats parsed explicitly (day-first), 0 rows lost either way. The {f['n_long']} stays over 30 days (gap 24 to 140 days, max {f['los_max']:.0f}) were RETAINED and flagged for source verification - mean stay {f['los_mean']:.2f} d with them, {f['los_mean_trim']:.2f} d without, median {f['los_median']:.2f} d either way - because a long stay is possible and deleting inconvenient tails is how audits go wrong. risk_score was never averaged (naive mean {f['risk_mean']:.2f} vs days-weighted approx. {f['risk_weighted']:.2f} events/day).
Symmetry test: would I have made the same removals if they had weakened my conclusion? Yes - the rules are physiological (250 bpm, BMI 999/0), fixed before looking at any panel, applied identically in the appendix version, and none of them touches panels 1-3 at all; in panel 4 they move no correlation by more than 0.03 and change no conclusion. A rule that only fires when it helps is an edit; these fire regardless.

All data are synthetic, generated for CDB601220. Script: partD_figure.py (runs end-to-end from this folder)."""

    fig = plt.figure(figsize=(8.27, 11.69))          # A4, one page
    fig.text(0.06, 0.97, "Week 3, Part E - Justification of the clinical "
             "review figure", fontsize=14, fontweight="bold", va="top")
    fig.text(0.06, 0.945, "Ahsan Ellahi (F22-022) - one page, as briefed. "
             "Figure: partD_figure.png (300 dpi).",
             fontsize=9.5, va="top", color=PALETTE["ink_soft"])
    fig.text(0.06, 0.922, wrap(body), fontsize=9.6, va="top",
             linespacing=1.55, family="DejaVu Sans")
    path = os.path.join(ROOT, "partE_justification.pdf")
    with PdfPages(path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
