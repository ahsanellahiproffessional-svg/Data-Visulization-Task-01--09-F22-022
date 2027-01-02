"""Week 8 Part C - four EDA figures, four different questions.

1 distribution, 2 relationship (the reversal, drawn), 3 correlation
structure, 4 normalised map.  Every figure carries its finding in the
title, a decision caption, declared parameters (rows, fills, bins, breaks)
and a source note; all are exported at 300 dpi via vizlib.save_fig.
Identity is never by colour alone: the three urbanicity groups use three
distinct Okabe-Ito colours AND three marker shapes AND direct labels.
Seed: 42.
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
import geolib
import vizlib
from vizlib import PALETTE, MARKERS

SEED = 42
HERE = Path(__file__).resolve().parent
CORE24 = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg",
          "pulse_bpm", "glucose_mgdl", "hba1c_pct", "chol_total_mgdl",
          "hdl_mgdl", "trig_mgdl", "creatinine_mgdl", "hb_gdl", "wbc_k",
          "platelets_k", "alt_u", "ast_u", "tsh_miu", "crp_mgl", "vitd_ngml",
          "ferritin_ngml", "albumin_gdl", "sodium_mmol", "potassium_mmol"]
GROUPS = ["Urban", "Peri-urban", "Rural"]  # fixed order, colour and marker


def find_data_dir() -> Path:
    candidates = []
    if os.environ.get("WEEK8_DATA_DIR"):
        candidates.append(Path(os.environ["WEEK8_DATA_DIR"]))
    candidates += [HERE / "data", HERE.parent / "data", Path.cwd() / "data"]
    for cand in candidates:
        if (cand / "regions.geojson").exists():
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
    district = pd.read_csv(HERE / "clean" / "district_health.csv")
    assert len(clean) == 9000
    print("palette CVD check (three group colours):")
    vizlib.cvd_report(PALETTE["series"], "deutan")
    for i in range(3):
        for j in range(i + 1, 3):
            print(f"  {PALETTE['series'][i]} vs {PALETTE['series'][j]}: "
                  f"deutan delta-E "
                  f"{vizlib.delta_e(vizlib.simulate_cvd([PALETTE['series'][i]], 'deutan')[0], vizlib.simulate_cvd([PALETTE['series'][j]], 'deutan')[0]):.1f}")

    # ------------------------------------------------ 1: distribution
    crp = clean["crp_mgl"].dropna()
    fences = edalib.outlier_fences(crp)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.2),
                                   gridspec_kw={"height_ratios": [3, 1]})
    bins_wide = np.arange(0, 45, 2.0)
    bins_narrow = np.arange(0, 45, 0.5)
    ax1.hist(crp, bins=bins_wide, color=PALETTE["series"][0], alpha=0.75,
             label="2.0 mg/L bins (bars)")
    counts, edges = np.histogram(crp, bins=bins_narrow)
    ax1.step(edges[:-1], counts * 4, where="post", color=PALETTE["series"][1],
             lw=1.6, label="0.5 mg/L bins (step, scaled ×4 to same area)")
    ax1.axvline(crp.median(), color=PALETTE["ink"], lw=1.6, ls="--",
                label=f"median {crp.median():.2f} mg/L")
    ax1.axvline(crp.mean(), color=PALETTE["series"][2], lw=1.6, ls=":",
                label=f"mean {crp.mean():.2f} mg/L (pulled by the tail)")
    ax1.set_xlabel("C-reactive protein (mg/L)")
    ax1.set_ylabel("patients per 2.0 mg/L bin")
    ax1.set_title("CRP is strongly right-skewed: quote the median, not the mean")
    ax1.legend(loc="upper right")
    ax1.annotate(f"skew {crp.skew():.2f}; IQR fence flags "
                 f"{fences['iqr_flagged']} rows, z rule {fences['z_flagged']}, "
                 f"agree {fences['both']}",
                 xy=(0.98, 0.62), xycoords="axes fraction", ha="right",
                 fontsize=8.5, color=PALETTE["ink_soft"])
    ax2.boxplot(crp, vert=False, patch_artist=True,
                boxprops={"facecolor": PALETTE["series"][0], "alpha": 0.35},
                medianprops={"color": PALETTE["ink"], "lw": 1.6},
                flierprops={"marker": "o", "markersize": 2.5,
                            "markerfacecolor": PALETTE["series"][1],
                            "markeredgecolor": "none"})
    ax2.set_xlabel("C-reactive protein (mg/L) — same scale; the box hides "
                   "the shape the histogram shows")
    ax2.set_yticks([])
    footer(fig, "Decision: report CRP as median + IQR. The histogram hides "
                 "its bin width, so both widths are drawn; the box plot "
                 "hides everything except quartiles and fliers.", f"Source: clean screening panel, n={len(crp):,} "
                         f"patients with CRP measured; no fill. Seed {SEED}.")
    vizlib.save_fig(fig, HERE / "partC_1.png")
    plt.close(fig)
    print(f"fig1 CRP fences: {fences}")

    # ------------------------------------------------ 2: the reversal
    d = clean.dropna(subset=["activity_score", "chol_total_mgdl"])
    pw = edalib.pooled_vs_within(clean, "activity_score", "chol_total_mgdl",
                                 "urban_rural")
    print(pw["groups"].to_string(index=False))
    print(f"pooled r={pw['pooled_r']:+.4f} within={pw['within_r_weighted']:+.4f} "
          f"reversal={pw['reversal']} n={pw['n']}")
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    for i, group in enumerate(GROUPS):
        sub = d[d["urban_rural"] == group]
        ax.scatter(sub["activity_score"], sub["chol_total_mgdl"], s=7,
                   color=PALETTE["series"][i], marker=MARKERS[i], alpha=0.35,
                   linewidths=0, label=f"{group} (n={len(sub):,})")
        slope, intercept = np.polyfit(sub["activity_score"],
                                      sub["chol_total_mgdl"], 1)
        xs = np.array([sub["activity_score"].min(), sub["activity_score"].max()])
        ax.plot(xs, intercept + slope * xs, color=PALETTE["series"][i], lw=2.4)
        r = sub["activity_score"].corr(sub["chol_total_mgdl"])
        ax.annotate(f"{group}: r = {r:+.2f}",
                    xy=(xs[1], intercept + slope * xs[1]),
                    xytext=(4, 6), textcoords="offset points", fontsize=9,
                    fontweight="bold", color=PALETTE["series"][i])
    slope, intercept = np.polyfit(d["activity_score"], d["chol_total_mgdl"], 1)
    xs = np.array([d["activity_score"].min(), d["activity_score"].max()])
    ax.plot(xs, intercept + slope * xs, color=PALETTE["ink"], lw=2.6, ls="--")
    ax.annotate(f"Pooled (all groups): r = {pw['pooled_r']:+.2f}",
                xy=(xs[1], intercept + slope * xs[1]), xytext=(-150, 10),
                textcoords="offset points", fontsize=9.5, fontweight="bold",
                color=PALETTE["ink"])
    ax.set_xlabel("Physical-activity score (0–100, self-reported)")
    ax.set_ylabel("Total cholesterol (mg/dL)")
    ax.set_title("Activity and cholesterol: positive pooled, negative in "
                 "every group")
    handles = [Line2D([], [], marker=MARKERS[i], color="none",
                      markerfacecolor=PALETTE["series"][i], markersize=7,
                      label=f"{g} — colour, marker and label")
               for i, g in enumerate(GROUPS)]
    handles.append(Line2D([], [], color=PALETTE["ink"], lw=2.4, ls="--",
                          label="Pooled fit (the memo's number)"))
    ax.legend(handles=handles, loc="upper left", title="Urbanicity group")
    footer(fig, "Decision: do not rewrite the exercise leaflet. The pooled "
                 "+0.25 measures urbanicity, which shifts both variables; "
                 "within Urban, Peri-urban and Rural patients the "
                 "relationship is about −0.74 in each group.", f"Source: clean screening panel; n={len(d):,} of "
                         f"9,000 patients with activity_score recorded "
                         f"(430 blank, declared). No fill. Seed {SEED}.")
    vizlib.save_fig(fig, HERE / "partC_2.png")
    plt.close(fig)

    # ------------------------------------------------ 3: correlation structure
    corr = clean[CORE24].corr()  # pairwise, un-imputed
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    shown = np.where(mask, corr.values, np.nan)
    fig, ax = plt.subplots(figsize=(10.5, 8.6))
    image = ax.imshow(shown, cmap=PALETTE["diverging"], vmin=-1, vmax=1)
    ax.set_xticks(range(len(CORE24)), CORE24, rotation=90, ha="center",
                  fontsize=7.5)
    ax.set_yticks(range(len(CORE24)), CORE24, fontsize=7.5)
    ax.grid(False)
    for i in range(len(CORE24)):
        for j in range(len(CORE24)):
            if mask[i, j] and abs(corr.values[i, j]) >= 0.50:
                ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center",
                        va="center", fontsize=6.5,
                        color="white" if abs(corr.values[i, j]) > 0.72
                        else PALETTE["ink"])
    bar = fig.colorbar(image, ax=ax, shrink=0.85)
    bar.set_label("Pearson r (pairwise, un-imputed)")
    ax.set_title("Only two core pairs exceed |r| = 0.90 — and neither is a "
                 "derived twin")
    footer(fig, "Decision: derived columns (glucose_mmol, ldl_calc_mgdl, "
                 "egfr) are excluded, so no measurement votes twice. "
                 "Upper triangle only, labels only where |r| ≥ 0.50: "
                 "576 cells is more channel than one figure should spend. "
                 "Un-imputed, so r(glucose, HbA1c) = +0.91, not the "
                 "median-filled +0.76.", "Source: clean screening panel, 9,000 patients; "
                         "24 core measured columns; pairwise-complete "
                         "correlations, no fill. Seed 42.")
    vizlib.save_fig(fig, HERE / "partC_3.png")
    plt.close(fig)
    pairs = [(CORE24[i], CORE24[j], round(float(corr.values[i, j]), 4))
             for i in range(len(CORE24)) for j in range(i + 1, len(CORE24))
             if abs(corr.values[i, j]) > 0.80]
    print(f"fig3 core pairs |r|>0.80: {pairs}")

    # ------------------------------------------------ 4: normalised map
    district = district.copy()
    district["positive_rate_pct"] = (100 * district["diagnosed"]
                                     / district["screened"])
    pooled_rate = 100 * district["diagnosed"].sum() / district["screened"].sum()
    top_count = district.nlargest(3, "diagnosed")
    top_rate = district.nlargest(3, "positive_rate_pct")
    print(f"map pooled rate {pooled_rate:.2f}%, range "
          f"{district['positive_rate_pct'].min():.2f}-"
          f"{district['positive_rate_pct'].max():.2f}; top count "
          f"{list(top_count['code'])}; top rate {list(top_rate['code'])}; "
          f"r(diagnosed,population)="
          f"{district['diagnosed'].corr(district['population']):+.4f}, "
          f"r(rate,population)="
          f"{district['positive_rate_pct'].corr(district['population']):+.4f}")
    feats = geolib.read_geojson(find_data_dir() / "regions.geojson")
    values = dict(zip(district["code"], district["positive_rate_pct"]))
    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    edges = geolib.choropleth(
        ax, feats, values, scheme="natural", k=5,
        cmap=PALETTE["sequential"],
        legend_title="Positive screens per 100\npeople screened (%)",
        fmt="{:.1f}")
    name_by_code = dict(zip(district["code"], district["district"]))
    for _, row in top_rate.iterrows():
        feat = next(f for f in feats if f["code"] == row["code"])
        x, y = geolib.representative_point(feat["ring"])
        ex, ey = geolib.equal_area_xy([x], [y],
                                      lat_ts=float(np.mean(
                                          [p[1] for f in feats
                                           for p in f["ring"]])))
        ax.annotate(f"{row['code']} {row['district']}\n"
                    f"{row['positive_rate_pct']:.1f}%",
                    xy=(ex[0], ey[0]), fontsize=8,
                    fontweight="bold", ha="center", va="center",
                    color=PALETTE["ink"],
                    bbox={"boxstyle": "round,pad=0.25", "facecolor": "white",
                          "alpha": 0.85, "edgecolor": "none"})
    ax.set_title("Site clinics by positive rate per person screened, "
                 "not by count")
    footer(fig, "Decision: recommend the rate districts "
                 + ", ".join(f"{r['code']} {r['district']}"
                             for _, r in top_rate.iterrows())
                 + ". A count map would instead send clinics to "
                 + ", ".join(f"{r['code']} {r['district']}"
                             for _, r in top_count.iterrows())
                 + " — the two top-three lists share no district, because "
                   "diagnosed counts track population (r = +0.98) while "
                   "the rate does not (r = −0.06).", f"Source: clean district register, 24 districts; "
                         f"denominator is people screened in each district "
                         f"(programme totals: {district['screened'].sum():,} "
                         f"screened, {district['diagnosed'].sum():,} "
                         f"diagnosed; pooled rate {pooled_rate:.2f}%). "
                         f"Jenks breaks printed in legend: "
                         f"{[round(e, 1) for e in edges]}. Equal-area "
                         f"projection. Seed {SEED}.")
    vizlib.save_fig(fig, HERE / "partC_4.png")
    plt.close(fig)

    # prevalence by filed age band, for the notes (comparison figure data)
    prev = (clean.groupby("age_band")["diagnosis"]
            .agg(n="size", positives="sum", prevalence="mean")
            .reindex(["18-29", "30-44", "45-59", "60+"]))
    print(prev.to_string())
    notes = f"""# Part C notes — captions, parameters and the numbers behind the figures

Palette: Okabe-Ito series {PALETTE['series']} (checked with
`vizlib.cvd_report` for deuteranopia in the script output); the three
urbanicity groups also carry different marker shapes and direct labels, so
identity is never by colour alone and no two categories share a colour.
All figures are 300 dpi, use `ax` methods, have no second y-axis, no
rainbow colormap, and carry a source note with n and exclusions.

- **partC_1.png (distribution).** CRP, n = {len(crp):,}, no fill. Both bin
  widths drawn because a histogram hides its bin width; box plot beneath
  because it hides everything except quartiles. Skew {crp.skew():.2f};
  IQR fence flags {fences['iqr_flagged']}, z rule {fences['z_flagged']},
  both {fences['both']}, IQR-only {fences['iqr_only']}, z-only
  {fences['z_only']}. Quote median + IQR.
- **partC_2.png (relationship / reversal).** Activity vs cholesterol,
  n = {len(d):,} of 9,000 (430 activity blanks declared on the figure).
  Pooled r = {pw['pooled_r']:+.4f}; within-group r: """ + ", ".join(
        f"{r['urban_rural']} {r['r']:+.4f} (n={int(r['n']):,})"
        for _, r in pw["groups"].iterrows()) + f"""; n-weighted within
  r = {pw['within_r_weighted']:+.4f}; reversal = {pw['reversal']}. Group
  means on the plotted rows: """ + "; ".join(
        f"{g} activity {d[d['urban_rural'] == g]['activity_score'].mean():.1f}, "
        f"cholesterol {d[d['urban_rural'] == g]['chol_total_mgdl'].mean():.1f} mg/dL"
        for g in GROUPS) + f""". (The brief's table gives Rural cholesterol
  as 153.9 mg/dL; that is the mean over all 2,986 Rural patients, whereas
  the plotted activity-present Rural subset of 2,846 has mean 154.2 mg/dL.
  The figure labels the plotted subset.) Calibration in this file:
  r(diagnosis, meds_dispensed) = {clean['diagnosis'].corr(clean['meds_dispensed']):+.4f}
  (the after-outcome column; they disagree on
  {int((clean['diagnosis'] != clean['meds_dispensed']).sum())} of 9,000 rows)
  against r(diagnosis, questionnaire_arm) =
  {clean['diagnosis'].corr(clean['questionnaire_arm']):+.4f} (randomised).
- **partC_3.png (correlation structure).** 24 core measured columns,
  pairwise-complete and un-imputed; derived `glucose_mmol`,
  `ldl_calc_mgdl` and `egfr` excluded so no measurement is counted twice.
  Core pairs above |r| = 0.80: {pairs}. On all 31 numeric columns the
  pairs above 0.95 are glucose_mgdl/glucose_mmol (r ≈ 1.000, one
  measurement in two units) and chol_total_mgdl/ldl_calc_mgdl
  (r = +0.9655, Friedewald) — derived against parent, not two instruments
  agreeing. r(sbp, dbp) = {corr.loc['sbp_mmhg', 'dbp_mmhg']:+.4f};
  r(glucose, HbA1c) = {corr.loc['glucose_mgdl', 'hba1c_pct']:+.4f}
  un-imputed (median-filling HbA1c would report about +0.76 instead).
- **partC_4.png (map).** Denominator named in words: positive screens per
  100 people screened in each district. Pooled rate {pooled_rate:.2f}%
  (diagnosed ÷ screened over 24 districts — not the mean of the 24 rates,
  which is {district['positive_rate_pct'].mean():.2f}%); district range
  {district['positive_rate_pct'].min():.2f}–{district['positive_rate_pct'].max():.2f}%.
  Jenks class breaks are printed in the legend. Top three by count:
  {", ".join(top_count['code'])}; top three by rate:
  {", ".join(top_rate['code'])}; overlap 0 districts.
  r(diagnosed, population) =
  {district['diagnosed'].corr(district['population']):+.4f};
  r(positive rate, population) =
  {district['positive_rate_pct'].corr(district['population']):+.4f}.

Prevalence of `diagnosis` by filed `age_band` (clean 9,000 patients;
the band disagreements flagged in Part A are retained as filed here):

| age_band | n | positives | prevalence |
|---|---:|---:|---:|
""" + "\n".join(f"| {i} | {int(r['n']):,} | {int(r['positives']):,} | "
                f"{r['prevalence']:.4f} |" for i, r in prev.iterrows()) + "\n"
    (HERE / "partC_notes.md").write_text(notes)
    print("wrote partC_1.png .. partC_4.png and partC_notes.md")


if __name__ == "__main__":
    main()
