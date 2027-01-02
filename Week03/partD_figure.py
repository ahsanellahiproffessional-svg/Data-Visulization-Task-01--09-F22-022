"""
Part D - the 2x2 clinical review figure (300 dpi), plus an appendix
version produced WITHOUT the heart-rate exclusion (ethics clause).

Run:  python3 partD_figure.py
Inputs : data/vitals_10k.csv, data/ward_los_wide.csv
         (synthetic, generated for CDB601220)
Outputs: partD_figure.png, partD_appendix_no_exclusion.png,
         partD_output.txt (the cleaning log - Part E item 3)

Every data problem found is handled with a stated rule and count in
clean(); nothing is dropped silently and no row is deleted outright -
faulty VALUES are set to missing so each panel uses pairwise-complete
data and its n can be stated. Seed 42 declared; no subsampling is used
(the scatter plots all 10,000 points at low alpha).
"""
from __future__ import annotations

import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from vizlib import PALETTE, save_fig, style_defaults

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
SEED = 42
np.random.seed(SEED)
style_defaults()
C = PALETTE["series"]
C4 = PALETTE["series_4th"]
INK, SOFT = PALETTE["ink"], PALETTE["ink_soft"]

WARD_MAP = {
    "general medicine": "General Medicine",
    "gen medicine": "General Medicine",
    "cardiology": "Cardiology",
    "cardio": "Cardiology",
    "day surgery": "Day Surgery",
    "day-surgery": "Day Surgery",
    "icu": "ICU",
    "i.c.u": "ICU",
    "intensive care": "ICU",
}


def inspect(df: pd.DataFrame) -> None:
    """The brief's four diagnostic commands, kept for the record."""
    print(df.info())
    print(df.describe().T)
    print("\nward values:\n", df.ward.value_counts())
    print("\nadmit_date, first 20:", df.admit_date.head(20).tolist())


def clean(df: pd.DataFrame):
    """Return (cleaned df, log lines, facts dict). Rules, in order:

    1. ward: 12 spellings -> 4 wards (strip, lower, map). No rows lost.
    2. admit_date: three text formats parsed explicitly, day-first.
    3. bmi: sentinel 999 and 0 -> missing.
    4. heart_rate: >250 bpm and 0 bpm device faults -> missing.
    5. map_mmhg: derived from systolic/diastolic -> excluded from
       correlation panel (arithmetic, not a measurement).
    6. risk_score: a ratio (events/day) -> never averaged, excluded
       from the heatmap; the days-weighted rate is reported instead.
    7. los_days: extreme right tail retained, shown on a log scale,
       summarised by medians; flagged for source verification.
    8. spo2: bounded at the 100% ceiling, left-skewed - retained as
       recorded; no KDE is drawn across the boundary.
    9. systolic: bimodal - retained; the distribution panel is built
       to show the two populations rather than average them away.
    """
    log, facts = [], {}
    df = df.copy()
    facts["n_loaded"] = len(df)
    log.append(f"Rows loaded: {len(df):,} (patient_id unique: "
               f"{df.patient_id.is_unique}; explicit missing cells: "
               f"{int(df.isna().sum().sum())} - the missingness is "
               "encoded as sentinels, below).")

    # 1. ward spellings
    raw_wards = df.ward.nunique()
    df["ward_clean"] = (df.ward.str.strip().str.lower().map(WARD_MAP))
    assert df.ward_clean.nunique() == 4 and df.ward_clean.isna().sum() == 0
    log.append(f"Ward: {raw_wards} spellings conformed to 4 wards "
               f"({df.ward_clean.value_counts().to_dict()}); 0 rows lost.")

    # 2. dates - parse each format explicitly; never let pandas guess
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    counts = {}
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d/%m/%Y"):
        attempt = pd.to_datetime(df.admit_date, format=fmt, errors="coerce")
        counts[fmt] = int(attempt.notna().sum())
        parsed = parsed.fillna(attempt)
    df["admit_dt"] = parsed
    assert df.admit_dt.notna().all()
    log.append(f"admit_date: three formats parsed explicitly {counts} "
               f"(day-first for %d/%m/%Y); range "
               f"{df.admit_dt.min().date()} to {df.admit_dt.max().date()}; "
               "0 rows lost.")

    # 3. BMI sentinels
    bmi_before = df.bmi.mean()
    n_999 = int((df.bmi == 999).sum())
    n_bmi0 = int((df.bmi == 0).sum())
    df.loc[df.bmi.isin([0, 999]), "bmi"] = np.nan
    facts.update(bmi_before=bmi_before, bmi_after=df.bmi.mean(),
                 n_999=n_999, n_bmi0=n_bmi0)
    log.append(f"BMI: sentinel values set to missing - 999 x {n_999}, "
               f"0 x {n_bmi0} (total {n_999 + n_bmi0} values, rows kept). "
               f"Mean BMI moves {bmi_before:.2f} -> {df.bmi.mean():.2f} "
               "kg/m2; median is barely affected, which is how the "
               "sentinels hid.")

    # 4. Heart-rate device faults (the ethics-clause exclusion)
    hr_before = df.heart_rate.mean()
    n_high = int((df.heart_rate > 250).sum())
    n_hr0 = int((df.heart_rate == 0).sum())
    df["heart_rate_raw"] = df.heart_rate
    df.loc[(df.heart_rate > 250) | (df.heart_rate == 0), "heart_rate"] = np.nan
    facts.update(hr_before=hr_before, hr_after=df.heart_rate.mean(),
                 n_high=n_high, n_hr0=n_hr0,
                 hr_max_raw=int(df.heart_rate_raw.max()))
    log.append(f"Heart rate: readings above 250 bpm were removed as "
               f"device faults (n = {n_high}, range "
               f"{int(df.loc[df.heart_rate_raw > 250, 'heart_rate_raw'].min())}"
               f"-{facts['hr_max_raw']} bpm), plus {n_hr0} readings of "
               f"0 bpm. Mean heart rate moves {hr_before:.2f} -> "
               f"{df.heart_rate.mean():.2f} bpm. The figure was also "
               "produced without this exclusion; it is in the appendix "
               "(partD_appendix_no_exclusion.png).")

    # 5. Derived column
    map_diff = (df.map_mmhg - (df.systolic + 2 * df.diastolic) / 3).abs().max()
    log.append(f"map_mmhg excluded from the correlation panel: it is "
               f"computed as (systolic + 2 x diastolic)/3 (max abs "
               f"deviation {map_diff:.3f} mmHg, i.e. rounding), so its "
               "correlations are arithmetic, not findings.")

    # 6. Ratio column
    events_approx = float((df.risk_score * df.los_days).sum())
    days = float(df.los_days.sum())
    facts.update(risk_mean=df.risk_score.mean(),
                 risk_weighted=events_approx / days)
    log.append(f"risk_score is a ratio (events/day) and is never "
               f"averaged: the naive column mean is "
               f"{df.risk_score.mean():.2f}, while the days-weighted rate "
               f"is approx. {events_approx / days:.2f} events/day "
               "(numerator reconstructed from the rounded ratio, so "
               "approximate). Excluded from the heatmap.")

    # 7. Length of stay tail
    n_long = int((df.los_days > 30).sum())
    facts.update(n_long=n_long, los_mean=df.los_days.mean(),
                 los_mean_trim=df.loc[df.los_days <= 30, "los_days"].mean(),
                 los_median=df.los_days.median(),
                 los_max=df.los_days.max())
    log.append(f"Length of stay: {n_long} stays exceed 30 days (max "
               f"{df.los_days.max():.0f} days, with a gap between 24 and "
               "140 days). Retained - a long stay is not impossible - "
               "but flagged for source verification, shown on a log "
               f"scale and summarised by medians (overall median "
               f"{df.los_days.median():.2f} days; mean "
               f"{df.los_days.mean():.2f}, or "
               f"{facts['los_mean_trim']:.2f} without the {n_long}). "
               "Fliers are shown, not hidden with showfliers=False.")

    # 8/9. Bounded and bimodal measures - retained, plotted honestly
    log.append(f"SpO2 retained as recorded: integer %, median "
               f"{df.spo2.median():.0f}%, max {df.spo2.max()}% (physical "
               f"ceiling), skew {df.spo2.skew():.2f}. No KDE is drawn "
               "across the boundary (Part A, case 9).")
    log.append(f"Systolic BP retained: bimodal (modes ~122 and ~162 "
               f"mmHg; {(df.systolic >= 140).mean() * 100:.1f}% at or "
               "above 140 mmHg). Panel 1 uses declared 5 mmHg bins so "
               "both populations are visible.")
    log.append("Checked and retained without change: age (spikes at 18 "
               "and 97 suggest floor/top coding), glucose (floor near "
               "5.1 mmol/L), sex, readmitted_30d (binary; not put in a "
               "Pearson heatmap). No duplicate patient_id rows.")
    return df, log, facts


def ward_los_long() -> pd.DataFrame:
    """ward_los_wide.csv melted to long form - Seaborn wants one row
    per observation. Ragged padding blanks drop out of the melt."""
    wide = pd.read_csv(os.path.join(DATA, "ward_los_wide.csv"))
    wide = wide.rename(columns={"Icu": "ICU"})
    long = wide.melt(var_name="ward", value_name="los_days").dropna()
    return long


HEAT_COLS = ["age", "systolic", "diastolic", "heart_rate", "spo2", "bmi",
             "chol_mmol_l", "glucose_mmol_l", "log_los"]
HEAT_LABELS = ["Age", "Systolic", "Diastolic", "Heart rate", "SpO2", "BMI",
               "Cholesterol", "Glucose", "log LOS"]


def build_figure(df: pd.DataFrame, exclude_hr_faults: bool = True):
    """The 2x2 figure. exclude_hr_faults=False builds the appendix
    version (heart-rate faults retained in the correlation panel)."""
    d = df.copy()
    if not exclude_hr_faults:
        d["heart_rate"] = d["heart_rate_raw"]
    d["log_los"] = np.log1p(d.los_days)

    fig, ax = plt.subplots(2, 2, figsize=(12.6, 8.6))

    # Panel 1 - distribution: systolic, declared 5 mmHg bins
    a = ax[0, 0]
    edges = np.arange(90, 201, 5)
    counts, _ = np.histogram(d.systolic, bins=edges)
    colours = [C[0] if e < 140 else C[1] for e in edges[:-1]]
    a.bar(edges[:-1], counts, width=4.6, align="edge", color=colours)
    a.axvline(140, color=INK, ls="--", lw=1.2)
    a.text(141, counts.max() * 1.02, "140 mmHg", fontsize=8.5, color=SOFT)
    a.set_ylim(0, 1720)
    a.annotate("main population\nmode ~122", xy=(122, 1430),
               xytext=(92, 1560), fontsize=9,
               arrowprops={"arrowstyle": "->", "color": SOFT})
    a.annotate("second population\nmode ~162", xy=(162, 830),
               xytext=(168, 1240), fontsize=9,
               arrowprops={"arrowstyle": "->", "color": SOFT})
    a.set_xlabel("Systolic blood pressure (mmHg) - bin width 5 mmHg")
    a.set_ylabel("Patients")
    a.set_title(f"1. Two BP populations: "
                f"{(d.systolic >= 140).mean() * 100:.0f}% at/above "
                "140 mmHg", fontsize=11)

    # Panel 2 - LOS by ward: melted wide file, log scale, median order
    b = ax[0, 1]
    long = ward_los_long()
    order = (long.groupby("ward").los_days.median()
             .sort_values().index.tolist())
    palette = dict(zip(order, [C[0], C[2], C[1], C4]))
    sns.boxplot(data=long, x="ward", y="los_days", order=order,
                hue="ward", palette=palette, legend=False, ax=b,
                flierprops={"marker": ".", "markersize": 2.5,
                            "alpha": 0.35})
    b.set_yscale("log")
    b.set_ylim(0.008, 600)
    b.set_yticks([0.1, 1, 10, 100])
    b.yaxis.set_minor_locator(plt.NullLocator())
    b.get_yaxis().set_major_formatter(
        plt.ScalarFormatter())
    medians = long.groupby("ward").los_days.median()
    ns = long.groupby("ward").size()
    q3 = long.groupby("ward").los_days.quantile(0.75)
    for i, ward in enumerate(order):
        b.text(i, q3[ward] * 2.1,
               f"median {medians[ward]:.2f} d\nn = {ns[ward]:,}",
               ha="center", fontsize=8.5, fontweight="bold")
    b.set_xlabel("Ward (direct labels; sorted by median stay)")
    b.set_ylabel("Length of stay (days, log scale)")
    ratio = medians["ICU"] / medians["Day Surgery"]
    b.set_title(f"2. ICU median stay is {ratio:.0f}x Day Surgery "
                "(log scale, fliers shown)", fontsize=11)

    # Panel 3 - scatter: the pair the heatmap singles out. Systolic-
    # diastolic (r = 0.89) is two components of one measurement; the
    # strongest substantive pair is age-cholesterol.
    c = ax[1, 0]
    sub = d[["age", "chol_mmol_l"]].dropna()
    r = sub.age.corr(sub.chol_mmol_l)
    slope, intercept = np.polyfit(sub.age, sub.chol_mmol_l, 1)
    c.scatter(sub.age, sub.chol_mmol_l, s=7, alpha=0.06, color=C[0],
              edgecolors="none")
    xs = np.array([sub.age.min(), sub.age.max()])
    c.plot(xs, intercept + slope * xs, color=C[1], lw=2)
    c.annotate(f"r = {r:.2f}\n+{slope * 10:.2f} mmol/L per decade",
               xy=(0.04, 0.88), xycoords="axes fraction", fontsize=10,
               fontweight="bold")
    c.set_xlabel("Age (years)")
    c.set_ylabel("Total cholesterol (mmol/L)")
    c.set_title("3. Cholesterol rises with age "
                f"(all {len(sub):,} points, alpha = 0.06)", fontsize=11)

    # Panel 4 - correlation heatmap to the Lecture 6 rules
    e = ax[1, 1]
    corr = d[HEAT_COLS].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    annot = corr.map(lambda v: f"{v:.2f}".replace("-0.00", "0.00"))
    sns.heatmap(corr, mask=mask, cmap=PALETTE["diverging"], vmin=-1,
                vmax=1, center=0, annot=annot, fmt="",
                annot_kws={"size": 7.5}, square=True,
                xticklabels=HEAT_LABELS, yticklabels=HEAT_LABELS,
                cbar_kws={"label": "Pearson r"}, ax=e)
    e.tick_params(axis="x", rotation=35, labelsize=8.5)
    e.tick_params(axis="y", rotation=0, labelsize=8.5)
    e.set_title("4. Only BP components (0.89) and age-cholesterol "
                "(0.34)\ncorrelate; MAP excluded as derived", fontsize=11)

    for p in ax.flat:
        p.spines["top"].set_visible(False)
        p.spines["right"].set_visible(False)
    title = ("Clinical review: a hypertensive sub-population, ICU stays, "
             "and faults removed in the open")
    if not exclude_hr_faults:
        title = ("APPENDIX - same figure WITHOUT the heart-rate "
                 "exclusion (faults retained in panel 4)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13.5,
                 fontweight="bold", color=INK)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    return fig


def main():
    raw = pd.read_csv(os.path.join(DATA, "vitals_10k.csv"))
    df, log, facts = clean(raw)

    note = (f"Source: synthetic data generated for CDB601220 "
            f"(vitals_10k.csv, n = {facts['n_loaded']:,}; ward LOS from "
            "ward_los_wide.csv melted to long form). "
            f"Heart-rate faults removed: {facts['n_high']} readings "
            f">250 bpm + {facts['n_hr0']} at 0 bpm (mean "
            f"{facts['hr_before']:.2f} -> {facts['hr_after']:.2f} bpm); "
            f"BMI sentinels set missing: {facts['n_999']} x 999 + "
            f"{facts['n_bmi0']} x 0. No rows deleted; panels use "
            "pairwise-complete data. Panel 1 bin width 5 mmHg; panel 2 "
            "log scale, fliers shown (2 zero-day stays cannot appear "
            "on a log axis; they remain in n and medians); panel 3 "
            "alpha = 0.06, no "
            "subsample; panel 4 RdBu_r pinned -1..+1, upper triangle "
            "masked, MAP excluded (derived), log1p LOS. "
            "300 dpi. Seed 42 (no random step used).")
    fig = build_figure(df, exclude_hr_faults=True)
    out = save_fig(fig, os.path.join(ROOT, "partD_figure.png"),
                   textwrap.fill(note, 168))
    plt.close(fig)

    appendix_note = (
        "APPENDIX (ethics clause): identical figure with the "
        f"{facts['n_high'] + facts['n_hr0']} heart-rate device faults "
        "RETAINED in panel 4, so the effect of the exclusion can be "
        "inspected. BMI sentinels remain set to missing. Synthetic "
        "data generated for CDB601220.")
    fig = build_figure(df, exclude_hr_faults=False)
    out2 = save_fig(fig, os.path.join(
        ROOT, "partD_appendix_no_exclusion.png"),
        textwrap.fill(appendix_note, 168))
    plt.close(fig)

    text = ("Part D cleaning log (Part E item 3)\n"
            "===================================\n"
            + "\n".join(f"- {line}" for line in log)
            + f"\n\nwrote {os.path.basename(out)} and "
              f"{os.path.basename(out2)} (300 dpi, bbox_inches='tight', "
              "saved before any show).")
    print(text)
    with open(os.path.join(ROOT, "partD_output.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
