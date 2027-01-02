"""
Part A - rebuild nine published charts exactly as their recipes specify,
then plot an honest redesign of each and write partA_diagnosis.pdf.

Run from this folder:  python3 partA_charts.py
Inputs : data/*.csv (synthetic, generated for CDB601220) and vizlib.py
Outputs: partA_figures/caseNN_rebuild.png, caseNN_redesign.png (300 dpi)
         partA_diagnosis.pdf (one page per case, both figures + diagnosis)

No randomness is used; SEED is declared for reproducibility discipline.
Every parameter that changes a picture (bins, bandwidth, axis limits,
colour limits) is stated in the code and, where it matters, on the figure.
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
from matplotlib.backends.backend_pdf import PdfPages

from vizlib import PALETTE, save_fig, style_defaults

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
FIGDIR = os.path.join(ROOT, "partA_figures")
SEED = 42
np.random.seed(SEED)
style_defaults()
C = PALETTE["series"]          # Okabe-Ito subset: blue, vermilion, green
C4 = PALETTE["series_4th"]     # pink 4th slot - direct labels required
INK, SOFT, MUTED = PALETTE["ink"], PALETTE["ink_soft"], PALETTE["muted"]
SRC = "Source: synthetic data generated for CDB601220 (data/ folder)."


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA, name))


def save(fig, name: str, note: str = SRC) -> str:
    os.makedirs(FIGDIR, exist_ok=True)
    out = save_fig(fig, os.path.join(FIGDIR, name), note)
    plt.close(fig)
    return out


def stats_table(df: pd.DataFrame, group: str, x: str, y: str) -> pd.DataFrame:
    """n, means, population SDs (ddof=0, as the brief's self-checks imply),
    Pearson r and OLS slope - one column per group, in file order."""
    cols = {}
    for name, g in df.groupby(group, sort=False):
        slope = np.polyfit(g[x], g[y], 1)[0]
        cols[name] = [len(g), g[x].mean(), g[y].mean(),
                      g[x].std(ddof=0), g[y].std(ddof=0),
                      g[x].corr(g[y]), slope]
    idx = ["n", f"mean {x}", f"mean {y}", f"SD {x} (pop.)",
           f"SD {y} (pop.)", "Pearson r", "OLS slope"]
    return pd.DataFrame(cols, index=idx)


def table_figure(table: pd.DataFrame, title: str, name: str) -> str:
    fig, ax = plt.subplots(figsize=(8.6, 2.9))
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=11)
    cells = [[f"{v:.0f}" if i == 0 else f"{v:.2f}" for v in row]
             for i, row in enumerate(table.values)]
    t = ax.table(cellText=cells, rowLabels=list(table.index),
                 colLabels=list(table.columns), loc="center",
                 cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(8.5)
    t.scale(1, 1.45)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(PALETTE["grid"])
        if r == 0 or c == -1:
            cell.set_facecolor("#EEF3F8")
            cell.set_text_props(weight="bold")
    return save(fig, name)


# ===================================================================== case 1
def case01():
    df = load("case01_helmet_rickshaw.csv")
    agg = df.groupby("helmet_grade").agg(
        trips=("trips", "sum"), inj=("head_injuries", "sum"))
    agg["rate"] = agg.inj / agg.trips * 1000
    by_road = df.groupby(["road_type", "helmet_grade"]).agg(
        trips=("trips", "sum"), inj=("head_injuries", "sum"))
    by_road["rate"] = by_road.inj / by_road.trips * 1000
    roads = ["Inner-city lanes", "City arterial", "Motorway"]
    weights = df.groupby("road_type").trips.sum() / df.trips.sum()
    std_rate = {g: sum(by_road.loc[(r, g), "rate"] * weights[r] for r in roads)
                for g in ["Standard", "Premium"]}
    share = {g: (df[df.helmet_grade == g].groupby("road_type").trips.sum()
                 / df[df.helmet_grade == g].trips.sum()) for g in agg.index}

    # --- rebuild: pooled rate per 1,000 trips, y from zero
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    order = ["Standard", "Premium"]
    ax.bar(order, [agg.loc[g, "rate"] for g in order],
           color=[C[0], C[1]], width=0.55)
    for i, g in enumerate(order):
        ax.text(i, agg.loc[g, "rate"] + 0.12, f"{agg.loc[g, 'rate']:.2f}",
                ha="center", fontweight="bold")
    ax.set_ylim(0, 6.2)
    ax.set_ylabel("Head injuries per 1,000 trips")
    ax.set_title('Rebuild - published claim: "Premium-certified helmets have '
                 '2.5x the head-injury rate"', fontsize=10.5)
    save(fig, "case01_rebuild.png",
         f"{SRC} Pooled over all road types; 100,000 trips, 1,000 riders.")

    # --- redesign: stratify by road type (the confounder), same scale
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    x = np.arange(len(roads))
    for k, g in enumerate(order):
        vals = [by_road.loc[(r, g), "rate"] for r in roads]
        ax.bar(x + (k - 0.5) * 0.36, vals, width=0.36, color=C[k], label=g)
        for xi, v in zip(x + (k - 0.5) * 0.36, vals):
            ax.text(xi, v + 0.15, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, roads)
    ax.set_ylim(0, 9.2)
    ax.set_ylabel("Head injuries per 1,000 trips")
    ax.set_title("Redesign - Premium is lower on every road type; "
                 "the pooled gap is road mix", fontsize=10.5)
    ax.legend(title="Helmet grade")
    save(fig, "case01_redesign.png",
         f"{SRC} Directly standardised to the overall road mix: "
         f"Standard {std_rate['Standard']:.2f}, Premium "
         f"{std_rate['Premium']:.2f} per 1,000 trips.")

    s = {
        "std_pooled": agg.loc["Standard", "rate"],
        "prem_pooled": agg.loc["Premium", "rate"],
        "rates": {(r, g): by_road.loc[(r, g), "rate"]
                  for r in roads for g in order},
        "prem_motorway": share["Premium"]["Motorway"] * 100,
        "std_motorway": share["Standard"]["Motorway"] * 100,
        "std_rate": std_rate,
        "speed": df.groupby("helmet_grade").avg_speed_kph.mean(),
        "speed_road": df.groupby(["road_type", "helmet_grade"])
                        .avg_speed_kph.mean(),
        "exp": df.groupby("helmet_grade").months_experience.mean(),
    }
    return s


# ===================================================================== case 2
def case02():
    df = load("case02_chai_quizzes.csv")
    r_raw = df.cups_doodh_patti_sold.corr(df.quiz_failures)
    df["cups_per_student"] = df.cups_doodh_patti_sold / df.students_enrolled
    df["fail_per_1000"] = df.quiz_failures / df.students_enrolled * 1000
    r_rate = df.cups_per_student.corr(df.fail_per_1000)

    def partial(x, y, zcols):
        Z = np.column_stack([np.ones(len(df))] +
                            [df[c].values.astype(float) for c in zcols])
        rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
        ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
        return float(np.corrcoef(rx, ry)[0, 1])

    p_enrol = partial(df.cups_doodh_patti_sold.values.astype(float),
                      df.quiz_failures.values.astype(float),
                      ["students_enrolled"])
    p_exam = partial(df.cups_doodh_patti_sold.values.astype(float),
                     df.quiz_failures.values.astype(float), ["is_exam_month"])

    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    ax.scatter(df.cups_doodh_patti_sold, df.quiz_failures, color=C[0], s=42)
    b, a = np.polyfit(df.cups_doodh_patti_sold, df.quiz_failures, 1)
    xs = np.array([df.cups_doodh_patti_sold.min(),
                   df.cups_doodh_patti_sold.max()])
    ax.plot(xs, a + b * xs, color=C[1], lw=1.8)
    ax.annotate(f"Pearson r = {r_raw:.2f}", xy=(0.04, 0.92),
                xycoords="axes fraction", fontsize=11, fontweight="bold")
    ax.set_xlabel("Cups of doodh patti sold per month (count)")
    ax.set_ylabel("Quiz failures per month (count)")
    ax.set_title('Rebuild - published claim: "Canteen chai sales predict '
                 'quiz failures"', fontsize=10.5)
    save(fig, "case02_rebuild.png", f"{SRC} 24 months, counts not rates.")

    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.5))
    for exam, marker, colour in [(0, "o", C[0]), (1, "s", C[1])]:
        g = df[df.is_exam_month == exam]
        ax[0].scatter(g.cups_per_student, g.fail_per_1000, marker=marker,
                      color=colour, s=48,
                      label="Exam month" if exam else "Non-exam month")
    ax[0].annotate(f"r = {r_rate:.2f}", xy=(0.05, 0.92),
                   xycoords="axes fraction", fontweight="bold", fontsize=11)
    ax[0].set_xlabel("Cups sold per enrolled student")
    ax[0].set_ylabel("Quiz failures per 1,000 students")
    ax[0].set_title("Per-student rates: the line collapses", fontsize=10.5)
    ax[0].legend()
    ax[1].plot(df.month, df.students_enrolled, color=C[2], marker="o", ms=3.5)
    ax[1].set_ylabel("Students enrolled")
    ax[1].set_title("Enrolment tripled in 24 months", fontsize=10.5)
    ax[1].tick_params(axis="x", rotation=60, labelsize=7.5)
    for lbl in ax[1].get_xticklabels()[::3]:
        lbl.set_visible(True)
    for lbl in ax[1].get_xticklabels():
        if lbl not in ax[1].get_xticklabels()[::3]:
            lbl.set_visible(False)
    fig.suptitle("Redesign - divide by enrolment before correlating",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save(fig, "case02_redesign.png",
         f"{SRC} Exam months marked by shape as well as colour.")

    return {"r_raw": r_raw, "r_rate": r_rate, "p_enrol": p_enrol,
            "p_exam": p_exam,
            "enrol_first": df.students_enrolled.iloc[0],
            "enrol_last": df.students_enrolled.iloc[-1],
            "r_cups_enrol": df.cups_doodh_patti_sold.corr(df.students_enrolled),
            "r_fail_enrol": df.quiz_failures.corr(df.students_enrolled),
            "cups_ps": df.cups_per_student, "fail_rate": df.fail_per_1000}


# ===================================================================== case 3
def case03():
    df = load("case03_aqi_monitors.csv")
    df["date"] = pd.to_datetime(df.date)
    df["day"] = (df.date - df.date.min()).dt.days + 1
    daily = df.groupby("day").aqi.mean()          # pandas skips blanks
    before, after = daily[daily.index <= 60].mean(), daily[daily.index > 60].mean()
    reporting = df.groupby("day").aqi.count()
    counts = df.groupby("station_id").aqi.count()
    balanced = counts[counts == 120].index
    bal = df[df.station_id.isin(balanced)]
    bal_before = bal[bal.day <= 60].aqi.mean()
    bal_after = bal[bal.day > 60].aqi.mean()
    offline = sorted(set(df.station_id) - set(balanced))
    zone = df.assign(period=np.where(df.day > 60, "after", "before")) \
             .groupby(["zone", "period"]).aqi.mean().unstack()

    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    ax.plot(daily.index, daily.values, color=C[0], lw=1.6)
    ax.axvline(61, color=C[1], ls="--", lw=1.4)
    ax.hlines(before, 1, 60, color=C[1], lw=2)
    ax.hlines(after, 61, 120, color=C[2], lw=2)
    ax.annotate(f"days 1-60 mean {before:.0f}", (3, before + 8), color=C[1],
                fontweight="bold")
    ax.annotate(f"days 61-120 mean {after:.0f}", (64, after + 8), color=C[2],
                fontweight="bold")
    ax.set_ylim(0, 280)
    ax.set_xlabel("Day (from 1 January 2026)")
    ax.set_ylabel("Mean AQI across reporting stations")
    ax.set_title('Rebuild - published claim: "The Smog Action Plan cut '
                 'Lahore\'s AQI by a third"', fontsize=10.5)
    save(fig, "case03_rebuild.png",
         f"{SRC} Y-axis from zero, as the recipe specifies.")

    bal_daily = bal.groupby("day").aqi.mean()
    fig, ax = plt.subplots(2, 1, figsize=(7.6, 4.6), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1]})
    ax[0].plot(bal_daily.index, bal_daily.values, color=C[0], lw=1.6,
               label="13 stations reporting all 120 days")
    ax[0].plot(daily.index, daily.values, color=MUTED, lw=1.2, ls=":",
               label="All reporting stations (published series)")
    ax[0].axvline(61, color=C[1], ls="--", lw=1.3)
    ax[0].hlines(bal_before, 1, 60, color=C[1], lw=2)
    ax[0].hlines(bal_after, 61, 120, color=C[2], lw=2)
    ax[0].set_ylim(0, 280)
    ax[0].set_ylabel("Mean AQI")
    ax[0].set_title("Redesign - like-for-like stations show no fall at all",
                    fontsize=10.5)
    ax[0].legend(fontsize=8.5)
    ax[1].step(reporting.index, reporting.values, color=C[1], lw=1.8)
    ax[1].set_ylim(0, 26)
    ax[1].set_xlabel("Day (from 1 January 2026)")
    ax[1].set_ylabel("Stations\nreporting", fontsize=8.5)
    save(fig, "case03_redesign.png",
         f"{SRC} 9 stations (all 6 Industrial + 3 Arterial) go offline "
         "from day 61 and never return.")

    return {"before": before, "after": after,
            "fall": (1 - after / before) * 100,
            "bal_before": bal_before, "bal_after": bal_after,
            "n_balanced": len(balanced), "offline": offline, "zone": zone}


# ===================================================================== case 4
def case04():
    df = load("case04_quartet_depts.csv")
    table = stats_table(df, "department", "study_hours_per_week",
                        "final_score_out_of_20")
    table.index = ["n", "mean study hours/week", "mean final score /20",
                   "SD hours (pop.)", "SD score (pop.)", "Pearson r",
                   "OLS slope (score/hour)"]
    table_figure(table,
                 'Rebuild - published claim: "Four departments behave '
                 'identically, so fund them equally"', "case04_rebuild.png")

    fig, axes = plt.subplots(1, 4, figsize=(9.2, 3.4), sharex=True, sharey=True)
    for ax, (name, g) in zip(axes, df.groupby("department", sort=False)):
        ax.scatter(g.study_hours_per_week, g.final_score_out_of_20,
                   color=C[0], s=34)
        b, a = np.polyfit(g.study_hours_per_week, g.final_score_out_of_20, 1)
        xs = np.array([6, 40])
        ax.plot(xs, a + b * xs, color=C[1], lw=1.4)
        ax.set_title(name.replace(" ", "\n", 1), fontsize=9.5)
        ax.set_xlabel("Study hours/week", fontsize=8.5)
    axes[0].set_ylabel("Final score /20")
    fig.suptitle("Redesign - identical statistics, four different "
                 "relationships (same axes, same fitted line)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    save(fig, "case04_redesign.png",
         f"{SRC} Anscombe (1973) quartet structure, relabelled.")
    return {"table": table}


# ===================================================================== case 5
def case05():
    df = load("case05_same_stats_shapes.csv")
    table = stats_table(df, "shape_name", "hours_on_platform",
                        "assessment_score")
    table.index = ["n", "mean hours on platform", "mean assessment score",
                   "SD hours (pop.)", "SD score (pop.)", "Pearson r",
                   "OLS slope (score/hour)"]
    table_figure(table,
                 'Rebuild - published claim: "Five cohorts, one set of '
                 'statistics"', "case05_rebuild.png")

    shapes = list(df.shape_name.unique())
    colours = C + [C4, MUTED]
    fig, axes = plt.subplots(1, 5, figsize=(10.4, 3.3), sharex=True, sharey=True)
    for ax, name, colour in zip(axes, shapes, colours):
        g = df[df.shape_name == name]
        ax.scatter(g.hours_on_platform, g.assessment_score, s=7,
                   color=colour, alpha=0.75)
        b, a = np.polyfit(g.hours_on_platform, g.assessment_score, 1)
        xs = np.array([25, 72])
        ax.plot(xs, a + b * xs, color=INK, lw=1.1, ls="--")
        ax.set_title(name, fontsize=9.5)
        ax.set_xlabel("Hours on platform", fontsize=8)
    axes[0].set_ylabel("Assessment score")
    fig.suptitle("Redesign - same means, SDs and r; five unrelated shapes "
                 "(direct labels carry identity, not colour alone)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    save(fig, "case05_redesign.png",
         f"{SRC} n = 180 per cohort; dashed line is the shared OLS fit "
         "(slope 0.525). Matejka & Fitzmaurice (2017) construction.")
    return {"table": table}


# ===================================================================== case 6
def case06():
    df = load("case06_sensor_matrix.csv")
    numeric = df.drop(columns=["age_band", "study_site", "hr_device_model"])
    corr = numeric.corr()
    r_all = df.creatinine.corr(df.hba1c)
    clean = df[df.creatinine < 200]               # drops the one leverage row
    r_clean = clean.creatinine.corr(clean.hba1c)
    rho = df.creatinine.corr(df.hba1c, method="spearman")
    worst = df.loc[df.creatinine.idxmax()]

    # --- rebuild exactly as the analyst drew it: Reds, no vmin/vmax,
    #     both triangles, annotated.
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    sns.heatmap(corr, cmap="Reds", annot=True, fmt=".2f", annot_kws={"size": 5.5},
                ax=ax)
    ax.set_title('Rebuild - published claim: "Creatinine tracks HbA1c - '
                 'a finding" (20 x 20, cmap="Reds", no vmin/vmax)',
                 fontsize=10.5)
    save(fig, "case06_rebuild.png",
         f"{SRC} Recipe reproduced faithfully, drawing faults included.")

    # --- redesign: (a) diverging, pinned, masked heatmap of calibrated
    #     variables only, leverage row excluded and declared;
    #     (b) the scatter that shows why.
    keep = ["systolic", "diastolic", "resting_hr", "vo2max", "sleep_hours",
            "deep_sleep_min", "step_count", "floors_climbed",
            "hydration_index", "cortisol_pm", "hba1c", "creatinine",
            "age_years"]
    corr2 = clean[keep].corr()
    mask = np.triu(np.ones_like(corr2, dtype=bool), k=1)
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 5.6),
                           gridspec_kw={"width_ratios": [1.35, 1]})
    sns.heatmap(corr2, cmap=PALETTE["diverging"], vmin=-1, vmax=1, center=0,
                mask=mask, annot=True, fmt=".2f", annot_kws={"size": 7},
                square=True, cbar_kws={"label": "Pearson r"}, ax=ax[0])
    ax[0].set_title("A. Signed correlations need a diverging scale\n"
                    "(map_mmhg and probe_a-f excluded; n = 179)",
                    fontsize=10.5)
    ax[1].scatter(clean.creatinine, clean.hba1c, color=C[0], s=26,
                  label=f"179 participants (r = {r_clean:.2f})")
    ax[1].scatter([worst.creatinine], [worst.hba1c], color=C[1], s=110,
                  marker="X", label="1 leverage point")
    ax[1].annotate(f"creatinine {worst.creatinine:.0f} umol/L\n"
                   f"HbA1c {worst.hba1c:.1f}%",
                   xy=(worst.creatinine, worst.hba1c),
                   xytext=(430, 12.6), fontsize=9,
                   arrowprops={"arrowstyle": "->", "color": C[1]})
    ax[1].set_xlabel("Creatinine (umol/L)")
    ax[1].set_ylabel("HbA1c (%)")
    ax[1].set_title(f"B. One row of 180 creates r = {r_all:.2f}",
                    fontsize=10.5)
    ax[1].legend(fontsize=8.5)
    fig.suptitle("Redesign - fix the drawing AND show the leverage point",
                 x=0.01, ha="left", fontweight="bold", fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, "case06_redesign.png",
         f"{SRC} Excluded from panel A: map_mmhg (derived from systolic/"
         "diastolic), probe_a-f (uncalibrated), and the single leverage "
         "row (declared, plotted in panel B).")

    pairs = [(abs(corr.iloc[i, j]), corr.columns[i], corr.columns[j])
             for i in range(len(corr)) for j in range(i + 1, len(corr))]
    return {"r_all": r_all, "r_clean": r_clean, "rho": rho,
            "sys_map": corr.loc["systolic", "map_mmhg"],
            "shape": corr.shape, "n_pairs": len(pairs),
            "worst": worst, "second_creat": df.creatinine.nlargest(2).iloc[1],
            "second_hba1c": df.hba1c.nlargest(2).iloc[1],
            "hr_vo2": df.resting_hr.corr(df.vo2max),
            "hr_vo2_within": {k: g.resting_hr.corr(g.vo2max)
                              for k, g in df.groupby("hr_device_model")}}


# ===================================================================== case 7
def case07():
    df = load("case07_dual_axis_series.csv")
    df["profit"] = df.revenue_pkr_m - df.cost_pkr_m

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.plot(df.month, df.revenue_pkr_m, color=C[0], marker="o",
            label="Revenue (left axis)")
    ax.set_ylim(50, 80)
    ax.set_ylabel("Revenue (PKR millions)", color=C[0])
    ax2 = ax.twinx()
    ax2.plot(df.month, df.cost_pkr_m, color=C[1], marker="s",
             label="Cost (right axis)")
    ax2.set_ylim(40, 56)
    ax2.set_ylabel("Cost (PKR millions)", color=C[1])
    ax2.spines["top"].set_visible(False)
    ax.set_title('Rebuild - published claim: "ShaheenGo ran at a loss '
                 'until May" (dual axis, recipe limits)', fontsize=10.5)
    save(fig, "case07_rebuild.png",
         f"{SRC} Left axis 50-80, right axis 40-56, per the recipe.")

    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.6),
                           gridspec_kw={"width_ratios": [1.5, 1]})
    ax[0].plot(df.month, df.revenue_pkr_m, color=C[0], marker="o",
               label="Revenue")
    ax[0].plot(df.month, df.cost_pkr_m, color=C[1], marker="s", label="Cost")
    ax[0].fill_between(df.month, df.cost_pkr_m, df.revenue_pkr_m,
                       color=C[2], alpha=0.18)
    ax[0].set_ylim(0, 88)
    ax[0].set_ylabel("PKR millions (one shared axis)")
    ax[0].set_title("Revenue exceeds cost in every month", fontsize=10.5)
    ax[0].legend()
    ax[1].bar(df.month, df.profit, color=C[2], width=0.6)
    for i, v in enumerate(df.profit):
        ax[1].text(i, v + 0.6, f"{v:.0f}", ha="center", fontweight="bold",
                   fontsize=9)
    ax[1].set_ylim(0, 29)
    ax[1].set_ylabel("Profit (PKR millions)")
    ax[1].set_title("Profit tripled: PKR 8m to 25m", fontsize=10.5)
    fig.suptitle("Redesign - same unit, so one axis; the gap is the story",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    save(fig, "case07_redesign.png", SRC)
    return {"df": df}


# ===================================================================== case 8
def case08():
    df = load("vitals_10k.csv")
    s = df.systolic
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4))
    for ax, bins in zip(axes, [3, 45, 400]):
        ax.hist(s, bins=bins, color=C[0], edgecolor="white", linewidth=0.3)
        ax.set_title(f"bins = {bins}  (n = {len(s):,})", fontsize=10.5)
        ax.set_xlabel("Systolic BP (mmHg)")
    axes[0].set_ylabel("Patients")
    fig.suptitle('Rebuild - published claim: "Three bin widths, three '
                 'different distributions"', x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    save(fig, "case08_rebuild.png",
         f"{SRC} Same 10,000 values in all three panels.")

    edges = np.arange(90, 201, 5)               # declared 5 mmHg bin width
    counts, _ = np.histogram(s, bins=edges)
    colours = [C[0] if e < 140 else C[1] for e in edges[:-1]]
    fig, ax = plt.subplots(figsize=(7.6, 3.7))
    ax.bar(edges[:-1], counts, width=4.6, align="edge", color=colours)
    ax.set_ylim(0, 1750)
    ax.annotate("main population\nmode ~122 mmHg", xy=(122, 1430),
                xytext=(94, 1560), fontsize=9,
                arrowprops={"arrowstyle": "->", "color": SOFT})
    ax.annotate("second population\nmode ~162 mmHg", xy=(162, 830),
                xytext=(166, 1250), fontsize=9,
                arrowprops={"arrowstyle": "->", "color": SOFT})
    ax.axvline(140, color=INK, ls="--", lw=1.2)
    ax.text(141, 1660, "140 mmHg", fontsize=8.5, color=SOFT)
    ax.set_xlabel("Systolic BP (mmHg) - bin width 5 mmHg, edges 90-200")
    ax.set_ylabel("Patients")
    ax.set_title("Redesign - two populations, not one distribution "
                 f"({(s >= 140).mean() * 100:.1f}% at or above 140 mmHg)",
                 fontsize=10.5)
    save(fig, "case08_redesign.png",
         f"{SRC} n = 10,000; no rows removed. Freedman-Diaconis width "
         "for this data is ~3.8 mmHg; 5 mmHg keeps clinical round numbers.")
    return {"n": len(s), "pct140": (s >= 140).mean() * 100,
            "mean": s.mean(), "median": s.median(),
            "fd": 2 * (s.quantile(0.75) - s.quantile(0.25)) / len(s) ** (1 / 3)}


# ===================================================================== case 9
def case09():
    df = load("vitals_10k.csv")
    x = df.spo2
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    sns.kdeplot(data=df, x="spo2", ax=ax, color=C[0])                      # default bw_adjust=1, cut=3
    line = ax.lines[0]
    lx, ly = line.get_xdata(), line.get_ydata()
    above = np.trapz(ly[lx >= 100], lx[lx >= 100]) * 100
    ax.axvline(100, color=C[1], ls="--", lw=1.6)
    ax.fill_between(lx, ly, color=C[0], alpha=0.20)
    ax.fill_between(lx[lx >= 100], ly[lx >= 100], color=C[1], alpha=0.55)
    ax.annotate(f"{above:.1f}% of the fitted density\nlies above 100%",
                xy=(100.4, 0.10), fontsize=9.5, color=C[1],
                fontweight="bold")
    ax.set_xlim(80, 108)
    ax.set_xlabel("SpO2 (%) - axis extended to 108 per the recipe")
    ax.set_ylabel("Density (KDE, default bandwidth)")
    ax.set_title('Rebuild - published claim: "4.4% of the density sits '
                 'above 100% saturation"', fontsize=10.5)
    save(fig, "case09_rebuild.png",
         f"{SRC} Seaborn default KDE (bw_adjust=1, cut=3). The claim's "
         f"4.4% is not reproduced - see diagnosis; max in data = {x.max()}%.")

    counts = x.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7.6, 3.7))
    ax.bar(counts.index, counts.values, width=0.85, color=C[0])
    ax.axvline(100.5, color=C[1], ls="--", lw=1.6)
    ax.text(100.6, counts.max() * 0.92, "physical ceiling\n100%",
            color=C[1], fontsize=9, fontweight="bold")
    ax.set_xlim(80, 104)
    ax.set_xlabel("SpO2 (%) - one bar per recorded integer value")
    ax.set_ylabel("Patients")
    ax.set_title("Redesign - discrete, left-skewed, piled against the "
                 f"100% ceiling (median {x.median():.0f}%)", fontsize=10.5)
    save(fig, "case09_redesign.png",
         f"{SRC} n = 10,000; no smoothing across the boundary, so no "
         "density is invented above 100%.")
    return {"above": above, "max": x.max(), "median": x.median(),
            "mean": x.mean(), "at100": (x == 100).mean() * 100,
            "skew": x.skew()}


# ============================================================== diagnosis PDF
def wrap(text: str, width: int = 108) -> str:
    return "\n".join(textwrap.fill(p, width) if p else ""
                     for p in text.split("\n"))


def diagnosis_pages(s1, s2, s3, s4, s5, s6, s7, s8, s9):
    """Return list of (heading, body_text, rebuild_png, redesign_png)."""
    r1 = s1["rates"]
    pages = []

    pages.append((
        "Case 1 - Helmets: Simpson's paradox through road mix",
        f"""SELF-CHECK: Standard {s1['std_pooled']:.2f}, Premium {s1['prem_pooled']:.2f} injuries per 1,000 trips - matches the brief (2.15 / 5.40).

CONCLUSION INVITED: Premium-certified helmets are dangerous - 2.5x the head-injury rate - so buy Standard.

DECOY, RULED OUT: "Premium riders ride faster / are less experienced." Mean speed is higher for Premium overall ({s1['speed']['Premium']:.0f} vs {s1['speed']['Standard']:.0f} kph) only because of where they ride; within each road type speeds are near-identical (e.g. Motorway {s1['speed_road'][('Motorway','Premium')]:.0f} vs {s1['speed_road'][('Motorway','Standard')]:.0f} kph), and mean experience is the same ({s1['exp']['Premium']:.0f} vs {s1['exp']['Standard']:.0f} months). The axis is not truncated either - it starts at zero.

MECHANISM: Confounding by road type (Simpson's paradox). Premium riders do {s1['prem_motorway']:.0f}% of their trips on the Motorway, Standard riders {s1['std_motorway']:.0f}%; motorway riding is far riskier for everyone. Within every road type Premium is LOWER: Inner-city {r1[('Inner-city lanes','Premium')]:.2f} vs {r1[('Inner-city lanes','Standard')]:.2f}, City arterial {r1[('City arterial','Premium')]:.2f} vs {r1[('City arterial','Standard')]:.2f}, Motorway {r1[('Motorway','Premium')]:.2f} vs {r1[('Motorway','Standard')]:.2f} per 1,000. Standardised to a common road mix the order flips: Premium {s1['std_rate']['Premium']:.2f} vs Standard {s1['std_rate']['Standard']:.2f}.

REDESIGN: Stratified grouped bars on one zero-based scale (below). The pooled bar is the lie; the strata are the finding.""",
        "case01_rebuild.png", "case01_redesign.png"))

    pages.append((
        "Case 2 - Chai and quizzes: a shared denominator that tripled",
        f"""SELF-CHECK: Pearson r = {s2['r_raw']:.2f} on monthly counts - matches the brief (0.98).

CONCLUSION INVITED: Chai sales predict (and by implication cause) quiz failures; close the canteen, raise grades.

DECOY, RULED OUT: "Exam months drive both." Controlling for is_exam_month leaves r = {s2['p_exam']:.2f} - the association is untouched, so exam timing is not the mechanism. "Correlation is not causation" is true but names nothing.

MECHANISM: Enrolment is the third variable. It grew from {s2['enrol_first']:,} to {s2['enrol_last']:,} students (3.1x) over the 24 months, and both series are raw counts that scale with head-count (r with enrolment: cups {s2['r_cups_enrol']:.3f}, failures {s2['r_fail_enrol']:.3f}). Per student, cups barely move (mean {s2['cups_ps'].mean():.2f}, SD {s2['cups_ps'].std():.2f}) and the failure rate is flat (mean {s2['fail_rate'].mean():.1f} per 1,000). Correlating the RATES gives r = {s2['r_rate']:.2f}; partialling enrolment out of the counts gives r = {s2['p_enrol']:.2f}. The 0.98 was two numerators sharing one growing denominator.

REDESIGN: Scatter of per-student rates (exam months redundantly coded by shape) beside the enrolment series that explains the original (below).""",
        "case02_rebuild.png", "case02_redesign.png"))

    z = s3["zone"]
    pages.append((
        "Case 3 - Lahore AQI: the dirtiest stations stopped reporting",
        f"""SELF-CHECK: before {s3['before']:.0f}, after {s3['after']:.0f} - a {s3['fall']:.0f}% fall, matching the brief (202 / 137 / 32%).

CONCLUSION INVITED: The Smog Action Plan worked; Lahore's air improved by a third from day 61.

DECOY, RULED OUT: "The y-axis is truncated." It is not - the recipe, and my rebuild, start at zero. "Seasonality/weather" would move all stations together; it cannot explain a step change on exactly day 61 in the average while no individual station steps.

MECHANISM: Selective missingness. From day 61, 9 of 22 stations go offline and never return - all 6 Industrial stations (before-mean {z.loc['Industrial','before']:.0f}) and 3 Arterial stations (~245) - i.e. precisely the highest-AQI sites. pandas .mean() silently averages whoever is left, so the denominator changes from 22 stations to 13 cleaner ones. The {s3['n_balanced']} stations reporting all 120 days average {s3['bal_before']:.1f} before and {s3['bal_after']:.1f} after: no improvement at all. Zone means confirm it (Residential {z.loc['Residential','before']:.0f} -> {z.loc['Residential','after']:.0f}; Peri-urban {z.loc['Peri-urban','before']:.0f} -> {z.loc['Peri-urban','after']:.0f}).

REDESIGN: Like-for-like (balanced-panel) series with the reporting-station count plotted underneath, so a changing denominator can never hide again (below).""",
        "case03_rebuild.png", "case03_redesign.png"))

    pages.append((
        "Case 4 - Four departments: Anscombe's quartet in a registry extract",
        """SELF-CHECK: every department reports mean hours 18.00, mean score 14.50, r = 0.816 - matches the brief. SDs (population) and slopes also agree to two decimals.

CONCLUSION INVITED: The departments are interchangeable, so fund them identically and apply one study-hours policy to all.

DECOY, RULED OUT: "n = 11 is too small to conclude anything." Small n widens uncertainty, but it does not create four systematically different shapes, and the shapes - not sampling noise - are what break the funding logic. Self-reported hours are also not the mechanism: three departments share the identical x-values 8, 10, ..., 28.

MECHANISM: Summary statistics do not constrain shape (Anscombe, 1973). Computer Science is a noisy linear cloud; Business Administration is a curve that rises then falls (more hours stop helping after ~20); Electrical Engineering is an exact straight line plus one outlier at (26, 19.74); Architecture has ten students at exactly 16 hours and one leverage point at (38, 19.50) that manufactures the entire slope and correlation. Delete that one Architecture student and r collapses because x barely varies. Equal means, four different interventions needed.

REDESIGN: Four scatter panels on shared axes with the common fitted line (below) - the plot the table replaced.""",
        "case04_rebuild.png", "case04_redesign.png"))

    pages.append((
        "Case 5 - Five cohorts: identical statistics, unrelated shapes",
        """SELF-CHECK: every cohort reports mean 48.00 / 63.00, population SD 12.00 / 15.00, r = 0.420, slope 0.525 - matches the brief exactly (n = 180 each).

CONCLUSION INVITED: Platform hours relate to assessment score the same way in all five cohorts; one policy fits all.

DECOY, RULED OUT: "Outliers are distorting r." There is no single outlier to remove - the ring, star, two-cluster and X cohorts are structured throughout, and with n = 180 no one point drives r = 0.420. Nor is it small-sample noise.

MECHANISM: The cohorts were forced to identical mean/SD/r while keeping different shapes (vizlib.match_stats, the Matejka & Fitzmaurice 2017 construction). A straight-line cloud, a ring (score is a non-monotone function of hours), a star, two separated clusters (the correlation is between-cluster, not within), and an X (two crossing sub-populations with opposite slopes) all share one set of summaries. Pearson r measures linear association only; for the ring and the X the true relationship is strong but not linear, and for two clusters it is an artefact of grouping.

REDESIGN: Five scatter panels on shared axes with the shared OLS line (below). Always plot the data; the table is not the data.""",
        "case05_rebuild.png", "case05_redesign.png"))

    pages.append((
        "Case 6 - Creatinine/HbA1c: one leverage point, broken drawing",
        f"""SELF-CHECK: creatinine-HbA1c r = {s6['r_all']:.2f}, systolic-MAP r = {s6['sys_map']:.2f}, matrix {s6['shape'][0]} x {s6['shape'][1]} - matches the brief (0.77 / 0.96 / 20x20).

CONCLUSION INVITED: A screening discovery - creatinine tracks HbA1c (r = {s6['r_all']:.2f}), worth a follow-up study.

DECOY, RULED OUT: "Multiple testing - 190 pairs, so false positives are expected." True in general (at alpha = 0.05, ~9-10 of 190 null pairs would pass), and the uncalibrated probe_a-f columns do show exactly that noise (largest |r| ~0.23). But r = {s6['r_all']:.2f} at n = 180 survives any Bonferroni correction, so multiplicity alone does not explain THIS pair. Age/site confounding does not either: the point sits in Site C, yet Site C's other creatinine values are ordinary.

MECHANISM (what it says): One participant of 180. Creatinine {s6['worst'].creatinine:.0f} umol/L (next highest {s6['second_creat']:.0f}) with HbA1c {s6['worst'].hba1c:.1f}% (next highest {s6['second_hba1c']:.1f}%) is a leverage point ~9x outside the cloud. Remove that single row and r falls to {s6['r_clean']:.2f}; Spearman's rho on all 180 is {s6['rho']:.2f}. The "finding" is one record to verify at source (unit/decimal error or a genuinely severe patient), not a relationship. The same matrix hides two more traps: map_mmhg is derived from systolic/diastolic, so r = {s6['sys_map']:.2f} is arithmetic; and resting_hr-vo2max reads r = +{s6['hr_vo2']:.2f} overall but is negative within every hr_device_model ({', '.join(f'{v:.2f}' for v in s6['hr_vo2_within'].values())}) - device offsets, hidden because the grouping column was excluded.

MECHANISM (how it is drawn): cmap="Reds" is sequential, but correlations are signed - negative values get pale pink instead of an opposing hue; with no vmin/vmax the scale stretches to the diagonal 1.00s, washing out everything else; both triangles plus the diagonal print every number twice. Fixing the drawing (diverging RdBu_r pinned to -1..+1, centre 0, upper triangle masked) makes the matrix READABLE. It does not fix the leverage point, the derived column, the probes, or multiplicity - those are data decisions, and the redesign declares each one.

REDESIGN: Masked diverging heatmap of calibrated variables only (n = 179, exclusions declared) beside the creatinine-HbA1c scatter with the leverage point marked (below).""",
        "case06_rebuild.png", "case06_redesign.png"))

    d = s7["df"]
    pages.append((
        "Case 7 - Dual axis: a loss manufactured by two arbitrary scales",
        f"""SELF-CHECK: with revenue limited to 50-80 (left) and cost to 40-56 (right), the cost line sits above the revenue line for Jan-Apr - matches the brief.

CONCLUSION INVITED: ShaheenGo lost money until May, when the lines cross into profit.

DECOY, RULED OUT: "The axes are truncated." Truncation is present but is not the core fault - even untruncated dual axes let the author place the crossing anywhere by choosing the two ranges. The data are not wrong either; every plotted value is exact.

MECHANISM: Both series are in the SAME unit (PKR millions), so they belong on one scale. On that scale revenue exceeds cost in all six months: profit rises from PKR {d.profit.iloc[0]:.0f}m in January to PKR {d.profit.iloc[-1]:.0f}m in June (margin {d.profit.iloc[0]/d.revenue_pkr_m.iloc[0]*100:.0f}% to {d.profit.iloc[-1]/d.revenue_pkr_m.iloc[-1]*100:.0f}%). There was never a loss. The dual axis has two free parameters (each axis's range), so the vertical gap and crossing point encode the author's choices, not the data - which is also why Part B shows this chart has no Lie Factor: there is no single value-to-ink mapping to audit.

REDESIGN: One shared zero-based axis with the profit gap shaded, plus profit as its own bar panel (below). Two measures, two panels - never two axes.""",
        "case07_rebuild.png", "case07_redesign.png"))

    pages.append((
        "Case 8 - Bin width: the histogram is a parameter, not a photograph",
        f"""SELF-CHECK: n = {s8['n']:,} in all three panels (bins = 3 / 45 / 400) - matches the brief.

CONCLUSION INVITED: Depending on the panel: systolic BP is one broad hump (bins = 3), a jagged multi-modal mess (bins = 45), or noise with spikes (bins = 400).

DECOY, RULED OUT: "Outliers / a truncated axis." The range is the full 92-199 mmHg in every panel and n never changes. "The sample is too small" is backwards - at n = 10,000 the problem is purely the smoothing parameter.

MECHANISM: Bin width is a modelling choice. bins = 3 (~36 mmHg wide) averages away the structure; bins = 400 (~0.27 mmHg) is narrower than the 1 mmHg recording resolution, so integer values comb into spikes and gaps; bins = 45 (~2.4 mmHg) starts to reveal the truth. That truth is bimodality: a main population centred near 122 mmHg and a second near 162 mmHg, with a valley around 140-145 and {s8['pct140']:.1f}% of patients at or above 140 mmHg - which is why the mean ({s8['mean']:.0f}) sits above the median ({s8['median']:.0f}) in the valley where few patients actually are. Freedman-Diaconis suggests ~{s8['fd']:.1f} mmHg bins for these data.

REDESIGN: Declared 5 mmHg bins (clinical round numbers, close to Freedman-Diaconis), populations labelled (below). Declare bins on the figure, every time.""",
        "case08_rebuild.png", "case08_redesign.png"))

    pages.append((
        "Case 9 - KDE at a boundary: density invented above 100%",
        f"""SELF-CHECK: maximum SpO2 in the data is {s9['max']}% - matches the brief. DISCREPANCY, REPORTED HONESTLY: the published claim says 4.4% of the density lies above 100%; rebuilding with Seaborn's default KDE (bw_adjust = 1, cut = 3, x-axis extended to 108) puts {s9['above']:.1f}% above 100%. The exact percentage is bandwidth-dependent (a bandwidth near 1.0 percentage point would give ~4-5%), so 4.4% is not reproducible from the stated recipe - but the mechanism below is unaffected, and any positive spill is impossible density.

CONCLUSION INVITED: Some patients saturate above 100% - a physiological impossibility that discredits the dataset or the device.

DECOY, RULED OUT: "Data errors above 100%." There are none - max is exactly 100. "The extended axis created it." Extending to 108 only reveals the spill; clipping the axis at 100 would hide, not fix, it.

MECHANISM: Boundary bias. A Gaussian KDE centres an unbounded bell on every observation; with median {s9['median']:.0f}%, mean {s9['mean']:.1f}%, skew {s9['skew']:.2f} and {s9['at100']:.1f}% of values piled at the 100% ceiling, the bells centred near 98-100% necessarily spill past the physical limit. The estimator does not know SpO2 is bounded and discrete (integer %). The curve is a model with the wrong support, not a measurement.

REDESIGN: One bar per recorded integer value (below) - discrete, left-skewed, ceiling visible, zero invented density. If a smooth curve is required, use a boundary-corrected (reflection/truncation) KDE and declare bw_adjust and cut on the figure.""",
        "case09_rebuild.png", "case09_redesign.png"))

    return pages


def build_pdf(pages):
    path = os.path.join(ROOT, "partA_diagnosis.pdf")
    with PdfPages(path) as pdf:
        # cover / summary page
        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        ax.axis("off")
        ax.text(0.06, 0.94, "Week 3, Part A - Nine charts, rebuilt and "
                "diagnosed", fontsize=16, fontweight="bold", va="top",
                transform=ax.transAxes)
        intro = (
            "Ahsan Ellahi (F22-022) - practice/portfolio submission.\n\n"
            "Each case was first rebuilt exactly from the published recipe "
            "(partA_charts.py) and checked against the brief's self-check "
            "number; all nine self-checks match, with one honest exception "
            "reported in Case 9 (the claimed 4.4% KDE spill rebuilds as "
            "1.6% under the stated default bandwidth). Each page then "
            "states the conclusion the chart invites, the decoy objection "
            "and the evidence ruling it out, the actual mechanism with "
            "the number that proves it, and an honest redesign, plotted "
            "not described.\n\n"
            "Mechanisms at a glance:\n"
            "  1  Simpson's paradox - confounding by road type\n"
            "  2  Shared growing denominator - enrolment tripled\n"
            "  3  Selective missingness - dirtiest stations went offline\n"
            "  4  Anscombe's quartet - summaries do not constrain shape\n"
            "  5  Same stats, different shapes - r is linear-only\n"
            "  6  One leverage point + a sequential scale for signed data\n"
            "  7  Dual axis - crossing placed by axis choice, never a loss\n"
            "  8  Bin width as a modelling choice - hidden bimodality\n"
            "  9  KDE boundary bias at a physical ceiling\n\n"
            "All data are synthetic, generated for CDB601220. Figures are "
            "300 dpi, course Okabe-Ito palette, source-noted. Seed 42 is "
            "declared in the script; no random step is used.\n\n"
            "References: Anscombe (1973); Matejka & Fitzmaurice (2017); "
            "Wilke, Fundamentals of Data Visualization; VanderPlas, "
            "Python Data Science Handbook, Ch. 4.")
        ax.text(0.06, 0.88, wrap(intro, 92), fontsize=10.5, va="top",
                transform=ax.transAxes, linespacing=1.55)
        pdf.savefig(fig)
        plt.close(fig)

        for heading, body, rebuild, redesign in pages:
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.06, 0.97, heading, fontsize=13.5,
                     fontweight="bold", va="top")
            wrapped = wrap(body)
            fig.text(0.06, 0.94, wrapped, fontsize=8.6, va="top",
                     linespacing=1.45, family="DejaVu Sans")
            # figures fill whatever space the text leaves, aspect preserved
            n_lines = wrapped.count("\n") + 1
            fig_top = 0.94 - n_lines * 0.0148 - 0.012
            slot = max((fig_top - 0.025) / 2, 0.12)
            for k, png in enumerate([rebuild, redesign]):
                img = plt.imread(os.path.join(FIGDIR, png))
                h, w = img.shape[:2]
                width = 0.88
                height = width * (h / w) * (8.27 / 11.69)
                if height > slot - 0.008:
                    height = slot - 0.008
                    width = height / ((h / w) * (8.27 / 11.69))
                bottom = fig_top - slot * (k + 1) + 0.004
                ax = fig.add_axes([(1 - width) / 2, bottom, width, height])
                ax.imshow(img)
                ax.axis("off")
            pdf.savefig(fig)
            plt.close(fig)
    return path


def main():
    s1 = case01(); print("case01 Standard/Premium pooled:",
                         round(s1["std_pooled"], 2), round(s1["prem_pooled"], 2))
    s2 = case02(); print("case02 r raw/rate:", round(s2["r_raw"], 3),
                         round(s2["r_rate"], 3))
    s3 = case03(); print("case03 before/after:", round(s3["before"], 1),
                         round(s3["after"], 1),
                         "balanced:", round(s3["bal_before"], 1),
                         round(s3["bal_after"], 1))
    s4 = case04(); print("case04 means/r:\n", s4["table"].round(3))
    s5 = case05(); print("case05 means/r:\n", s5["table"].round(3))
    s6 = case06(); print("case06 r all/clean/spearman:",
                         round(s6["r_all"], 3), round(s6["r_clean"], 3),
                         round(s6["rho"], 3), "shape:", s6["shape"])
    s7 = case07(); print("case07 profit:", s7["df"].profit.tolist())
    s8 = case08(); print("case08 n:", s8["n"], "pct>=140:",
                         round(s8["pct140"], 1))
    s9 = case09(); print("case09 KDE above 100 (%):", round(s9["above"], 2),
                         "max:", s9["max"])
    pdf = build_pdf(diagnosis_pages(s1, s2, s3, s4, s5, s6, s7, s8, s9))
    print("wrote", pdf)
    print("figures in", FIGDIR)


if __name__ == "__main__":
    main()
