"""Week 6, Task B: three charts, three different kinds of question.

  partB_1.png  trend        (grid_daily)      peak load by zone over time
  partB_2.png  composition  (generation_mix)  monthly generation shares
  partB_3.png  relationship (district_grid)   income vs interruption rate

Reads only the cleaned files written by partA_process.py. Every parameter
that changed a picture is declared on its figure. Seed: 42 (declared; no
sampling or jitter is used).
"""

from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tslib
import vizlib

SEED = 42
HERE = Path(__file__).resolve().parent
CLEAN = HERE / "clean"
def footnote(fig, text):
    fig.text(0.01, 0.01, textwrap.fill(text, 155), fontsize=7.5,
             color=PAL["ink_soft"], ha="left", va="bottom")


SOURCE = "Source: National Grid Authority files as cleaned in Task A (synthetic, CDB601220 Week 6)."

vizlib.style_defaults()
PAL = vizlib.PALETTE


def chart1_trend():
    daily = pd.read_csv(CLEAN / "grid_daily_clean.csv", parse_dates=["date"])
    zones = sorted(daily["zone"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True)
    for ax, zone in zip(axes.flat, zones):
        sub = daily[daily["zone"] == zone].set_index("date").sort_index()
        # Put the calendar back: unreported days become NaN and break the line.
        peak = tslib.reindex_full(sub["peak_load_mw"], "D")
        smooth = peak.rolling(28, center=True, min_periods=14).mean()
        ax.plot(peak.index, peak, color=PAL["muted"], lw=0.5, alpha=0.55,
                label="Daily peak")
        ax.plot(smooth.index, smooth, color=PAL["series"][0], lw=2.0,
                label="28-day centred mean")
        ax.set_title(f"Zone {zone}", fontsize=10)
        ax.tick_params(labelsize=8)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    axes[0, 0].set_ylabel("Peak load (MW)")
    axes[1, 0].set_ylabel("Peak load (MW)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=8)
    fig.suptitle("Every zone peaks in July at about 1.7x its January load — "
                 "capacity must be planned for summer, not the annual mean",
                 fontsize=12, fontweight="bold", x=0.01, ha="left")
    footnote(fig,              "Decision supported: size summer capacity and maintenance windows "
             "zone by zone. Declared: daily peak_load_mw, 28-day centred rolling "
             "mean (min. 14 reported days); 46 SCADA -1 codes excluded as missing; "
             "128 unreported zone-days break the line rather than vanishing; "
             "y-scales differ by panel because zones differ in size; "
             "1-11 Sep 2026 is a partial month shown as days only.\n" + SOURCE,)
    fig.tight_layout(rect=(0, 0.09, 1, 0.93))
    vizlib.save_fig(fig, HERE / "partB_1.png")
    plt.close(fig)


# Okabe-Ito hues, grouped so fossil / hydro / renewable / imported read as
# families; every segment is also named in the legend (colour is not alone).
GEN_COLOURS = {
    "Gas": "#0072B2", "Coal": "#56B4E9", "Furnace oil": "#999999",
    "Dam": "#009E73", "Run-of-river": "#66C2A5",
    "Solar": "#E69F00", "Wind": "#F0E442", "Imported": "#CC79A7",
}
GEN_ORDER = ["Gas", "Coal", "Furnace oil", "Dam", "Run-of-river",
             "Solar", "Wind", "Imported"]


def chart2_composition():
    gen = pd.read_csv(CLEAN / "generation_mix_clean.csv", parse_dates=["month_start"])
    shares = (gen.pivot_table(index="month_start", columns="subsource",
                              values="share_of_month_pct", aggfunc="sum")
                .reindex(columns=GEN_ORDER).sort_index())
    months = shares.index
    fig, ax = plt.subplots(figsize=(11, 5.4))
    bottom = np.zeros(len(shares))
    for name in GEN_ORDER:
        vals = shares[name].to_numpy()
        ax.bar(months, vals, width=24, bottom=bottom, color=GEN_COLOURS[name],
               edgecolor="white", linewidth=0.4, label=name)
        bottom += vals
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of month's generation (%)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.set_title("Solar nearly doubles its share (4.1% to 7.9%) while total "
                 "generation falls 5.0% — the shift is real, not just arithmetic")
    ax.legend(ncol=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
    # Annotate solar at both ends of the span.
    solar = shares["Solar"]
    below_solar = shares[GEN_ORDER[:GEN_ORDER.index("Solar")]].sum(axis=1)
    for when in (months[0], months[-1]):
        ax.annotate(f"solar {solar.loc[when]:.1f}%",
                    xy=(when, below_solar.loc[when] + solar.loc[when] / 2),
                    xytext=(0, 26), textcoords="offset points", ha="center",
                    fontsize=8, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=PAL["ink_soft"], lw=0.8))
    footnote(fig,              "Decision supported: the communications line on rooftop solar — "
             "solar grew +82.1% in MWh (457,579 to 833,383) even as the total "
             "fell, so the rising share is not a shrinking-denominator artefact. "
             "Declared: 8 mutually exclusive part categories only; the published "
             "'All sources / Total' row is the denominator, never a ninth segment; "
             "shares are of each month's published total, Apr 2025-Sep 2026; "
             "no 'Other' bucket.\n" + SOURCE,)
    fig.tight_layout(rect=(0, 0.12, 1, 0.96))
    vizlib.save_fig(fig, HERE / "partB_2.png")
    plt.close(fig)


def chart3_relationship():
    dist = pd.read_csv(CLEAN / "district_grid_clean.csv")
    pooled = dist["outages"].sum() / dist["households"].sum() * 1000
    r = dist["income_pc_usd"].corr(dist["outages_per_1000_households"])
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    sizes = 420 * dist["households"] / dist["households"].max()  # area, not radius
    ax.scatter(dist["income_pc_usd"], dist["outages_per_1000_households"],
               s=sizes, color=PAL["series"][0], alpha=0.65,
               edgecolor="white", linewidth=0.7)
    # Least-squares line, declared as descriptive only.
    slope, intercept = np.polyfit(dist["income_pc_usd"],
                                  dist["outages_per_1000_households"], 1)
    xs = np.array([dist["income_pc_usd"].min(), dist["income_pc_usd"].max()])
    ax.plot(xs, intercept + slope * xs, color=PAL["highlight"], lw=1.6,
            label=f"Least-squares fit (r = {r:+.2f})")
    ax.axhline(pooled, color=PAL["ink_soft"], lw=1.0, ls="--",
               label=f"National pooled rate, {pooled:.1f} per 1,000 households")
    offsets = {"D12": (6, 6), "D11": (6, 6), "D13": (6, 6),
               "D05": (-64, 8), "D17": (-72, -18)}
    for code, offset in offsets.items():
        row = dist.loc[dist["code"] == code].iloc[0]
        ax.annotate(f"{code} {row['district']}",
                    (row["income_pc_usd"], row["outages_per_1000_households"]),
                    xytext=offset, textcoords="offset points", fontsize=8)
    # Size legend with real household values.
    for hh in [100_000, 500_000, 1_500_000]:
        ax.scatter([], [], s=420 * hh / dist["households"].max(),
                   color=PAL["muted"], alpha=0.65, edgecolor="white",
                   label=f"{hh:,} households")
    ax.set_xlabel("Income per head (USD per person per year)")
    ax.set_ylabel("Interruptions per 1,000 households (12 months)")
    ax.set_title("Poorer districts get the worst supply: interruption rate "
                 "falls as income rises")
    ax.legend(fontsize=8, loc="upper right")
    footnote(fig,              "Decision supported: weight the reliability budget towards "
             "low-income districts, where service is worst per household. "
             "Declared: one point per district (n = 24); rate is interruptions "
             "per 1,000 households over 12 months; symbol area (not radius) is "
             "proportional to households; the fit is descriptive, not causal.\n"
             + SOURCE,)
    fig.tight_layout(rect=(0, 0.10, 1, 0.96))
    vizlib.save_fig(fig, HERE / "partB_3.png")
    plt.close(fig)


def main():
    chart1_trend()
    chart2_composition()
    chart3_relationship()
    print("wrote partB_1.png (trend), partB_2.png (composition), "
          "partB_3.png (relationship) at 300 dpi")


if __name__ == "__main__":
    main()
