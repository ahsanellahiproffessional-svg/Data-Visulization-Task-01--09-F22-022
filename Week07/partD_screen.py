"""Week 7 Part D - the one screen (5 panels, 300 dpi).
Run after partA_process.py:  python3 partD_screen.py
Reading order: A reversal -> B decomposition -> C why (departure mix) ->
D where (district rate map) -> E fare box. The Secretary's top-left panel
already contains the correction to the headline.
"""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from partA_process import (HERE, MODE_COLOURS, MODE_MARKERS, MODE_ORDER,
                           SOURCE_NOTE, clean_path, ensure_clean, load_toolkits)

vizlib, dashlib, geolib, tslib = load_toolkits()
vizlib.style_defaults()
INK, SOFT = vizlib.PALETTE["ink"], vizlib.PALETTE["ink_soft"]

def quarters():
    rid = pd.read_csv(clean_path("ridership_daily_clean.csv"), parse_dates=["date"])
    # Punctuality = summed on-time / summed operated (never a mean of daily %).
    # Rows flagged unusable have trips_on_time missing and drop out of both
    # sums via the usable filter, matching the published anchors.
    rid = rid[rid.punctuality_usable == True]  # noqa: E712
    before = rid[(rid.date >= "2025-04-01") & (rid.date <= "2025-06-30")]
    after = rid[(rid.date >= "2026-04-01") & (rid.date <= "2026-06-30")]
    dec = dashlib.rate_decomposition(before, after, "mode",
                                     "trips_on_time", "trips_operated")
    return dec

def main():
    ensure_clean()
    dec = quarters()
    g = dec["groups"].reindex(MODE_ORDER)
    print(f"network {dec['rate_before']:.2f}% -> {dec['rate_after']:.2f}% "
          f"({dec['change']:+.2f} pts); within {dec['within']:+.2f}, "
          f"mix {dec['mix']:+.2f}, reversal={dec['reversal']}")
    print(g.round(2).to_string())

    fig = plt.figure(figsize=(16, 10))
    axd = dashlib.dashboard_grid(
        fig,
        [["reversal", "reversal", "decomp"],
         ["mix", "mix", "map"],
         ["fare", "fare", "map"]],
        headline="Punctuality 'improved' only because the network ran "
                 "more Metro and fewer buses",
        standfirst="Federal Transit Authority board screen - Q2 2025 vs Q2 2026. "
                   "Punctuality = on-time share of operated departures; "
                   "boardings and journeys are labelled separately and never mixed. "
                   "Read A to E, top-left first.",
        height_ratios=[1.0, 1.0, 1.0], width_ratios=[1.15, 1.15, 1.0],
        hspace=0.65, wspace=0.35, top=0.86)

    # A - the reversal, top-left where the Secretary looks.
    ax = axd["reversal"]
    rows = ["Network"] + MODE_ORDER
    before = [dec["rate_before"]] + [g.loc[m, "rate_before"] for m in MODE_ORDER]
    after = [dec["rate_after"]] + [g.loc[m, "rate_after"] for m in MODE_ORDER]
    for i, (name, b, a) in enumerate(zip(rows, before, after)):
        colour = INK if name == "Network" else MODE_COLOURS[name]
        marker = "o" if name == "Network" else MODE_MARKERS[name]
        ax.plot([b, a], [i, i], color=colour, lw=3 if name == "Network" else 2,
                alpha=0.55, solid_capstyle="round")
        ax.scatter([b], [i], s=90, facecolors="white", edgecolors=colour,
                   marker=marker, linewidths=2, zorder=5)
        ax.scatter([a], [i], s=90, color=colour, marker=marker, zorder=5)
        ax.text(max(b, a) + 0.7, i, f"{name} {b:.2f}% -> {a:.2f}% ({a-b:+.2f} pts)",
                va="center", fontsize=10,
                fontweight="bold" if name == "Network" else "normal", color=colour)
    ax.set_yticks([]); ax.invert_yaxis()
    ax.set_xlim(68, 112)
    ax.set_xlabel("On-time share of operated departures (%)  o = Q2 2025, filled = Q2 2026")
    ax.set_title("A. Headline up +1.73 pts - every mode down", loc="left", fontsize=12)

    # B - decomposition (ink/grey + signed labels; hue stays = mode).
    ax = axd["decomp"]
    labels = ["Within-mode\n(all modes worse)", "Mix shift\n(more Metro,\nfewer Bus)",
              "Headline\nchange"]
    vals = [dec["within"], dec["mix"], dec["change"]]
    colours = [SOFT, INK, vizlib.PALETTE["muted"]]
    bars = ax.bar(labels, vals, color=colours, width=0.72)
    ax.axhline(0, color=INK, lw=1)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v / 2, f"{v:+.2f} pts",
                ha="center", va="center", fontsize=10, fontweight="bold",
                color="white")
    ax.set_ylabel("Percentage points")
    ax.set_title("B. Why: mix (+2.82) hides within (-1.10)", loc="left", fontsize=12)
    ax.tick_params(axis="x", labelsize=9)

    # C - departure mix slope (labels generated from the data, mode by mode).
    ax = axd["mix"]
    for mode in MODE_ORDER:
        b, a = g.loc[mode, "share_before"], g.loc[mode, "share_after"]
        ax.plot([0, 1], [b, a], color=MODE_COLOURS[mode], lw=2.6,
                marker=MODE_MARKERS[mode], ms=8)
        ax.text(-0.03, b, f"{mode} {b:.1f}%", ha="right", va="center",
                fontsize=10, fontweight="bold", color=MODE_COLOURS[mode])
        ax.text(1.03, a, f"{mode} {a:.1f}%", ha="left", va="center",
                fontsize=10, fontweight="bold", color=MODE_COLOURS[mode])
    ax.set_xticks([0, 1], ["Q2 2025\nshare of departures", "Q2 2026\nshare of departures"])
    ax.set_xlim(-0.45, 1.45); ax.set_ylim(0, 80)
    ax.set_ylabel("Share of operated departures (%)")
    ax.set_title("C. Metro departures 10.9% -> 21.8%; Bus 71.6% -> 57.6%",
                 loc="left", fontsize=12)

    # D - normalized map (lightness = rate; denominator in words).
    from partB_charts import chart3_map
    chart3_map(ax=axd["map"], fig=fig, standalone=False)
    axd["map"].set_title("D. Where: boardings per 1,000 residents\n"
                         "Lashkar D12, Ushkan D21, Ilyaspur D09 lead",
                         loc="left", fontsize=12)

    # E - fare box: journeys vs revenue shares, Aug 2026 (complete month).
    ax = axd["fare"]
    f = pd.read_csv(clean_path("fare_revenue_clean.csv"))
    x = f[f.month == "2026-08"].groupby("mode")[["trips", "revenue_pkr"]].sum()
    jshare = x.trips / x.trips.sum() * 100
    rshare = x.revenue_pkr / x.revenue_pkr.sum() * 100
    y = np.arange(len(MODE_ORDER))
    for i, mode in enumerate(MODE_ORDER):
        ax.barh(i - 0.2, jshare[mode], height=0.38, color=MODE_COLOURS[mode])
        ax.barh(i + 0.2, rshare[mode], height=0.38, color=MODE_COLOURS[mode],
                alpha=0.45, hatch="///", edgecolor=MODE_COLOURS[mode])
        ax.text(jshare[mode] + 1, i - 0.2, f"{mode} journeys {jshare[mode]:.1f}%",
                va="center", fontsize=9.5, fontweight="bold", color=MODE_COLOURS[mode])
        ax.text(rshare[mode] + 1, i + 0.2, f"{mode} revenue {rshare[mode]:.1f}%",
                va="center", fontsize=9.5, color=MODE_COLOURS[mode])
    ax.set_yticks([]); ax.invert_yaxis(); ax.set_xlim(0, 82)
    ax.set_xlabel("Share in Aug 2026 (%) - solid = journeys, hatched = revenue; "
                  "journeys +12.1% and revenue +26.9% vs Apr 2025")
    ax.set_title("E. Fare box: Metro is 49.4% of journeys but 58.8% of revenue",
                 loc="left", fontsize=12)
    ax.grid(axis="y", visible=False)

    vizlib.save_fig(fig, HERE / "partD_screen.png",
                    note=SOURCE_NOTE + " Parameters: Q2 2025 vs Q2 2026 complete "
                    "quarters; punctuality from summed counts (7 impossible rows "
                    "excluded from punctuality only); map Jenks 5 classes, "
                    "equal-area; fare month Aug 2026, parts only. "
                    "Channel plan + CVD report in partA_audit.txt.")
    plt.close(fig)
    print("wrote partD_screen.png (300 dpi, 5 panels)")

if __name__ == "__main__":
    main()
