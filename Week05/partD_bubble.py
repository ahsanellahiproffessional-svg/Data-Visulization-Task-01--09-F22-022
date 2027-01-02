"""Week 5 Part D1: four-variable bubble chart. Run: python3 partD_bubble.py
Output: partD_bubble.png (300 dpi). Synthetic CDB601220 data; seed 42.
Channels: x=log GDP per capita, y=healthcare access, area=population
(sizes=(30, 900) pt², Part B Q1), hue=region (identity, 6 categories).
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from vizlib import PALETTE, style_defaults, save_fig

np.random.seed(42)
HERE = Path(__file__).resolve().parent
style_defaults()
REGIONS = ["Andara", "Borealis", "Caldera", "Dravira", "Esperia", "Fenwick"]
COLOURS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
MARKERS = ["o"] * 6  # circles only: mixed shapes would distort area comparison


def sizes(pop, lo=30, hi=900, pmin=0.6, pmax=353.4):
    """Area (pt²) mapped affinely in population - area, never radius."""
    return lo + (hi - lo) * (np.asarray(pop, dtype=float) - pmin) / (pmax - pmin)


def main():
    hi = pd.read_csv(HERE / "data" / "health_indicators.csv")
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    for region, colour, marker in zip(REGIONS, COLOURS, MARKERS):
        d = hi[hi.region == region]
        ax.scatter(d.gdp_pc, d.healthcare_access, s=sizes(d.pop_m), color=colour,
                   marker=marker, alpha=0.62, edgecolor="white", linewidth=0.6,
                   label=f"{region} (n={len(d)})")
    ax.set_xscale("log")
    ax.set_xlabel("GDP per capita (USD per person per year, log scale)")
    ax.set_ylabel("Healthcare access (index, 0-100)")
    ax.set_ylim(8, 88)
    ax.set_title("Healthcare access rises with GDP; population (bubble area) is spread across both")
    for name, off in [("Aldonia", (-58, 10)), ("Wessant", (20, 12)),
                      ("Vornath", (10, 8)), ("Ironvale", (8, 6))]:
        r = hi.loc[hi.country == name].iloc[0]
        ax.annotate(f"{name} ({r.pop_m:.1f}M)", (r.gdp_pc, r.healthcare_access),
                    xytext=off, textcoords="offset points", fontsize=8.5)
    ax.annotate("Aldonia retained: GDP $120,219 is 9.2x the next country;\n"
                "the log axis, not deletion, is how the outlier is handled.",
                xy=(120219, 71), xytext=(9000, 20), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color=PALETTE["ink_soft"]))
    region_legend = ax.legend(title="Region (hue)", loc="upper left",
                              bbox_to_anchor=(1.01, 1.0), fontsize=8.5, title_fontsize=8.5)
    ax.add_artist(region_legend)
    handles = [ax.scatter([], [], s=float(sizes([v])[0]), color=PALETTE["muted"],
                          alpha=0.65, edgecolor="white", label=f"{v:,.1f}")
               for v in [1, 100, 353.4]]
    ax.legend(handles=handles, title="Population (millions)\narea, sizes=(30, 900) pt²",
              loc="upper left", bbox_to_anchor=(1.01, 0.52), labelspacing=1.5,
              fontsize=8.5, title_fontsize=8.5)
    save_fig(fig, HERE / "partD_bubble.png",
             "Source: synthetic health_indicators.csv for CDB601220; fictional countries, n=60. "
             "No rows removed. Bubble area (not radius) carries population; compression declared in Part B Q1.")
    plt.close(fig)
    print(f"D1: n={len(hi)}; r(log10 GDP, access)="
          f"{np.corrcoef(np.log10(hi.gdp_pc), hi.healthcare_access)[0,1]:.3f}; "
          "wrote partD_bubble.png at 300 dpi")


if __name__ == "__main__":
    main()
