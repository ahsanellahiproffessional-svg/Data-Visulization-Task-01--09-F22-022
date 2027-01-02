"""Week 5 Part D2: parallel coordinates plot. Run: python3 partD_pcp.py
Output: partD_pcp.png (300 dpi). Synthetic CDB601220 data; seed 42.
Decisions, declared on the figure: percentile-rank scaling; greedy |r| axis
order (geolib.corr_chain, chosen before plotting); grey all, brush Andara.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import geolib
from vizlib import style_defaults, save_fig

np.random.seed(42)
HERE = Path(__file__).resolve().parent
style_defaults()
COLS = ["gdp_pc", "healthcare_access", "urban_pct", "median_age", "cases_per_100k"]


def main():
    hi = pd.read_csv(HERE / "data" / "health_indicators.csv")
    order = geolib.corr_chain(hi, COLS)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    geolib.pcp(ax, hi, order, "rank", highlight=(hi.region == "Andara").to_numpy(),
               hl_color="#D55E00", alpha_bg=0.35)
    ax.set_title("Better healthcare access tracks lower case rates: the X-shaped waist (r = -0.799)")
    ax.text(0.0, 1.14,
            "Scaling: percentile rank on every axis (order kept, gap size discarded; real min/max at axis feet/heads).\n"
            "Axis order: greedy |r| chain healthcare_access -> cases_per_100k -> urban_pct -> median_age -> gdp_pc.\n"
            "Clutter: all 60 countries grey; Andara (n=10) brushed in orange. Rank scaling stops Aldonia's GDP outlier owning an axis.",
            transform=ax.transAxes, fontsize=8.5, va="bottom")
    ax.annotate("access -> cases:\ncrossing waist, r=-0.80", xy=(0.5, 0.5),
                xytext=(0.28, 0.86), textcoords="axes fraction", fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color="#5B6573"))
    ax.annotate("urban -> median age:\nparallel rise, r=+0.64", xy=(2.5, 0.55),
                xytext=(0.62, 0.10), textcoords="axes fraction", fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color="#5B6573"))
    save_fig(fig, HERE / "partD_pcp.png",
             "Source: synthetic health_indicators.csv for CDB601220; fictional countries, n=60. "
             "cases_per_100k is already a rate. No rows removed.")
    plt.close(fig)
    adj = [f"{order[i]}-{order[i+1]} r={hi[order[i]].corr(hi[order[i+1]]):.3f}"
           for i in range(len(order) - 1)]
    print("D2 order:", " -> ".join(order)); print("Adjacent:", "; ".join(adj))
    print("Relationships: (1) healthcare_access/cases_per_100k crossing waist r=-0.799; "
          "(2) urban_pct/median_age parallel rise r=+0.644 (also cases/urban r=-0.619).")
    print("Wrote partD_pcp.png at 300 dpi")


if __name__ == "__main__":
    main()
