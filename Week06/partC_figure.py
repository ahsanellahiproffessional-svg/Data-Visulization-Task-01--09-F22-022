"""Week 6, Task C: the one figure for the board.

Where is supply least reliable? A normalized choropleth (interruptions per
1,000 households, Jenks classes, equal-area projection) beside the same
rates as a sorted bar chart, so no reader has to do the arithmetic and the
large, empty districts do not get ink in proportion to land instead of
people. Reads clean/district_grid_clean.csv and data/regions.geojson.
Seed: 42 (declared; no sampling or jitter is used).
"""

from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import geolib
import vizlib

SEED = 42
HERE = Path(__file__).resolve().parent
SOURCE = ("Source: National Grid Authority district register as cleaned in "
          "Task A (synthetic, CDB601220 Week 6); boundaries regions.geojson.")


def main():
    vizlib.style_defaults()
    pal = vizlib.PALETTE
    dist = pd.read_csv(HERE / "clean" / "district_grid_clean.csv")
    feats = geolib.read_geojson(HERE / "data" / "regions.geojson")
    assert {f["code"] for f in feats} == set(dist["code"]), "join must be 24/24"
    rates = dist.set_index("code")["outages_per_1000_households"]
    pooled = dist["outages"].sum() / dist["households"].sum() * 1000

    edges = geolib.breaks(rates.to_numpy(), scheme="natural", k=5)
    print("Jenks (natural breaks) edges, interruptions per 1,000 households:",
          [round(e, 1) for e in edges],
          "GVF", round(geolib.gvf(rates.to_numpy(), edges), 3))
    print("pooled rate", round(pooled, 1))
    print("top 3 by rate:", ", ".join(dist.nlargest(3, "outages_per_1000_households")["code"]))
    print("top 3 by count:", ", ".join(dist.nlargest(3, "outages")["code"]))

    fig, (ax_map, ax_bar) = plt.subplots(
        1, 2, figsize=(11.5, 6.4), gridspec_kw={"width_ratios": [0.8, 1.2]})
    geolib.choropleth(
        ax_map, feats, rates.to_dict(), scheme="natural", k=5,
        cmap=pal["sequential"], projection="equal_area",
        legend=False)
    # District codes at representative points, so map and bars cross-reference.
    # One shared reference latitude for the whole collection, as choropleth()
    # itself uses, so labels land in the same projection as the polygons.
    lat_ts = float(np.mean([p[1] for f in feats for p in f["ring"]]))
    for f in feats:
        lon, lat = geolib.representative_point(f["ring"])
        x, y = geolib.equal_area_xy([lon], [lat], lat_ts=lat_ts)
        ax_map.annotate(f["code"], (x[0], y[0]), ha="center", va="center",
                        fontsize=7, color=pal["ink"])
    from matplotlib.patches import Patch
    cmap = plt.get_cmap(pal["sequential"])
    shades = [cmap(0.18 + 0.78 * c / 4) for c in range(5)]
    ax_map.legend(handles=[Patch(facecolor=shades[c], edgecolor="white",
                                 label=f"{edges[c]:.1f} - {edges[c + 1]:.1f}")
                           for c in range(5)],
                  title="Interruptions per 1,000 households", loc="upper center",
                  bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=7.5,
                  title_fontsize=8, frameon=False)
    ax_map.set_title("Worst rates are scattered across the\n"
                     "federation, not in the biggest cities", fontsize=11)

    ordered = dist.sort_values("outages_per_1000_households")
    colours = [pal["highlight"] if c in ("D12", "D11", "D13") else pal["series"][0]
               for c in ordered["code"]]
    ax_bar.barh(ordered["code"] + " " + ordered["district"],
                ordered["outages_per_1000_households"], color=colours)
    ax_bar.axvline(pooled, color=pal["ink"], lw=1.2, ls="--")
    ax_bar.annotate(f"national pooled rate {pooled:.1f}",
                    xy=(pooled, len(ordered) - 0.4), xytext=(4, 0),
                    textcoords="offset points", fontsize=8)
    for _, row in ordered.tail(3).iterrows():
        ax_bar.annotate(f"{row['outages_per_1000_households']:.1f}",
                        xy=(row["outages_per_1000_households"],
                            f"{row['code']} {row['district']}"),
                        xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, fontweight="bold")
    ax_bar.set_xlim(0, ordered["outages_per_1000_households"].max() * 1.18)
    ax_bar.set_xlabel("Interruptions per 1,000 households (12 months)")
    ax_bar.set_title("Same rates, sorted: Lashkar, Kotla and\n"
                     "Mehrabad need the budget first", fontsize=11)
    ax_bar.tick_params(labelsize=8)

    fig.suptitle("Where supply is least reliable: interruptions per 1,000 "
                 "households, by district", fontsize=13, fontweight="bold",
                 x=0.01, ha="left")
    fig.text(0.01, 0.01, textwrap.fill(             "For the National Grid Authority board's reliability-budget split. "
             "Declared: quantity is interruptions per 1,000 households over "
             "12 months (denominator = billed domestic connections); map classes "
             "are 5 Jenks natural breaks, printed in the legend; equal-area "
             "projection so land area is not distorted; bars start at zero and "
             "are sorted by the same rate; no district suppressed or merged "
             "(smallest denominator 76,721 households). The 5 most populous "
             "districts hold 59.9% of people on 12.6% of land, which is why the "
             "sorted bars sit beside the map.\n" + SOURCE, 150), fontsize=7.5, color=pal["ink_soft"], ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    vizlib.save_fig(fig, HERE / "partC_figure.png")
    plt.close(fig)
    print("wrote partC_figure.png at 300 dpi")


if __name__ == "__main__":
    main()
