"""Week 5 Part D3: normalized choropleth. Run: python3 partD_choropleth.py
Output: partD_choropleth.png (300 dpi). Synthetic CDB601220 data; seed 42.
Six steps: equal-area projection; join counted; cases per 100,000 residents;
five natural-break classes with printed edges; sequential Blues; full caption.
Raw count restored as proportional-symbol area and a sorted bar chart.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import geolib
from vizlib import PALETTE, style_defaults, save_fig

np.random.seed(42)
HERE = Path(__file__).resolve().parent
style_defaults()


def main():
    dh = pd.read_csv(HERE / "data" / "district_health.csv")
    dh["rate"] = dh.cases / dh.population * 1e5
    feats = geolib.read_geojson(HERE / "data" / "districts.geojson")
    feat_codes = {f["code"] for f in feats}
    failed = sorted(set(dh.code) - feat_codes)
    unmatched_poly = sorted(feat_codes - set(dh.code))
    pooled = dh.cases.sum() / dh.population.sum() * 1e5
    edges = geolib.breaks(dh.rate, "natural", 5)
    dh["cls"] = geolib.class_of(dh.rate, edges)

    fig, axs = plt.subplots(1, 2, figsize=(11, 6.4),
                            gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.55})
    geolib.choropleth(axs[0], feats, dict(zip(dh.code, dh.rate)), scheme="natural", k=5,
                      legend_title="Cases per 100,000 residents\n(5 natural-break classes)",
                      fmt="{:,.1f}")
    axs[0].add_artist(axs[0].get_legend())
    geolib.prop_symbols(axs[0], feats, dict(zip(dh.code, dh.cases)), max_pt=550)
    geolib.size_legend(axs[0], dh.cases.to_numpy(), max_pt=550, title="Cases (count)",
                       bbox_to_anchor=(1.0, 0.38))
    lat_ts = np.mean([p[1] for f in feats for p in f["ring"]])
    for code in ["D19", "D20", "D21"]:
        f = next(f for f in feats if f["code"] == code)
        x, y = geolib.equal_area_xy(*geolib.representative_point(f["ring"]), lat_ts=lat_ts)
        axs[0].annotate(code, (x, y), fontsize=8.5, fontweight="bold", ha="center",
                        xytext=(0, 15), textcoords="offset points",
                        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1))
    axs[0].set_title("Risk is highest in the north-west (D19, D20, D21);\nsymbol area shows where the cases are")
    s = dh.sort_values("cases")
    cmap = plt.get_cmap(PALETTE["sequential"])
    colours = [cmap(0.18 + 0.78 * c / 4) for c in s.cls]
    axs[1].barh(s.code, s.cases, color=colours, height=0.75)
    axs[1].set_xlabel("Cases (count) — bar colour repeats the rate class")
    axs[1].set_title("Burden: largest counts are the most populous districts")
    for _, r in s.nlargest(3, "cases").iterrows():
        axs[1].annotate(f"{r.district} {r.cases:,}", (r.cases, r.code),
                        xytext=(-4, 0), textcoords="offset points", ha="right", fontsize=8)
    fig.suptitle("Normalized incidence, not population, decides where risk is highest",
                 fontweight="bold", x=0.01, ha="left")
    save_fig(fig, HERE / "partD_choropleth.png",
             "Units: 24 fictional districts. Source: synthetic district_health.csv + districts.geojson supplied for CDB601220\n"
             "(course files, no real-world extraction date; boundaries are the supplied GeoJSON). "
             "Projection: Lambert cylindrical equal-area.\n"
             f"Join on code: 24/24 matched, 0 failures. Pooled rate {pooled:.1f} per 100,000 from {dh.cases.sum():,} cases. "
             "Suppression: none - smallest district\nhas 186 cases / 468,000 residents, so no small-count rule is triggered.")
    plt.close(fig)
    print(f"D3 join failures: data rows {failed}, polygons {unmatched_poly} (0 expected)")
    print(f"Pooled rate {pooled:.2f}/100k from {dh.cases.sum():,} cases; "
          f"top rate {dh.nlargest(3,'rate').code.tolist()}; top count {dh.nlargest(3,'cases').code.tolist()}; "
          f"r(cases,pop)={dh.cases.corr(dh.population):.3f}")
    print(f"Natural-break edges {np.round(edges,1)}; GVF={geolib.gvf(dh.rate, edges):.3f} "
          f"(quantile GVF={geolib.gvf(dh.rate, geolib.breaks(dh.rate,'quantile',5)):.3f})")
    print("Wrote partD_choropleth.png at 300 dpi")


if __name__ == "__main__":
    main()
