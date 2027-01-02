"""Week 5 Part B: five channel/spatial decisions, computed.

Run: python3 partB_decisions.py
Outputs: printed report (also saved by the caller as partB_output.txt),
partB_overplotting.png and partB_funnel.png. Synthetic CDB601220 data.
PCA uses scikit-learn when available; otherwise the identical SVD of the
standardised matrix (same explained-variance ratios).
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
DATA = HERE / "data"
style_defaults()
BLUE, ORANGE = "#0072B2", "#D55E00"
COLS = ["gdp_pc", "healthcare_access", "urban_pct", "median_age", "cases_per_100k"]


def q1(hi):
    lo, hi_pt = 30, 900
    print("Q1 SIZE RANGE")
    print(f"  pop_m range {hi.pop_m.min():.1f}-{hi.pop_m.max():.1f}M, ratio "
          f"{hi.pop_m.max()/hi.pop_m.min():.0f}. Strictly proportional area with a "
          f"{hi_pt} pt² maximum would give the smallest country "
          f"{hi_pt*hi.pop_m.min()/hi.pop_m.max():.2f} pt² (invisible).")
    print(f"  Chosen sizes=({lo}, {hi_pt}) pt², area mapped affinely in pop_m: "
          f"lo={lo} pt² is a {2*np.sqrt(lo/np.pi):.1f} pt diameter, still readable and "
          f"label-able; hi={hi_pt} pt² is a {2*np.sqrt(hi_pt/np.pi):.1f} pt diameter, "
          f"large enough to rank first without swallowing neighbours at 300 dpi.")
    print(f"  Implied area ratio {hi_pt/lo:.0f}:1; diameter ratio "
          f"sqrt({hi_pt}/{lo}) = {np.sqrt(hi_pt/lo):.2f}:1. The square root is the proof "
          f"area (not radius) carries the value; the 589:1 population ratio is "
          f"deliberately compressed and the size legend shows real values "
          f"(1, 100, 353.4M) so the reader can convert area back to people.")


def q2():
    sd = pd.read_csv(DATA / "scatter_dense.csv")
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), sharex=True, sharey=True)
    axs[0].scatter(sd.x, sd.y, s=4, color=BLUE)
    axs[0].set_title("Opaque (alpha=1.0, s=4)")
    axs[1].scatter(sd.x, sd.y, s=4, color=BLUE, alpha=0.08, edgecolor="none")
    axs[1].set_title("Transparent (alpha=0.08, s=4)")
    hb = axs[2].hexbin(sd.x, sd.y, gridsize=35, cmap="Blues", mincnt=1)
    axs[2].set_title("Hexbin (gridsize=35)")
    fig.colorbar(hb, ax=axs[2], label="Points per cell", shrink=0.85)
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(np.vstack([sd.x, sd.y]))  # Scott bandwidth, declared
    gx, gy = np.mgrid[-3.5:4.2:120j, -3.9:4.3:120j]
    dens = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    cf = axs[3].contourf(gx, gy, dens, levels=12, cmap="Blues")
    axs[3].set_title("2-D KDE (Scott bandwidth)")
    fig.colorbar(cf, ax=axs[3], label="Density", shrink=0.85)
    for ax in axs:
        ax.scatter([3.1], [3.0], s=90, facecolor="none", edgecolor=ORANGE, lw=1.6)
        ax.set_xlabel("x")
    axs[0].set_ylabel("y")
    fig.suptitle("9,000 points: aggregation/alpha reveal cluster density at (3.1, 3.0)",
                 fontweight="bold", x=0.01, ha="left", y=1.04)
    save_fig(fig, HERE / "partB_overplotting.png",
             "Source: synthetic scatter_dense.csv (CDB601220), n=9,000. Orange ring marks (3.1, 3.0).")
    plt.close(fig)
    near = int((((sd.x - 3.1) ** 2 + (sd.y - 3.0) ** 2) < 0.25).sum())
    peak = np.unravel_index(np.argmax(dens), dens.shape)
    print("\nQ2 OVERPLOTTING (9,000 points; alpha=0.08, gridsize=35 declared)")
    print(f"  Points within radius 0.5 of (3.1, 3.0): {near} (the planted 800-point "
          f"cluster plus background). KDE peak at ({gx[peak]:.2f}, {gy[peak]:.2f}).")
    print("  Opaque: cluster LOCATION visible as a saturated blob, but its internal density "
          "and count are not - 800 points and 80 would look the same.")
    print("  Transparent alpha=0.08: cluster VISIBLE as a darker knot at (3.1, 3.0), "
          "but darkness is not a calibrated count.")
    print("  Hexbin gridsize=35: cluster VISIBLE and quantified - the darkest cells sit "
          "at (3.1, 3.0) with a points-per-cell colour bar.")
    print("  2-D KDE (Scott): cluster VISIBLE as a secondary density peak (global peak is the "
          "main cloud at the origin), but the surface is a smoothed model whose shape "
          "depends on bandwidth and extends beyond the data.")
    print("  Publish: the hexbin. It aggregates honestly, every cell is a real count a "
          "reader can recover from the colour bar, and it invents no density between points.")


def q3(hi):
    print("\nQ3 SCALING AND PCA (gdp_pc axis under three scalings)")
    for how in ["minmax", "zscore", "rank"]:
        s = geolib.scale_frame(hi, COLS, how)["gdp_pc"]
        print(f"  {how:7s} min={s.min():.3f} q1={s.quantile(.25):.3f} median={s.median():.3f} "
              f"q3={s.quantile(.75):.3f} max={s.max():.3f}")
    mm = geolib.scale_frame(hi, COLS, "minmax")["gdp_pc"]
    print(f"  Min-max: {(mm<0.10).sum()}/60 below 0.10, median {mm.median():.3f} - Aldonia "
          f"($120,219) owns the axis. Z-score: median -0.225, Aldonia at +7.50 sd, IQR only "
          f"0.22 sd wide - still outlier-dominated. Rank: uniform 0.017-1.000 by construction, "
          f"median 0.508 - order kept, gap size discarded.")
    X = (hi[COLS] - hi[COLS].mean()) / hi[COLS].std(ddof=0)
    try:
        from sklearn.decomposition import PCA
        pca = PCA().fit(X)
        ratio, comps = pca.explained_variance_ratio_, pca.components_
        method = "sklearn.decomposition.PCA"
    except ImportError:
        _, sv, vt = np.linalg.svd(X.to_numpy(), full_matrices=False)
        var = sv ** 2 / (len(X) - 1); ratio, comps = var / var.sum(), vt
        method = "SVD of standardised matrix (scikit-learn not installed; identical ratios)"
    print(f"  PCA ({method}) on standardised columns: PC1={ratio[0]*100:.1f}%, "
          f"PC2={ratio[1]*100:.1f}%, cumulative={ratio[:2].sum()*100:.1f}%.")
    print("  PC1 loadings: " + ", ".join(f"{c}={v:+.2f}" for c, v in zip(COLS, comps[0])))
    print("  PC2 loadings: " + ", ".join(f"{c}={v:+.2f}" for c, v in zip(COLS, comps[1])))
    print(f"  A two-axis picture therefore misses {(1-ratio[:2].sum())*100:.1f}% of the "
          f"standardised variance - and PC2 is largely the GDP outlier axis, so even the "
          f"retained plane must be read with Aldonia in mind.")


def q4():
    feats = geolib.read_geojson(DATA / "districts.geojson")
    rows = []
    for f in feats:
        ring = f["ring"]
        x = np.array([p[0] for p in ring]); y = np.array([p[1] for p in ring])
        deg = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
        rows.append(dict(code=f["code"], sph=geolib.polygon_area_km2(ring), deg=deg,
                         clat=geolib.representative_point(ring)[1]))
    a = pd.DataFrame(rows)
    a["sph_share"] = a.sph / a.sph.sum() * 100
    a["deg_share"] = a.deg / a.deg.sum() * 100
    a["diff_pp"] = a.deg_share - a.sph_share
    a["rel_pct"] = (a.deg_share / a.sph_share - 1) * 100
    north = a.nlargest(4, "clat")
    worst_pp = a.loc[a.diff_pp.abs().idxmax()]
    worst_rel = a.loc[a.rel_pct.abs().idxmax()]
    print("\nQ4 PROJECT BEFORE YOU MEASURE")
    print(f"  Four northernmost districts (by representative-point latitude): "
          f"{north.code.tolist()}. Share of total area: spherical "
          f"{north.sph_share.sum():.2f}% vs degree-shoelace {north.deg_share.sum():.2f}% "
          f"({north.deg_share.sum()-north.sph_share.sum():+.2f} percentage points).")
    print(f"  Most distorted share in percentage points: {worst_pp.code} "
          f"({worst_pp.sph_share:.2f}% true vs {worst_pp.deg_share:.2f}% in degrees, "
          f"{worst_pp.diff_pp:+.2f} pp). Largest relative distortion: {worst_rel.code} "
          f"({worst_rel.rel_pct:+.1f}%). Degree arithmetic over-weights the north and "
          f"under-weights the south, systematically, by latitude.")
    sec = 1 / np.cos(np.radians([24, 36]))
    print(f"  Mercator area inflation sec(latitude): {sec[0]:.3f}x at 24N to {sec[1]:.3f}x "
          f"at 36N, so northern districts gain {sec[1]/sec[0]:.3f}x more ink than southern "
          f"ones for the same land. That is why a choropleth - whose encoding channel is "
          f"coloured area - needs an equal-area projection: otherwise the projection, not "
          f"the data, decides how much of the page each district owns.")


def q5():
    sa = pd.read_csv(DATA / "smallarea_cases.csv")
    sa["rate"] = sa.cases / sa.population * 1e5
    pooled = sa.cases.sum() / sa.population.sum() * 1e5
    fl = geolib.funnel_limits(sa.population, pooled)
    merged = sa.sort_values("population").reset_index(drop=True)
    merged["lo"], merged["hi"] = fl.lo.values, fl.hi.values
    outside = merged[(merged.rate < merged.lo) | (merged.rate > merged.hi)]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    grid = geolib.funnel_limits(np.linspace(sa.population.min(), sa.population.max(), 200), pooled)
    ax.fill_between(grid.population, grid.lo, grid.hi, color=BLUE, alpha=0.15,
                    label="95% Poisson limits")
    ax.axhline(pooled, color="black", ls="--", label=f"Pooled rate {pooled:.2f} per 100,000")
    ax.scatter(sa.population, sa.rate, s=32, color=BLUE, alpha=0.75, edgecolor="white")
    u = sa.loc[sa.unit == "U32"].iloc[0]
    ax.scatter([u.population], [u.rate], s=100, color=ORANGE, edgecolor="white", zorder=5)
    ax.annotate("U32: 9 cases / 22,000", (u.population, u.rate),
                xytext=(8, 4), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Population (denominator)"); ax.set_ylabel("Cases per 100,000 people")
    ax.set_title("Small-area funnel: 1 of 40 units outside the 95% limits")
    ax.legend(fontsize=8)
    save_fig(fig, HERE / "partB_funnel.png",
             "Source: synthetic smallarea_cases.csv (CDB601220), 40 units, one shared true rate.")
    plt.close(fig)
    # Minimum population: upper 95% limit around 9/100k falls below 18/100k.
    pop = next(p for p in range(100, 500000)
               if (9e-5 * p + 1.96 * np.sqrt(9e-5 * p)) / p * 1e5 < 18)
    pop_strict = next(p for p in range(100, 500000)
                      if (18e-5 * p - 1.96 * np.sqrt(18e-5 * p)) / p * 1e5 > 9)
    print("\nQ5 SMALL-AREA STABILITY")
    print(f"  Pooled rate {pooled:.2f} per 100,000. Units outside the 95% Poisson funnel: "
          f"{len(outside)} of 40 ({', '.join(outside.unit)}). About 2 false alarms are "
          f"expected at 95% even when every unit shares one true rate, as here.")
    print("  So the case-6 map's 'hotspot' is exactly what Poisson noise on a 22,000-person "
          "denominator looks like; ranking or colouring raw small-area rates manufactures "
          "hotspots from the smallest denominators.")
    print(f"  Minimum population to distinguish 9 from 18 per 100,000 (95% upper limit "
          f"around 9 below 18): {pop:,} people (expected {9e-5*pop:.1f} cases). Under the "
          f"stricter rule that the two 95% funnels do not overlap at all: {pop_strict:,} people.")


def main():
    hi = pd.read_csv(DATA / "health_indicators.csv")
    print("Week 5 Part B - five decisions, computed (synthetic CDB601220 data, seed 42)\n")
    q1(hi); q2(); q3(hi); q4(); q5()
    print("\nWrote partB_overplotting.png and partB_funnel.png")


if __name__ == "__main__":
    main()
