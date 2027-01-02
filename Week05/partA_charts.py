"""Week 5 Part A: rebuild nine misleading charts and plot honest redesigns.

Run from this folder:  python3 partA_charts.py
Outputs: partA_case01.png ... partA_case09.png and partA_diagnosis.pdf
All data are the synthetic course files in data/ (CDB601220). Seed fixed.
"""
from pathlib import Path
import itertools
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

import geolib
from vizlib import PALETTE, style_defaults, save_fig

np.random.seed(42)
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
style_defaults()
BLUE, ORANGE, GREEN, PINK = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
SOURCE = "Source: synthetic course data for CDB601220 (data/); fictional places."


def bubble_sizes(pop, lo=30, hi=900):
    """Affine area mapping sizes=(lo, hi): area, never radius, carries pop."""
    pop = np.asarray(pop, dtype=float)
    return lo + (hi - lo) * (pop - pop.min()) / (pop.max() - pop.min())


def size_legend_custom(ax, values, all_pop, title):
    handles = [ax.scatter([], [], s=float(bubble_sizes([v, all_pop.min(), all_pop.max()])[0]),
                          color=PALETTE["muted"], alpha=0.65, edgecolor="white",
                          label=f"{v:,.1f}") for v in values]
    return ax.legend(handles=handles, title=title, loc="upper left",
                     bbox_to_anchor=(1.01, 1.0), labelspacing=1.4,
                     frameon=False, fontsize=8, title_fontsize=8)


def load():
    hi = pd.read_csv(DATA / "health_indicators.csv")
    dh = pd.read_csv(DATA / "district_health.csv")
    dh["rate"] = dh.cases / dh.population * 1e5
    feats = geolib.read_geojson(DATA / "districts.geojson")
    return hi, dh, feats


def case1(hi):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    axs[0].scatter(hi.gdp_pc, hi.healthcare_access, s=hi.pop_m ** 2,
                   color=BLUE, alpha=0.55, edgecolor="white", linewidth=0.4)
    axs[0].set_xscale("log"); axs[0].set_xlabel("GDP per capita (USD, log scale)")
    axs[0].set_ylabel("Healthcare access (0-100)")
    axs[0].set_title("REBUILD: s = pop_m**2 (value drives diameter)")
    axs[1].scatter(hi.gdp_pc, hi.healthcare_access, s=bubble_sizes(hi.pop_m),
                   color=BLUE, alpha=0.55, edgecolor="white", linewidth=0.4)
    axs[1].set_xscale("log"); axs[1].set_xlabel("GDP per capita (USD, log scale)")
    axs[1].set_ylabel("Healthcare access (0-100)")
    axs[1].set_title("REDESIGN: area carries population, sizes=(30, 900) pt²")
    for name, off in [("Wessant", (18, 14)), ("Aldonia", (-52, -22)), ("Ironvale", (8, 8))]:
        r = hi.loc[hi.country == name].iloc[0]
        axs[1].annotate(f"{name}\n{r.pop_m:.1f}M", (r.gdp_pc, r.healthcare_access),
                        xytext=off, textcoords="offset points", fontsize=8)
    size_legend_custom(axs[1], [1, 100, 353.4], hi.pop_m, "Population (millions)")
    fig.suptitle("Case 1 — Squaring population makes area exaggerate it 589-fold again",
                 fontweight="bold", x=0.02, ha="left")
    save_fig(fig, HERE / "partA_case01.png", SOURCE + " n=60 countries.")
    plt.close(fig)
    print(f"Case 1: n={len(hi)}; pop ratio={hi.pop_m.max()/hi.pop_m.min():.1f}; "
          f"s=pop**2 area ratio={(hi.pop_m.max()/hi.pop_m.min())**2:,.0f}, "
          f"diameter ratio={hi.pop_m.max()/hi.pop_m.min():.1f}; "
          f"pop<2M: {(hi.pop_m<2).sum()} (s<4 pt²); s<1 pt²: {(hi.pop_m**2<1).sum()}")


def map_panel(ax, feats, values, title, legend_title, fmt="{:,.0f}", scheme="natural"):
    edges = geolib.choropleth(ax, feats, values, scheme=scheme, k=5,
                              legend_title=legend_title, fmt=fmt)
    ax.set_title(title, fontsize=10)
    return edges


def case2(dh, feats):
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8))
    map_panel(axs[0], feats, dict(zip(dh.code, dh.cases)),
              "REBUILD: raw cases (a population map)", "Cases (count)")
    map_panel(axs[1], feats, dict(zip(dh.code, dh.rate)),
              "REDESIGN: risk, with case count as symbol area",
              "Cases per 100,000 residents", fmt="{:,.1f}")
    axs[1].add_artist(axs[1].get_legend())
    geolib.prop_symbols(axs[1], feats, dict(zip(dh.code, dh.cases)), max_pt=500)
    geolib.size_legend(axs[1], dh.cases.to_numpy(), max_pt=500, title="Cases (count)",
                       bbox_to_anchor=(1.0, 0.35))
    for code in ["D19", "D20", "D21"]:
        f = next(f for f in feats if f["code"] == code)
        x, y = geolib.equal_area_xy(*geolib.representative_point(f["ring"]),
                                    lat_ts=np.mean([p[1] for ff in feats for p in ff["ring"]]))
        axs[1].annotate(code, (x, y), fontsize=8, fontweight="bold", ha="center",
                        xytext=(0, 14), textcoords="offset points",
                        bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1))
    fig.suptitle("Case 2 — The darkest count districts are the most populous, not the highest-risk",
                 fontweight="bold", x=0.02, ha="left")
    save_fig(fig, HERE / "partA_case02.png",
             SOURCE + " 24 districts; equal-area projection; natural breaks, 5 classes.")
    plt.close(fig)
    print(f"Case 2: cases={dh.cases.sum():,}; pop={dh.population.sum():,}; "
          f"top count={dh.nlargest(3,'cases').code.tolist()}; top rate={dh.nlargest(3,'rate').code.tolist()}; "
          f"r(cases,pop)={dh.cases.corr(dh.population):.3f}; r(rate,pop)={dh.rate.corr(dh.population):.3f}")


def case3(hi):
    cols = ["gdp_pc", "healthcare_access", "urban_pct", "median_age", "cases_per_100k"]
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6))
    geolib.pcp(axs[0], hi, cols, "minmax")
    axs[0].set_title("REBUILD: min-max scaling (GDP axis flattened)")
    geolib.pcp(axs[1], hi, cols, "rank",
               highlight=(hi.country == "Aldonia").to_numpy())
    axs[1].set_title("REDESIGN: percentile-rank scaling (Aldonia in orange)")
    fig.suptitle("Case 3 — One GDP outlier, not uniform GDP, flattens the min-max axis",
                 fontweight="bold", x=0.02, ha="left")
    save_fig(fig, HERE / "partA_case03.png",
             SOURCE + " n=60. Rank scaling keeps order, discards gap size; axis feet/heads show real min/max.")
    plt.close(fig)
    mm = geolib.scale_frame(hi, cols, "minmax")["gdp_pc"]
    print(f"Case 3: {(mm<0.10).sum()}/60 below 0.10; median={mm.median():.3f}; "
          f"GDP $283-$120,219; Aldonia is {120219/13009:.1f}x the second-largest")


def case4(hi):
    cols = ["gdp_pc", "healthcare_access", "urban_pct", "median_age", "cases_per_100k"]
    chain = geolib.corr_chain(hi, cols)
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6))
    geolib.pcp(axs[0], hi, cols, "minmax")
    axs[0].set_title("REBUILD: file order, min-max scaled")
    geolib.pcp(axs[1], hi, chain, "minmax")
    axs[1].set_title("REDESIGN: greedy |r| order, min-max scaled")
    fig.suptitle("Case 4 — Separating related axes hides the access/case-rate crossing (r = -0.799)",
                 fontweight="bold", x=0.02, ha="left")
    save_fig(fig, HERE / "partA_case04.png",
             SOURCE + f" n=60. Redesign order: {' -> '.join(chain)}.")
    plt.close(fig)
    print(f"Case 4: file order access/cases axes three apart; chain={chain}; "
          f"r(access,cases)={hi.healthcare_access.corr(hi.cases_per_100k):.3f}")


def case5(feats):
    c5 = pd.read_csv(DATA / "case05_flat_rates.csv")
    c5["rate"] = c5.cases / c5.population * 1e5
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8),
                            gridspec_kw={"width_ratios": [1.15, 1]})
    map_panel(axs[0], feats, dict(zip(c5.code, c5.rate)),
              "REBUILD: five quantile classes", "Cases per 100,000 residents",
              fmt="{:,.2f}", scheme="quantile")
    s = c5.sort_values("rate")
    axs[1].barh(s.code, s.rate, color=BLUE, height=0.75)
    axs[1].axvline(c5.cases.sum() / c5.population.sum() * 1e5, color=ORANGE,
                   label="Pooled rate 32.25")
    axs[1].set_xlim(0, 36); axs[1].set_xlabel("Cases per 100,000 residents")
    axs[1].set_title("REDESIGN: sorted bars from zero — nearly identical")
    axs[1].legend(fontsize=8); axs[1].tick_params(labelsize=7)
    fig.suptitle("Case 5 — Five quantile shades invent a gradient across a 7.2% spread",
                 fontweight="bold", x=0.02, ha="left")
    save_fig(fig, HERE / "partA_case05.png",
             SOURCE + " 24 districts; equal-area projection. Bars start at zero.")
    plt.close(fig)
    print(f"Case 5: rate {c5.rate.min():.2f}-{c5.rate.max():.2f}; spread="
          f"{(c5.rate.max()-c5.rate.min())/c5.rate.mean()*100:.1f}% of mean; "
          f"quantile breaks={np.round(geolib.breaks(c5.rate,'quantile',5),2)}")


def case6():
    sa = pd.read_csv(DATA / "smallarea_cases.csv")
    sa["rate"] = sa.cases / sa.population * 1e5
    pooled = sa.cases.sum() / sa.population.sum() * 1e5
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6))
    s = sa.sort_values("rate")
    axs[0].barh(s.unit, s.rate, color=[ORANGE if u == "U32" else BLUE for u in s.unit], height=0.8)
    axs[0].axvline(pooled, color="black", ls="--", label=f"Pooled {pooled:.2f}")
    axs[0].set_xlabel("Cases per 100,000 people"); axs[0].tick_params(labelsize=6)
    axs[0].set_title("REBUILD: ranked rates (U32 looks like a hotspot)"); axs[0].legend(fontsize=8)
    fl = geolib.funnel_limits(np.linspace(sa.population.min(), sa.population.max(), 200), pooled)
    axs[1].fill_between(fl.population, fl.lo, fl.hi, color=BLUE, alpha=0.15,
                        label="95% Poisson limits")
    axs[1].axhline(pooled, color="black", ls="--", label=f"Pooled {pooled:.2f}")
    axs[1].scatter(sa.population, sa.rate, s=28, color=BLUE, alpha=0.75, edgecolor="white")
    u = sa.loc[sa.unit == "U32"].iloc[0]
    axs[1].scatter([u.population], [u.rate], s=90, color=ORANGE, edgecolor="white", zorder=5)
    axs[1].annotate("U32: 9 cases / 22,000", (u.population, u.rate),
                    xytext=(8, 4), textcoords="offset points", fontsize=8)
    axs[1].set_xlabel("Population (denominator)"); axs[1].set_ylabel("Cases per 100,000 people")
    axs[1].set_title("REDESIGN: funnel plot — uncertainty widens as population falls")
    axs[1].legend(fontsize=8)
    fig.suptitle("Case 6 — U32's 4.7x rate rests on nine cases; every unit shares one true rate",
                 fontweight="bold", x=0.02, ha="left")
    save_fig(fig, HERE / "partA_case06.png", SOURCE + " 40 small units; no unit suppressed in this diagnostic.")
    plt.close(fig)
    big = sa[sa.population > 100000]
    print(f"Case 6: pooled={pooled:.2f}; U32={u.rate:.1f} ({u.rate/pooled:.1f}x) from 9/22,000; "
          f"{len(big)} units >100k span {big.rate.min():.1f}-{big.rate.max():.1f}")


def case7(dh):
    zone = dh.groupby("zone").agg(cases=("cases", "sum"), pop=("population", "sum"),
                                   income=("income_pc_usd", "mean")).reset_index()
    zone["rate"] = zone.cases / zone["pop"] * 1e5
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6))
    axs[0].scatter(dh.income_pc_usd, dh.rate, s=55, color=BLUE, alpha=0.75, edgecolor="white")
    for _, r in dh.iterrows():
        axs[0].annotate(r.code, (r.income_pc_usd, r.rate), fontsize=6,
                        xytext=(3, 3), textcoords="offset points")
    axs[0].set_xlabel("District income per head (USD)"); axs[0].set_ylabel("Cases per 100,000 residents")
    axs[0].set_title(f"REBUILD: 24 districts, r = {dh.income_pc_usd.corr(dh.rate):.3f}")
    axs[1].scatter(dh.income_pc_usd, dh.rate, s=45, color=PALETTE["muted"], alpha=0.65,
                   edgecolor="white", label="Districts (n=24)")
    axs[1].scatter(zone.income, zone.rate, s=170, color=ORANGE, edgecolor="white",
                   zorder=5, label="Zone means (n=6)")
    for _, r in zone.iterrows():
        axs[1].annotate(r.zone, (r.income, r.rate), fontsize=9, fontweight="bold",
                        xytext=(5, 5), textcoords="offset points")
    axs[1].set_xlabel("Income per head (USD)"); axs[1].set_ylabel("Cases per 100,000 residents")
    axs[1].set_title(f"REDESIGN: both scales shown; zone r = {zone.income.corr(zone.rate):.3f}")
    axs[1].legend(fontsize=8)
    fig.suptitle("Case 7 — The income/rate correlation depends on the areal scale (MAUP)",
                 fontweight="bold", x=0.02, ha="left")
    save_fig(fig, HERE / "partA_case07.png",
             SOURCE + " Zone rate is pooled cases/population; zone income is the mean of district incomes.")
    plt.close(fig)
    print(f"Case 7: district r={dh.income_pc_usd.corr(dh.rate):.3f} (n=24); "
          f"zone r={zone.income.corr(zone.rate):.3f} (n=6)")


def case8(dh, feats):
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8))
    map_panel(axs[0], feats, dict(zip(dh.code, dh.rate)),
              "REBUILD: rate choropleth (ink follows land)",
              "Cases per 100,000 residents", fmt="{:,.1f}")
    map_panel(axs[1], feats, dict(zip(dh.code, dh.rate)),
              "REDESIGN: same rate, population as symbol area",
              "Cases per 100,000 residents", fmt="{:,.1f}")
    axs[1].add_artist(axs[1].get_legend())
    geolib.prop_symbols(axs[1], feats, dict(zip(dh.code, dh.population)), max_pt=700)
    geolib.size_legend(axs[1], dh.population.to_numpy(), max_pt=700,
                       title="Population (people)", bbox_to_anchor=(1.0, 0.35),
                       fmt="{:,.0f}")
    fig.suptitle("Case 8 — Half the population occupies a twelfth of the map's ink",
                 fontweight="bold", x=0.02, ha="left")
    save_fig(fig, HERE / "partA_case08.png",
             SOURCE + " 24 districts; equal-area projection; natural breaks, 5 classes.")
    plt.close(fig)
    top5 = dh.nlargest(5, "population")
    print(f"Case 8: five most populous {top5.code.tolist()} hold "
          f"{top5.area_km2.sum()/dh.area_km2.sum()*100:.1f}% of land and "
          f"{top5.population.sum()/dh.population.sum()*100:.1f}% of population")


def radar_area(v):
    v = np.asarray(v, dtype=float)
    return 0.5 * np.sin(2 * np.pi / len(v)) * sum(v[i] * v[(i + 1) % len(v)] for i in range(len(v)))


def case9():
    rp = pd.read_csv(DATA / "region_profiles.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8),
                            subplot_kw={"projection": None})
    fig.delaxes(axs[0]); ax0 = fig.add_subplot(1, 2, 1, projection="polar")
    ang = np.linspace(0, 2 * np.pi, len(rp), endpoint=False)
    for col, colour, label in [("region_a", BLUE, "Region A"), ("region_b", ORANGE, "Region B")]:
        vals = np.r_[rp[col], rp[col].iloc[0]]; a = np.r_[ang, ang[0]]
        ax0.plot(a, vals, color=colour, label=label); ax0.fill(a, vals, color=colour, alpha=0.25)
    ax0.set_xticks(ang); ax0.set_xticklabels(rp.indicator, fontsize=8)
    ax0.set_ylim(0, 100); ax0.set_title("REBUILD: radar, file axis order", pad=18)
    ax0.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=8)
    s = rp.assign(diff=rp.region_a - rp.region_b).sort_values("diff")
    y = np.arange(len(s))
    axs[1].hlines(y, s.region_b, s.region_a, color=PALETTE["muted"], lw=2)
    axs[1].scatter(s.region_a, y, s=70, color=BLUE, label="Region A", zorder=3)
    axs[1].scatter(s.region_b, y, s=70, color=ORANGE, label="Region B", zorder=3)
    axs[1].set_yticks(y); axs[1].set_yticklabels(s.indicator)
    axs[1].set_xlim(0, 100); axs[1].set_xlabel("Rating (0-100, common scale)")
    axs[1].set_title("REDESIGN: dumbbell sorted by A-B difference")
    axs[1].legend(fontsize=8)
    fig.suptitle("Case 9 — Nearly equal means (62.3 vs 62.0); radar area is an axis-order artefact",
                 fontweight="bold", x=0.02, ha="left")
    save_fig(fig, HERE / "partA_case09.png", SOURCE + " Six indicators, each region wins three.")
    plt.close(fig)
    diffs = [radar_area(rp.region_a.values[list(p)]) - radar_area(rp.region_b.values[list(p)])
             for p in itertools.permutations(range(6))]
    print(f"Case 9: means {rp.region_a.mean():.2f} vs {rp.region_b.mean():.2f}; "
          f"file-order areas {radar_area(rp.region_a):,.0f} vs {radar_area(rp.region_b):,.0f}; "
          f"permutation area difference ranges {min(diffs):,.0f} to {max(diffs):,.0f}")


DIAGNOSES = [
    ("Case 1 — Population driving diameter, not area",
     "Conclusion invited: population is unrelated to healthcare access because the visibly large countries span the access range, while small countries barely register.",
     "Decoy ruled out: the log GDP axis is not the culprit; it correctly handles multiplicative GDP spread, and log-GDP vs access r = +0.83. Population vs access is genuinely weak (r = +0.21; log-population r = +0.27), so the honest claim is weak association, not invisibility.",
     "Mechanism: s is area in points², so s = pop_m² makes diameter proportional to population. Population ratio 589 becomes an area ratio of 589² = 346,921. Nine countries under 2.0M get s < 4 pt² (three get s < 1 pt²); Wessant swallows its neighbours. Note: the brief's self-check wording calls 589 the area ratio; 589 is the diameter ratio, and the area ratio is its square.",
     "Redesign: area carries population with declared sizes=(30, 900) pt², a real-value size legend (1, 100, 353.4M), and direct labels. The floor keeps the smallest mark readable; the declared compression is the price, stated rather than hidden."),
    ("Case 2 — A raw-count choropleth is a population map",
     "Conclusion invited: the outbreak is concentrated in D17, D13 and D09 around the capital.",
     "Decoy ruled out: those districts are not a contiguous capital cluster (zones P6, P4 and P2) and their rates (51.0, 64.0, 49.9 per 100,000) are not the three highest. Colour choice is also innocent: any sequential ramp on counts gives the same ranking.",
     "Mechanism: the missing denominator. r(cases, population) = +0.986 while r(rate, population) = -0.000. Top three by count (D17, D13, D09; 6.3-11.0M people) and by rate (D19, D20, D21; 0.7-1.8M people) overlap by zero. The map colours where people live.",
     "Redesign: choropleth of cases per 100,000 residents (denominator in the legend title, natural-break edges printed), with the raw count restored honestly as proportional-symbol area plus a size legend, so burden and risk are both visible and neither impersonates the other."),
    ("Case 3 — Min-max scaling flattened by one outlier",
     "Conclusion invited: GDP per capita barely varies; almost every country sits at the bottom of its axis.",
     "Decoy ruled out: GDP really does vary — median $2,367, interquartile range $1,516-$4,869, range $283-$120,219. The flatness is not in the data; 58 of 60 countries fall below 0.10 only after scaling.",
     "Mechanism: min-max scaling divides by a range set by Aldonia ($120,219, 9.2x the second-largest, Brightmoor at $13,009). The median country lands at 0.017. One legitimate outlier owns the axis and compresses everyone else into its foot.",
     "Redesign: percentile-rank scaling for the parallel coordinates plot, with Aldonia brushed in orange and real minima/maxima printed at each axis. Rank scaling is outlier-immune but discards gap size, which is declared on the figure; a log-GDP axis is the alternative when gap size matters."),
    ("Case 4 — Axis order separating the related pair",
     "Conclusion invited: healthcare access and case rate are unrelated because no crossing pattern appears between them.",
     "Decoy ruled out: the relationship is neither weak nor hidden by scaling alone — r(healthcare_access, cases_per_100k) = -0.799, the strongest pair in the file. In file order the two axes are three apart, with urban_pct and median_age between them, so no adjacent gap can show the crossing.",
     "Mechanism: parallel coordinates only reveal relationships between adjacent axes. File order is an accident of storage, not an analytical choice; it spends adjacency on weaker pairs and separates the pair the reader most needs to compare.",
     "Redesign: the same min-max scaling (isolating the order decision) with the greedy |r| chain healthcare_access -> cases_per_100k -> urban_pct -> median_age -> gdp_pc, chosen before looking at the picture and printed with the figure. The X-shaped waist between the first two axes is the -0.799 relationship."),
    ("Case 5 — Five quantile classes over a 7.2% spread",
     "Conclusion invited: there is a clear five-level incidence gradient across the federation.",
     "Decoy ruled out: swapping quantile for natural breaks would not rescue it. Any five-class scheme must partition 31.07-33.40 per 100,000 into five shades; quantile merely guarantees about five districts per shade regardless of whether a pattern exists.",
     "Mechanism: classification invents structure. The total spread is 2.33 per 100,000, 7.2% of the mean (32.25), with class widths of roughly 0.4-0.6. Five confident shades encode differences smaller than ordinary Poisson noise at these counts.",
     "Redesign: sorted bars from zero with the pooled rate marked. Every district reads as nearly identical, which is the finding. If a map is required, one class (or a continuous scale anchored to a meaningful range) is the honest classification."),
    ("Case 6 — A small-denominator rate read as a hotspot",
     "Conclusion invited: unit U32 is a hotspot running at nearly five times the national rate and needs intervention first.",
     "Decoy ruled out: a genuine local outbreak cannot be distinguished here, because the file states every unit shares one true rate. The ten units over 100,000 people all sit between 5.5 and 12.0 per 100,000; only small denominators produce extreme ranks.",
     "Mechanism: denominator size controls rate variance. U32 is 9 cases in 22,000 people = 40.9 per 100,000 against a pooled 8.72. One case more or less moves its rate by 4.5 points. Ranking raw small-area rates ranks noise, smallest first.",
     "Redesign: a funnel plot of rate against population with 95% Poisson limits. U32 sits outside the funnel (the only one of 40; about two false alarms are expected at 95%), which flags it for checking, not for a headline. Publish with a suppression/aggregation rule for tiny counts and state it."),
    ("Case 7 — A correlation quoted at the wrong areal scale",
     "Conclusion invited: district income and case rate are only weakly related, r = -0.308, so income is a minor factor.",
     "Decoy ruled out: this is not one outlier district. Aggregating the same 24 districts into the six zones (pooled zone rate, mean zone income) gives r = -0.889. The data did not change; the boundaries did.",
     "Mechanism: the modifiable areal unit problem (MAUP), scale effect. Averaging within zones removes within-zone variation and strengthens the ecological correlation, while n falls from 24 to 6, so the zone coefficient is both larger and less stable. Neither number is 'the' relationship.",
     "Redesign: plot both scales together — districts in grey, zone means bold and labelled — and quote each r with its n and aggregation rule. Any policy claim must name the scale at which it was measured."),
    ("Case 8 — Land area read as people",
     "Conclusion invited: this is a rural outbreak, because so much of the map is dark.",
     "Decoy ruled out: the rate itself is correctly normalized and classified. The top two natural-break classes cover 31.2% of the land but only 26.5% of the population; darkness measures hectares, not patients.",
     "Mechanism: a choropleth gives ink in proportion to land area. The five most populous districts hold 59.9% of the population on 12.6% of the land, so most people receive a twelfth of the visual weight, while large sparse districts dominate the impression.",
     "Redesign: keep the normalized rate choropleth and add population as proportional-symbol area with a real-value size legend (equivalently, a sorted population bar chart beside the map). The reader can then see risk and where the people exposed to it actually are."),
    ("Case 9 — Radar area depends on axis order",
     "Conclusion invited: Region A is stronger because its radar profile encloses visibly more area (9,933 vs 9,433).",
     "Decoy ruled out: A does not win more indicators — each region wins three of six — and the means are 62.3 vs 62.0, a 0.33-point difference on a 0-100 scale. The 5.3% area gap has no counterpart in the data.",
     "Mechanism: enclosed radar area multiplies adjacent axis values, so it is a function of the arbitrary file order. Across all 720 axis permutations the A-minus-B area difference ranges from -1,131 to +1,659: the sign, and therefore the 'winner', flips with ordering alone.",
     "Redesign: a dumbbell plot on the common 0-100 scale, sorted by A-B difference. Position carries the values, each indicator's winner is explicit, and no invented area is available to misread."),
]


def diagnosis_pdf():
    with PdfPages(HERE / "partA_diagnosis.pdf") as pdf:
        fig, ax = plt.subplots(figsize=(8.27, 11.69)); ax.axis("off")
        ax.text(0.08, 0.92, "Week 5 — Part A Diagnosis", fontsize=22, fontweight="bold", transform=ax.transAxes)
        ax.text(0.08, 0.87, "Multivariate Data & Geospatial Visualization", fontsize=13, transform=ax.transAxes)
        ax.text(0.08, 0.82, "Ahsan Ellahi\nPractice / portfolio submission\n\n"
                "Nine charts rebuilt from the brief's recipes, then diagnosed:\n"
                "conclusion and decoy, mechanism with its number, and an honest redesign.\n\n"
                "All data are synthetic and generated for CDB601220; places are fictional.\n"
                "Scripts: partA_charts.py (relative paths, seed 42).", fontsize=11,
                transform=ax.transAxes, va="top", linespacing=1.6)
        pdf.savefig(fig); plt.close(fig)
        for i, (title, concl, decoy, mech, redesign) in enumerate(DIAGNOSES, 1):
            fig = plt.figure(figsize=(8.27, 11.69))
            ax = fig.add_axes([0.07, 0.55, 0.86, 0.38]); ax.axis("off")
            ax.imshow(plt.imread(HERE / f"partA_case{i:02d}.png"))
            ax.set_title(title, fontsize=14, fontweight="bold", loc="left")
            y = 0.50
            for label, body in [("Conclusion and decoy. ", concl), ("", decoy),
                                ("Mechanism. ", mech), ("Redesign. ", redesign)]:
                text = "\n".join(textwrap.wrap(label + body, 96))
                fig.text(0.07, y, text, fontsize=9.5, va="top", linespacing=1.45)
                y -= 0.028 * (text.count("\n") + 1) + 0.018
            fig.text(0.07, 0.03, f"Part A, case {i} of 9. {SOURCE}", fontsize=7.5,
                     color=PALETTE["ink_soft"])
            pdf.savefig(fig); plt.close(fig)


def main():
    hi, dh, feats = load()
    case1(hi); case2(dh, feats); case3(hi); case4(hi); case5(feats)
    case6(); case7(dh); case8(dh, feats); case9()
    diagnosis_pdf()
    print("Wrote partA_case01.png ... partA_case09.png and partA_diagnosis.pdf")


if __name__ == "__main__":
    main()
