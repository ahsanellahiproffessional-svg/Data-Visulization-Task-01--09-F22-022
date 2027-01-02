"""Generate partE_justification.pdf (exactly one page). Run: python3 partE_justification.py"""
from pathlib import Path
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vizlib import PALETTE, style_defaults

HERE = Path(__file__).resolve().parent
style_defaults()

SECTIONS = [
    ("1. Which variable got which channel, and why (the budget)",
     "Position is spent first because it is read most precisely. In D1 the two variables the "
     "reader must compare country-by-country get the two positions: GDP per capita on x "
     "(log scale, because its spread is multiplicative and Aldonia at $120,219 is 9.2x the "
     "next country) and healthcare access on y (a bounded 0-100 index, so its axis keeps real "
     "bounds). Their association is the headline (r = +0.83 on log GDP). Population gets area, "
     "the next channel down the ranking: it must be ranked and roughly sized, not read exactly, "
     "so sizes=(30, 900) pt² with a real-value legend (1, 100, 353.4M) is an honest trade — "
     "strict proportionality would shrink the smallest country to 1.5 pt². Region gets hue, "
     "because hue carries identity, not amount: six categories, one Okabe-Ito colour each, "
     "circles only so shape never distorts area. In D3 position is already spent by geography, "
     "so lightness (sequential Blues, dark = more) carries the rate and symbol area carries the "
     "count — amount channels for amounts, in precision order."),
    ("2. Parallel coordinates: scaling, order, and what it revealed",
     "D2 uses percentile-rank scaling, declared on the figure. Min-max scaling lets Aldonia "
     "flatten the GDP axis (58 of 60 countries below 0.10, median 0.017) and z-scores still "
     "leave it at +7.5 sd; rank scaling is outlier-immune at the stated cost of discarding gap "
     "size, with real minima/maxima printed at each axis. The order is not eyeballed: "
     "geolib.corr_chain's greedy |r| rule, fixed before plotting, gives healthcare_access -> "
     "cases_per_100k -> urban_pct -> median_age -> gdp_pc. All 60 lines are grey and Andara "
     "(n=10) is brushed orange, one pop-out only. Two adjacent-axis relationships are visible: "
     "the X-shaped waist between access and case rate (r = -0.799) and the parallel rise from "
     "urban share to median age (r = +0.644). What a pairwise scatter matrix would not show is "
     "the whole profile at once: the same brushed countries that cross the waist also sit high "
     "on urban share and median age, so the five-variable syndrome — older, more urban, better "
     "served, lower incidence — reads as one bundle of lines, not ten separate correlations. "
     "PCA agrees a flat picture is lossy: two components hold only 83.7% of standardised variance."),
    ("3. Spatial decisions: denominator, classification, projection",
     "Denominator: cases per 100,000 residents, in words in the legend title, because a count "
     "choropleth is a population map (r(cases, population) = +0.986; r(rate, population) = "
     "-0.000). The count is restored as proportional-symbol area and a sorted bar chart, so "
     "burden and risk are both present and neither impersonates the other. Classification: five "
     "natural-break (Jenks) classes, edges printed (30.4-33.8-47.5-54.4-64.8-76.5), chosen "
     "because they maximise goodness of variance fit (GVF 0.969 vs 0.908 for quantile) on a "
     "genuinely spread rate — unlike case 5, where five classes over a 7.2% spread would invent "
     "a gradient. Projection: Lambert cylindrical equal-area, because coloured area is the "
     "encoding channel; Mercator would inflate northern districts by up to 1.236x against "
     "1.095x in the south (Part B Q4). The join was counted: 24 of 24 districts matched, zero "
     "failures. No unit was suppressed or merged: the smallest district has 186 cases among "
     "468,000 residents, so no small-count rule is triggered; had one been, the rule and count "
     "would be printed on the figure, accepting the loss of the most interesting pattern as the "
     "price of not publishing a health record with a map reference."),
    ("4. Counterfactual: the raw-count map, and who it would have pointed at",
     "Had D3 coloured raw cases, the darkest districts would have been Qilabad (D17, 5,588 "
     "cases), Mehrabad (D13, 4,048) and Ilyaspur (D09, 3,437) — the three most populous "
     "districts, with middling rates of 51.0, 64.0 and 49.9 per 100,000 — while the genuinely "
     "highest-risk districts, Sibbi East (D19, 76.5), Tarmak (D20, 74.2) and Ushkan (D21, "
     "68.8), would have looked unremarkable. The overlap between the two top-threes is zero, so "
     "every intervention the count map provokes lands in the wrong place, and repeated "
     "publication would brand Qilabad's 11.0 million residents as the outbreak's home on "
     "evidence that only says they are numerous. That reputational cost falls on residents, not "
     "on the mapmaker. Part C was designed to measure exactly this reader behaviour with the "
     "county-crime maps (count and rate top-threes also disjoint, r(crimes, population) = "
     "+0.935). Run with five readers on 2026-12-31, it gave overlaps of 3, 0, 0, 0, 0 "
     "(mean 0.60, median 0): one reader repeated the count top-three on the rate map, "
     "citing colour strength both times, while the others changed all three. R3-R5 were "
     "reported together with identical answers, so independence cannot be verified for "
     "them; even so, the session shows the denominator deciding who gets pointed at."),
]


def main():
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.axis("off")
    ax.text(0.07, 0.965, "Week 5 — Part E: Written Justification", fontsize=16,
            fontweight="bold", transform=ax.transAxes, va="top")
    ax.text(0.07, 0.94, "Ahsan Ellahi · Multivariate Data & Geospatial Visualization · "
            "All data synthetic (CDB601220); places fictional.",
            fontsize=8.5, color=PALETTE["ink_soft"], transform=ax.transAxes, va="top")
    y = 0.915
    for title, body in SECTIONS:
        ax.text(0.07, y, title, fontsize=10.5, fontweight="bold",
                transform=ax.transAxes, va="top")
        y -= 0.022
        wrapped = "\n".join(textwrap.wrap(body, 104))
        ax.text(0.07, y, wrapped, fontsize=8.8, transform=ax.transAxes, va="top",
                linespacing=1.42)
        y -= 0.0165 * (wrapped.count("\n") + 1) + 0.020
    fig.savefig(HERE / "partE_justification.pdf", bbox_inches="tight",
                facecolor=PALETTE["surface"])
    plt.close(fig)
    print("Wrote partE_justification.pdf (one page)")


if __name__ == "__main__":
    main()
