"""Week 5 Part C: the two-map activity - stimulus maps and reader protocol.

Run: python3 partC_maps.py
Outputs: partC_map_A.png (show first, alone), partC_map_B.png (show second),
partC_two_maps.png (report only - never show before both answers are recorded),
partC_protocol_and_report.pdf. partC_reader_results.csv holds the recorded
readers and is never overwritten by this script (a header-only template is
written only if the file is missing or empty).

Reader session: run 2026-12-31 in chat, n = 5 (R1-R5). R1 and R2 answered
individually; R3-R5 were reported together as giving the same answers as R2,
so independence of administration cannot be verified for R3-R5 and strict
one-at-a-time protocol is not claimed for them. See the report PDF.
Synthetic CDB601220 data; seed 42.
"""
from pathlib import Path
import csv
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
HEADER = ["reader_id", "mapA_choice1", "mapA_choice2", "mapA_choice3", "mapA_reason",
          "mapB_choice1", "mapB_choice2", "mapB_choice3", "mapB_reason",
          "overlap_count", "notes"]


def draw_map(ax, feats, values, labels, title, legend_title, fmt):
    edges = geolib.choropleth(ax, feats, values, scheme="natural", k=5,
                              legend_title=legend_title, fmt=fmt)
    lat_ts = np.mean([p[1] for f in feats for p in f["ring"]])
    for f in feats:
        x, y = geolib.equal_area_xy(*geolib.representative_point(f["ring"]), lat_ts=lat_ts)
        ax.annotate(labels[f["code"]], (x, y), fontsize=7, ha="center", va="center",
                    bbox=dict(facecolor="white", alpha=0.65, edgecolor="none", pad=0.8))
    ax.set_title(title, fontsize=11)
    return edges


def main():
    cc = pd.read_csv(DATA / "county_crime.csv")
    cc["rate"] = cc.crimes_reported / cc.population * 1e5
    feats_all = geolib.read_geojson(DATA / "districts.geojson")
    codes = set(cc.code)
    feats = [f for f in feats_all if f["code"] in codes]
    unmatched = [f["code"] for f in feats_all if f["code"] not in codes]
    labels = dict(zip(cc.code, cc.county))
    note = ("Source: synthetic county_crime.csv + districts.geojson (CDB601220). "
            "20 counties (D01-D20) on an equal-area projection; D21-D24 have no county "
            "record and are omitted. Five natural-break classes, Blues ramp.")
    # Separate stimulus maps: identical boundaries, scheme and ramp.
    for suffix, col, title, legend, fmt in [
            ("A", "crimes_reported", "Map A — Where would you send extra police?",
             "Crimes reported (count)", "{:,.0f}"),
            ("B", "rate", "Map B — Where would you send extra police?",
             "Crimes per 100,000 residents", "{:,.0f}")]:
        fig, ax = plt.subplots(figsize=(6.2, 6.8))
        draw_map(ax, feats, dict(zip(cc.code, cc[col])), labels, title, legend, fmt)
        save_fig(fig, HERE / f"partC_map_{suffix}.png", note)
        plt.close(fig)
    # Combined figure for the report only.
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 6.2))
    draw_map(axs[0], feats, dict(zip(cc.code, cc.crimes_reported)), labels,
             "Map A: crimes reported (count)", "Crimes reported (count)", "{:,.0f}")
    draw_map(axs[1], feats, dict(zip(cc.code, cc.rate)), labels,
             "Map B: crimes per 100,000 residents", "Crimes per 100,000 residents", "{:,.0f}")
    fig.suptitle("Same counties, same scheme — only the denominator changes, and the top three change completely",
                 fontweight="bold", x=0.01, ha="left")
    save_fig(fig, HERE / "partC_two_maps.png", note + " Report figure only.")
    plt.close(fig)

    cc["rank_count"] = cc.crimes_reported.rank(ascending=False).astype(int)
    cc["rank_rate"] = cc.rate.rank(ascending=False).astype(int)
    cc["move"] = (cc.rank_count - cc.rank_rate).abs()
    top_count = cc.nlargest(3, "crimes_reported").county.tolist()
    top_rate = cc.nlargest(3, "rate").county.tolist()
    print(f"Join: {len(feats)} of 20 counties matched; unmatched polygons omitted: {unmatched}")
    print(f"r(crimes_reported, population) = {cc.crimes_reported.corr(cc.population):.3f}")
    print(f"Top 3 by count: {top_count}; top 3 by rate: {top_rate}; "
          f"overlap = {len(set(top_count) & set(top_rate))}")
    print(f"Counties moving >=3 places between rankings: {(cc.move>=3).sum()} of 20")
    readers = pd.read_csv(HERE / "partC_reader_results.csv")
    print(f"Reader experiment: run 2026-12-31, n = {len(readers)}; "
          f"overlaps {readers.overlap_count.tolist()}, "
          f"mean {readers.overlap_count.mean():.2f}, "
          f"median {readers.overlap_count.median():.0f}.")

    csv_path = HERE / "partC_reader_results.csv"
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        with open(csv_path, "w", newline="") as fh:
            csv.writer(fh).writerow(HEADER)

    protocol_pdf(cc, top_count, top_rate, unmatched)
    print("Wrote partC_map_A.png, partC_map_B.png, partC_two_maps.png, "
          "partC_protocol_and_report.pdf (reader results preserved)")


def protocol_pdf(cc, top_count, top_rate, unmatched):
    readers = pd.read_csv(HERE / "partC_reader_results.csv")
    overlaps = readers.overlap_count.tolist()
    pages = [
        ("Part C — Two-Map Reader Activity: Protocol and Report",
         ["Status: reader experiment run on 2026-12-31 in chat, n = 5 (R1-R5).",
          f"Overlaps (Map A three reappearing in Map B three): {overlaps};",
          f"mean overlap {readers.overlap_count.mean():.2f} of 3, "
          f"median {readers.overlap_count.median():.0f}.",
          "Distribution: one reader at 3/3, four readers at 0/3.",
          "",
          "Results by reader (choices in the order given):",
          "  R1  Map A: Dunmere, Grimsby, Pellbrook.",
          "      Map B: Dunmere, Grimsby, Pellbrook. Overlap 3.",
          "  R2  Map A: Netherby, Pellbrook, Dunmere.",
          "      Map B: Hollowfield, Ironbridge, Grimsby. Overlap 0.",
          "  R3, R4, R5: reported as giving the same answers as R2 on both",
          "      maps. Overlap 0 each (see caveats overleaf).",
          "",
          "Against the stimulus league tables:",
          f"  Top three by count (Map A): {', '.join(top_count)}.",
          f"  Top three by rate (Map B):  {', '.join(top_rate)}. Overlap: zero.",
          "  R1 picked exactly the count top three from Map A - and repeated",
          "  the same three on Map B, where Dunmere's rate is unremarkable.",
          "  R2-R5 picked two of the count top three plus Netherby (4th by",
          "  count, 3,031 vs Grimsby's 3,038) from Map A; from Map B they",
          "  picked Hollowfield (1st by rate) with Grimsby (5th) and",
          "  Ironbridge (6th) - dark on the rate map, but not its top three.",
          "",
          "Reasons were given in Roman Urdu and are recorded verbatim in",
          "partC_reader_results.csv, with English glosses in its notes.",
          "R1, both maps: the colour is stronger, meaning crime is higher.",
          "R2 Map A: send them where crimes / the colour are higher.",
          "R2 Map B: because the crime ratio is higher - the only reason",
          "that names the denominator, and it came with a changed triple.",
          "",
          "Stimulus check (computed from the data):",
          f"  r(crimes_reported, population) = {cc.crimes_reported.corr(cc.population):.3f}",
          f"  {(cc.move>=3).sum()} of 20 counties move three or more places between rankings;",
          "  Elmsworth (22,000 people) rises 13th to 3rd and Hollowfield (12,000) 16th to 1st.",
          f"  Join: 20 counties matched D01-D20; polygons {', '.join(unmatched)} omitted and declared.",
          "",
          "What each map is a map of: Map A is largely a map of where people live",
          "(r = +0.935 with population); Map B is a map of reported-crime risk per resident.",
          "In this small session the denominator moved four of five reported",
          "allocations completely and one not at all."]),
        ("Administration, caveats and honest limits",
         ["Protocol as administered: Map A shown first, alone, with the",
          "scripted question \"Which three counties would you send extra",
          "police to, and why?\"; then Map B with the same question. Answers",
          "were typed in chat; county names were read against the map labels",
          "(R1 typed \"Denmark\" and \"peelibrook\", read as Dunmere and",
          "Pellbrook). Reasons are verbatim Roman Urdu in the CSV.",
          "",
          "Caveats, stated plainly:",
          "- R1 and R2 answered individually in chat. R3, R4 and R5 were",
          "  reported together as giving the same answers as R2 (confirmed",
          "  when asked). Independence of administration cannot be verified",
          "  for R3-R5, so strict one-at-a-time protocol is NOT claimed for",
          "  them; their identical answers may reflect discussion or copying",
          "  rather than three independent readings. The effective number",
          "  of independently observed response patterns is two, not five.",
          "- With n = 5 (and that caveat), the mean overlap of 0.60 is a",
          "  description of this session, not an estimate of reader",
          "  behaviour in general. The median (0) and the split - one reader",
          "  unchanged, the rest fully changed - describe it better.",
          "- R1's unchanged triple is reported as the result it is: colour",
          "  strength was the stated cue on both maps, so the denominator",
          "  change did not move this reader's allocation.",
          "- No reader was briefed on denominators before answering; the",
          "  word \"ratio\" in R2's Map B reason was the reader's own.",
          "",
          "Recording sheet columns: " + ", ".join(HEADER) + ".",
          "The completed recording sheet is printed on the next page."]),
    ]
    with PdfPages(HERE / "partC_protocol_and_report.pdf") as pdf:
        for title, lines in pages:
            fig, ax = plt.subplots(figsize=(8.27, 11.69)); ax.axis("off")
            ax.text(0.07, 0.94, "\n".join(textwrap.wrap(title, 62)), fontsize=15,
                    fontweight="bold", transform=ax.transAxes, va="top")
            ax.text(0.07, 0.86, "\n".join(lines), fontsize=9.5, transform=ax.transAxes,
                    va="top", linespacing=1.55, family="DejaVu Sans")
            ax.text(0.07, 0.04, "Part C report. Synthetic CDB601220 data; fictional counties. "
                    "Reader session 2026-12-31, n = 5.", fontsize=7.5,
                    color=PALETTE["ink_soft"], transform=ax.transAxes)
            pdf.savefig(fig); plt.close(fig)
        # Completed recording sheet.
        fig, ax = plt.subplots(figsize=(11.69, 8.27)); ax.axis("off")
        ax.set_title("Part C recording sheet (completed 2026-12-31; reasons verbatim in CSV)",
                     fontsize=13, fontweight="bold", loc="left")
        cols = ["Reader", "Map A: three counties", "Map B: three counties", "Overlap /3"]
        cells = [[r.reader_id,
                  f"{r.mapA_choice1}, {r.mapA_choice2}, {r.mapA_choice3}",
                  f"{r.mapB_choice1}, {r.mapB_choice2}, {r.mapB_choice3}",
                  str(r.overlap_count)] for r in readers.itertuples()]
        table = ax.table(cellText=cells, colLabels=cols, loc="center", cellLoc="left")
        table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1, 2.2)
        ax.text(0.02, 0.08, "R3-R5 reported together as giving the same answers as R2; "
                "independence of administration cannot be verified for R3-R5.",
                fontsize=9, transform=ax.transAxes)
        pdf.savefig(fig); plt.close(fig)
        # Combined maps as final page (report only).
        fig, ax = plt.subplots(figsize=(11.69, 8.27)); ax.axis("off")
        ax.imshow(plt.imread(HERE / "partC_two_maps.png"))
        ax.set_title("Stimulus maps side by side (report only - administer separately)",
                     fontsize=12, fontweight="bold", loc="left")
        pdf.savefig(fig); plt.close(fig)


if __name__ == "__main__":
    main()
