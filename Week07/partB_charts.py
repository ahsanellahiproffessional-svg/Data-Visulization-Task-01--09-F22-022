"""Week 7 Part B - four static charts, four kinds of question.
Run after partA_process.py:  python3 partB_charts.py
Writes partB_1.png .. partB_4.png at 300 dpi with source notes.
"""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from partA_process import (HERE, MODE_COLOURS, MODE_MARKERS, MODE_ORDER,
                           SOURCE_NOTE, clean_path, data_dir, ensure_clean,
                           load_toolkits)

vizlib, dashlib, geolib, tslib = load_toolkits()
vizlib.style_defaults()
INK, SOFT = vizlib.PALETTE["ink"], vizlib.PALETTE["ink_soft"]

def caption(fig, text):
    fig.text(0.01, -0.01, text, fontsize=8.5, style="italic", color=INK,
             ha="left", va="top", wrap=True)

def monthly_boardings():
    rid = pd.read_csv(clean_path("ridership_daily_clean.csv"), parse_dates=["date"])
    rid = rid[(rid.date >= "2025-04-01") & (rid.date <= "2026-08-31")].copy()
    rid["month"] = rid.date.dt.to_period("M").dt.to_timestamp()
    g = (rid.groupby(["month", "mode"])
            .agg(boardings=("boardings", "sum"), days_filed=("date", "nunique"))
            .reset_index())
    g["per_filed_day"] = g.boardings / g.days_filed
    return g

def chart1_trend():
    """Trend (daily returns): boardings per filed day by mode."""
    g = monthly_boardings()
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for mode in MODE_ORDER:
        s = g[g["mode"] == mode].sort_values("month")
        ax.plot(s.month, s.per_filed_day / 1000, color=MODE_COLOURS[mode],
                marker=MODE_MARKERS[mode], ms=4.5, lw=2.2, label=mode)
        last = s.iloc[-1]
        ax.annotate(f"{mode} {last.per_filed_day/1000:,.0f}k",
                    (last.month, last.per_filed_day / 1000),
                    textcoords="offset points", xytext=(8, 0), va="center",
                    fontsize=9, fontweight="bold", color=MODE_COLOURS[mode])
    feb = g[(g["mode"] == "Metro") & (g.month == "2026-02-01")].iloc[0]
    ax.annotate(f"Metro Feb 2026: only {int(feb.days_filed)} days filed\n"
                "(14-day gap) - plotted per filed day,\nnot as a demand collapse",
                (feb.month, feb.per_filed_day / 1000),
                textcoords="offset points", xytext=(-190, -52), fontsize=8.5,
                color=INK, arrowprops=dict(arrowstyle="-", color=SOFT))
    ax.set_title("Metro boardings per filed day rose 93%;\n"
                 "Bus boardings fell by about two-fifths", loc="left")
    ax.set_ylabel("Boardings per filed day (thousands)\n[boardings, not journeys]")
    ax.set_xlabel("Month (complete months only, Apr 2025-Aug 2026)")
    ax.set_ylim(0, None)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.legend(title="Mode", loc="upper left", ncols=4)
    fig.tight_layout()
    caption(fig, "Decision: where capacity is needed next - growth is Metro, "
                 "decline is Bus. Parameters: monthly boardings / days actually "
                 "filed that month (unfiled days are missing, never zero); "
                 "Sep 2026 excluded as a partial month.")
    vizlib.save_fig(fig, HERE / "partB_1.png", note=SOURCE_NOTE)
    plt.close(fig)
    a = g[g.month == "2025-04-01"].set_index("mode").per_filed_day
    b = g[g.month == "2026-08-01"].set_index("mode").per_filed_day
    print("B1 boardings/filed day Apr25->Aug26 % change:",
          ((b / a - 1) * 100).round(1).to_dict())

def chart2_composition():
    """Composition (fare table): share of journeys by mode, two months."""
    f = pd.read_csv(clean_path("fare_revenue_clean.csv"))
    months = ["2025-04", "2026-08"]
    share, rev_share, fare = {}, {}, {}
    for mo in months:
        x = f[f.month == mo].groupby("mode")[["trips", "revenue_pkr"]].sum()
        share[mo] = x.trips / x.trips.sum() * 100
        rev_share[mo] = x.revenue_pkr / x.revenue_pkr.sum() * 100
        fare[mo] = x.revenue_pkr / x.trips
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for row, mo in enumerate(months):
        left = 0.0
        for mode in MODE_ORDER:
            w = share[mo][mode]
            ax.barh(row, w, left=left, height=0.52, color=MODE_COLOURS[mode],
                    edgecolor="white", linewidth=1.2)
            if w > 4:
                ax.text(left + w / 2, row, f"{mode}\n{w:.1f}%", ha="center",
                        va="center", fontsize=9, fontweight="bold", color="white")
            else:
                ax.text(left + w / 2, row + (0.42 if row == 0 else -0.42), f"{mode} {w:.1f}%",
                        ha="center", va="bottom", fontsize=8.5,
                        fontweight="bold", color=MODE_COLOURS[mode])
            left += w
    ax.set_yticks(range(len(months)), ["Apr 2025", "Aug 2026"])
    ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("Share of journeys (%)  [journeys, not boardings; parts only - "
                  "'All tickets' totals excluded]")
    ax.set_title("Metro went from 27.8% to 49.4% of journeys;\n"
                 "Bus fell from 43.3% to 23.5%", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    caption(fig, "Decision: is the fare box recovering on ridership or fares? "
                 "This draws JOURNEYS. Revenue shares differ (Aug 2026 Metro "
                 f"{rev_share['2026-08']['Metro']:.1f}%, Bus {rev_share['2026-08']['Bus']:.1f}%) "
                 f"because a Metro journey earns {fare['2026-08']['Metro']:.1f} PKR vs "
                 f"Bus {fare['2026-08']['Bus']:.1f} PKR - quote the one you mean.")
    vizlib.save_fig(fig, HERE / "partB_2.png", note=SOURCE_NOTE)
    plt.close(fig)
    print("B2 journey shares:", {m: share[m].round(1).to_dict() for m in months})
    print("B2 revenue shares Aug26:", rev_share["2026-08"].round(1).to_dict())

def chart3_map(ax=None, fig=None, standalone=True):
    """Map, normalized: boardings per 1,000 residents by district."""
    d = pd.read_csv(clean_path("district_transit_clean.csv"), dtype={"code": str})
    feats = geolib.read_geojson(data_dir() / "regions.geojson")
    values = dict(zip(d.code, d.boardings_per_1000_residents))
    assert set(values) == {f["code"] for f in feats}, "join miss on map"
    if standalone:
        fig, ax = plt.subplots(figsize=(9.5, 6.2))
    edges = geolib.choropleth(
        ax, feats, values, scheme="natural", k=5, cmap="Blues",
        projection="equal_area",
        legend_title="Boardings per 1,000 residents\n(12 months to 31 Aug 2026)",
        fmt="{:,.0f}", legend_loc="upper left", legend_anchor=(1.02, 1.0))
    top = d.nlargest(3, "boardings_per_1000_residents")
    # Labels must go through the same equal-area projection as the polygons
    # (shared reference latitude), not raw lon/lat degrees.
    lat_ts = float(np.mean([pt[1] for f in feats for pt in f["ring"]]))
    for _, r_ in top.iterrows():
        lx, ly = geolib.equal_area_xy([r_.lon], [r_.lat], lat_ts=lat_ts)
        ax.annotate(f"{r_.code} {r_.district}\n{r_.boardings_per_1000_residents:,.0f}",
                    (float(lx[0]), float(ly[0])), fontsize=8, fontweight="bold", color=INK,
                    ha="center",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                              edgecolor=SOFT, alpha=0.9))
    ax.set_title("Highest boardings per 1,000 residents:\n"
                 "Lashkar (D12), Ushkan (D21), Ilyaspur (D09)", loc="left",
                 fontsize=11 if not standalone else 12)
    ax.set_axis_off()
    print("B3 Jenks breaks (boardings/1,000 residents):",
          [round(float(e)) for e in edges])
    print("B3 top3 by rate:", top[["code", "district"]].values.tolist())
    if standalone:
        fig.tight_layout()
        caption(fig, "Decision: where the next corridor goes - by rate per "
                     "1,000 residents (denominator: district population), not "
                     "raw counts. Parameters: Jenks natural breaks, 5 classes "
                     f"({', '.join(f'{e:,.0f}' for e in edges)}), equal-area "
                     "projection, sequential Blues (lightness = rate).")
        vizlib.save_fig(fig, HERE / "partB_3.png", note=SOURCE_NOTE)
        plt.close(fig)
    return edges

def chart4_relationship():
    """Relationship (routes): crowding vs punctuality, size = boardings."""
    r = pd.read_csv(clean_path("routes_clean.csv"))
    usable = r.dropna(subset=["punctuality_pct"]).copy()
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for mode in MODE_ORDER:
        s = usable[usable["mode"] == mode]
        ax.scatter(s.crowding_index, s.punctuality_pct,
                   s=s.boardings_annual / 120000, color=MODE_COLOURS[mode],
                   marker=MODE_MARKERS[mode], alpha=0.78,
                   edgecolors="white", linewidths=0.7, label=f"{mode} (n={len(s)})")
    ax.axvline(1.0, color=SOFT, lw=1.2, ls="--")
    ax.text(1.01, 64, "crowding = 1.0\n(at capacity)", fontsize=8.5, color=SOFT)
    # size legend: area encodes boardings (s is area in points^2); handles
    # are drawn at true relative area but capped so the legend stays readable
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=MODE_MARKERS[m], color="none",
                      markerfacecolor=MODE_COLOURS[m], markeredgecolor="white",
                      markersize=9, label=f"{m} (n={int((usable['mode'] == m).sum())})")
               for m in MODE_ORDER]
    for val in [10_000_000, 50_000_000, 100_000_000]:
        handles.append(Line2D([], [], marker="o", color="none",
                              markerfacecolor="white", markeredgecolor=SOFT,
                              markersize=(val / 120000) ** 0.5 / 2.2,
                              label=f"{val/1e6:.0f}m boardings/yr (bubble area)"))
    ax.set_xlabel("Crowding index (peak passengers / capacity; 1.0 = at capacity)")
    ax.set_ylabel("Route punctuality (% departures on time)")
    ax.set_title("Crowded routes are the punctual Metro/BRT ones;\n"
                 "uncrowded Bus routes are the late ones", loc="left")
    ax.legend(handles=handles, title="Mode / bubble area = annual boardings",
              loc="lower left", fontsize=8.5)
    fig.tight_layout()
    caption(fig, "Decision: crowding relief and punctuality are different "
                 "problems on different modes - do not fund one expecting the "
                 "other. Parameters: 33/36 routes (3 punctuality codes = 999 "
                 "excluded as missing); bubble AREA proportional to annual "
                 "boardings; colour+shape = mode.")
    vizlib.save_fig(fig, HERE / "partB_4.png", note=SOURCE_NOTE)
    plt.close(fig)
    print("B4 usable routes:", len(usable),
          "corr(crowding,punctuality)=", round(usable.crowding_index.corr(usable.punctuality_pct), 3))

def main():
    ensure_clean()
    chart1_trend(); chart2_composition(); chart3_map(); chart4_relationship()
    print("wrote partB_1.png .. partB_4.png (300 dpi)")

if __name__ == "__main__":
    main()
