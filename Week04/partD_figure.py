"""Part D — the 2x2 e-commerce review figure (300 dpi).

Panel 1: daily sessions (sum/day), raw in grey, 7-day centred rolling mean
         named in the title; partial final month shaded; missing days break
         the line. Appendix: same panel with a 28-day window.
Panel 2: day-of-week x hour-of-day heatmap of mean sessions (sequential).
Panel 3: treemap, category -> subcategory net revenue, one hue per parent,
         values printed (area is the weakest channel, Week 2).
Panel 4: same subcategories as sorted horizontal bars with values printed.
Cleaning and fault handling: common_week4.py (audited, rules stated there).
Data: synthetic course data for CDB601220.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from common_week4 import load_sessions, load_catalogue
from tslib import treemap, audit_index, banked_figsize
from vizlib import PALETTE, style_defaults, save_fig

style_defaults()
hourly, daily, valid_per_day, audit = load_sessions()
cat_df, table, cat_audit = load_catalogue()
print("Sessions audit:", audit)
print("Catalogue audit:", cat_audit)
print("Hourly index audit:", audit_index(hourly.dropna(subset=["sessions"]), "h"))

# Self-check against shares_eight.csv
given = pd.read_csv("data/shares_eight.csv").set_index("subcategory")["share_pct"]
merged = table.set_index("subcategory").join(given.rename("given_pct"))
merged["diff_pp"] = merged["share_pct"] - merged["given_pct"]
print(merged[["category", "net_revenue_pkr_m", "share_pct", "given_pct", "diff_pp"]].round(2))
assert merged["diff_pp"].abs().max() < 0.3, "subcategory shares off by >0.3pp"

PARENT_HUE = {"Mobile": PALETTE["series"][0], "Computing": PALETTE["series"][1],
              "Audio & Imaging": PALETTE["series"][2], "Lifestyle": PALETTE["series_4th"]}


def shade(hex_color, alpha):
    import matplotlib.colors as mc
    rgb = np.array(mc.to_rgb(hex_color))
    return tuple(rgb * alpha + (1 - alpha) * np.ones(3))


# One hue per parent; lighter shade for the smaller subcategory in each parent.
colors = []
for cat, grp in table.groupby("category", sort=False):
    ranks = grp["net_revenue_pkr_m"].rank(ascending=False)
    for idx, rank in ranks.items():
        colors.append((idx, shade(PARENT_HUE[cat], 1.0 if rank == 1 else 0.55)))
color_by_idx = dict(colors)
table["color"] = [color_by_idx[i] for i in table.index]

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
(ax1, ax2), (ax3, ax4) = axes

# ---- Panel 1
roll7 = daily.rolling(7, center=True).mean()
ax1.plot(daily.index, daily.values, color=PALETTE["muted"], lw=0.8,
         label="Raw daily sessions")
ax1.plot(roll7.index, roll7.values, color=PALETTE["series"][0], lw=2.2,
         label="7-day centred rolling mean")
ax1.axvspan(pd.Timestamp("2025-09-01"), daily.index.max() + pd.Timedelta(days=1),
            color=PALETTE["series"][1], alpha=0.12)
ax1.annotate("Sep 2025:\npartial month\n(11 days)", xy=(pd.Timestamp("2025-09-05"), 95000),
             fontsize=7.5, color=PALETTE["ink_soft"], ha="center")
ax1.annotate("Black Friday\n29 Nov 2024: 113,710", xy=(pd.Timestamp("2024-11-29"), 113710),
             xytext=(-95, -6), textcoords="offset points", fontsize=8,
             arrowprops=dict(arrowstyle="->", color=PALETTE["ink_soft"]))
ax1.set_ylabel("Sessions per day (sum)")
ax1.set_title("Traffic is growing once the weekly rhythm is averaged out\n"
              "(7-day centred rolling mean; raw daily sum in grey)", fontsize=11)
ax1.legend(fontsize=8)
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))

# ---- Panel 2
h = hourly.dropna(subset=["sessions"]).copy()
h["dow"] = getattr(h.index, "day_of_week", h.index.weekday)
h["hour"] = h.index.hour
pivot = h.groupby(["dow", "hour"])["sessions"].mean().unstack()
im = ax2.imshow(pivot.values, aspect="auto", cmap=PALETTE["sequential"])
ax2.set_xticks(range(0, 24, 3)); ax2.set_xticklabels(range(0, 24, 3))
ax2.set_yticks(range(7)); ax2.set_yticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
ax2.set_xlabel("Hour of day"); ax2.set_ylabel("Day of week")
ax2.grid(False)
peak = np.unravel_index(np.argmax(pivot.values), pivot.shape)
ax2.set_title(f"The week has a rhythm: weekends peak near {peak[1]:02d}:00\n"
              "(mean sessions per hour)", fontsize=11)
cb = fig.colorbar(im, ax=ax2, shrink=0.9)
cb.set_label("Mean sessions per hour")

# ---- Panel 3
labels = [f"{r.subcategory}\n({r.category})" for r in table.itertuples()]
treemap(ax3, table["net_revenue_pkr_m"].values, labels=labels,
        values=table["net_revenue_pkr_m"].values,
        colors=table["color"].tolist(), fontsize=8, value_fmt="PKR {:,.0f}m")
ax3.set_title("Where the money sits: Phones alone are a quarter of net revenue\n"
              "(treemap area = net revenue; one hue per category)", fontsize=11)

# ---- Panel 4
bars_table = table.sort_values("net_revenue_pkr_m")
ax4.barh(bars_table["subcategory"], bars_table["net_revenue_pkr_m"],
         color=bars_table["color"].tolist())
for i, r in enumerate(bars_table.itertuples()):
    ax4.text(r.net_revenue_pkr_m + 6, i,
             f"PKR {r.net_revenue_pkr_m:,.0f}m ({r.share_pct:.1f}%)",
             va="center", fontsize=8.5)
ax4.set_xlim(0, bars_table["net_revenue_pkr_m"].max() * 1.38)
ax4.set_xlabel("Net revenue over the period (PKR millions, sum)")
ax4.set_title("By how much: the same eight, ranked exactly\n"
              "(sorted bars; length beats area for comparison)", fontsize=11)

fig.suptitle("E-commerce weekly review — traffic trend, weekly rhythm, and where revenue sits",
             x=0.01, ha="left", fontsize=15, fontweight="bold")
fig.tight_layout(rect=[0, 0.03, 1, 0.95])
note = ("Source: synthetic course data (CDB601220), sessions_hourly.csv + revenue_catalogue.csv, "
        "2024-04-01 to 2025-09-11. Cleaning: day-first slash dates parsed separately; "
        f"{audit['duplicate_rows_removed']} duplicate rows and {audit['sentinel_sessions_minus1']} "
        "sentinel (sessions=-1) hours removed; "
        f"{audit['wholly_missing_days']} wholly missing days break the line; "
        "September 2025 is a partial month (11 days), shaded, never compared as a month. "
        f"Catalogue: 1 duplicate SKU removed; {cat_audit['negative_net_skus']} negative-net SKUs "
        f"(PKR {cat_audit['negative_net_total_pkr_m']:.2f}m) kept in subcategory totals, listed in Part E, "
        "never drawn as area. No 'Other' bucket: all 8 subcategories shown.")
import textwrap
save_fig(fig, "partD_figure.png", note="\n".join(textwrap.wrap(note, 175)))
plt.close(fig)
print("Written: partD_figure.png (300 dpi)")

# Appendix: 28-day version of panel 1 (window sensitivity, Part E ethics clause)
fig, ax = plt.subplots(figsize=(10, 4.6))
roll28 = daily.rolling(28, center=True).mean()
ax.plot(daily.index, daily.values, color=PALETTE["muted"], lw=0.8, label="Raw daily sessions")
ax.plot(roll28.index, roll28.values, color=PALETTE["series"][1],
        label="28-day centred rolling mean")
ax.set_ylabel("Sessions per day (sum)")
ax.set_title("Appendix: 28-day centred rolling mean — same direction as the 7-day version")
ax.legend(fontsize=8)
save_fig(fig, "partD_appendix_28day.png",
         note="Synthetic course data (CDB601220). Window sensitivity check for Part E.")
plt.close(fig)
print("Written: partD_appendix_28day.png")
print("Banked size for panel-1 series at 6.5in wide:",
      tuple(round(v, 2) for v in banked_figsize(roll7.dropna().values, width=6.5)))
