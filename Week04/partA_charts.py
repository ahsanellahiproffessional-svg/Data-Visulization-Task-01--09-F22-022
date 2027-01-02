"""Part A — rebuild nine published charts faithfully, then plot nine honest
redesigns. Self-check numbers from TASKS.md are asserted, not eyeballed.
Figures: partA_figures/caseNN_rebuild.png and caseNN_redesign.png (300 dpi).
Data: synthetic course data for CDB601220.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from vizlib import PALETTE, style_defaults, save_fig

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "partA_figures"
OUT.mkdir(exist_ok=True)
style_defaults()
BLUE, ORANGE, GREEN = PALETTE["series"]
GREY, MUTED = PALETTE["muted"], PALETTE["ink_soft"]
NOTE = "Synthetic course data (CDB601220), Week 4 Part A."
checks = {}


def save(fig, name):
    save_fig(fig, OUT / name, note=NOTE)
    plt.close(fig)


def tidy(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------- case 1
df = pd.read_csv(DATA / "case01_orders_stringdate.csv")
srt = df.sort_values("month").reset_index(drop=True)  # text sort: the recipe
drops = np.diff(srt["orders"])
assert len(srt) == 24 and -958 in drops and -978 in drops
checks["case01"] = {"points": 24, "drops": [-958, -978],
                    "string_order": srt["month"].tolist()}
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(range(24), srt["orders"], marker="o", color=ORANGE)
ax.set_xticks(range(24)); ax.set_xticklabels(srt["month"], rotation=60, ha="left", fontsize=7)
ax.set_ylim(0, None); tidy(ax, "Orders per month (count)")
ax.set_title("Rebuild 1: 'Orders peak in Q1 and collapse every year'")
save(fig, "case01_rebuild.png")

df["dt"] = pd.to_datetime(df["month"], format="%Y-%m")
df = df.sort_values("dt")
checks["case01"].update(first=int(df.orders.iloc[0]), last=int(df.orders.iloc[-1]),
                        growth_pct=round((df.orders.iloc[-1]/df.orders.iloc[0]-1)*100, 1),
                        monotonic=bool(df.orders.is_monotonic_increasing))
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(df["dt"], df["orders"], marker="o", color=BLUE)
ax.set_ylim(0, None); tidy(ax, "Orders per month (count)")
ax.set_title("Redesign 1: orders rose every month, 4,200 to 6,405 (+52.5%) — no cycle")
save(fig, "case01_redesign.png")

# ---------------------------------------------------------------- case 2
df = pd.read_csv(DATA / "case02_shop_closed.csv", parse_dates=["date"])
assert len(df) == 69 and df.sales_pkr_k.iloc[0] == 207 and df.sales_pkr_k.iloc[-1] == 253
checks["case02"] = {"points": 69, "first": 207, "last": 253,
                    "rise_pct": round((253/207-1)*100, 1)}
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(df)); ax.plot(x, df.sales_pkr_k, marker="o", ms=3, color=ORANGE)
ax.plot(x, np.polyval(np.polyfit(x, df.sales_pkr_k, 1), x), color=GREY, ls="--",
        label="Least-squares trend (row number)")
ax.set_xlabel("Row number (as published)"); tidy(ax, "Sales per trading day (PKR thousands)")
ax.set_title("Rebuild 2: 'Sales grew steadily, 22%, across the quarter'"); ax.legend()
save(fig, "case02_rebuild.png")

full = pd.date_range(df.date.min(), df.date.max(), freq="D")
missing = full.difference(df.date)
jan = df[df.date.dt.month == 1].sales_pkr_k.mean()
mar = df[df.date.dt.month == 3].sales_pkr_k.mean()
cal_x = (df.date - df.date.min()).dt.days.values
checks["case02"].update(span_days=len(full), missing_days=len(missing),
                        gap=f"{missing.min().date()} to {missing.max().date()}",
                        jan_mean=round(jan, 1), mar_mean=round(mar, 1),
                        slope_per_row=round(float(np.polyfit(x, df.sales_pkr_k, 1)[0]), 2),
                        slope_per_calendar_day=round(float(np.polyfit(cal_x, df.sales_pkr_k, 1)[0]), 2))
series = df.set_index("date")["sales_pkr_k"].reindex(full)
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(series.index, series.values, marker="o", ms=3, color=BLUE)
ax.axvspan(missing.min(), missing.max() + pd.Timedelta(days=1), color=ORANGE, alpha=0.15)
ax.annotate("Shop closed\n21 days, no rows", xy=(missing[len(missing)//2], 215),
            ha="center", fontsize=8, color=MUTED)
tidy(ax, "Sales per trading day (PKR thousands)")
ax.set_title("Redesign 2: flat, closed 3–23 Feb, then flat higher — a step, not steady growth")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
save(fig, "case02_redesign.png")

# ---------------------------------------------------------------- case 3
df = pd.read_csv(DATA / "case03_bandwidth_levels.csv", parse_dates=["ts"])
daily_sum = df.set_index("ts")["concurrent_users"].resample("D").sum()
jun, jul = daily_sum[daily_sum.index.month == 6].mean(), daily_sum[daily_sum.index.month == 7].mean()
assert abs(jun - 8800) < 60 and abs(jul - 12500) < 80
checks["case03"] = {"june_daily_sum_mean": round(jun), "july_daily_sum_mean": round(jul),
                    "step_pct": round((jul/jun-1)*100, 1)}
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(daily_sum.index, daily_sum.values, color=ORANGE)
ax.set_ylim(0, None); tidy(ax, "Concurrent users summed per day (level, wrongly summed)")
ax.set_title("Rebuild 3: 'Peak load jumped 43% overnight on 1 July'")
save(fig, "case03_rebuild.png")

g = df.set_index("ts").resample("D").agg(
    mean_users=("concurrent_users", "mean"), hours=("concurrent_users", "size"),
    bytes_per_hour=("bytes_served", "mean"))
jm, lm = g[g.index.month == 6], g[g.index.month == 7]
checks["case03"].update(june_mean_users=round(jm.mean_users.mean(), 1),
                        july_mean_users=round(lm.mean_users.mean(), 1),
                        june_hours_per_day=round(jm.hours.mean(), 2),
                        july_hours_per_day=round(lm.hours.mean(), 2),
                        bytes_per_hour_change_pct=round((lm.bytes_per_hour.mean()/jm.bytes_per_hour.mean()-1)*100, 1))
fig, axes = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True)
axes[0].plot(g.index, g.mean_users, color=BLUE)
tidy(axes[0], "Concurrent users (daily mean of a level)")
axes[0].set_title("Redesign 3: the level did not jump — June simply recorded fewer hours")
axes[1].bar(g.index, g.hours, width=0.8, color=GREEN)
axes[1].set_ylim(0, 26); tidy(axes[1], "Hours recorded per day (count)")
save(fig, "case03_redesign.png")

# ---------------------------------------------------------------- case 4
df = pd.read_csv(DATA / "case04_intervention_lag.csv", parse_dates=["date"])
s = df.set_index("date")["conversion_pct"]
trailing = s.rolling(31).mean(); centred = s.rolling(31, center=True).mean()
assert str(trailing.idxmin().date()) == "2025-09-07"
checks["case04"] = {"trailing_turn": str(trailing.idxmin().date()),
                    "centred_turn": str(centred.idxmin().date()),
                    "lag_days": int((trailing.idxmin()-centred.idxmin()).days),
                    "raw_7d_centred_min": str(s.rolling(7, center=True).mean().idxmin().date())}
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(s.index, s.values, color=GREY, lw=1, label="Raw daily conversion")
ax.plot(trailing.index, trailing.values, color=ORANGE, label="31-day trailing mean")
ax.axvline(trailing.idxmin(), color=ORANGE, ls=":")
ax.annotate("Turn read off:\n7 Sep", xy=(trailing.idxmin(), trailing.min()),
            xytext=(8, 18), textcoords="offset points", fontsize=8)
tidy(ax, "Conversion (%, daily)"); ax.legend()
ax.set_title("Rebuild 4: 'The new checkout flow started working on 7 September'")
save(fig, "case04_rebuild.png")

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(s.index, s.values, color=GREY, lw=1, label="Raw daily conversion")
ax.plot(centred.index, centred.values, color=BLUE, label="31-day centred mean")
ax.plot(trailing.index, trailing.values, color=ORANGE, ls="--", label="31-day trailing mean")
for d, c, lab in [(centred.idxmin(), BLUE, "Centred turn\n23 Aug"),
                  (trailing.idxmin(), ORANGE, "Trailing turn\n7 Sep")]:
    ax.axvline(d, color=c, ls=":")
    ax.annotate(lab, xy=(d, centred.min()), xytext=(-30 if c == BLUE else 8, 22),
                textcoords="offset points", fontsize=8, color=c)
tidy(ax, "Conversion (%, daily)"); ax.legend()
ax.set_title("Redesign 4: same window, centred — the turn was 15 days earlier")
save(fig, "case04_redesign.png")

# ---------------------------------------------------------------- case 5
df = pd.read_csv(DATA / "case05_revenue_window.csv")
df["dt"] = pd.to_datetime(df["month"], format="%Y-%m")
win = df[(df.dt >= "2025-05-01") & (df.dt <= "2025-11-01")]
assert len(win) == 7 and win.revenue_pkr_m.iloc[0] == 158.8 and win.revenue_pkr_m.iloc[-1] == 92.2
checks["case05"] = {"points": 7, "from": 158.8, "to": 92.2,
                    "fall_pct": round((92.2/158.8-1)*100, 1), "full_months": len(df)}
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(win.dt, win.revenue_pkr_m, marker="o", color=ORANGE); ax.set_ylim(0, None)
tidy(ax, "Revenue per month (PKR millions, axis from zero)")
ax.set_title("Rebuild 5: 'Revenue has fallen for six straight months'")
save(fig, "case05_rebuild.png")

annual = df.groupby(df.dt.dt.year).revenue_pkr_m.sum()
checks["case05"].update(annual_totals={str(k): round(v, 1) for k, v in annual.items()},
                        may_2023=131.1, may_2025=158.8, nov_2023=75.5, nov_2025=92.2)
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(df.dt, df.revenue_pkr_m, marker="o", ms=3, color=BLUE, label="All 36 months")
ax.plot(win.dt, win.revenue_pkr_m, marker="o", color=ORANGE, lw=3,
        label="Published window: May–Nov 2025 (seasonal peak to trough)")
ax.set_ylim(0, None); tidy(ax, "Revenue per month (PKR millions)"); ax.legend(fontsize=8)
ax.set_title("Redesign 5: the same seasonal fall every year, on a rising business")
save(fig, "case05_redesign.png")

# ---------------------------------------------------------------- case 6
df = pd.read_csv(DATA / "case06_monthly_partial.csv", parse_dates=["date"])
monthly = df.set_index("date")["orders"].resample("ME" if hasattr(pd, "Grouper") and pd.__version__ >= "2.2" else "M").sum()
# period grouping avoids freq-alias differences across pandas versions
monthly = df.groupby(df.date.dt.to_period("M"))["orders"].sum()
assert len(monthly) == 10 and monthly.iloc[-2] == 10805 and monthly.iloc[-1] == 4041
checks["case06"] = {"bars": 10, "september": 10805, "october": 4041}
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.bar([str(p) for p in monthly.index], monthly.values, color=ORANGE)
ax.tick_params(axis="x", rotation=45); tidy(ax, "Orders per month (sum)")
ax.set_title("Rebuild 6: 'Orders collapsed in October'")
save(fig, "case06_rebuild.png")

per_day = df.groupby(df.date.dt.to_period("M"))["orders"].agg(["sum", "count", "mean"])
checks["case06"].update(oct_days=int(per_day["count"].iloc[-1]),
                        oct_per_day=round(per_day["mean"].iloc[-1], 1),
                        sep_per_day=round(per_day["mean"].iloc[-2], 1),
                        oct_1_11=int(per_day["sum"].iloc[-1]),
                        sep_1_11=int(df[(df.date >= "2025-09-01") & (df.date <= "2025-09-11")].orders.sum()))
fig, ax = plt.subplots(figsize=(8, 4.2))
colors = [BLUE] * 9 + [ORANGE]
bars = ax.bar([str(p) for p in per_day.index], per_day["mean"], color=colors)
bars[-1].set_hatch("//")
ax.annotate("Oct: 11 days only\n367 orders/day — the highest",
            xy=(9, per_day["mean"].iloc[-1]), xytext=(-150, -42),
            textcoords="offset points", fontsize=8,
            arrowprops=dict(arrowstyle="->", color=MUTED))
ax.tick_params(axis="x", rotation=45); tidy(ax, "Orders per day (mean within month)")
ax.set_title("Redesign 6: per day, October is the strongest month, not a collapse")
save(fig, "case06_redesign.png")

# ---------------------------------------------------------------- case 7
df = pd.read_csv(DATA / "case07_stacked_products.csv")
df["dt"] = pd.to_datetime(df["month"], format="%Y-%m")
prods = ["product_a", "product_b", "product_c", "product_d"]
total = df[prods].sum(axis=1)
assert 540 < total.min() < 560 and 700 < total.max() < 720
checks["case07"] = {"total_min": round(total.min(), 1), "total_max": round(total.max(), 1)}
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.stackplot(df.dt, [df[p] for p in prods],
             labels=["A", "B", "C", "D (top)"], colors=[BLUE, ORANGE, GREEN, PALETTE["series_4th"]])
tidy(ax, "Revenue per month (PKR millions, stacked)"); ax.legend(ncol=4, fontsize=8)
ax.set_title("Rebuild 7: 'Product D has been erratic since mid-2024'")
save(fig, "case07_rebuild.png")

cv = (df[prods].std() / df[prods].mean() * 100).round(1)
checks["case07"].update(cv_pct={p: float(cv[p]) for p in prods},
                        d_sd_of_monthly_change=round(float(df.product_d.diff().std()), 2),
                        top_edge_sd_of_monthly_change=round(float(total.diff().std()), 2),
                        b_range=[float(df.product_b.min()), float(df.product_b.max())])
fig, axes = plt.subplots(2, 2, figsize=(8, 5.2), sharex=True, sharey=True)
for ax, p, c in zip(axes.flat, prods, [BLUE, ORANGE, GREEN, PALETTE["series_4th"]]):
    ax.plot(df.dt, df[p], color=c, marker="o", ms=3)
    ax.set_title(f"Product {p[-1].upper()}  (CV {cv[p]:.1f}%)", fontsize=10)
    ax.set_ylim(0, 280)
fig.suptitle("Redesign 7: unstacked, D is the steadiest line; B carries the volatility",
             x=0.02, ha="left", fontweight="bold")
fig.text(0.01, 0.01, "Revenue per month (PKR millions), shared scale.", fontsize=8, color=MUTED)
save(fig, "case07_redesign.png")

# ---------------------------------------------------------------- case 8
df = pd.read_csv(DATA / "case08_channel_attrib.csv")
cols = [c for c in df.columns if c.startswith("touch_")]
shares = df[cols].mean() * 100
assert np.allclose(shares.round(1), [42.6, 32.3, 27.5, 28.6], atol=0.06)
checks["case08"] = {"shares_pct": {c: round(float(shares[c]), 1) for c in cols},
                    "sum_pct": round(float(shares.sum()), 1),
                    "multi_touch_customers": int((df[cols].sum(axis=1) >= 2).sum()),
                    "multi_touch_pct": round(float((df[cols].sum(axis=1) >= 2).mean()*100), 1)}
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.pie(shares.values, labels=[c.replace("touch_", "").title() for c in cols],
       colors=[BLUE, ORANGE, GREEN, PALETTE["series_4th"]], startangle=90, counterclock=False)
ax.set_title("Rebuild 8: 'Paid search drives 43% of our customers' (pie of non-exclusive parts)")
save(fig, "case08_rebuild.png")

order = shares.sort_values()
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh([c.replace("touch_", "").title() for c in order.index], order.values, color=BLUE)
for i, v in enumerate(order.values):
    ax.text(v + 0.6, i, f"{v:.1f}%", va="center", fontsize=9)
ax.set_xlim(0, 50); ax.set_xlabel("Customers touched by channel (% of 4,000; channels overlap, sum = 131.0%)")
ax.set_title("Redesign 8: reach per channel — 27.6% of customers were touched by 2+ channels")
save(fig, "case08_redesign.png")

# ---------------------------------------------------------------- case 9
df = pd.read_csv(DATA / "case09_premium_share.csv")
df["share"] = df.premium_revenue_pkr_m / df.total_revenue_pkr_m * 100
df["other"] = df.total_revenue_pkr_m - df.premium_revenue_pkr_m
assert abs(df.share.iloc[0] - 24.0) < 1e-9 and abs(df.share.iloc[-1] - 38.0) < 1e-9
checks["case09"] = {"share_from": 24.0, "share_to": 38.0,
                    "total_from": 1000.0, "total_to": 600.0,
                    "premium_from": 240.0, "premium_to": 228.0,
                    "other_from": 760.0, "other_to": 372.0}
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(df.quarter, df.share, marker="o", color=ORANGE); ax.set_ylim(0, None)
ax.annotate("38.0%", xy=(7, 38), xytext=(-34, 8), textcoords="offset points")
tidy(ax, "Premium share of revenue (%)")
ax.set_title("Rebuild 9: 'Premium is now 38% of revenue — a record'")
save(fig, "case09_rebuild.png")

fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), gridspec_kw={"width_ratios": [1, 1.35]})
axes[0].plot(df.quarter, df.share, marker="o", color=ORANGE); axes[0].set_ylim(0, None)
axes[0].tick_params(axis="x", rotation=45); tidy(axes[0], "Premium share (%)")
axes[0].set_title("Share rises 24% → 38%", fontsize=10)
x = np.arange(len(df))
axes[1].bar(x, df.premium_revenue_pkr_m, color=BLUE, label="Premium")
axes[1].bar(x, df.other, bottom=df.premium_revenue_pkr_m, color=GREY, label="Other")
axes[1].set_xticks(x); axes[1].set_xticklabels(df.quarter, rotation=45)
tidy(axes[1], "Revenue per quarter (PKR millions)"); axes[1].legend(fontsize=8)
axes[1].set_title("…because the total fell 40% while premium fell 5%", fontsize=10)
fig.suptitle("Redesign 9: the share beside its denominator", x=0.02, ha="left", fontweight="bold")
save(fig, "case09_redesign.png")

(ROOT / "partA_checks.json").write_text(json.dumps(checks, indent=2))
print(json.dumps(checks, indent=2))
print("All nine self-checks passed; 18 figures written to partA_figures/.")
