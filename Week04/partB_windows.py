"""Part B — smoothing, windows and panel shape, computed.

Series: cleaned daily sessions (sum per day) from common_week4, complete
months only (2024-04-01 to 2025-08-31); the partial final month
(September 2025, 11 days) is excluded here and flagged in Part D.
13 wholly missing days stay NaN in the series; they are linearly
interpolated ONLY inside the decomposition, which cannot run with NaNs,
and that is stated where it happens.
Data: synthetic course data for CDB601220.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common_week4 import load_sessions
from tslib import window_report, lag_at_turn, banked_figsize, audit_index
from vizlib import PALETTE, style_defaults, save_fig

style_defaults()
hourly, daily_all, valid_per_day, audit = load_sessions()
daily = daily_all.loc[:"2025-08-31"].copy()  # complete months only
print("Cleaned daily series:", daily.index.min().date(), "to", daily.index.max().date(),
      f"({len(daily)} calendar days, {int(daily.isna().sum())} wholly missing, kept as NaN)")
print("Hourly audit before resampling:", {k: audit[k] for k in
      ["rows_raw", "duplicate_rows_removed", "sentinel_sessions_minus1",
       "expected_hours", "missing_session_hours", "wholly_missing_days"]})

print("\nB1. Window report (centred rolling mean)")
wr = window_report(daily, (7, 28, 91))
print(wr.to_string(index=False))
print("  7 days removes the weekly (day-of-week) cycle: each window holds every")
print("  weekday exactly once. 28 days also cancels the weekly cycle (4 whole")
print("  weeks) and damps month-scale wobble, at 14 days lost at each end.")
print("  91 days (13 weeks) damps quarter-scale movement and loses 45 days at")
print("  each end, hiding the most recent quarter leadership is reviewing.")
print("  Choice for Part D: 7 days, because the cycle to cancel is weekly;")
print("  longer windows remove little extra variation (see table) while")
print("  discarding the ends. A 28-day appendix version is supplied.")

print("\nB2. Three smoothers at Black Friday, 2024-11-29")
d = pd.Timestamp("2024-11-29")
raw = daily[d]
fortnight_median = daily.loc["2024-11-15":"2024-11-28"].median()
mean14 = daily.rolling(14, center=True).mean()[d]
median14 = daily.rolling(14, center=True).median()[d]
ewma14 = daily.ewm(span=14, adjust=False).mean()[d]
print(f"  raw = {raw:,.0f}; preceding-fortnight median = {fortnight_median:,.0f}")
print(f"  14-day centred mean   = {mean14:,.0f}  (spike smeared over the window)")
print(f"  14-day centred median = {median14:,.0f}  (spike rejected as an outlier)")
print(f"  EWMA span=14 trailing = {ewma14:,.0f}  (spike partly absorbed, decays after)")
print("  Monitoring dashboard: trailing EWMA — it is available today (centred")
print("  windows need future data) and still reacts to a real level shift,")
print("  while one exceptional day cannot dominate it as it does a mean.")
print("  Quarterly report: centred median — the quarter is complete, so")
print("  centring costs nothing, and the median stops one promotional day")
print("  from being read as the quarter's level; the raw spike is annotated.")

print("\nB3. Additive decomposition, period=7")
from statsmodels.tsa.seasonal import seasonal_decompose
filled = daily.interpolate(limit_direction="both")
print(f"  ({int(daily.isna().sum())} missing days linearly interpolated for this "
      "calculation only; marked here, not plotted as data.)")
res = seasonal_decompose(filled, model="additive", period=7, extrapolate_trend="period")
seasonal = pd.Series(res.seasonal, index=daily.index)
resid = pd.Series(res.resid, index=daily.index)
amp = seasonal.max() - seasonal.min()
print(f"  Weekly seasonal peak-to-trough amplitude = {amp:,.0f} sessions/day")
by_dow = seasonal.groupby(getattr(seasonal.index, "day_of_week", seasonal.index.weekday)).first()
print("  Seasonal component by weekday (Mon..Sun):",
      [f"{v:+,.0f}" for v in by_dow.values])
print(f"  Largest residual: {resid.idxmax().date()} at {resid.max():+,.0f} sessions")
print("  That is Black Friday: after trend and weekly rhythm are removed,")
print("  the promotional spike is the event left to investigate.")
try:
    seasonal_decompose(filled, model="additive", period=365, extrapolate_trend="period")
    print("  period=365 ran.")
except ValueError as e:
    print(f"  period=365 cannot run honestly here: {e}")
    print(f"  The series has {len(daily)} days, under two annual cycles (730).")
    print("  If it could run, annual seasonality (and recurring annual events")
    print("  such as Black Friday) would move out of resid into seasonal,")
    print("  shrinking the residual — but estimating 365 seasonal values from")
    print("  1.4 cycles would fit noise, so the annual component is reported")
    print("  as not estimable rather than fabricated.")

print("\nB4. Trailing vs centred, 31-day window (tslib.lag_at_turn)")
for how in ("min", "max"):
    lag = lag_at_turn(daily, 31, how=how)
    print(f"  {how}: trailing turn {lag['trailing_turn'].date()}, "
          f"centred turn {lag['centred_turn'].date()}, "
          f"lag {lag['lag_periods']} days (half-window {lag['half_window']})")
print("  A live dashboard refreshed each morning must show the trailing mean:")
print("  a centred mean needs 15 days of future data that do not exist yet.")
print("  Its caption must say so, e.g. '31-day trailing mean — turning points")
print("  appear about 15 days after they occur; the last point averages the")
print("  past month, not today.'")

print("\nB5. The window as a claim: 12 start months x 5 window lengths")
starts = pd.date_range("2024-04-01", periods=12, freq="MS")
lengths = [7, 14, 28, 56, 91]
rising = falling = 0
rows = []
for st in starts:
    row = {"start": str(st.date())}
    for w in lengths:
        seg = daily.loc[st:st + pd.Timedelta(days=w - 1)]
        x = (seg.index - st).days.values.astype(float)
        m = seg.notna().values
        slope = np.polyfit(x[m], seg.values[m], 1)[0]
        row[f"{w}d"] = round(float(slope))
        if slope > 0:
            rising += 1
        else:
            falling += 1
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))
print(f"  Rising trends: {rising} of 60; falling trends: {falling} of 60 "
      "(slopes in sessions/day per day).")
print("  Tufte's Lie Factor needs an 'effect in the data' — one true change")
print("  that the graphic exaggerates or understates. A cherry-picked window")
print("  has no such denominator: the same unchanged series genuinely rises")
print("  over some windows and falls over others, so the 'effect' is created")
print("  by the choice of frame, not distorted by the drawing. The honest")
print("  substitute is disclosure plus sensitivity: fix the window before")
print("  looking, state it on the chart, show the full series, and report")
print("  how many alternative windows reverse the sign (here, the counts")
print("  above) — a sign-flip audit instead of a ratio.")

w, h = banked_figsize(daily.rolling(7, center=True).mean().dropna().values, width=6.5)
print(f"\nPanel shape: banked-to-45deg size for the 7-day series at 6.5in wide "
      f"is {w:.2f} x {h:.2f} in (aspect ratio {w/h:.2f}:1); stated in Part E.")

# Figure: raw + three windows
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.plot(daily.index, daily.values, color=PALETTE["muted"], lw=0.8, label="Raw daily sessions (sum/day)")
for wnd, c in [(7, PALETTE["series"][0]), (28, PALETTE["series"][1]), (91, PALETTE["series"][2])]:
    r = daily.rolling(wnd, center=True).mean()
    ax.plot(r.index, r.values, color=c, label=f"{wnd}-day centred rolling mean")
ax.set_ylabel("Sessions per day (sum)")
ax.set_title("Longer windows remove little more variation but discard the ends")
ax.legend(fontsize=8, ncol=2)
save_fig(fig, "partB_windows.png",
         note="Synthetic course data (CDB601220). Complete months only; "
              "13 missing days break the raw line.")
plt.close(fig)
print("\nFigure written: partB_windows.png")
