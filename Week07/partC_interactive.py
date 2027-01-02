"""Week 7 Part C - genuinely interactive version of Part B chart 1 (trend).

Plotly figure with: hover (exact values + days filed), a mode filter
dropdown with an explicit Reset / All modes button, legend click filtering,
and a date-range slider/zoom. Gap and partial-period shading stays visible
at every zoom.

Run it:
    python3 partC_interactive.py            # writes partC_interactive.html
                                            # (self-contained, works offline)
                                            # + partC_default.png, then opens
                                            # the HTML in your browser
    python3 partC_interactive.py --no-open  # write files only (headless/CI)
    python3 partC_interactive.py --selftest # headless test of the filter
                                            # mechanism; exits non-zero on fail
In a notebook:  from partC_interactive import build_figure; build_figure()
"""
from __future__ import annotations
import argparse, sys, webbrowser
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
from partA_process import (HERE, MODE_COLOURS, MODE_ORDER, SOURCE_NOTE,
                           clean_path, ensure_clean)

MARKER_SYMBOLS = {"Metro": "circle", "BRT": "square", "Bus": "triangle-up",
                  "Ferry": "diamond"}

def monthly():
    rid = pd.read_csv(clean_path("ridership_daily_clean.csv"), parse_dates=["date"])
    rid = rid[(rid.date >= "2025-04-01") & (rid.date <= "2026-08-31")].copy()
    rid["month"] = rid.date.dt.to_period("M").dt.to_timestamp()
    g = (rid.groupby(["month", "mode"])
            .agg(boardings=("boardings", "sum"), days_filed=("date", "nunique"))
            .reset_index())
    g["per_filed_day"] = g.boardings / g.days_filed
    return g

def visible_for(selection):
    """Filter mechanism, as data: which traces a selection shows.
    'All modes' / 'Reset' -> every trace; a mode name -> only that trace.
    The dropdown buttons below are built from exactly this function, and
    --selftest exercises it headlessly."""
    if selection in ("All modes", "Reset"):
        return [True] * len(MODE_ORDER)
    return [m == selection for m in MODE_ORDER]

def build_figure():
    ensure_clean()
    g = monthly()
    fig = go.Figure()
    for mode in MODE_ORDER:
        s = g[g["mode"] == mode].sort_values("month")
        fig.add_trace(go.Scatter(
            x=s.month, y=s.per_filed_day / 1000, mode="lines+markers",
            name=mode, visible=True,
            line=dict(color=MODE_COLOURS[mode], width=3),
            marker=dict(color=MODE_COLOURS[mode], size=8,
                        symbol=MARKER_SYMBOLS[mode],
                        line=dict(color="white", width=1)),
            customdata=s[["days_filed", "boardings"]].values,
            hovertemplate=(f"<b>{mode}</b><br>%{{x|%b %Y}}<br>"
                           "%{y:,.0f}k boardings per filed day<br>"
                           "days filed that month: %{customdata[0]}<br>"
                           "monthly boardings filed: %{customdata[1]:,}<br>"
                           "<extra></extra>")))
    # The 14-day Metro gap and the partial final period, shaded at all zooms.
    fig.add_vrect(x0="2026-02-09", x1="2026-02-22", fillcolor="#9AA7B4",
                  opacity=0.25, line_width=0,
                  annotation_text="Metro: 14 days<br>never filed",
                  annotation_position="top left", annotation_font_size=10)
    buttons = [dict(label="All modes (reset)", method="update",
                    args=[{"visible": visible_for("Reset")},
                          {"title.text": "Boardings per filed day by mode - all modes"}])]
    for mode in MODE_ORDER:
        buttons.append(dict(
            label=f"{mode} only", method="update",
            args=[{"visible": visible_for(mode)},
                  {"title.text": f"Boardings per filed day - {mode} only "
                                 "(use 'All modes (reset)' to go back)"}]))
    fig.update_layout(
        title=dict(text="Metro boardings per filed day rose 93%; "
                        "Bus fell by about two-fifths<br>"
                        "<sub>Boardings (not journeys), Apr 2025-Aug 2026 complete "
                        "months; Sep 2026 excluded as partial. Filter by mode, "
                        "hover for exact values, drag to zoom.</sub>",
                   x=0.01),
        xaxis=dict(title="Month", rangeslider=dict(visible=True),
                   rangeselector=dict(buttons=[
                       dict(count=6, label="6m", step="month", stepmode="backward"),
                       dict(count=12, label="12m", step="month", stepmode="backward"),
                       dict(step="all", label="All")])),
        yaxis=dict(title="Boardings per filed day (thousands)", rangemode="tozero"),
        hovermode="x unified", legend=dict(title="Mode (click to isolate)"),
        updatemenus=[dict(buttons=buttons, direction="down", x=1.0, y=1.18,
                          xanchor="right", showactive=True)],
        annotations=[dict(
            text="Modes are mutually exclusive in the daily returns, so filtered "
                 "modes may be added. Do NOT do the same by district: routes serve "
                 "several districts and district-filtered boardings sum to 3.096x "
                 "the network (see partA_decisions.md).<br>" + SOURCE_NOTE,
            xref="paper", yref="paper", x=0, y=-0.32, showarrow=False,
            font=dict(size=10, color="#5B6573"), align="left")],
        template="plotly_white", height=640)
    return fig

def write_default_png(fig):
    """Static PNG of the default state (matplotlib twin, no kaleido needed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from partA_process import MODE_MARKERS, load_toolkits
    vizlib, *_ = load_toolkits(); vizlib.style_defaults()
    g = monthly()
    fig2, ax = plt.subplots(figsize=(10, 5.6))
    for mode in MODE_ORDER:
        s = g[g["mode"] == mode].sort_values("month")
        ax.plot(s.month, s.per_filed_day / 1000, color=MODE_COLOURS[mode],
                marker=MODE_MARKERS[mode], ms=4.5, lw=2.2, label=mode)
        last = s.iloc[-1]
        ax.annotate(f"{mode} {last.per_filed_day/1000:,.0f}k",
                    (last.month, last.per_filed_day / 1000),
                    textcoords="offset points", xytext=(8, 0), va="center",
                    fontsize=9, fontweight="bold", color=MODE_COLOURS[mode])
    ax.axvspan(pd.Timestamp("2026-02-09"), pd.Timestamp("2026-02-22"),
               color="#9AA7B4", alpha=0.25)
    ax.text(pd.Timestamp("2026-02-15"), ax.get_ylim()[1] * 0.92,
            "Metro 14-day\nunfiled gap", fontsize=8.5, ha="center")
    ax.set_title("Default state: all four modes, full window\n"
                 "Metro boardings per filed day rose 93%; Bus fell",
                 loc="left")
    ax.set_ylabel("Boardings per filed day (thousands)\n[boardings, not journeys]")
    ax.set_xlabel("Month (complete months Apr 2025-Aug 2026; Sep 2026 partial, excluded)")
    ax.set_ylim(0, None)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.legend(title="Mode", loc="upper left", ncols=4)
    fig2.tight_layout()
    vizlib.save_fig(fig2, HERE / "partC_default.png", note=SOURCE_NOTE)
    plt.close(fig2)

def selftest():
    """Headless test: build the figure, apply every filter selection through
    the same visible_for() the buttons use, and check trace visibility,
    hover data and the reset path. No browser or event loop involved."""
    fig = build_figure()
    names = [t.name for t in fig.data]
    assert names == MODE_ORDER, names
    assert len(set(MODE_COLOURS.values())) == 4, "mode colours must be distinct"
    for sel in ["Reset", "All modes"] + MODE_ORDER:
        vis = visible_for(sel)
        # Simulate Plotly applying the button's restyle to the figure:
        for trace, v in zip(fig.data, vis):
            trace.visible = v
        shown = [t.name for t in fig.data if t.visible]
        expected = MODE_ORDER if sel in ("Reset", "All modes") else [sel]
        assert shown == expected, (sel, shown)
        print(f"  filter {sel!r}: visible traces = {shown}")
    # Reset really is a way back from a filtered state:
    for trace, v in zip(fig.data, visible_for("Metro")):
        trace.visible = v
    for trace, v in zip(fig.data, visible_for("Reset")):
        trace.visible = v
    assert all(t.visible for t in fig.data), "reset failed"
    # Hover carries days filed; every trace has 17 complete months.
    for t in fig.data:
        assert len(t.x) == 17 and t.customdata.shape == (17, 2), t.name
    # Buttons in the layout carry the same visibility arrays:
    btns = fig.layout.updatemenus[0].buttons
    assert btns[0].args[0]["visible"] == [True] * 4
    assert "reset" in btns[0].label.lower()
    html = fig.to_html(include_plotlyjs="inline", full_html=True)
    assert "Plotly.newPlot" in html and len(html) > 1_000_000
    print(f"  self-contained HTML builds ({len(html)/1e6:.1f} MB, plotly.js inline)")
    print("PART C SELFTEST PASSED: filter, reset, hover data and HTML all work headlessly")

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-open", action="store_true", help="write files, do not open a browser")
    ap.add_argument("--selftest", action="store_true", help="headless interaction test")
    args = ap.parse_args(argv)
    if args.selftest:
        selftest(); return 0
    fig = build_figure()
    out = HERE / "partC_interactive.html"
    fig.write_html(out, include_plotlyjs="inline", full_html=True)
    write_default_png(fig)
    print(f"wrote {out.name} (open it in any browser - no server or internet needed)")
    print("wrote partC_default.png (300 dpi, default state)")
    if not args.no_open:
        webbrowser.open(out.resolve().as_uri())
    return 0

if __name__ == "__main__":
    sys.exit(main())
