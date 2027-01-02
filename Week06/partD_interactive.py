"""Week 6, Task D (bonus, D1): Task B chart 2 rebuilt interactively in Plotly.

The generation-mix composition, with hover values in MWh and percent, a
legend that filters categories, and a date-range zoom. Reads
clean/generation_mix_clean.csv and writes partD_interactive.html
(self-contained; no internet needed to open it). Seed: 42 (declared; no
sampling or jitter is used).
"""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

SEED = 42
HERE = Path(__file__).resolve().parent

GEN_COLOURS = {
    "Gas": "#0072B2", "Coal": "#56B4E9", "Furnace oil": "#999999",
    "Dam": "#009E73", "Run-of-river": "#66C2A5",
    "Solar": "#E69F00", "Wind": "#F0E442", "Imported": "#CC79A7",
}
GEN_ORDER = ["Gas", "Coal", "Furnace oil", "Dam", "Run-of-river",
             "Solar", "Wind", "Imported"]


def main():
    gen = pd.read_csv(HERE / "clean" / "generation_mix_clean.csv",
                      parse_dates=["month_start"])
    fig = go.Figure()
    for name in GEN_ORDER:
        sub = gen[gen["subsource"] == name].sort_values("month_start")
        fig.add_trace(go.Bar(
            x=sub["month_start"], y=sub["share_of_month_pct"], name=name,
            marker_color=GEN_COLOURS[name],
            customdata=sub[["mwh"]].to_numpy(),
            hovertemplate=(f"{name}<br>%{{x|%b %Y}}<br>"
                           "%{y:.1f}% of month<br>%{customdata[0]:,.0f} MWh"
                           "<extra></extra>")))
    fig.update_layout(
        barmode="stack",
        title=("Solar nearly doubles its share (4.1% to 7.9%) while total "
               "generation falls 5.0% — the shift is real, not just arithmetic"),
        xaxis_title="Month (hover for MWh; click legend entries to filter; "
                    "drag to zoom a date range)",
        yaxis_title="Share of month's generation (%)",
        yaxis_range=[0, 100],
        legend_title="Generation category (8 parts; published total is the "
                     "denominator, not a segment)",
        annotations=[dict(
            text=("Source: National Grid Authority generation file as cleaned "
                  "in Task A (synthetic, CDB601220 Week 6). Solar +82.1% in "
                  "MWh, Apr 2025-Sep 2026, against a total down 5.0%."),
            xref="paper", yref="paper", x=0, y=-0.22, showarrow=False,
            font=dict(size=10, color="#5B6573"), align="left")],
        margin=dict(b=110))
    fig.write_html(HERE / "partD_interactive.html", include_plotlyjs=True,
                   full_html=True)
    print("wrote partD_interactive.html")


if __name__ == "__main__":
    main()
