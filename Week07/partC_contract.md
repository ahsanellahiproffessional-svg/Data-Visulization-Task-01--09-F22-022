# Part C - interaction contract

**View:** Part B chart 1 (trend) as a Plotly figure - monthly boardings per
filed day by mode, Apr 2025-Aug 2026. Run `python3 partC_interactive.py`
(it writes and opens the self-contained `partC_interactive.html`; no server
or internet needed), `--no-open` for headless, `--selftest` to test the
filter mechanism without a browser. `partC_default.png` is the default state.

**Default state (what a reader who never touches it sees):** all four modes
over the full complete-month window, Metro rising 93% per filed day and Bus
falling 41%, with the Metro 14-day unfiled gap (9-22 Feb 2026) shaded and
labelled, Sep 2026 excluded as a partial month, and the unit stated as
boardings, not journeys.

**Controls - what each changes, what it does not, and the way back:**

| Control | Changes | Does not change | Way back |
|---|---|---|---|
| Mode dropdown ("Metro only", etc.) | Which mode traces are visible; title names the filter | Data, axis scale (y stays anchored at zero), gap shading, unit | "All modes (reset)" is the first dropdown item |
| Legend click / double-click | Isolates/restores a mode | Same as above | Double-click legend, or the reset item |
| Date-range slider, 6m/12m buttons, drag-zoom | Visible date window only | Values (monthly, per filed day), shading, exclusions | "All" range button / double-click plot |
| Hover | Shows exact value, days filed that month, monthly boardings filed | Nothing - read-only | Move the pointer |

**The wrong conclusion this control makes easy - and what was done about it.**
Two were designed against. (1) *Zooming onto the gap or the partial tail:*
a reader can zoom to Feb 2026 or to the end of the series and read missing
filing as collapsing demand. The gap is therefore shaded at every zoom,
values are per *filed* day with days-filed in the hover, and Sep 2026 (Bus
and Ferry stopped filing after 21 Sep) is not in the data at all - the
control cannot reach it. (2) *Adding filtered views up:* filtering by mode
is safe here because each daily row belongs to exactly one mode, so modes
may be summed; the same move by district would credit multi-district routes
to every district they serve and sum to 3.096x the network
(`overlap_factor`, Part A). No district filter is offered, and the figure
caption says why, with the number.
