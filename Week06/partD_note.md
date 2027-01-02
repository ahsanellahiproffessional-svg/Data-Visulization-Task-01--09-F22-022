# Week 6, Task D (bonus, D1) — interactive generation mix

`partD_interactive.py` rebuilds Task B chart 2 (monthly generation shares,
April 2025 to September 2026) in Plotly and writes `partD_interactive.html`,
which is self-contained and opens in a browser with no internet connection.

What the interaction lets a reader do that the static version cannot: hover
any segment to read its exact share and MWh for that month, click legend
entries to isolate a category (for example solar alone against the rest),
and drag to zoom into a date range — so the solar claim can be checked
month by month instead of trusted from two annotations.

What it lets them do that I would rather they did not: filter categories out
until the remaining stack no longer sums to the whole, then read the
surviving shares as if they were still shares of total generation — the
exact part-to-whole error Task A removed from the file, now available at
the click of a legend entry.
