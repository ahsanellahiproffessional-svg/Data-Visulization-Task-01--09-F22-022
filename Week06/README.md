# Week 6 — National Grid Authority: integration checkpoint (Ahsan Ellahi)
Setup: place the provided `data/` folder and the provided `vizlib.py`, `tslib.py` and `geolib.py` beside these scripts (they are not re-committed here); install `requirements.txt` (Python 3.12).
Run order: `python3 partA_process.py`, then `python3 partB_charts.py`, then `python3 partC_figure.py`, then optionally `python3 partD_interactive.py`.
`partA_process.py` audits the raw files, writes `clean/district_grid_clean.csv`, `clean/grid_daily_clean.csv`, `clean/generation_mix_clean.csv`, `partA_audit.txt` and `partA_decisions.md`.
`partB_charts.py` reads `clean/` and writes `partB_1.png` (trend), `partB_2.png` (composition) and `partB_3.png` (relationship), each at 300 dpi with a source note.
`partC_figure.py` reads `clean/` plus `data/regions.geojson` and writes `partC_figure.png` at 300 dpi; the argument is in `partC_note.md`.
`partD_interactive.py` (bonus) reads `clean/` and writes the self-contained `partD_interactive.html`; see `partD_note.md`.
All paths are relative to this folder; seed 42 is declared in every script and no sampling or jitter is used.
Cleaned data is written only by `partA_process.py`; the raw files in `data/` are never modified.
