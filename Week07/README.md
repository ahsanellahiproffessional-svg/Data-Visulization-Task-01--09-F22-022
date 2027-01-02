# Week 7 - The dashboard: one screen, six weeks (Ahsan Ellahi)
Place the course `data/` folder and `vizlib.py`, `tslib.py`, `geolib.py`,
`dashlib.py` beside these scripts (raw data is not re-committed, per brief).
1. `python3 partA_process.py` - audit; writes `clean/`, `partA_audit.txt`, `partA_decisions.md`.
2. `python3 partB_charts.py` - writes `partB_1.png` to `partB_4.png` (300 dpi).
3. `python3 partC_interactive.py` - writes/opens `partC_interactive.html` + `partC_default.png`.
   `--no-open` writes files only; `--selftest` tests the filter headlessly.
4. `python3 partD_screen.py` - writes `partD_screen.png` (5 panels, 300 dpi).
`partC_contract.md` is the interaction contract; `partE_note.md` is the note.
Cleaned data is written only by `partA_process.py`; raw files are unmodified.
No absolute paths; seed 20261231 declared in Part A (pipeline is deterministic).
