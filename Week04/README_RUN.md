# Week 4 — Time-Series, Proportions & Hierarchies

Ahsan Ellahi (F22-022). All data are synthetic course data generated for
CDB601220, supplied in `data/`; no number describes a real business.
Only the provided data were used.

## Run

```bash
pip install pandas numpy matplotlib seaborn scipy statsmodels squarify reportlab
python3 partA_charts.py     # 9 rebuilds + 9 redesigns, self-checks asserted
python3 partB_windows.py    # printed output in partB_output.txt
python3 partC_shares.py     # legality tests + the two stimuli
python3 partD_figure.py     # partD_figure.png (300 dpi) + 28-day appendix
python3 build_pdfs.py       # partA_diagnosis.pdf, partC_answers.pdf,
                            # partE_justification.pdf (one page)
```

`vizlib.py` / `tslib.py` are the course toolkits, unchanged.
`common_week4.py` holds the audited cleaning shared by Parts B and D
(each fault, rule and count is stated there and in Part E).
All paths are relative; scripts run from this folder.

## Contents vs the brief's hand-in list

| Brief | Here |
|---|---|
| `partA_charts.py` | yes (+ `partA_figures/` 18 PNGs, `partA_checks.json`, `partA_output.txt`) |
| `partA_diagnosis.pdf` | yes — 9 cases, both figures per case |
| `partB_windows.py` + printed output | yes (+ `partB_output.txt`, `partB_windows.png`) |
| `partC_shares.py` + `pie_ranking_results.csv` + two stimuli | yes — session run 2026-12-31, see below |
| `partD_figure.py`, `partD_figure.png` | yes (+ 28-day appendix figure) |
| `partE_justification.pdf` (one page) | yes, exactly one page |
| `partF_cycle.py` (bonus, optional) | not attempted: it requires sourcing an external dataset, and this submission uses only the provided data |

## Part C reader experiment — completed 2026-12-31

One real reader ("reader 1") completed both stimuli unaided through an
in-chat widget: pie first, then sorted bars, no values shown, first
complete answer recorded, timed from display to answer.

| Stimulus | Order given | Seconds | Letters wrong | True order |
|---|---|---|---|---|
| pie | ABCDEFGH | 30.9 | 5 | ABCHGDEF |
| sorted_bars | ABCDEFGH | 37.8 | 5 | ABCHGDEF |

The reader gave the alphabetical order both times. The top three are
correct only because the file order starts with the three largest shares;
positions 4–8 are all wrong. With n=1 and an alphabetical response on
both stimuli, this supports no pie-vs-bars claim either way — see
`partC_answers.pdf` (C2–C3) for the honest reading. The timed runner
remains available for repeat sessions:

```bash
python3 partC_shares.py --run-reader
```

Note: running it overwrites `pie_ranking_results.csv`, so keep a copy of
the recorded session first.

## Notes on two brief items

- Part B.3 asks for `seasonal_decompose(..., period=365)`. The cleaned
  series has 518 days, under the 730 needed for two annual cycles, so it
  cannot run honestly; `partB_windows.py` reports the error and what would
  move from `resid` to `seasonal` if it could, instead of fabricating it.
- Part D's six sessions faults, as found: mixed day-first/ISO timestamps,
  286 duplicate rows, 287 sentinel `sessions = -1` hours, inconsistent
  device labels, 312 unrecorded hours including 13 wholly missing days,
  and a partial final month (September 2025, 11 days). The catalogue adds
  one duplicate SKU and seven negative-net SKUs, handled in Part E.
