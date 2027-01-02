Week 3 - Python Visualization Foundations: Matplotlib & Seaborn
Ahsan Ellahi (F22-022) - practice/portfolio submission
ZIP name as briefed: W3_F22-022.zip

CONTENTS (brief's hand-in list first)
  partA_charts.py            rebuilds all nine charts + nine redesigns,
                             writes partA_figures/*.png and
                             partA_diagnosis.pdf
  partA_diagnosis.pdf        nine diagnoses, both figures per case
  partA_figures/             18 PNGs (caseNN_rebuild / caseNN_redesign)
  partB_lie_factor.py        Lie Factor audit A-F, computed in Python
  partB_output.txt           its printed output
  partC_palette.py           palette proof (simulation + OKLab dE)
  partC_palette.png          before/after swatches (300 dpi)
  partC_output.txt           its printed output (Q3/Q4 answers)
  partC_partD_deutan_check.png  whole Part D figure under simulated
                             deuteranopia
  partD_figure.py            clinical review figure script
  partD_figure.png           exported 300 dpi 2x2 figure
  partD_appendix_no_exclusion.png  same figure WITHOUT the heart-rate
                             exclusion (ethics clause appendix)
  partD_output.txt           cleaning log (Part E item 3)
  partE_justification.pdf    one page, as briefed
  partE_justification.py     regenerates that page from the data
  popout_experiment.py       bonus experiment (panels 3-4 completed)
  popout_panels.png          stimulus panels (300 dpi)
  popout_timings.csv         recorded timings, five real participants
  popout_results.png         results chart from those timings
  popout_timing_template.csv blank recording sheet
  vizlib.py                  provided course toolkit (unchanged)
  data/                      provided datasets + DATA_DICTIONARY.md
                             (included so every script runs as-is)

HOW TO RUN (Python 3.9+; pip install pandas numpy matplotlib seaborn scipy)
  python3 partA_charts.py
  python3 partB_lie_factor.py
  python3 partC_palette.py
  python3 partD_figure.py
  python3 partE_justification.py
  python3 popout_experiment.py
All paths are relative to the script folder. No absolute paths.
Seed 42 is declared in Parts A-D (no random step affects any figure;
the scatter plots all 10,000 points at alpha = 0.06). Pop-out seed
1947 (from the starter) fixes target positions.

HONEST NOTES
- All data are synthetic, generated for CDB601220.
- Every Part A self-check number in the brief is reproduced exactly,
  with one exception reported in the diagnosis: Case 9's published
  claim ("4.4% of the density above 100%") rebuilds as 1.6% under
  Seaborn's default KDE (bw_adjust=1, cut=3). The percentage is
  bandwidth-dependent; the boundary-bias mechanism is unaffected.
- BONUS: run on 2026-12-31 with five real participants (n = 5),
  administered through in-chat widgets on the same 12x18 grid
  (seed 1947, 9 targets, fixed positions, random panel order per
  participant, count typed, time measured in the widget). Recorded
  data are in popout_timings.csv; popout_results.png charts them.
  Mean seconds by panel: 1. No channel 10.20 s, 2. Colour 6.18 s,
  3. Size only 5.12 s, 4. Colour + shape 5.98 s. Honest reading: a
  strong learning / position-memory effect dominates - the targets
  occupy the same positions in every panel, so once a participant
  had seen a highlighted panel, later panels took roughly 3 s
  regardless of channel. P1 took 35.4 s on the no-channel panel,
  while participants who met highlighted panels first answered it
  in 3.4-4.3 s, and P4 counted 7 (not 9) there. These means
  therefore do not support a clean channel ranking; they mostly
  measure presentation order and memory, and are reported as found
  without overclaiming.
- Part D: no rows deleted. Heart-rate faults (29 readings >250 bpm
  + 8 at 0) and BMI sentinels (402 x 999 + 84 x 0) are set to missing
  with counts and mean shifts stated on the figure, in Part E, and
  in partD_output.txt; the no-exclusion appendix figure is included.
