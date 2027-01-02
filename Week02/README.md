# Week 2 — Visual Perception (Ahsan Ellahi)

Five notebooks, one per task, submitted with outputs and runnable top to bottom.
All paths are relative; run Jupyter from this folder.

| File | Contents |
|---|---|
| `task1.ipynb` | Preattentive attributes and visual search (`stimuli_search.csv`) |
| `task2.ipynb` | Gestalt principles of grouping (`stimuli_gestalt.csv`, `tips.csv`) |
| `task3.ipynb` | Cognitive load and the data-ink ratio (`car_crashes.csv`, `tips.csv`) |
| `task4.ipynb` | Channel effectiveness (`channel_trials.csv`, `iris.csv`) |
| `task5.ipynb` | Capstone redesign (`gapminder.csv`) |
| `search_results.csv` | Task 1 results — completed by one real participant (author's brother, in-chat widget, 2026-12-31) |
| `channel_results.csv` | Task 4 results — completed by one real participant (author's brother, in-chat widget, 2026-12-31) |
| `gestalt_results.csv` | Task 2 recording table — completed by one real reader (author's brother, 2026-12-31) |
| `perception_redesign.png` | Task 5 redesign, 300 dpi, `bbox_inches="tight"` |
| `bad_example_car_crashes.png` | Task 3 deliberately overloaded chart, 300 dpi |
| `data/` | The eight provided datasets, unmodified (stimulus seed 42 unchanged) |

## Participant sessions — honest status

The brief requires timing/questioning one real person in Tasks 1, 2, 4 and 5
and states that invented results are worth zero. All four sessions have now
been run with one real reader (the author's brother, 2026-12-31); no human
data have been fabricated.

- **Task 1 — done.** All 30 selected trials (the brief says "18 trials — two
  per (condition × set_size) cell", but 3 × 5 × 2 = 30; the notebook follows
  the explicit cell rule and flags the inconsistency) were presented in the
  saved order in an in-chat widget that rendered the provided stimuli and
  timed each HAAN/NAHI button response. Accuracy was 19/30 overall (colour
  8/10, shape 6/10, conjunction 5/10) with a strong yes-bias (24/30 "yes",
  including 0/5 correct on target-absent conjunction trials). Target-present
  slopes: colour −1.91, shape +57.44, conjunction +17.11 ms/item; the shape
  slope is carried by one slow trial against two flagged very fast responses
  (217 ms, 221 ms, kept in the data). Full honest analysis in `task1.ipynb`;
  raw responses in `search_results.csv`.
- **Task 2 — done.** The reader was shown the six Gestalt panels and asked
  how many groups he saw in each: proximity 4, similarity 4 (colour groups),
  enclosure 4, continuity 2 (lines), closure 2 (circles), connection 5.
  Five panels matched the true count; connection did not (5 perceived groups
  against 24 connected pairs). Answers are in `gestalt_results.csv` and
  analysed in `task2.ipynb`.
- **Task 5 — done.** The reader was shown only `perception_redesign.png` as
  a fresh reader and his one sentence is recorded verbatim in `task5.ipynb`
  (Section 5), with the judgement that he read Oman as having the highest
  life expectancy rather than the largest gain.
- **Task 4 — done.** All 30 shuffled trials were presented in an in-chat
  widget and the reader typed a percentage estimate for each. Mean absolute
  errors: length 0.115, area 0.197, position 0.400, angle 0.450, colour
  0.458, giving length > area > position > angle > colour for this reader.
  Eleven estimates were exactly 90% and the opening trials included extreme
  values (0%, 2%, 2%); all are kept as recorded and discussed honestly in
  `task4.ipynb`. Raw estimates in `channel_results.csv`.

Everything else —
stimulus rendering, Gestalt panels, load/data-ink analysis, five channel
encoders, iris comparison, capstone audit and redesign — is complete and
verified against the provided data.

## Rules followed

Object-oriented API throughout (`fig, ax = plt.subplots()`, methods on `ax`;
no implicit-pyplot drawing), one pop-out per final chart, grey context with a
single accent, Gestalt principle and preattentive attribute named for every
chart, `BAD EXAMPLE` in the title of every deliberately bad chart, bars from
zero, no dual axes, no rainbow palette for ordered data, exclusions/`n`
declared on figures, relative paths only.
