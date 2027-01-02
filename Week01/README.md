# Week 1 — Why Visualization & Choosing the Right Chart

**Author:** Ahsan Ellahi

Five notebooks, one per task in the Week 1 brief (`assignments/TASKS.md`). Each notebook
contains the code, the charts (executed, with outputs saved), and a short markdown
explanation under every chart stating why that chart type was chosen.

| Notebook | Dataset | Task |
|---|---|---|
| `task1_datasaurus.ipynb` | `data/datasaurus.csv` | Prove why we visualize: 13 datasets, near-identical statistics |
| `task2_gapminder.ipynb` | `data/gapminder.csv` | Trends, and fixing a spaghetti chart two ways |
| `task3_penguins.ipynb` | `data/penguins.csv` | Distributions, relationships, and Simpson's paradox |
| `task4_mpg.ipynb` | `data/mpg.csv` | Choosing a different chart for each of five questions |
| `task5_flights.ipynb` | `data/flights.csv` | Separating a trend from a seasonal cycle |

## Running

The provided datasets are included in `data/` so the notebooks run from a clean
checkout with no downloads. Notebooks read them by relative path (for example
`data/penguins.csv`), so run Jupyter from this folder:

```bash
jupyter notebook task1_datasaurus.ipynb
```

Requires `pandas`, `numpy`, `matplotlib` and `jupyter`.

## Rules followed on every chart

- The title states the finding, not the axis names.
- Bars start at zero; there are no dual y-axes anywhere (Task 4 Q5 uses two
  stacked panels sharing the year axis instead).
- Colour always encodes a named variable, or a single colour is used.
- Labels are selective; lines are labelled directly instead of through legends
  wherever the brief allows (the one exception is the deliberate 142-country
  anti-example in Task 2, which the brief explicitly asks to keep).
- Any excluded rows are stated on the chart itself (see Task 3, missing values).
- Only the five provided datasets are used; no external or synthetic data.
