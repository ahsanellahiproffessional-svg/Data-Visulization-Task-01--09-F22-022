"""
Bonus - Week 1 preattentive experiment, rebuilt in code (panels 3 and 4
completed: size only, then colour AND shape together).

Run:  python3 popout_experiment.py
Outputs: popout_panels.png (the four stimulus panels, 300 dpi),
         popout_timing_template.csv (blank recording sheet),
         popout_results.png (chart of the recorded timings in
         popout_timings.csv).

STATUS: the human-participant part was run on 2026-12-31 with five
real participants (n = 5), administered through in-chat widgets using
the same 12x18 grid, seed 1947, and 9 targets in fixed positions.
Panel order was randomised per participant and recorded; each
participant typed the count and the widget measured the time.
popout_timings.csv holds the recorded seconds, counts, and
presentation orders. Re-running this script charts mean seconds by
panel with individual times as a strip plot over a faded bar, zero
baseline, and a source note carrying n and the randomisation method.

Honest reading: a strong learning / position-memory effect dominates.
Because the 9 targets sit in the same positions in every panel, once
a participant had seen a highlighted panel they knew where the 3s
were, and later panels took roughly 3 s regardless of channel. P1,
whose no-channel panel came third but who still searched it fully,
took 35.4 s there, while participants who met highlighted panels
first answered no-channel in 3.4-4.3 s. P4 counted 7 (not 9) on the
no-channel panel. The panel means therefore do NOT support a clean
channel ranking; they mostly measure order and memory, and are
reported as found without overclaiming.
"""
from __future__ import annotations

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vizlib import PALETTE, save_fig, style_defaults

ROOT = os.path.dirname(os.path.abspath(__file__))
style_defaults()
ROWS, COLS = 12, 18
TARGET = "3"
N_TARGETS = 9
SEED = 1947
PANELS = ["1. No channel", "2. Colour", "3. Size only",
          "4. Colour + shape"]


def make_grid(seed=SEED):
    """A grid of digits with exactly N_TARGETS threes, in fixed positions."""
    rng = np.random.default_rng(seed)
    others = [d for d in "0123456789" if d != TARGET]
    grid = np.array([[rng.choice(others) for _ in range(COLS)]
                     for _ in range(ROWS)], dtype=object)
    flat = rng.choice(ROWS * COLS, size=N_TARGETS, replace=False)
    for k in flat:
        grid[k // COLS, k % COLS] = TARGET
    return grid


def draw(ax, grid, title, colour=False, size=False, shape=False):
    ax.set_xlim(-0.5, COLS - 0.5)
    ax.set_ylim(-0.5, ROWS - 0.5)
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_title(title, fontsize=10.5, loc="left")
    for r in range(ROWS):
        for c in range(COLS):
            d = grid[r, c]
            hit = d == TARGET
            if shape and hit:
                ax.add_patch(plt.Circle((c, r), 0.40, fill=False,
                                        edgecolor=PALETTE["ink"], lw=1.6))
            ax.text(c, r, d, ha="center", va="center",
                    fontsize=15 if (size and hit) else 11,
                    fontweight="bold" if (size and hit) else "normal",
                    color=PALETTE["highlight"] if (colour and hit)
                    else PALETTE["ink"])


def build_panels():
    grid = make_grid()
    assert (grid == TARGET).sum() == N_TARGETS
    fig, ax = plt.subplots(2, 2, figsize=(13.0, 8.0))
    draw(ax[0, 0], grid, "1. No channel - you have to read every cell")
    draw(ax[0, 1], grid, "2. Colour - the targets appear before you look",
         colour=True)
    draw(ax[1, 0], grid, "3. Size only - larger, no colour", size=True)
    draw(ax[1, 1], grid, "4. Colour AND shape - redundant coding",
         colour=True, shape=True)
    fig.suptitle(f"Count the {TARGET}s. Same {N_TARGETS} targets in all "
                 "four panels, same positions.",
                 x=0.006, ha="left", fontsize=13.5, fontweight="bold",
                 color=PALETTE["ink"])
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = save_fig(fig, os.path.join(ROOT, "popout_panels.png"),
                   f"{ROWS}x{COLS} grid, {N_TARGETS} targets, seed {SEED}. "
                   "Week 1 activity, rebuilt in Matplotlib. Stimulus "
                   "panels; timings collected 2026-12-31, n = 5 (popout_timings.csv).")
    plt.close(fig)
    return out


def write_template():
    path = os.path.join(ROOT, "popout_timing_template.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["participant", "panel", "seconds", "correct_count",
                    "presentation_order"])
        for p in range(1, 6):
            for panel in PANELS:
                w.writerow([f"P{p}", panel, "", "", ""])
    return path


def chart_results(timings_path):
    """Chart REAL timings only. Called only when popout_timings.csv
    exists and contains entered seconds."""
    df = pd.read_csv(timings_path)
    df = df.dropna(subset=["seconds"])
    if df.empty:
        return None
    means = df.groupby("panel").seconds.mean().reindex(PANELS)
    n = df.participant.nunique()
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.bar(PANELS, means.values, color=PALETTE["series"][0], alpha=0.35,
           width=0.55)
    rng = np.random.default_rng(SEED)
    for i, panel in enumerate(PANELS):
        vals = df[df.panel == panel].seconds.values
        ax.scatter(i + rng.normal(0, 0.05, len(vals)), vals,
                   color=PALETTE["series"][1], s=55, zorder=3)
        ax.text(i, means[panel] + 0.3, f"mean {means[panel]:.1f} s",
                ha="center", fontweight="bold", fontsize=9.5)
    ax.set_ylim(0, max(means.max(), df.seconds.max()) * 1.18)
    ax.set_ylabel("Seconds to count the 3s")
    fastest, slowest = means.idxmin(), means.idxmax()
    ax.set_title("Panel means mostly reflect learning/position memory, "
                 "not a clean channel ranking", fontsize=11.5)
    out = save_fig(fig, os.path.join(ROOT, "popout_results.png"),
                   f"n = {n} participants, run 2026-12-31 via in-chat "
                   "widgets; panel order randomised per participant and "
                   "recorded in popout_timings.csv; "
                   f"seed {SEED} fixes target positions, so later panels "
                   "benefit from position memory. Individual times shown "
                   "over faded mean bars; zero baseline.")
    plt.close(fig)
    print(f"Fastest panel by mean: {fastest} (mean {means.min():.2f} s).")
    print(f"Slowest panel by mean: {slowest} (mean {means.max():.2f} s).")
    for panel in PANELS:
        print(f"  {panel}: mean {means[panel]:.2f} s")
    print("Honest reading: a strong learning/position-memory effect "
          "dominates - the 9 targets occupy the same positions in every "
          "panel, so later panels took roughly 3 s regardless of "
          "channel. P1 took 35.4 s on no-channel, while participants "
          "who saw highlighted panels first answered it in 3.4-4.3 s; "
          "P4 counted 7 (not 9) on no-channel. These means do not "
          "support a clean channel ranking and are reported as found.")
    print(f"Redundant coding (panel 4 vs panel 2): "
          f"{means[PANELS[3]] - means[PANELS[1]]:+.2f} s - "
          + ("no meaningful cost." if abs(means[PANELS[3]]
                                          - means[PANELS[1]]) < 1
             else "a measurable difference, reported as found."))
    return out


def main():
    print("wrote", os.path.basename(build_panels()))
    print("wrote", os.path.basename(write_template()))
    timings = os.path.join(ROOT, "popout_timings.csv")
    if os.path.exists(timings):
        out = chart_results(timings)
        if out:
            print("wrote", os.path.basename(out))
            return
    print("\nSTATUS: popout_timings.csv not found - no results chart "
          "produced.\nThe recorded 2026-12-31 timings (n = 5) belong in "
          "that file;\nrestore it and re-run to produce "
          "popout_results.png.")


if __name__ == "__main__":
    main()
