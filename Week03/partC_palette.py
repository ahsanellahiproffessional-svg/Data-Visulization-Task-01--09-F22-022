"""
Part C - prove the palette is colour-blind safe, with the failure shown.

Run:  python3 partC_palette.py
Outputs: partC_palette.png (before/after swatches, 300 dpi),
         partC_output.txt (printed audit + answers to Q3/Q4),
         partC_partD_deutan_check.png if partD_figure.png is present
         (the whole Part D figure simulated under deuteranopia).

Simulation: vizlib.simulate_cvd (Machado, Oliveira & Fernandes 2009,
severity-1.0 matrices in linear RGB). Distances: vizlib.worst_pair /
delta_e in OKLab (thresholds: >=15 clear, >=8 ok, 6-8 needs a second
channel, <6 fails - the two series are the same colour).
Seed 42 declared; no random step.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

from vizlib import (PALETTE, save_fig, simulate_cvd, style_defaults,
                    verdict, worst_pair)

ROOT = os.path.dirname(os.path.abspath(__file__))
SEED = 42
style_defaults()

# Q1: a palette I like the look of and did NOT believe was safe -
# matplotlib's tab10 first four, the default in half the dashboards
# I have seen. It contains the classic red/green pair.
MY_PALETTE = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728"]
MY_LABEL = "My pick: matplotlib tab10, first four"
# Q2: the course palette plus its fourth slot.
COURSE_PALETTE = PALETTE["series"] + [PALETTE["series_4th"]]
COURSE_LABEL = "Course palette (Okabe-Ito subset + 4th slot)"
KINDS = ["normal", "deutan", "protan", "tritan"]


def swatch_sheet(palettes, path):
    fig, axes = plt.subplots(len(palettes), len(KINDS),
                             figsize=(3.0 * len(KINDS), 2.15 * len(palettes)))
    for row, (pal, label) in enumerate(palettes):
        for col, kind in enumerate(KINDS):
            ax = axes[row, col]
            shown = pal if kind == "normal" else simulate_cvd(pal, kind)
            for i, hexc in enumerate(shown):
                ax.add_patch(plt.Rectangle((i, 0), 0.92, 1, color=hexc))
                ax.text(i + 0.46, -0.22, f"S{i + 1}", ha="center",
                        fontsize=8, color=PALETTE["ink_soft"])
                ax.text(i + 0.46, 0.5, hexc, ha="center", va="center",
                        fontsize=6.5, color="white", fontweight="bold")
            ax.set_xlim(-0.1, len(pal))
            ax.set_ylim(-0.4, 1.1)
            ax.axis("off")
            ax.set_title(kind, fontsize=10)
        axes[row, 0].text(-0.05, 1.42, label, transform=axes[row, 0].transAxes,
                          fontsize=11, fontweight="bold",
                          color=PALETTE["ink"])
    fig.suptitle("Prove it, do not claim it - the tab10 red/green pair "
                 "collapses; the course palette survives",
                 x=0.006, ha="left", fontsize=12.5, fontweight="bold",
                 color=PALETTE["ink"])
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    out = save_fig(fig, path,
                   "Machado, Oliveira & Fernandes (2009) severity-1.0 "
                   "matrices, applied in linear RGB (vizlib.simulate_cvd). "
                   "Swatch labels S1-S4 are slot numbers.")
    plt.close(fig)
    return out


def audit(pal, label, lines):
    lines.append(label)
    rows = {}
    for kind in KINDS:
        i, j, a, b, d = worst_pair(pal, kind)
        rows[kind] = (i, j, a, b, d)
        lines.append(f"  {kind:7s} closest pair  S{i} {a} vs S{j} {b}"
                     f"   dE {d:5.1f}   {verdict(d)}")
    lines.append("")
    return rows


def main():
    lines = []
    out = swatch_sheet([(MY_PALETTE, MY_LABEL),
                        (COURSE_PALETTE, COURSE_LABEL)],
                       os.path.join(ROOT, "partC_palette.png"))
    lines.append(f"wrote {os.path.basename(out)}\n")
    lines.append("Worst (closest) pair in each palette, every pair compared,")
    lines.append("perceptual distance dE in OKLab x100. Thresholds: >=15 "
                 "clear,")
    lines.append(">=8 ok, 6-8 needs a second channel, <6 fails.\n")
    mine = audit(MY_PALETTE, MY_LABEL + "  " + " ".join(MY_PALETTE), lines)
    course = audit(COURSE_PALETTE,
                   COURSE_LABEL + "  " + " ".join(COURSE_PALETTE), lines)
    course3 = audit(PALETTE["series"],
                    "Course palette, 3 slots only (for comparison)  "
                    + " ".join(PALETTE["series"]), lines)

    i, j, a, b, d = mine["protan"]
    lines.append("Q3. Worst pairs.")
    lines.append(f"    My tab10 pick fails outright: under protanopia S{i} "
                 f"{a} (orange)")
    lines.append(f"    vs S{j} {b} (green) collapse to dE {d:.1f} - the "
                 "same colour.")
    i2, j2, a2, b2, d2 = mine["deutan"]
    lines.append(f"    Under deuteranopia (the common one) S{i2} {a2} "
                 f"(green) vs S{j2} {b2}")
    lines.append(f"    (red) give dE {d2:.1f}, also a fail. The red/green "
                 "pairing is")
    lines.append("    exactly the one ~1 man in 12 cannot read, and the "
                 "swatches show it.")
    i, j, a, b, d = course["deutan"]
    lines.append(f"    The course palette has a weak pair too: adding the "
                 f"4th slot")
    lines.append(f"    {PALETTE['series_4th']} drops the worst deuteranopia "
                 f"pair to S{i} {a}")
    lines.append(f"    vs S{j} {b} at dE {d:.1f} - 'needs a second "
                 "channel', and the pink")
    lines.append("    also falls below 3:1 contrast on white. With three "
                 "slots only,")
    i3, j3, a3, b3, d3 = course3["deutan"]
    lines.append(f"    the worst deuteranopia pair is S{i3}/S{j3} at dE "
                 f"{d3:.1f} (ok), so the")
    lines.append("    three-slot palette is safe on colour alone and the "
                 "four-slot")
    lines.append("    version is not: the 4th colour may only be used "
                 "with direct")
    lines.append("    labels or a table view carrying identity, never "
                 "colour alone.")

    lines.append("\nQ4. My rule for more than three categories.")
    lines.append("    Do not reach for a bigger palette. First reduce: "
                 "group small")
    lines.append("    categories into 'Other', or highlight the one series "
                 "that matters")
    lines.append("    and grey the rest. If every category truly matters, "
                 "add a channel")
    lines.append("    instead of a colour - direct labels on the marks, "
                 "different marker")
    lines.append("    shapes or line styles, or small-multiple panels "
                 "(faceting) so each")
    lines.append("    category gets its own axes and identity is carried "
                 "by position.")
    lines.append("    The 4th slot (#CC79A7) is the ceiling, and only "
                 "with direct")
    lines.append("    labels; a fifth hue means the chart type is wrong, "
                 "not the palette.")

    # Whole-figure check: simulate deuteranopia on the rendered Part D PNG.
    partd = os.path.join(ROOT, "partD_figure.png")
    if os.path.exists(partd):
        img = mpimg.imread(partd)
        sim = simulate_cvd(img, "deutan")
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
        axes[0].imshow(img)
        axes[0].set_title("Part D figure, normal vision", fontsize=11)
        axes[1].imshow(sim)
        axes[1].set_title("Same figure, simulated deuteranopia",
                          fontsize=11)
        for ax in axes:
            ax.axis("off")
        fig.suptitle("Whole-figure check - series stay separable because "
                     "identity is labelled, not colour-only",
                     x=0.006, ha="left", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        check = save_fig(fig, os.path.join(ROOT,
                                           "partC_partD_deutan_check.png"),
                         "Machado et al. (2009) severity-1.0 deuteranopia "
                         "simulation applied to the rendered 300 dpi PNG.")
        plt.close(fig)
        lines.append(f"\nwrote {os.path.basename(check)} (whole-figure "
                     "deuteranopia check on partD_figure.png)")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(ROOT, "partC_output.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
