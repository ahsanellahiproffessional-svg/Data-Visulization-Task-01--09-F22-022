"""
Part B - Lie Factor audit, computed in Python with vizlib.lie_factor().

Run:  python3 partB_lie_factor.py
Prints the audit table and answers to questions 2-5, and writes the same
text to partB_output.txt (the "printed output" handed in with this script).

Data: data/case07_lie_factor.csv and data/case07_dual_axis_series.csv
(synthetic, generated for CDB601220). Seed 42 declared; no random step.
"""
from __future__ import annotations

import os

import pandas as pd

from vizlib import lie_factor, lie_verdict

ROOT = os.path.dirname(os.path.abspath(__file__))
SEED = 42


def main() -> str:
    df = pd.read_csv(os.path.join(ROOT, "data", "case07_lie_factor.csv"))
    lines = []
    out = lines.append

    out("Part B - Lie Factor audit (Tufte: honest = 1.0, accepted 0.95-1.05)")
    out("Lie Factor = effect shown in the graphic / effect in the data,")
    out("where effect = (final - initial) / initial.\n")

    # Q1 ------------------------------------------------------------------
    out("Q1. Audit table for graphics A-E (vizlib.lie_factor, with the "
        "ink_dimension given in the data):\n")
    header = (f"{'Chart':<6}{'Subject':<32}{'Data effect':>12}"
              f"{'Graphic effect':>15}{'Lie Factor':>12}  Verdict")
    out(header)
    out("-" * len(header))
    results = {}
    for _, r in df.iterrows():
        lf, de, ge = lie_factor(r.value_start, r.value_end,
                                r.ink_start, r.ink_end,
                                ink_dimension=int(r.ink_dimension))
        results[r.chart_id] = (lf, de, ge, r)
        out(f"{r.chart_id:<6}{r.subject:<32}{de:>+12.3f}{ge:>+15.3f}"
            f"{lf:>12.2f}  {lie_verdict(lf)}")

    # Q2 ------------------------------------------------------------------
    out("\nQ2. Exactly one graphic is honest: C (export earnings).")
    out("    Its bars run from zero and ink length is proportional to "
        "value")
    out("    (25 -> 30 is +20%; 5.0 -> 6.0 cm is +20%; LF = 1.00).")
    out("    What the other four do wrong, in terms of the ink:")
    out("    A (LF 75.00): bars drawn from a 29.6% baseline, so only the "
        "tips show.")
    out("        The ink encodes value-minus-29.6, not value: a +6.7% rise "
        "in the")
    out("        tax rate becomes a 6x taller tip (+500% ink effect).")
    out("    B (LF 2.50): a coin icon scaled 1.5x in BOTH height and "
        "width.")
    out("        The reader sees AREA, which grows 1.5^2 = 2.25x (+125%) "
        "for a")
    out("        +50% budget rise. The ink encodes the square of the "
        "intended scale.")
    out("    D (LF 0.25): bars of 8.0 -> 9.0 cm for a 100 -> 150 index.")
    out("        The ink encodes a compressed scale: +50% in the data is "
        "drawn")
    out("        as +12.5% of ink. The chart understates (see Q4).")
    out("    E (LF 5.00): a bubble whose RADIUS was set proportional to "
        "value.")
    out("        Area therefore grows with the square: population x4 "
        "(+300%) is")
    out("        drawn as x16 the ink area (+1500%). Radius is not the "
        "channel")
    out("        readers judge; area is.")

    # Q3 ------------------------------------------------------------------
    out("\nQ3. ink_dimension=2 is required for B and E - the two graphics "
        "where")
    out("    quantity is encoded by AREA (scaled icon; bubble radius), "
        "not length.")
    out("    If it is left at 1, the audit itself lies: B computes as "
        "LF = 1.00")
    out("    and E as LF = 1.00, so the two area distortions pass as "
        "perfectly")
    out("    honest. Forgetting the square is exactly how a 1.5x icon "
        "reads as")
    out("    a 2.25x increase while the spreadsheet says 1.5x.")

    # Q4 ------------------------------------------------------------------
    out("\nQ4. D has Lie Factor 0.25 - below 1. An understated chart is "
        "still a")
    out("    distortion because the reader's takeaway ('pollution crept "
        "up a")
    out("    little') is false in the direction that matters for the "
        "decision:")
    out("    the index rose 50%, not 12.5%. Exaggeration manufactures "
        "alarm;")
    out("    understatement manufactures complacency. Who benefits is "
        "whoever")
    out("    is responsible for the number - here, the polluter or the "
        "authority")
    out("    reporting air quality - because a 50% rise demands action "
        "and a")
    out("    12.5% creep does not. The Lie Factor is symmetric for a "
        "reason:")
    out("    0.25 is as far from honest, multiplicatively, as 4.0.")

    # Q5 ------------------------------------------------------------------
    dual = pd.read_csv(os.path.join(ROOT, "data",
                                    "case07_dual_axis_series.csv"))
    dual["profit"] = dual.revenue_pkr_m - dual.cost_pkr_m
    out("\nQ5. Chart F (the Part A case 7 dual-axis chart) has NO Lie "
        "Factor,")
    out("    and that is the point. The formula assumes ONE encoding: a "
        "single")
    out("    mapping from data value to ink, so that 'effect in the "
        "graphic' is")
    out("    defined. A dual-axis chart has two independent mappings "
        "(revenue")
    out("    onto 50-80, cost onto 40-56), each with a freely chosen "
        "range. The")
    out("    vertical gap between the lines, and where they cross, can "
        "be placed")
    out("    anywhere by re-choosing those ranges without touching a "
        "single data")
    out("    point - so there is no ink effect to divide by the data "
        "effect.")
    out("    A chart that cannot be audited cannot be trusted; that is "
        "why the")
    out("    course rule is absolute: two measures, two panels (or one "
        "shared")
    out("    axis when the unit is the same, as it is here).")
    out("\n    What the data actually shows (both series in PKR millions, "
        "one unit):")
    out(dual.to_string(index=False))
    out(f"    Revenue exceeds cost in every month. ShaheenGo never ran "
        f"at a loss:")
    out(f"    profit rises from PKR {dual.profit.iloc[0]:.0f}m (Jan) to "
        f"PKR {dual.profit.iloc[-1]:.0f}m (Jun),")
    out(f"    margin {dual.profit.iloc[0] / dual.revenue_pkr_m.iloc[0] * 100:.0f}% "
        f"to {dual.profit.iloc[-1] / dual.revenue_pkr_m.iloc[-1] * 100:.0f}%. "
        "The 'loss until May' was")
    out("    manufactured entirely by the choice of axis ranges.")

    out("\nSource: synthetic data generated for CDB601220 "
        "(data/case07_lie_factor.csv,")
    out("data/case07_dual_axis_series.csv). Method: Tufte's Lie Factor "
        "via vizlib.")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(ROOT, "partB_output.txt"), "w") as f:
        f.write(text + "\n")
    return text


if __name__ == "__main__":
    main()
