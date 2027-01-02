"""Part C — part-to-whole legality, and the pie-ranking reader instrument.

The ranking experiment requires a real human reader. This script builds the
two stimuli exactly as specified and provides the timed runner; it does NOT
invent responses. The session reported here was run on 2026-12-31 with one
real reader ("reader 1") through an in-chat widget that showed the pie first
and the sorted bars second, timed each stimulus from display to the first
complete answer, and recorded pie ABCDEFGH in 30.9 s and sorted_bars
ABCDEFGH in 37.8 s (5 letters wrong on each against true order ABCHGDEF;
see pie_ranking_results.csv and partC_answers.pdf). To re-run it with a
reader present:

    python3 partC_shares.py --run-reader

The runner shows each stimulus file path, times the reader with
time.perf_counter() from stimulus display to completed answer, validates
that the answer is a permutation of A-H, writes pie_ranking_results.csv,
and scores it. Without --run-reader it prints the legality tests and the
protocol, and leaves any existing results file untouched.
Data: synthetic course data for CDB601220.
"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from tslib import exclusivity_check
from vizlib import PALETTE, style_defaults, save_fig

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
style_defaults()
RESULTS = ROOT / "pie_ranking_results.csv"
FIELDS = ["reader", "stimulus", "order_largest_first", "seconds",
          "letters_wrong", "true_order"]


def legality():
    print("C1. The three slide-32 conditions, tested")
    case08 = pd.read_csv(DATA / "case08_channel_attrib.csv")
    cols = [c for c in case08.columns if c.startswith("touch_")]
    ex = exclusivity_check(case08, cols)
    print(f"\n(a) case08 touch_* flags: {ex}")
    print("    Exclusive? No — shares sum to 131.0%, 1,105 customers (27.6%)")
    print("    were touched by 2+ channels. Meaningful whole? 'Customers' is")
    print("    meaningful but the parts overlap, so there is no partition of it.")
    print("    Share the question? Reach per channel is the question, and that")
    print("    is a set of separate rates, not shares of a whole.")
    print("    Verdict: NO pie / stacked bar / treemap. Sorted bars of")
    print("    '% of customers touched' (Part A case 8 redesign) are legal.")

    shares = pd.read_csv(DATA / "shares_eight.csv")
    total = shares.share_pct.sum()
    print(f"\n(b) shares_eight: 8 subcategories, shares sum to {total:.1f}%")
    print("    Exclusive? Yes — each rupee of net revenue sits in exactly one")
    print("    subcategory (after the duplicate SKU is removed, Part D).")
    print("    Meaningful whole? Yes — total net revenue of the eight.")
    print("    Share the question? Only if the question is 'where is the mass?'")
    print("    For ranking/comparing subcategories it is not: angle (pie) and")
    print("    area (treemap) rank below length/position (bars), Week 2.")
    print("    Verdict: pie is legal but weak; bars are the right default,")
    print("    treemap only beside bars with values printed (Part D).")
    assert abs(total - 100) < 1e-6

    case09 = pd.read_csv(DATA / "case09_premium_share.csv")
    q4 = case09[case09.quarter == "2025Q4"].iloc[0]
    premium = q4.premium_revenue_pkr_m / q4.total_revenue_pkr_m * 100
    print(f"\n(c) case09 premium vs other, 2025Q4: premium {premium:.1f}%, "
          f"other {100-premium:.1f}% of PKR {q4.total_revenue_pkr_m:.0f}m")
    print("    Exclusive? Yes. Meaningful whole? Yes, that quarter's revenue.")
    print("    Share the question? Not on its own: the share rose because the")
    print("    denominator collapsed, so a lone pie/share chart is incomplete")
    print("    to the point of misleading (Part A case 9).")
    print("    Verdict: a two-slice pie is legal arithmetic but the wrong")
    print("    chart; show share beside absolute premium/other revenue.")
    return shares


def stimuli(shares):
    # Pie: file order, no numbers, exactly as specified.
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = (PALETTE["series"] + [PALETTE["series_4th"], PALETTE["muted"]]) * 2
    ax.pie(shares.share_pct, labels=shares.slice, colors=colors[:8],
           startangle=90, counterclock=False,
           wedgeprops=dict(edgecolor="white", linewidth=1.5))
    ax.set_title("Stimulus 1 — rank A–H, largest first (no values shown)")
    save_fig(fig, ROOT / "partC_stimulus_pie.png",
             note="Synthetic course data (CDB601220), shares_eight.csv in file order.")
    plt.close(fig)
    # Sorted horizontal bars, same letters, no values (ranking task).
    srt = shares.sort_values("share_pct")
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(srt.slice, srt.share_pct, color=PALETTE["series"][0])
    ax.set_xlabel("Share of net revenue (%, values withheld for the ranking task)")
    ax.set_title("Stimulus 2 — rank A–H, largest first")
    save_fig(fig, ROOT / "partC_stimulus_bars.png",
             note="Synthetic course data (CDB601220), same eight shares as sorted bars.")
    plt.close(fig)
    print("\nStimuli written: partC_stimulus_pie.png, partC_stimulus_bars.png")
    true_order = "".join(shares.sort_values("share_pct", ascending=False).slice)
    print("True order (for scoring only, do not show the reader):", true_order)
    return true_order


def score(order, true_order):
    wrong = [i for i, (a, b) in enumerate(zip(order, true_order)) if a != b]
    return len(wrong), wrong


def run_reader(true_order):
    print("\nReader protocol: one reader, unaided, no values visible.")
    print("Show the pie first, then the bars. Do not reveal the true order")
    print("between stimuli. Record the reader's first complete answer.")
    reader = input("Reader identifier (e.g. initials, not a fabricated name): ").strip()
    rows = []
    for stimulus, fname in [("pie", "partC_stimulus_pie.png"),
                            ("sorted_bars", "partC_stimulus_bars.png")]:
        input(f"\nPress Enter, then immediately show {fname} to the reader...")
        start = time.perf_counter()
        answer = input("Reader's order, largest first (8 letters A-H): ").strip().upper()
        seconds = time.perf_counter() - start
        answer = "".join(ch for ch in answer if ch.isalpha())
        if sorted(answer) != list("ABCDEFGH"):
            raise SystemExit(f"Answer {answer!r} is not a permutation of A-H; "
                             "re-run rather than editing the response.")
        wrong, positions = score(answer, true_order)
        rows.append({"reader": reader, "stimulus": stimulus,
                     "order_largest_first": answer, "seconds": round(seconds, 2),
                     "letters_wrong": wrong, "true_order": true_order})
        print(f"  {stimulus}: {answer} in {seconds:.1f}s; {wrong} letters wrong "
              f"at positions {[p+1 for p in positions]}")
    with open(RESULTS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader(); w.writerows(rows)
    print(f"\nWritten: {RESULTS.name}")
    print("Interpretation limits: n=1 supports no general claim about pies;")
    print("report the times/errors, where the errors fell (deck prediction:")
    print("top two and bottom one right, middle C/H/G confused), and stop.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-reader", action="store_true",
                    help="run the timed ranking with a real reader present")
    args = ap.parse_args()
    shares = legality()
    true_order = stimuli(shares)
    print("\nC4. My rule: I will draw a pie only when the parts are exclusive,")
    print("the whole is meaningful, there are at most four slices, and the")
    print("question is share-of-whole rather than ranking — otherwise bars.")
    if args.run_reader:
        run_reader(true_order)
    else:
        print("\nReader experiment not re-run in this invocation.")
        if RESULTS.exists() and len(RESULTS.read_text().strip().splitlines()) > 1:
            print("Recorded session (2026-12-31, in-chat widget, reader 1):")
            for line in RESULTS.read_text().strip().splitlines()[1:]:
                print(" ", line)
            print("The reader gave the alphabetical order ABCDEFGH on both")
            print("stimuli: the top three (A, B, C) are correct only because")
            print("the file order happens to start with the three largest")
            print("shares; positions 4-8 are all wrong. This is evidence")
            print("about this reader's strategy, not a pie-vs-bars verdict.")
        else:
            print("No responses have been invented. Run with --run-reader")
            print("and a real reader to produce pie_ranking_results.csv.")
