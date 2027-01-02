"""Task E -- the honest number.

E1 writes every classification metric from scratch and evaluates the
IRLS model from Part D on the 720 test rows at t = 0.50, beside the
do-nothing baseline.  E2 computes ROC/AUC three ways (trapezoid,
concordant pairs, sklearn oracle) after the ten-patient hand check.
E3 chooses a threshold from the Ministry's costs and prices the
leaked meds_dispensed column.

Split: SEED = 9, 1,680 train / 720 test.  The model is refitted here
with mylib.irls_logistic on train only, exactly as in Part D, so this
script runs standalone.  Class balance is stated beside every metric.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
for _cand in (BASE, BASE / "assignments",
              BASE.parent / "source" / "week9" / "assignments"):
    if (_cand / "data" / "screening_outcomes.csv").exists():
        TOOLKIT = _cand
        break
else:
    raise FileNotFoundError("data/screening_outcomes.csv not found")
sys.path.insert(0, str(TOOLKIT))

import mylib  # noqa: E402
import reglib  # noqa: E402
import vizlib  # noqa: E402

SEED = 9
FEATURES = ["age_years", "bmi", "glucose_mgdl", "sbp_mmhg",
            "family_history", "smoker", "activity_hrs_week"]
COST_FP = 4000      # PKR, confirmatory test booked on a false positive
COST_FN = 180000    # PKR, estimated later treatment after a miss
SOURCE_NOTE = ("Source: screening_outcomes.csv (synthetic, CDB601220), "
               "720 test rows, SEED = 9 split; no rows excluded.")
HAND_TEN = [  # patient, y, p -- published in TASKS.md for the hand count
    ("Q00005", 0, 0.600578), ("Q01578", 1, 0.557679),
    ("Q00204", 1, 0.212158), ("Q00841", 1, 0.123537),
    ("Q00444", 0, 0.114367), ("Q00678", 1, 0.074773),
    ("Q00484", 0, 0.061313), ("Q00250", 0, 0.032861),
    ("Q00641", 1, 0.016037), ("Q01644", 0, 0.004317),
]


def main():
    """Run Task E and write its five figures and note."""
    vizlib.style_defaults()
    screen = pd.read_csv(TOOLKIT / "data" / "screening_outcomes.csv")
    perm = np.random.default_rng(SEED).permutation(len(screen))
    train, test = perm[:int(0.70 * len(screen))], perm[int(0.70 * len(screen)):]
    X, names = reglib.design_matrix(screen, FEATURES, ["sex"],
                                    intercept=True, drop_first=True)
    y = screen["diagnosis"].to_numpy(float)
    beta, _, n_irls = mylib.irls_logistic(X[train], y[train],
                                          max_iter=100, tol=1e-12)
    p_test = mylib.sigmoid(X[test] @ beta)
    y_test = y[test].astype(int)
    prevalence = float(y_test.mean())
    print(f"IRLS {n_irls} iterations; test n = {len(test)}, "
          f"positives = {int(y_test.sum())}, "
          f"prevalence = {prevalence:.6f}")

    # ---------------- E1: metrics and the baseline --------------------
    tp, fn, fp, tn = mylib.confusion(y_test, (p_test >= 0.50).astype(int))
    base_tp, base_fn, base_fp, base_tn = mylib.confusion(
        y_test, np.zeros(len(y_test), dtype=int))
    metrics = {
        "accuracy": mylib.accuracy(tp, fn, fp, tn),
        "precision": mylib.precision(tp, fn, fp, tn),
        "recall": mylib.recall(tp, fn, fp, tn),
        "specificity": mylib.specificity(tp, fn, fp, tn),
        "f1": mylib.f1(tp, fn, fp, tn),
    }
    baseline_acc = mylib.accuracy(base_tp, base_fn, base_fp, base_tn)
    print(f"E1 t=0.50 TP/FN/FP/TN = {tp}/{fn}/{fp}/{tn}; {metrics}; "
          f"do-nothing accuracy {baseline_acc:.6f}")

    fig, ax = plt.subplots(figsize=(6, 5.5))
    reglib.confusion_plot(ax, tp, fn, fp, tn)
    ax.set_title("Confusion at t = 0.50 (actual positive on the top row)")
    vizlib.save_fig(
        fig, BASE / "partE_confusion.png",
        note=SOURCE_NOTE + " Orientation: actual class on rows, "
             "predicted on columns -- opposite of sklearn's "
             "confusion_matrix.")
    plt.close(fig)

    # ---------------- E2: ROC and AUC three ways ----------------------
    hand_y = np.array([row[1] for row in HAND_TEN])
    hand_p = np.array([row[2] for row in HAND_TEN])
    hand_auc, hand_concordant, hand_total = mylib.auc_pairs(hand_y, hand_p)
    print(f"E2 hand check: {hand_concordant:.0f} of {hand_total} pairs, "
          f"AUC {hand_auc:.2f}")

    sweep = mylib.roc_sweep(y_test, p_test)
    auc_trap = mylib.auc_trapezoid(sweep["fpr"], sweep["tpr"])
    auc_pair, concordant, total_pairs = mylib.auc_pairs(y_test, p_test)
    from sklearn.metrics import roc_auc_score
    auc_oracle = float(roc_auc_score(y_test, p_test))
    print(f"E2 thresholds {len(sweep['thresholds'])}, AUC trapezoid "
          f"{auc_trap:.8f}, pairs {auc_pair:.8f}, sklearn {auc_oracle:.8f}")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    reglib.roc_plot(ax, sweep["fpr"], sweep["tpr"], auc=auc_trap)
    ax.set_title("ROC curve, honest model (720 test rows, "
                 f"prevalence {prevalence:.4f})")
    vizlib.save_fig(fig, BASE / "partE_roc.png", note=SOURCE_NOTE)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    reglib.pr_plot(ax, sweep["recall"], sweep["precision"],
                   baseline=prevalence)
    ax.set_title("Precision-recall curve, honest model "
                 f"(baseline = prevalence {prevalence:.4f})")
    vizlib.save_fig(fig, BASE / "partE_pr.png", note=SOURCE_NOTE)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    calib = reglib.calibration_plot(ax, p_test, y_test, bins=10)
    ax.set_title("Calibration, honest model (equal-count bins)")
    vizlib.save_fig(fig, BASE / "partE_calibration.png", note=SOURCE_NOTE)
    plt.close(fig)
    print(calib.to_string(index=False))

    # ---------------- E3: threshold from costs, and the leak ----------
    grid = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 0.90]
    table = mylib.threshold_table(y_test, p_test, grid, COST_FP, COST_FN)
    for row in table:
        print(row)
    best_f1 = max(table, key=lambda r: r["f1"])
    # Cost-optimal threshold over a fine declared grid, not just the
    # published eight: t in 0.01..0.99 by 0.01.
    fine = mylib.threshold_table(y_test, p_test,
                                 np.round(np.arange(0.01, 1.00, 0.01), 2),
                                 COST_FP, COST_FN)
    chosen = min(fine, key=lambda r: r["total_cost"])
    print(f"Best F1 on published grid: t = {best_f1['threshold']:.2f}, "
          f"F1 {best_f1['f1']:.6f}; cost-optimal on 0.01 grid: "
          f"t = {chosen['threshold']:.2f}, cost PKR "
          f"{chosen['total_cost']:,}")

    curves = {
        "precision": [r["precision"] for r in fine],
        "recall": [r["recall"] for r in fine],
        "F1": [r["f1"] for r in fine],
        "accuracy": [r["accuracy"] for r in fine],
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    reglib.threshold_plot(ax, [r["threshold"] for r in fine], curves,
                          chosen=chosen["threshold"])
    ax.set_title("Metrics against threshold "
                 f"(prevalence {prevalence:.4f}; chosen t from costs)")
    vizlib.save_fig(fig, BASE / "partE_threshold.png", note=SOURCE_NOTE)
    plt.close(fig)

    # The leak: add meds_dispensed (recorded after the outcome), refit.
    x_leak, names_leak = reglib.design_matrix(
        screen, FEATURES + ["meds_dispensed"], ["sex"],
        intercept=True, drop_first=True)
    beta_leak, _, _ = mylib.irls_logistic(x_leak[train], y[train],
                                          max_iter=100, tol=1e-12)
    p_leak = mylib.sigmoid(x_leak[test] @ beta_leak)
    ltp, lfn, lfp, ltn = mylib.confusion(y_test,
                                         (p_leak >= 0.50).astype(int))
    leak = {
        "accuracy": mylib.accuracy(ltp, lfn, lfp, ltn),
        "f1": mylib.f1(ltp, lfn, lfp, ltn),
        "auc": mylib.auc_pairs(y_test, p_leak)[0],
        "beta_meds": float(beta_leak[names_leak.index("meds_dispensed")]),
    }
    leak["odds_ratio"] = float(np.exp(leak["beta_meds"]))
    print(f"E3 leak: {leak}; confusion {ltp}/{lfn}/{lfp}/{ltn}")

    table_lines = "\n".join(
        f"| {r['threshold']:.2f} | {r['tp']} | {r['fn']} | {r['fp']} | "
        f"{r['tn']} | {r['precision']:.4f} | {r['recall']:.4f} | "
        f"{r['f1']:.4f} | {r['accuracy']:.4f} | PKR {r['total_cost']:,} |"
        for r in table)
    note = f"""# Task E -- the honest number

Model: mylib IRLS logistic regression fitted on the 1,680 training
rows only (Part D), evaluated on the 720 test rows.  Class balance,
stated beside every metric as required: {int(y_test.sum())} diagnosed
of {len(y_test)} test patients, prevalence {prevalence:.6f}.  The
threshold t = 0.50 below was a choice, not a default to hide behind;
E3 replaces it with a threshold chosen from costs.

## E1 -- metrics from scratch, and the baseline

At t = 0.50: TP/FN/FP/TN = {tp}/{fn}/{fp}/{tn}.
Accuracy {metrics['accuracy']:.6f}, precision
{metrics['precision']:.6f}, recall {metrics['recall']:.6f},
specificity {metrics['specificity']:.6f}, F1 {metrics['f1']:.6f}.
Predicting "clear" for everybody scores accuracy {baseline_acc:.6f}
on the same rows -- higher than the fitted model -- while finding
none of the {int(y_test.sum())} diagnosed patients.  Figure
partE_confusion.png; orientation: actual class on rows with actual
positive on the top row, predicted class on columns, which is the
opposite of sklearn.metrics.confusion_matrix.

The two sentences the Ministry needs: the memo's "91.8% accurate"
described a model that, at t = 0.50, flags {tp + fp} of 720 patients
and finds {tp} of the {int(y_test.sum())} who are actually diagnosed,
so the number was measuring the rarity of diagnosis, not the quality
of the classifier.  A do-nothing model that clears everybody scores
{baseline_acc:.4f} on the same test set, so 91.8% is worse than doing
nothing at all.

## E2 -- ROC and AUC

Hand check on the ten published patients: {hand_concordant:.0f}
concordant pairs of {hand_total}, AUC = {hand_auc:.2f}.  On all 720
test rows the sweep has {len(sweep['thresholds'])} distinct
thresholds (+inf, then every distinct predicted probability).
AUC by trapezoid = {auc_trap:.8f}; by concordant pairs
({concordant:,.0f} of {total_pairs:,} pairs) = {auc_pair:.8f}; by
sklearn.metrics.roc_auc_score as oracle = {auc_oracle:.8f}.  The
trapezoid and pair-counting rules are the same number because each
step right in the ROC curve, as the threshold passes one negative
patient, adds a rectangle whose height is exactly the fraction of
positives scored above that negative -- summing those rectangles
counts every concordant pair once, divided by the total number of
pairs.  Figures partE_roc.png (with chance diagonal) and
partE_pr.png (baseline at the prevalence {prevalence:.4f}, not 0.5).
The calibration plot, partE_calibration.png, says whether a predicted
probability of, say, 0.2 happens about 20% of the time, which the ROC
cannot say at all: a model can rank perfectly and still report
probabilities that mean nothing.

## E3 -- a threshold from costs, and the price of the leak

False positive PKR {COST_FP:,}, false negative PKR {COST_FN:,}.
Total cost = FP x {COST_FP:,} + FN x {COST_FN:,} on the 720 test rows.

| t | TP | FN | FP | TN | precision | recall | F1 | accuracy | total cost |
|---|---|---|---|---|---|---|---|---|---|
{table_lines}

Best F1 on this grid is t = {best_f1['threshold']:.2f},
F1 = {best_f1['f1']:.6f}.  Over a declared fine grid t = 0.01..0.99
by 0.01, total cost is minimised at t = {chosen['threshold']:.2f}
(TP {chosen['tp']}, FN {chosen['fn']}, FP {chosen['fp']},
TN {chosen['tn']}, precision {chosen['precision']:.4f},
recall {chosen['recall']:.4f}, accuracy {chosen['accuracy']:.4f},
total cost PKR {chosen['total_cost']:,}), marked on
partE_threshold.png.  That is the threshold to ship: a missed
diagnosis costs {COST_FN // COST_FP} confirmatory tests, so the
cost-minimising rule flags far more patients than t = 0.50 and
accepts many false positives to avoid a small number of very
expensive misses, which is exactly the trade the Ministry's numbers
describe.  Note t = 0.70: the model clears all 720 patients and
records its best accuracy of the sweep, {baseline_acc:.4f}, while
finding nobody -- accuracy rewarding the refusal to predict.

The leak: adding meds_dispensed, recorded after the diagnosis, and
refitting gives accuracy {leak['accuracy']:.6f} (honest
{metrics['accuracy']:.6f}), F1 {leak['f1']:.6f} (honest
{metrics['f1']:.6f}), AUC {leak['auc']:.6f} (honest {auc_pair:.6f}),
beta(meds_dispensed) = {leak['beta_meds']:+.5f}, odds ratio
{leak['odds_ratio']:.2f}.  An odds ratio of {leak['odds_ratio']:.0f} is
not a risk factor; it is the diagnosis written twice, because
medication is issued because of the diagnosis.  Without the data
dictionary it would be found by asking when each column is recorded
relative to the outcome, and by suspicion at any single column whose
association is orders of magnitude stronger than every clinical
column -- checked by its cross-tabulation against the target and by
the collapse in score when it is removed.  Deploying such a model
would cost the whole programme: at screening time the column does
not exist yet, so the deployed model would either fail to run or be
fed a placeholder and perform at its honest level while budgets and
clinic capacity had been planned around the leaked score.
"""
    (BASE / "partE_note.md").write_text(note, encoding="utf-8")
    print("Wrote partE_confusion.png, partE_roc.png, partE_pr.png, "
          "partE_calibration.png, partE_threshold.png, partE_note.md")


if __name__ == "__main__":
    main()
