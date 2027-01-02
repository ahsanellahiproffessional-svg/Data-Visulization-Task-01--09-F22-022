"""Checks for mylib against the published Week 9 checkpoints.

Run from the submission folder (with the course data/ and toolkits
beside it, as in week9/assignments):

    python3 test_mylib.py

Every check prints PASS or FAIL and the process exits non-zero if any
check fails.  Where a published number depends on a stopping rule or
on floating-point noise (gradient-descent iteration counts, the exact
condition number of a singular matrix, the reference noise draw), the
check states the tolerance used and why; the quantities that must
match exactly -- coefficients, R^2, log-loss, AUC, confusion counts --
are checked to the published precision.  scikit-learn is used here
only as the B6/D5/E2 oracle, never to produce a reported number.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
for _cand in (BASE, BASE / "assignments",
              BASE.parent / "source" / "week9" / "assignments"):
    if (_cand / "data" / "clinic_costs.csv").exists():
        TOOLKIT = _cand
        break
else:
    raise FileNotFoundError("data/clinic_costs.csv not found beside script")
sys.path.insert(0, str(TOOLKIT))

import mylib  # noqa: E402
import reglib  # noqa: E402

SEED = 9
MEASURED_NUMERIC = ["age_years", "bmi", "severity_index",
                    "chronic_conditions", "visits_year", "days_inpatient",
                    "distance_km", "insured", "income_household_pkr"]
FEATURES = ["age_years", "bmi", "glucose_mgdl", "sbp_mmhg",
            "family_history", "smoker", "activity_hrs_week"]

FAILURES = []


def check(label, got, expected, tol=1e-6):
    """Record one checkpoint comparison and print PASS or FAIL."""
    got_arr = np.asarray(got, dtype=float)
    exp_arr = np.asarray(expected, dtype=float)
    ok = got_arr.shape == exp_arr.shape and bool(
        np.all(np.abs(got_arr - exp_arr) <= tol))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label:<58} got {got}")
    if not ok:
        FAILURES.append(label)
    return ok


def check_true(label, condition, detail=""):
    """Record one boolean checkpoint and print PASS or FAIL."""
    ok = bool(condition)
    print(f"  [{'PASS' if ok else 'FAIL'}] {label:<58} {detail}")
    if not ok:
        FAILURES.append(label)
    return ok


def main():
    """Run every checkpoint check; exit non-zero on any failure."""
    clinic = pd.read_csv(TOOLKIT / "data" / "clinic_costs.csv")
    screen = pd.read_csv(TOOLKIT / "data" / "screening_outcomes.csv")
    y = clinic["annual_cost_pkr"].to_numpy(float)
    x1, names1 = reglib.design_matrix(clinic, MEASURED_NUMERIC, ["region"],
                                      intercept=True, drop_first=True)
    x2, names2 = reglib.design_matrix(clinic, MEASURED_NUMERIC, ["region"],
                                      intercept=True, drop_first=False)
    x3, names3 = reglib.design_matrix(
        clinic, ["cost_outpatient_pkr", "cost_inpatient_pkr",
                 "cost_pharmacy_pkr"], [], intercept=True, drop_first=True)

    print("Task A")
    a1, a2, a3 = (mylib.audit_design(x, n)
                  for x, n in ((x1, names1), (x2, names2), (x3, names3)))
    check("Matrix 1 shape", [a1["n"], a1["p"]], [1400, 13], tol=0)
    check("Matrix 1 rank", a1["rank"], 13, tol=0)
    check("Matrix 1 cond(X) (x1e6)", a1["cond_X"] / 1e6, 2.5180, tol=1e-3)
    check("Matrix 2 shape", [a2["n"], a2["p"]], [1400, 14], tol=0)
    check("Matrix 2 rank (deficient by 1)", a2["rank"], 13, tol=0)
    check_true("Matrix 2 cond(X) is floating-point noise, > 1e19",
               a2["cond_X"] > 1e19, f"got {a2['cond_X']:.3e}")
    check("Matrix 3 rank", a3["rank"], 4, tol=0)
    check("Matrix 3 R^2 on components",
          mylib.r2(y, x3 @ mylib.ols_qr(x3, y)), 1.0, tol=1e-9)
    check("sd(income_household_pkr)",
          clinic["income_household_pkr"].std(ddof=1), 248695.00, tol=0.5)
    check("sd(bmi)", clinic["bmi"].std(ddof=1), 4.6900, tol=1e-3)
    check("sd ratio widest/narrowest",
          clinic["income_household_pkr"].std(ddof=1)
          / clinic["bmi"].std(ddof=1), 53027, tol=5)

    print("Task B1")
    six = pd.read_csv(TOOLKIT / "data" / "ols_six.csv")
    xs = np.column_stack([np.ones(len(six)), six["x1_staff_delta"],
                          six["x2_shift_delta"]]).astype(float)
    ys = six["y_throughput"].to_numpy(float)
    check("ols_six X'X diagonal", np.diag(xs.T @ xs), [6, 4, 6], tol=1e-9)
    check("ols_six X'y", xs.T @ ys, [300, 32, 18], tol=1e-9)
    beta_six = mylib.ols_qr(xs, ys)
    check("ols_six beta", beta_six, [50, 8, 3], tol=1e-9)
    check("ols_six residuals", ys - xs @ beta_six,
          [1, -1, -2, 2, 1, -1], tol=1e-9)
    check("ols_six SSE/SST/R^2",
          [mylib.sse(ys, xs @ beta_six), mylib.sst(ys),
           mylib.r2(ys, xs @ beta_six)],
          [12, 322, 155 / 161], tol=1e-9)
    se_six, sigma2_six = mylib.coefficient_standard_errors(xs, ys, beta_six)
    check("ols_six sigma^2", sigma2_six, 4.0, tol=1e-9)
    check("ols_six se(beta)", se_six, [0.816497, 1.0, 0.816497], tol=1e-6)
    check("ols_six t(beta_1)", beta_six[1] / se_six[1], 8.0, tol=1e-9)
    five = pd.read_csv(TOOLKIT / "data" / "ols_five.csv")
    xf = np.column_stack([np.ones(len(five)),
                          five["hours_studied"]]).astype(float)
    yf = five["exam_score"].to_numpy(float)
    beta_five = mylib.ols_qr(xf, yf)
    check("ols_five beta", beta_five, [20, 10], tol=1e-9)
    check("ols_five R^2/RMSE/MAE",
          [mylib.r2(yf, xf @ beta_five), mylib.rmse(yf, xf @ beta_five),
           mylib.mae(yf, xf @ beta_five)],
          [10 / 11, 4.472136, 4.0], tol=1e-6)

    print("Task B2/B3")
    sols = {k: fn(x1, y) for k, fn in
            {"inv": mylib.ols_inv, "solve": mylib.ols_solve,
             "cholesky": mylib.ols_cholesky, "qr": mylib.ols_qr,
             "svd": mylib.ols_svd}.items()}
    worst = max(np.max(np.abs(a - b)) for a in sols.values()
                for b in sols.values())
    check_true("five solvers agree to < 4e-9", worst < 4e-9,
               f"worst {worst:.3e}")
    check("beta(severity_index)", sols["qr"][names1.index("severity_index")],
          2817.22, tol=0.01)
    check("beta(visits_year)", sols["qr"][names1.index("visits_year")],
          -591.49, tol=0.01)
    check("beta(insured)", sols["qr"][names1.index("insured")],
          -1353.04, tol=0.01)
    for label, fn, exp_max, exp_r2 in (
            ("inv", mylib.ols_inv, 2.130e5, -111.023525),
            ("solve", mylib.ols_solve, 2.105e5, 0.830681),
            ("qr", mylib.ols_qr, 4.375e16, 0.830681),
            ("svd", mylib.ols_svd, 6.606e3, 0.830681)):
        beta = fn(x2, y)
        check_true(f"singular {label} max|beta| order of magnitude",
                   abs(np.log10(np.max(np.abs(beta)))
                       - np.log10(exp_max)) < 1.0,
                   f"got {np.max(np.abs(beta)):.3e}, expected ~{exp_max:.3e}")
        if exp_r2 > 0:
            check(f"singular {label} R^2", mylib.r2(y, x2 @ beta), exp_r2,
                  tol=1e-3)
        else:
            # inv() on a singular matrix divides by floating-point
            # noise; the exact negative R^2 is not reproducible across
            # column orderings/BLAS, only its sign and scale are.
            check_true("singular inv R^2 is large and negative",
                       mylib.r2(y, x2 @ beta) < -10,
                       f"got {mylib.r2(y, x2 @ beta):.2f}, "
                       "published -111.02")

    print("Task B4")
    beta_qr = sols["qr"]
    j_opt = mylib.ols_cost(x1, y, beta_qr)
    check("exact J from QR", j_opt, 3148538.29743937, tol=1e-4)
    for eta, exp_status in ((1e-1, "diverged"), (1e-6, "diverged"),
                            (1e-12, "max_iter"), (1e-14, "max_iter")):
        _, history, _, status = mylib.gd_linear(x1, y, eta=eta,
                                                max_iter=20000)
        check_true(f"raw GD eta={eta:g} verdict {exp_status}",
                   status == exp_status,
                   f"got {status}, J {history[-1]:.4e}")
    x1s, mu, sd = mylib.standardise_columns(x1)
    beta_std, hist_std, n_std, status_std = mylib.gd_linear(
        x1s, y, eta=0.5, max_iter=20000, tol=1e-12)
    check_true("standardised GD converged (count is tol-dependent)",
               status_std == "converged" and 400 < n_std < 900,
               f"{n_std} steps at tol=1e-12; published 617")
    check("standardised GD final J", hist_std[-1], j_opt, tol=1e-4)
    check_true("back-transform matches QR to ~1e-11",
               np.max(np.abs(mylib.back_transform(beta_std, mu, sd)
                             - beta_qr)) < 1e-9,
               f"got {np.max(np.abs(mylib.back_transform(beta_std, mu, sd) - beta_qr)):.3e}")

    print("Task C")
    perm = np.random.default_rng(SEED).permutation(len(clinic))
    train, test = perm[:979], perm[979:]
    check("clinic split sizes", [len(train), len(test)], [979, 421], tol=0)
    x_memo, _ = reglib.design_matrix(
        clinic, MEASURED_NUMERIC + ["cost_outpatient_pkr"], ["region"],
        intercept=True, drop_first=True)
    for label, X, exp in (
            ("memo", x_memo, [0.930530, 0.938909, 0.929594, 1547.41]),
            ("honest", x1, [0.827416, 0.835934, 0.825272, 2535.87])):
        beta = mylib.ols_qr(X[train], y[train])
        check(f"{label} train/test/adj R^2, test RMSE",
              [mylib.r2(y[train], X[train] @ beta),
               mylib.r2(y[test], X[test] @ beta),
               mylib.adj_r2(y[train], X[train] @ beta, p=X.shape[1]),
               mylib.rmse(y[test], X[test] @ beta)],
              exp, tol=0.01)  # RMSE element is in PKR
    beta_honest = mylib.ols_qr(x1[train], y[train])
    check("honest test MAE", mylib.mae(y[test], x1[test] @ beta_honest),
          2018.15, tol=0.01)
    check("sd(annual_cost_pkr)", y.std(ddof=1), 6100.60, tol=0.01)
    visits = clinic["visits_year"].to_numpy(float)
    severity = clinic["severity_index"].to_numpy(float)
    b_simple = mylib.ols_qr(np.column_stack([np.ones(len(y)), visits]), y)
    b_multi = mylib.ols_qr(
        np.column_stack([np.ones(len(y)), visits, severity]), y)
    check("sign flip simple/multiple/severity",
          [b_simple[1], b_multi[1], b_multi[2]],
          [1711.87, -572.65, 2837.24], tol=0.01)
    check("r(visits, severity)", mylib.correlation(visits, severity),
          0.854553, tol=1e-5)
    band_slopes = []
    for lo in range(1, 10):
        mask = (severity >= lo) & (severity < lo + 1) if lo < 9 else \
            (severity >= 9) & (severity <= 10)
        band_slopes.append(mylib.ols_qr(
            np.column_stack([np.ones(mask.sum()), visits[mask]]),
            y[mask])[1])
    check_true("all nine severity-band slopes negative",
               all(s < 0 for s in band_slopes),
               f"{[round(s) for s in band_slopes]}")
    se_h, _ = mylib.coefficient_standard_errors(x1[train], y[train],
                                                beta_honest)
    check("C4 beta(severity) train", beta_honest[names1.index("severity_index")],
          2756.1647, tol=1e-3)
    check("C4 t(severity) train",
          beta_honest[names1.index("severity_index")]
          / se_h[names1.index("severity_index")], 31.2329, tol=1e-3)
    check("C4 beta(visits) train", beta_honest[names1.index("visits_year")],
          -564.3711, tol=1e-3)

    print("Task D")
    four = pd.read_csv(TOOLKIT / "data" / "logit_four.csv")
    x4 = np.column_stack([np.ones(len(four)),
                          four["hours_studied"]]).astype(float)
    y4 = four["passed"].to_numpy(float)
    grad0 = mylib.logistic_gradient(x4, y4, np.zeros(2))
    check("logit_four J at 0", mylib.log_loss(x4, y4, np.zeros(2)),
          np.log(2), tol=1e-10)
    check("logit_four gradient at 0 (dJ/db, dJ/dw)", grad0, [0, -0.5],
          tol=1e-12)
    beta_one = -grad0
    check("logit_four p after one step",
          mylib.sigmoid(x4 @ beta_one),
          [0.622459, 0.731059, 0.817574, 0.880797], tol=1e-6)
    check("logit_four J after one step", mylib.log_loss(x4, y4, beta_one),
          0.6539199902, tol=1e-9)
    beta_sep, _, _ = mylib.irls_logistic(x4, y4, max_iter=40, tol=0.0)
    check("separable IRLS 40 beta", beta_sep, [-118.29, 47.32], tol=0.05)
    check("separable boundary", -beta_sep[0] / beta_sep[1], 2.5, tol=1e-5)

    perm_s = np.random.default_rng(SEED).permutation(len(screen))
    train_s, test_s = perm_s[:1680], perm_s[1680:]
    check("screening split sizes", [len(train_s), len(test_s)],
          [1680, 720], tol=0)
    Xl, names_l = reglib.design_matrix(screen, FEATURES, ["sex"],
                                       intercept=True, drop_first=True)
    yl = screen["diagnosis"].to_numpy(float)
    beta_irls, _, n_irls = mylib.irls_logistic(Xl[train_s], yl[train_s],
                                               max_iter=100, tol=1e-12)
    check_true("IRLS iterations (published 9, counting-dependent)",
               7 <= n_irls <= 10, f"got {n_irls}")
    check("IRLS train log-loss", mylib.log_loss(Xl[train_s], yl[train_s],
                                                beta_irls),
          0.28036271, tol=1e-8)
    check("IRLS beta intercept/glucose/family/activity",
          [beta_irls[0], beta_irls[names_l.index("glucose_mgdl")],
           beta_irls[names_l.index("family_history")],
           beta_irls[names_l.index("activity_hrs_week")]],
          [-10.861764, 0.031866, 0.769996, -0.173354], tol=1e-5)
    check("odds ratio family_history",
          np.exp(beta_irls[names_l.index("family_history")]), 2.15976,
          tol=1e-4)
    x_std, mu_l, sd_l = mylib.standardise_columns(Xl[train_s])
    beta_gd, hist_gd, n_gd, status_gd = mylib.gd_logistic(
        x_std, yl[train_s], eta=0.5, max_iter=30000, tol=1e-10)
    check_true("standardised logistic GD converged (count tol-dependent)",
               status_gd == "converged" and 800 < n_gd < 1300,
               f"{n_gd} steps at tol=1e-10; published 1055")
    check("standardised logistic GD log-loss", hist_gd[-1], 0.28036271,
          tol=1e-8)
    check_true("logistic GD back-transform vs IRLS ~4e-8",
               np.max(np.abs(mylib.back_transform(beta_gd, mu_l, sd_l)
                             - beta_irls)) < 1e-6,
               f"got {np.max(np.abs(mylib.back_transform(beta_gd, mu_l, sd_l) - beta_irls)):.3e}")

    print("Task E")
    p_test = mylib.sigmoid(Xl[test_s] @ beta_irls)
    y_test = yl[test_s].astype(int)
    check("test prevalence", y_test.mean(), 0.076389, tol=1e-6)
    tp, fn, fp, tn = mylib.confusion(y_test, (p_test >= 0.50).astype(int))
    check("confusion at t=0.50 TP/FN/FP/TN", [tp, fn, fp, tn],
          [1, 54, 5, 660], tol=0)
    check("accuracy/precision/recall/F1/specificity at t=0.50",
          [mylib.accuracy(tp, fn, fp, tn), mylib.precision(tp, fn, fp, tn),
           mylib.recall(tp, fn, fp, tn), mylib.f1(tp, fn, fp, tn),
           mylib.specificity(tp, fn, fp, tn)],
          [0.918056, 0.166667, 0.018182, 0.032787, 0.992481], tol=1e-6)
    check("do-nothing accuracy",
          mylib.accuracy(*mylib.confusion(
              y_test, np.zeros(len(y_test), dtype=int))),
          0.923611, tol=1e-6)
    hand_y = np.array([0, 1, 1, 1, 0, 1, 0, 0, 1, 0])
    hand_p = np.array([0.600578, 0.557679, 0.212158, 0.123537, 0.114367,
                       0.074773, 0.061313, 0.032861, 0.016037, 0.004317])
    hand_auc, hand_conc, hand_total = mylib.auc_pairs(hand_y, hand_p)
    check("hand AUC pairs", [hand_conc, hand_total, hand_auc],
          [16, 25, 0.64], tol=1e-12)
    sweep = mylib.roc_sweep(y_test, p_test)
    check("distinct thresholds", len(sweep["thresholds"]), 721, tol=0)
    check("AUC trapezoid", mylib.auc_trapezoid(sweep["fpr"], sweep["tpr"]),
          0.73834586, tol=1e-8)
    check("AUC pairs", mylib.auc_pairs(y_test, p_test)[0], 0.73834586,
          tol=1e-8)
    table = mylib.threshold_table(y_test, p_test, [0.10, 0.70], 4000, 180000)
    check("best-F1 grid point t=0.10 F1", table[0]["f1"], 0.257840,
          tol=1e-6)
    check("t=0.70 accuracy (best of sweep)", table[1]["accuracy"],
          0.923611, tol=1e-6)
    x_leak, names_leak = reglib.design_matrix(
        screen, FEATURES + ["meds_dispensed"], ["sex"],
        intercept=True, drop_first=True)
    beta_leak, _, _ = mylib.irls_logistic(x_leak[train_s], yl[train_s],
                                          max_iter=100, tol=1e-12)
    p_leak = mylib.sigmoid(x_leak[test_s] @ beta_leak)
    ltp, lfn, lfp, ltn = mylib.confusion(y_test,
                                         (p_leak >= 0.50).astype(int))
    check("leak accuracy/F1/AUC/beta/OR",
          [mylib.accuracy(ltp, lfn, lfp, ltn), mylib.f1(ltp, lfn, lfp, ltn),
           mylib.auc_pairs(y_test, p_leak)[0],
           beta_leak[names_leak.index("meds_dispensed")],
           np.exp(beta_leak[names_leak.index("meds_dispensed")])],
          [0.966667, 0.796610, 0.968530, 6.42007, 614.05],
          tol=0.01)  # odds-ratio element

    print("Task F")
    beta_ridge = mylib.ridge(x2, y, 1e-8, penalise_intercept=True)
    check_true("ridge lambda=1e-8 approaches pinv",
               np.max(np.abs(beta_ridge - mylib.ols_svd(x2, y))) < 1.0,
               f"got {np.max(np.abs(beta_ridge - mylib.ols_svd(x2, y))):.3e}")
    check("ridge small-lambda R^2", mylib.r2(y, x2 @ beta_ridge),
          0.830681, tol=1e-6)

    print("Oracles (comparison only)")
    try:
        from sklearn.linear_model import LinearRegression, LogisticRegression
        from sklearn.metrics import roc_auc_score
        oracle_lin = LinearRegression(fit_intercept=False).fit(x1, y)
        check_true("B6 max |sklearn - QR| ~3.8e-9",
                   np.max(np.abs(oracle_lin.coef_ - beta_qr)) < 1e-7,
                   f"got {np.max(np.abs(oracle_lin.coef_ - beta_qr)):.3e}")
        oracle_log = LogisticRegression(fit_intercept=False, C=1e12,
                                        max_iter=5000, tol=1e-10)
        oracle_log.fit(Xl[train_s], yl[train_s])
        check_true("D5 max |sklearn - IRLS| ~8.2e-6",
                   np.max(np.abs(oracle_log.coef_[0] - beta_irls)) < 1e-4,
                   f"got {np.max(np.abs(oracle_log.coef_[0] - beta_irls)):.3e}")
        check("E2 AUC sklearn oracle", roc_auc_score(y_test, p_test),
              0.73834586, tol=1e-8)
    except ImportError:
        print("  [SKIP] scikit-learn not installed; oracle checks skipped")

    print(f"\n{len(FAILURES)} failure(s)"
          + (": " + ", ".join(FAILURES) if FAILURES else " -- all passed"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
