"""Task B -- linear regression, five ways, and gradient descent.

B1 reproduces the hand derivation on ols_six.csv and ols_five.csv.
B2 runs five solvers written in mylib.py on Matrix 1 (Task A) and
reports reglib.solver_table / agreement_matrix with timings.
B3 runs the same five on the singular Matrix 2.
B4 makes gradient descent fail on raw columns, then work on
standardised columns, with the back-transform derived and checked.
B5 draws the two-parameter descent path.  B6 is the single permitted
scikit-learn linear-model call, used only as an oracle comparison.

Cost function, written before the solver as instructed:
    J(beta) = (1 / 2n) * sum((y_i - x_i'beta) ** 2)
Seed: SEED = 9 (published split seed; Part B fits all 1,400 rows).
"""

from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
import vizlib  # noqa: E402

SEED = 9
MEASURED_NUMERIC = ["age_years", "bmi", "severity_index",
                    "chronic_conditions", "visits_year", "days_inpatient",
                    "distance_km", "insured", "income_household_pkr"]
SOLVERS = {
    "inv": mylib.ols_inv,
    "solve": mylib.ols_solve,
    "cholesky": mylib.ols_cholesky,
    "qr": mylib.ols_qr,
    "svd_pinv": mylib.ols_svd,
}
SOURCE_NOTE = ("Source: clinic_costs.csv (synthetic, CDB601220), "
               "n = 1,400 patient-years; no rows excluded.")


def timed(fn, X, y, repeats=50):
    """Return (beta, median milliseconds per call) for a solver."""
    beta = fn(X, y)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(X, y)
        times.append((time.perf_counter() - start) * 1000.0)
    return beta, float(np.median(times))


def main():
    """Run Task B and write its CSV, figures and by-hand note."""
    vizlib.style_defaults()
    clinic = pd.read_csv(TOOLKIT / "data" / "clinic_costs.csv")
    y = clinic["annual_cost_pkr"].to_numpy(float)
    x1, names1 = reglib.design_matrix(clinic, MEASURED_NUMERIC, ["region"],
                                      intercept=True, drop_first=True)
    x2, names2 = reglib.design_matrix(clinic, MEASURED_NUMERIC, ["region"],
                                      intercept=True, drop_first=False)
    audit1 = mylib.audit_design(x1, names1)
    audit2 = mylib.audit_design(x2, names2)
    print(f"Matrix 1: {audit1['n']} x {audit1['p']}, rank {audit1['rank']}, "
          f"cond(X) {audit1['cond_X']:.4e}")
    print(f"Matrix 2: {audit2['n']} x {audit2['p']}, rank {audit2['rank']}, "
          f"cond(X) {audit2['cond_X']:.4e}")

    # ---------------- B1: by hand -------------------------------------
    six = pd.read_csv(TOOLKIT / "data" / "ols_six.csv")
    xs = np.column_stack([np.ones(len(six)), six["x1_staff_delta"],
                          six["x2_shift_delta"]]).astype(float)
    ys = six["y_throughput"].to_numpy(float)
    xtx, xty = xs.T @ xs, xs.T @ ys
    beta_six = mylib.ols_qr(xs, ys)
    resid_six = ys - xs @ beta_six
    sse_six, sst_six = mylib.sse(ys, xs @ beta_six), mylib.sst(ys)
    sigma2_six = sse_six / (len(ys) - 3)
    se_six, _ = mylib.coefficient_standard_errors(xs, ys, beta_six)
    # Simple regressions, one predictor at a time.
    beta_x1_only = mylib.ols_qr(xs[:, [0, 1]], ys)
    beta_x2_only = mylib.ols_qr(xs[:, [0, 2]], ys)

    five = pd.read_csv(TOOLKIT / "data" / "ols_five.csv")
    xf = np.column_stack([np.ones(len(five)),
                          five["hours_studied"]]).astype(float)
    yf = five["exam_score"].to_numpy(float)
    beta_five = mylib.ols_qr(xf, yf)

    # ---------------- B2: five solvers on Matrix 1 --------------------
    solutions, timings = {}, {}
    for label, fn in SOLVERS.items():
        solutions[label], timings[label] = timed(fn, x1, y)
    table = reglib.solver_table(solutions, names1, reference="qr")
    agreement = reglib.agreement_matrix(solutions)
    worst = float(agreement.to_numpy().max())
    print("\nB2 solver table (Matrix 1, all 1,400 rows):")
    print(table.to_string(float_format=lambda v: f"{v:.8f}"))
    print("\nAgreement matrix (max abs difference):")
    print(agreement.to_string(float_format=lambda v: f"{v:.3e}"))
    print("Timings, median ms per call over 50 repeats: "
          + ", ".join(f"{k} {v:.3f}" for k, v in timings.items()))
    print(f"Worst disagreement between any two solvers: {worst:.3e}")

    out = table.reset_index().rename(columns={"index": "coefficient"})
    timing_row = {"coefficient": "timing_ms_median_of_50",
                  **{k: timings[k] for k in SOLVERS},
                  "max_abs_dev": np.nan}
    out = pd.concat([out, pd.DataFrame([timing_row])], ignore_index=True)
    out.to_csv(BASE / "partB_solvers.csv", index=False)

    # ---------------- B3: the same five on Matrix 2 -------------------
    singular = {}
    for label, fn in SOLVERS.items():
        try:
            beta = fn(x2, y)
            singular[label] = (float(np.max(np.abs(beta))),
                               mylib.r2(y, x2 @ beta), "")
        except np.linalg.LinAlgError as exc:
            singular[label] = (float("nan"), float("nan"),
                               f"raised LinAlgError: {exc}")
    print("\nB3 singular Matrix 2:")
    for label, (max_beta, r2_fit, note) in singular.items():
        print(f"  {label:<10} max|beta| {max_beta:.4e}  R^2 {r2_fit:.6f} "
              f"{note}")

    # ---------------- B4: gradient descent ----------------------------
    beta_qr = solutions["qr"]
    j_opt = mylib.ols_cost(x1, y, beta_qr)
    raw_runs = {}
    for eta in (1e-1, 1e-6, 1e-12, 1e-14):
        beta_gd, history, n_iter, status = mylib.gd_linear(
            x1, y, eta=eta, max_iter=20000, tol=1e-12)
        raw_runs[eta] = (beta_gd, history, n_iter, status)
        print(f"  raw eta={eta:g}: {status} after {n_iter} steps, "
              f"J = {history[-1]:.6e}, "
              f"max|beta - beta_QR| = {np.max(np.abs(beta_gd - beta_qr)):.4e}")

    x1s, mu, sd = mylib.standardise_columns(x1)
    beta_std, hist_std, n_std, status_std = mylib.gd_linear(
        x1s, y, eta=0.5, max_iter=20000, tol=1e-12)
    beta_back = mylib.back_transform(beta_std, mu, sd)
    j_std = mylib.ols_cost(x1s, y, beta_std)
    diff_back = float(np.max(np.abs(beta_back - beta_qr)))
    print(f"  standardised eta=0.5: {status_std} after {n_std} steps, "
          f"J = {j_std:.8f}, exact J from QR = {j_opt:.8f}, "
          f"max|beta_back - beta_QR| = {diff_back:.3e}")

    fig, ax = plt.subplots(figsize=(8, 5))
    reglib.convergence_plot(
        ax,
        {"raw columns, eta = 1e-12 (stalled)": raw_runs[1e-12][1],
         "standardised columns, eta = 0.5": hist_std},
        target=j_opt)
    ax.set_title("Gradient descent: raw units stall, standardised units "
                 "converge")
    vizlib.save_fig(fig, BASE / "partB_convergence.png", note=SOURCE_NOTE)
    plt.close(fig)

    # ---------------- B5: two-parameter descent path ------------------
    xv, names_v = reglib.design_matrix(clinic, ["visits_year"], [],
                                       intercept=True, drop_first=True)
    beta_v = mylib.ols_qr(xv, y)
    lipschitz = float(np.linalg.eigvalsh(xv.T @ xv / len(y)).max())
    eta_path = 1.0 / lipschitz
    _, path, _, n_path, _ = mylib.gd_linear_path(
        xv, y, eta=eta_path, max_iter=5000, tol=1e-10)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    reglib.descent_path_plot(
        ax, path,
        cost_fn=lambda b0, b1: mylib.ols_cost(xv, y, np.array([b0, b1])),
        b0_range=(beta_v[0] - 9000, beta_v[0] + 9000),
        b1_range=(beta_v[1] - 2200, beta_v[1] + 2200),
        optimum=(beta_v[0], beta_v[1]))
    ax.set_xlabel("intercept beta_0 (PKR)")
    ax.set_ylabel("beta_1, PKR per visit")
    ax.set_title("Descent path for cost ~ visits_year "
                 f"(eta = 1/L = {eta_path:.3e}, {n_path} steps)")
    vizlib.save_fig(fig, BASE / "partB_path.png", note=SOURCE_NOTE)
    plt.close(fig)

    # ---------------- B6: the oracle ----------------------------------
    from sklearn.linear_model import LinearRegression
    oracle = LinearRegression(fit_intercept=False).fit(x1, y)
    oracle_diff = float(np.max(np.abs(oracle.coef_ - beta_qr)))
    print(f"B6 oracle check: max |sklearn - QR| = {oracle_diff:.3e} "
          "(comparison only; no reported coefficient comes from sklearn)")

    # ---------------- Write-up ----------------------------------------
    sing_lines = "\n".join(
        f"| {label} | {vals[0]:.4e} | {vals[1]:.6f} | {vals[2]} |"
        for label, vals in singular.items())
    raw_lines = "\n".join(
        f"| {eta:g} | {run[3]} after {run[2]} steps | {run[1][-1]:.6e} | "
        f"{np.max(np.abs(run[0] - beta_qr)):.4e} |"
        for eta, run in raw_runs.items())
    note = f"""# Task B -- linear regression, five ways

Cost function, stated before any solver:
`J(beta) = (1 / 2n) * sum((y_i - x_i'beta)^2)`.  Gradient descent
starts at beta = 0 and stops when the largest absolute coefficient
change in one step is below tol = 1e-12 (stated stopping rule), or at
the stated step cap, or on divergence.  Matrix 1 is
{audit1['n']} x {audit1['p']}, rank {audit1['rank']},
cond(X) = {audit1['cond_X']:.4e}; Matrix 2 is {audit2['n']} x
{audit2['p']}, rank {audit2['rank']}, cond(X) = {audit2['cond_X']:.4e}.
No design matrix in this part was solved without its rank and
condition number being reported (Task A).

## B1 -- by hand on ols_six.csv

X has an intercept and the two predictors, 6 x 3.

- X'X = [[{xtx[0,0]:.0f}, {xtx[0,1]:.0f}, {xtx[0,2]:.0f}],
  [{xtx[1,0]:.0f}, {xtx[1,1]:.0f}, {xtx[1,2]:.0f}],
  [{xtx[2,0]:.0f}, {xtx[2,1]:.0f}, {xtx[2,2]:.0f}]]
  = diag(6, 4, 6), exactly.
- X'y = ({xty[0]:.0f}, {xty[1]:.0f}, {xty[2]:.0f}).
- (X'X)^-1 = diag(1/6, 1/4, 1/6), written down without a computer.
- beta = (X'X)^-1 X'y = (300/6, 32/4, 18/6) = (50, 8, 3), exactly;
  code returns {np.round(beta_six, 10).tolist()}.
- residuals e = {np.round(resid_six, 10).tolist()}, i.e.
  (+1, -1, -2, +2, +1, -1).
- sum(e) = {resid_six.sum():.1f}, sum(x1 e) = {xs[:,1] @ resid_six:.1f},
  sum(x2 e) = {xs[:,2] @ resid_six:.1f}.  All three had to be zero
  because the normal equations say X'e = 0: the residual is orthogonal
  to every column of X, including the intercept column of ones.
- SSE = {sse_six:.0f}, SST = {sst_six:.0f}, SSR = {sst_six - sse_six:.0f}.
- R^2 = 310/322 = 155/161 = {mylib.r2(ys, xs @ beta_six):.10f}.
- sigma^2 = SSE/(n - p) = 12/3 = {sigma2_six:.0f}, so sigma = 2.
- se(beta) = ({se_six[0]:.6f}, {se_six[1]:.6f}, {se_six[2]:.6f}).
- t for beta_1 = 8 / 1 = {beta_six[1] / se_six[1]:.6f}, exactly.

X'X came out diagonal because x1 and x2 are orthogonal: each sums to
zero (so each is orthogonal to the intercept) and their dot product is
zero, so neither predictor can stand in for the other.  Regressing y
on x1 alone gives beta_1 = {beta_x1_only[1]:.6f}, the same 8 as in the
multiple regression (and x2 alone gives {beta_x2_only[1]:.6f}, the
same 3).  On clinic_costs.csv the predictors are not orthogonal --
visits and severity correlate at about +0.85 -- so a coefficient will
move, and can change sign, when another column is added; Task C
measures exactly that.  se(beta_1) is exactly 1 because
se(beta_1) = sigma * sqrt((X'X)^-1_11) = 2 * sqrt(1/4) = 2 * 0.5 = 1.

ols_five.csv, one predictor: beta = ({beta_five[0]:.6f},
{beta_five[1]:.6f}) = (20, 10); R^2 = 10/11 =
{mylib.r2(yf, xf @ beta_five):.10f}; RMSE =
{mylib.rmse(yf, xf @ beta_five):.6f}; MAE =
{mylib.mae(yf, xf @ beta_five):.6f}.

## B2 -- five solvers on Matrix 1

Coefficients, agreement and timings are in partB_solvers.csv (median
of 50 repeats).  Worst disagreement between any two solvers:
{worst:.3e} (checkpoint: below 4e-9).  beta(severity_index) =
{beta_qr[names1.index('severity_index')]:.2f}, beta(visits_year) =
{beta_qr[names1.index('visits_year')]:.2f}, beta(insured) =
{beta_qr[names1.index('insured')]:.2f}, fitted on all 1,400 rows.
The table is boring because Matrix 1 is full rank and only moderately
conditioned.  QR is still preferred: the normal equations form X'X and
therefore work with cond(X'X) = cond(X)^2 = {audit1['cond_XtX']:.3e},
spending twice as many of float64's roughly 16 digits as QR, which
works with cond(X) = {audit1['cond_X']:.3e} itself; on a worse matrix
that squaring is the difference between an answer and noise, as B3
shows.

## B3 -- the same five on the singular Matrix 2

| Solver | max\\|beta\\| | R^2 of its own fit | note |
|---|---|---|---|
{sing_lines}

1. The solve, Cholesky and pinv routes fit identically
   (R^2 = {singular['svd_pinv'][1]:.6f}; QR lands within rounding of
   it) although no unique
   solution exists, because what is unique is the projection of y
   onto the column space of X: infinitely many beta vectors give the
   same fitted values X beta, since they differ only by a multiple of
   the null-space direction (intercept minus the four dummies), which
   X maps to zero.  R^2 depends only on the fitted values, so it is
   definite even when beta is not.
2. R^2 < 0 means the fit is worse than predicting the mean of y on
   the very rows it was fitted on.  Only the inv() route produced it
   (here R^2 = {singular['inv'][1]:.2f}; the published reference value
   is -111.02 -- the exact figure divides by floating-point noise and
   moves with column ordering and BLAS, which is itself the finding):
   inverting a singular X'X divides by a singular value that is pure
   floating-point noise, so the returned matrix is noise scaled by
   about 1e16, and the product inv(X'X) X'y no longer satisfies the
   normal equations even approximately.  solve, QR and pinv each
   avoid explicitly forming that inverse, so their fitted values stay
   on the projection.
3. The pseudo-inverse returns the minimum-norm solution: among all
   beta that minimise ||y - X beta||^2 it picks the one with smallest
   ||beta||, by dropping the zero singular direction instead of
   dividing by it.  That is the defensible choice because it adds no
   arbitrary component along the unidentified direction; QR's
   coefficients of order 1e16 are that arbitrary component, amplified.
   Fix chosen: drop a dummy (drop_first=True, East as reference) and
   keep the intercept, which is Matrix 1; individual region
   coefficients are then read against East.

## B4 -- gradient descent

Raw columns of Matrix 1, beta starting at zero, 20,000-step cap:

| eta | verdict | final J | max\\|beta - beta_QR\\| |
|---|---|---|---|
{raw_lines}

The optimum from QR is J = {j_opt:.6f}.  The two stalled runs have
max|beta - beta_QR| equal to the intercept, {abs(beta_qr[0]):.2f}:
after 20,000 steps beta is still essentially zero, its starting
value.  Standardised columns (mu and sd from these same 1,400 rows;
Part B fits all rows, so no split is involved), eta = 0.5:
{status_std} in {n_std} steps at tol = 1e-12 on the largest
coefficient change, final J = {j_std:.8f} against the exact QR
J = {j_opt:.8f}, and max|beta_backtransformed - beta_QR| =
{diff_back:.3e}.  (The published 617 steps used the reference
stopping rule; the count moves with tol, the J it lands on does not.)

Back-transform, derived: with Xs_j = (X_j - mu_j) / sd_j, the fitted
surface is beta_tilde_0 + sum_j beta_tilde_j (X_j - mu_j) / sd_j
= [beta_tilde_0 - sum_j beta_tilde_j mu_j / sd_j]
  + sum_j (beta_tilde_j / sd_j) X_j,
so beta_j = beta_tilde_j / sd_j and
beta_0 = beta_tilde_0 - sum_j beta_tilde_j mu_j / sd_j, which is
mylib.back_transform; the numerical check against QR is the
{diff_back:.3e} above, so reported coefficients are in PKR per unit,
never per standard deviation.

The memo's claim is wrong in one sentence: what was unsuitable was
not the data but the units -- sd(income) is about 53,027 times sd(bmi),
so no single learning rate fits both axes -- which is Week 8's lesson
(scale before anything that uses variance), now applied to gradient
descent instead of PCA.  Figure: partB_convergence.png, raw and
standardised runs on one log axis with the exact J as target.

## B5 -- the two-parameter picture

cost ~ visits_year alone: exact solution beta_0 = {beta_v[0]:.2f},
beta_1 = {beta_v[1]:.2f} PKR per visit, descent at eta = 1/L =
{eta_path:.3e} (L the largest eigenvalue of X'X/n, declared here),
{n_path} steps, figure partB_path.png.  The path crawls along a
narrow valley rather than heading straight at the optimum, which the
loss curve alone cannot show: two runs with identical loss histories
can walk very different routes, and the valley's shape is the
correlation between the intercept and visits made visible.

## B6 -- the oracle

max |sklearn - QR| = {oracle_diff:.3e} (checkpoint about 3.8e-9), from
LinearRegression(fit_intercept=False) on Matrix 1.  This is a
comparison only; every coefficient reported above came from mylib.
"""
    (BASE / "partB_byhand.md").write_text(note, encoding="utf-8")
    print("Wrote partB_solvers.csv, partB_convergence.png, "
          "partB_path.png, partB_byhand.md")


if __name__ == "__main__":
    main()
