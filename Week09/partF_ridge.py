"""Task F (bonus) -- ridge from scratch, singular matrix made solvable.

Implements beta = (X'X + lambda I)^-1 X'y by a solve (mylib.ridge,
intercept penalised, exactly the formula in TASKS.md) on Matrix 2,
the rank-deficient design with all four region dummies.  Traces the
coefficients as lambda goes from 1e-8 to 1e6, compares the
lambda -> 0 limit with the SVD pseudo-inverse answer from Part B, and
chooses lambda by a five-fold cross-validation loop written here
(folds from SEED = 9, inside the 979 published training rows only;
the 421 test rows are touched once, at the chosen lambda).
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
SOURCE_NOTE = ("Source: clinic_costs.csv (synthetic, CDB601220), "
               "n = 1,400 patient-years; no rows excluded.")


def main():
    """Run the ridge bonus and write its CSV, figure and note."""
    vizlib.style_defaults()
    clinic = pd.read_csv(TOOLKIT / "data" / "clinic_costs.csv")
    y = clinic["annual_cost_pkr"].to_numpy(float)
    X, names = reglib.design_matrix(clinic, MEASURED_NUMERIC, ["region"],
                                    intercept=True, drop_first=False)
    audit = mylib.audit_design(X, names)
    print(f"Matrix 2: {audit['n']} x {audit['p']}, rank {audit['rank']}, "
          f"cond(X) {audit['cond_X']:.4e}")
    beta_pinv = mylib.ols_svd(X, y)

    lambdas = np.logspace(-8, 6, 29)
    rows = []
    betas = []
    for lam in lambdas:
        beta = mylib.ridge(X, y, lam, penalise_intercept=True)
        betas.append(beta)
        rows.append({
            "lambda": lam,
            "max_abs_beta": float(np.max(np.abs(beta))),
            "beta_norm": float(np.linalg.norm(beta)),
            "r2_full": mylib.r2(y, X @ beta),
            "max_abs_diff_vs_pinv": float(np.max(np.abs(beta - beta_pinv))),
            "cond_XtX_plus_lambdaI": float(np.linalg.cond(
                X.T @ X + lam * np.eye(X.shape[1]))),
        })
    trace = pd.DataFrame(rows)
    print(trace.to_string(index=False))
    betas = np.array(betas)

    # Five-fold CV inside the published training rows only.
    perm = np.random.default_rng(SEED).permutation(len(clinic))
    train, test = perm[:int(0.70 * len(clinic))], perm[int(0.70 * len(clinic)):]
    fold_perm = np.random.default_rng(SEED).permutation(len(train))
    folds = np.array_split(fold_perm, 5)
    cv_rows = []
    for lam in np.logspace(-4, 6, 41):
        fold_mse = []
        for fold in folds:
            val_idx = train[fold]
            fit_idx = np.setdiff1d(train, val_idx)
            beta = mylib.ridge(X[fit_idx], y[fit_idx], lam,
                               penalise_intercept=True)
            fold_mse.append(np.mean((y[val_idx] - X[val_idx] @ beta) ** 2))
        cv_rows.append({"lambda": lam,
                        "cv_mse_mean": float(np.mean(fold_mse)),
                        "cv_mse_sd": float(np.std(fold_mse, ddof=1))})
    cv = pd.DataFrame(cv_rows)
    best = cv.loc[cv["cv_mse_mean"].idxmin()]
    lam_best = float(best["lambda"])
    beta_best = mylib.ridge(X[train], y[train], lam_best,
                            penalise_intercept=True)
    test_r2 = mylib.r2(y[test], X[test] @ beta_best)
    test_rmse = mylib.rmse(y[test], X[test] @ beta_best)
    print(f"CV chose lambda = {lam_best:.4g} (CV MSE "
          f"{best['cv_mse_mean']:,.0f}); test R^2 {test_r2:.6f}, "
          f"test RMSE {test_rmse:,.2f}")
    trace.to_csv(BASE / "partF_ridge_trace.csv", index=False)
    cv.to_csv(BASE / "partF_ridge_cv.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    ax = axes[0]
    for j, name in enumerate(names):
        if name.startswith("region=") or name == "intercept":
            ax.plot(lambdas, betas[:, j], lw=1.8, label=name)
    ax.set_xscale("log")
    ax.set_xlabel("lambda (log scale)")
    ax.set_ylabel("coefficient (PKR)")
    ax.set_title("(a) intercept and region coefficients vs lambda")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    ax.plot(cv["lambda"], np.sqrt(cv["cv_mse_mean"]), lw=2.0,
            color=vizlib.PALETTE["series"][0], marker="o", ms=3)
    ax.axvline(lam_best, ls="--", color="#222222",
               label=f"CV choice lambda = {lam_best:.3g}")
    ax.set_xscale("log")
    ax.set_xlabel("lambda (log scale)")
    ax.set_ylabel("cross-validated RMSE (PKR)")
    ax.set_title("(b) five-fold CV inside the 979 training rows")
    ax.legend(frameon=False, fontsize=9)
    vizlib.save_fig(fig, BASE / "partF_ridge.png", note=SOURCE_NOTE)
    plt.close(fig)

    small = trace.iloc[0]
    note = f"""# Task F (bonus) -- ridge and the singular matrix

Matrix 2 (all four region dummies plus intercept) is
{audit['n']} x {audit['p']} with rank {audit['rank']}: no unique OLS
solution exists, and Part B showed inv() returning R^2 = -111 and QR
coefficients of order 1e16 on it.  Ridge replaces the problem with
beta = (X'X + lambda I)^-1 X'y, computed by a solve in mylib.ridge
with the intercept penalised, exactly as written in TASKS.md.

Any lambda > 0 makes the solution unique because X'X + lambda I is
positive definite: every eigenvalue of X'X, including the exact zero
along the dummy-trap direction, is shifted up by lambda, so the
matrix is invertible and the penalised objective
||y - X beta||^2 + lambda ||beta||^2 is strictly convex with one
minimiser.  The trace is in partF_ridge_trace.csv and
partF_ridge.png(a): at lambda = 1e-8, max|beta| =
{small['max_abs_beta']:,.1f} and R^2 = {small['r2_full']:.6f}, the
same fit as pinv in Part B; as lambda grows the intercept and the
four region coefficients shrink smoothly towards a shared value
instead of cancelling each other at enormous magnitude, the
coefficient norm falls monotonically, and R^2 falls with it -- the
bias-variance trade made visible on the exact direction OLS could
not identify.

As lambda -> 0 the ridge solution converges to the pseudo-inverse
answer: at lambda = 1e-8, max|beta_ridge - beta_pinv| =
{small['max_abs_diff_vs_pinv']:.3e}.  That is not a coincidence.
Ridge picks, among near-optimal fits, the one with small ||beta||;
in the limit it picks the smallest-norm exact least-squares solution,
which is precisely what the SVD pseudo-inverse returns by dropping
the zero singular direction.  Ridge is therefore pinv with a dial:
lambda controls how much of the unidentified direction is allowed
back in, and at any lambda > 0 the answer is unique and stable
rather than an accident of floating-point noise.

Choosing lambda by cross-validation (loop written in partF_ridge.py:
five folds from SEED = {SEED} inside the 979 published training rows,
lambda on a log grid 1e-4 to 1e6, partF_ridge_cv.csv,
partF_ridge.png(b)) gives lambda = {lam_best:.4g} with CV RMSE
{np.sqrt(best['cv_mse_mean']):,.1f} PKR.  Fitted on all 979 training
rows at that lambda and evaluated once on the 421 test rows:
R^2 = {test_r2:.6f}, RMSE = {test_rmse:,.2f} PKR, comparable to the
honest drop-first model of Part C -- as it should be, since both are
fitting the same column space; ridge's contribution here is not a
better score but a unique, reportable coefficient vector on a matrix
where OLS has none.  The individual region coefficients at small
lambda should still be read as a set, not as four separate effects:
the data identify their contrasts, and ridge's split of the shared
level among intercept and dummies is the penalty's choice, stated
here rather than hidden.
"""
    (BASE / "partF_ridge.md").write_text(note, encoding="utf-8")
    print("Wrote partF_ridge_trace.csv, partF_ridge_cv.csv, "
          "partF_ridge.png, partF_ridge.md")


if __name__ == "__main__":
    main()
