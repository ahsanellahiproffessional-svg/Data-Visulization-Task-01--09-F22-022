"""Task D -- logistic regression, built twice.

D1 does the hand step on logit_four.csv and demonstrates separability.
D2 runs gradient descent on screening_outcomes.csv, raw then
standardised (scaler learned on train only).  D3 writes Newton/IRLS
and compares the two solvers.  D4 reads coefficients as odds ratios.
D5 is the single permitted scikit-learn logistic call, as an oracle.

Cost function, stated before any solver:
    J(beta) = -(1/n) sum(y log p + (1 - y) log(1 - p)), p = sigmoid(X beta)
Split: SEED = 9, 1,680 train / 720 test, exactly the published rule.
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
SOURCE_NOTE = ("Source: screening_outcomes.csv (synthetic, CDB601220), "
               "1,680 train / 720 test, SEED = 9; no rows excluded.")


def main():
    """Run Task D and write its figure, CSV and by-hand note."""
    vizlib.style_defaults()
    screen = pd.read_csv(TOOLKIT / "data" / "screening_outcomes.csv")
    perm = np.random.default_rng(SEED).permutation(len(screen))
    train, test = perm[:int(0.70 * len(screen))], perm[int(0.70 * len(screen)):]
    X, names = reglib.design_matrix(screen, FEATURES, ["sex"],
                                    intercept=True, drop_first=True)
    y = screen["diagnosis"].to_numpy(float)
    print(f"Split: {len(train)} train / {len(test)} test; columns {names}")

    # ---------------- D1: by hand on logit_four -----------------------
    four = pd.read_csv(TOOLKIT / "data" / "logit_four.csv")
    x4 = np.column_stack([np.ones(len(four)),
                          four["hours_studied"]]).astype(float)
    y4 = four["passed"].to_numpy(float)
    beta0 = np.zeros(2)
    p0 = mylib.sigmoid(x4 @ beta0)
    j0 = mylib.log_loss(x4, y4, beta0)
    grad0 = mylib.logistic_gradient(x4, y4, beta0)
    beta1 = beta0 - 1.0 * grad0
    p1 = mylib.sigmoid(x4 @ beta1)
    j1 = mylib.log_loss(x4, y4, beta1)
    print(f"D1 p0 {p0}, J0 {j0:.10f}, grad {grad0}, "
          f"beta after one step {beta1}, p1 {np.round(p1, 6)}, "
          f"J1 {j1:.10f}")

    separable = {}
    for n_iter in (10, 40, 100, 1000):
        beta_sep, _, _ = mylib.irls_logistic(x4, y4, max_iter=n_iter,
                                             tol=0.0)
        separable[n_iter] = beta_sep
        print(f"  IRLS {n_iter} iterations: beta "
              f"{np.round(beta_sep, 4)}, log-loss "
              f"{mylib.log_loss(x4, y4, beta_sep):.3e}, boundary "
              f"{-beta_sep[0] / beta_sep[1]:.7f}")

    # ---------------- D3 first (D2 compares against it) ---------------
    beta_irls, hist_irls, n_irls = mylib.irls_logistic(
        X[train], y[train], max_iter=100, tol=1e-12)
    ll_irls = mylib.log_loss(X[train], y[train], beta_irls)
    print(f"D3 IRLS raw columns: {n_irls} iterations, "
          f"train log-loss {ll_irls:.8f}")
    print(dict(zip(names, np.round(beta_irls, 6))))

    # ---------------- D2: gradient descent ----------------------------
    raw_runs = {}
    for eta in (1e-1, 1e-4, 1e-6):
        beta_gd, history, n_gd, status = mylib.gd_logistic(
            X[train], y[train], eta=eta, max_iter=30000, tol=1e-10)
        raw_runs[eta] = (beta_gd, history, n_gd, status)
        print(f"  raw eta={eta:g}: {status} after {n_gd} steps, "
              f"log-loss {history[-1]:.8f}, "
              f"max|beta - beta_IRLS| "
              f"{np.max(np.abs(beta_gd - beta_irls)):.4f}")

    # Scaler learned on train only, then applied to train.
    x_train_std, mu, sd = mylib.standardise_columns(X[train])
    beta_std, hist_std, n_std, status_std = mylib.gd_logistic(
        x_train_std, y[train], eta=0.5, max_iter=30000, tol=1e-10)
    beta_back = mylib.back_transform(beta_std, mu, sd)
    ll_std = mylib.log_loss(x_train_std, y[train], beta_std)
    diff_back = float(np.max(np.abs(beta_back - beta_irls)))
    print(f"  standardised eta=0.5: {status_std} after {n_std} steps, "
          f"train log-loss {ll_std:.8f}, "
          f"max|beta_back - beta_IRLS| {diff_back:.3e}")

    fig, ax = plt.subplots(figsize=(8, 5))
    reglib.convergence_plot(
        ax,
        {"gradient descent, standardised, eta = 0.5": hist_std,
         "Newton/IRLS, raw columns": hist_irls},
        target=ll_irls, ylabel="train log-loss J")
    ax.set_title(f"Logistic regression: {n_irls} Newton steps "
                 "against gradient descent")
    vizlib.save_fig(fig, BASE / "partD_convergence.png", note=SOURCE_NOTE)
    plt.close(fig)

    # ---------------- D4: odds ratios ---------------------------------
    ors = mylib.odds_ratio(beta_irls)
    coef = pd.DataFrame({
        "column": names,
        "beta": beta_irls,
        "odds_ratio": ors,
    })
    coef.to_csv(BASE / "partD_coefficients.csv", index=False)
    or_family = float(ors[names.index("family_history")])
    p_at_05 = mylib.probability_from_odds_ratio(0.05, or_family)
    p_at_40 = mylib.probability_from_odds_ratio(0.40, or_family)
    print(coef.to_string(index=False))
    print(f"Family-history OR {or_family:.5f}: p 0.05 -> {p_at_05:.4f}, "
          f"p 0.40 -> {p_at_40:.4f}")

    # ---------------- D5: the oracle ----------------------------------
    from sklearn.linear_model import LogisticRegression
    oracle = LogisticRegression(fit_intercept=False, C=1e12,
                                max_iter=5000, tol=1e-10)
    oracle.fit(X[train], y[train])
    oracle_diff = float(np.max(np.abs(oracle.coef_[0] - beta_irls)))
    print(f"D5 oracle check: max |sklearn - IRLS| = {oracle_diff:.3e} "
          "(comparison only)")

    readings = {
        "age_years": "each additional year of age multiplies the odds "
                     "of diagnosis by this factor, other columns held fixed",
        "bmi": "each additional kg/m^2 multiplies the odds by this factor",
        "glucose_mgdl": "each additional mg/dL of fasting glucose "
                        "multiplies the odds by this factor",
        "sbp_mmhg": "each additional mmHg of systolic pressure "
                    "multiplies the odds by this factor",
        "family_history": "having a first-degree relative diagnosed "
                          "multiplies the odds by this factor",
        "smoker": "being a smoker multiplies the odds by this factor",
        "activity_hrs_week": "each additional hour of weekly activity "
                             "multiplies the odds by this factor "
                             "(below 1, so the odds fall)",
        "sex=M": "being recorded M rather than F multiplies the odds "
                 "by this factor",
    }
    coef_lines = "\n".join(
        f"| {name} | {beta_irls[i]:+.6f} | {ors[i]:.5f} | "
        f"{readings.get(name, 'baseline log-odds when every column is 0')} |"
        for i, name in enumerate(names))
    sep_lines = "\n".join(
        f"| {n} | {b[0]:.2f} | {b[1]:+.2f} | "
        f"{mylib.log_loss(x4, y4, b):.3e} | {-b[0] / b[1]:.7f} |"
        for n, b in separable.items())
    raw_lines = "\n".join(
        f"| {eta:g} | {run[3]} after {run[2]} steps | {run[1][-1]:.8f} | "
        f"{np.max(np.abs(run[0] - beta_irls)):.2f} |"
        for eta, run in raw_runs.items())
    note = f"""# Task D -- logistic regression, built twice

Cost function, stated before any solver:
`J(beta) = -(1/n) sum(y log p + (1 - y) log(1 - p))`,
`p = sigmoid(X beta)`.  Split SEED = {SEED}: {len(train)} train /
{len(test)} test.  Features {FEATURES} plus sex with drop_first=True
(sex=M against the F reference) and an intercept.  Gradient descent
stops when the largest coefficient change in one step is below
tol = 1e-10; IRLS stops when the largest Newton step is below
tol = 1e-12, counting the final confirming step, with IRLS weights
floored at 1e-10 as declared in mylib (the floor does not bind on the
screening data).

## D1 -- by hand on logit_four.csv

At w = b = 0 every p is exactly 0.5: p = {np.round(p0, 6).tolist()}.
J = {j0:.10f} = ln 2.  dJ/db = {grad0[0]:.1f} exactly, because
dJ/db = mean(p - y) = 0.5 - mean(y) and two of the four students
passed, so mean(y) = 0.5.  dJ/dw = {grad0[1]:.1f} exactly.  After one
step at eta = 1: w = {beta1[1]:.1f}, b = {beta1[0]:.1f};
p = {np.round(p1, 6).tolist()}; J = {j1:.10f}.

The four points are perfectly separable (passed iff hours >= 3), so
running IRLS on does not converge to finite weights:

| IRLS iterations | beta_0 | beta_1 | log-loss | boundary -beta_0/beta_1 |
|---|---|---|---|---|
{sep_lines}

The weights keep growing while the boundary stays at 2.5.  Separability
makes the maximum-likelihood estimate non-existent because the
log-likelihood increases monotonically as the weights scale up -- every
fitted probability moves closer to its label -- so its supremum is at
infinite beta and is never attained.  The boundary -beta_0/beta_1 is
nonetheless the quantity to report because it is the identified,
finite object: where the model is indifferent between the classes,
which is what a reader can act on, while the individual weights are
an artefact of when the solver was stopped.

## D2 -- gradient descent on screening_outcomes.csv

Raw columns, 30,000-step cap:

| eta | verdict | train log-loss | max\\|beta - beta_IRLS\\| |
|---|---|---|---|
{raw_lines}

At eta = 0.1 the raw run oscillates and ends far worse than the
0.693147 of predicting p = 0.5 for everybody; the smaller rates crawl
and are still stalled at the cap.  Standardised columns (mu and sd
learned on the 1,680 training rows only), eta = 0.5: {status_std} in
{n_std} steps, train log-loss {ll_std:.8f}, and after the
back-transform of Part B, max|beta_back - beta_IRLS| =
{diff_back:.3e}.  Figure: partD_convergence.png.

## D3 -- Newton-Raphson / IRLS

On the raw, unstandardised columns IRLS converged in {n_irls}
iterations to train log-loss {ll_irls:.8f}, the same value gradient
descent needed standardising and {n_std} steps to reach.
beta(intercept) = {beta_irls[0]:.6f},
beta(glucose_mgdl) = {beta_irls[names.index('glucose_mgdl')]:+.6f},
beta(family_history) = {beta_irls[names.index('family_history')]:+.6f},
beta(activity_hrs_week) =
{beta_irls[names.index('activity_hrs_week')]:+.6f}.

Newton's method did not care about column scale because (X'WX)^-1 is
a matrix step size: it rescales and rotates the gradient by the
curvature in every direction at once, so a column measured in mg/dL
and a column measured in hours each get the step their own curvature
requires, which no single scalar learning rate can do.  What IRLS
costs is forming and solving a p x p system every iteration --
O(n p^2 + p^3) work and O(p^2) memory against gradient descent's
O(n p) -- and it can fail outright when X'WX is singular or the data
are separable, as D1 shows.  Gradient descent is still the choice
when p or n is very large, when only a stream of rows is available,
or when the model is not a smooth convex problem with a usable
Hessian.

## D4 -- coefficients as odds ratios

| Column | beta | odds ratio | reading |
|---|---|---|---|
{coef_lines}

A coefficient of +0.77 is not "77% more likely": exp(0.77) = {or_family:.2f}
multiplies the odds, not the probability.  For a patient whose other
covariates put them at p = 0.05, family history moves the odds from
0.05/0.95 to {or_family:.5f} x 0.05/0.95, giving p = {p_at_05:.4f}.
For a patient at p = 0.40 the same odds ratio gives p = {p_at_40:.4f}.
The same odds ratio moves the two probabilities by different amounts
(+{p_at_05 - 0.05:.4f} against +{p_at_40 - 0.40:.4f}), which is why an
odds ratio must never be reported as a probability or a percentage
change in risk.  Full table: partD_coefficients.csv.

## D5 -- the oracle

LogisticRegression(fit_intercept=False, C=1e12, max_iter=5000,
tol=1e-10) on the same training matrix:
max |sklearn - IRLS| = {oracle_diff:.3e}.  C must be set enormous
because sklearn penalises by default with strength 1/C; only as
C -> infinity does its objective become the unpenalised
log-likelihood mylib minimises, so only then is the comparison fair.
This is a comparison only; no reported coefficient comes from sklearn.
"""
    (BASE / "partD_byhand.md").write_text(note, encoding="utf-8")
    print("Wrote partD_convergence.png, partD_coefficients.csv, "
          "partD_byhand.md")


if __name__ == "__main__":
    main()
