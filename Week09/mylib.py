"""mylib -- Week 9 solvers and metrics, written from scratch.

Every coefficient, probability, metric and curve reported in this
submission is produced by the functions in this file, using numpy for
linear algebra and nothing above it.  There is deliberately no
scikit-learn import here: sklearn appears only in partB_linear.py (B6),
partD_logistic.py (D5) and partE_honest.py (E2) as an oracle to check
these answers against, never as the source of a reported number.

Conventions used throughout:

* ``X`` is a two-dimensional float array whose first column is usually an
  intercept column of ones; ``y`` is a one-dimensional float array.
* The linear cost is ``J(beta) = (1 / 2n) * sum((y - X beta) ** 2)``.
* The logistic cost is the mean negative log-likelihood
  ``J(beta) = -(1 / n) * sum(y log p + (1 - y) log(1 - p))`` with
  ``p = sigmoid(X beta)``.
* Gradient descent starts at ``beta = 0`` and stops when the largest
  absolute change in any coefficient in one step falls below ``tol``
  (the stated stopping rule), or when ``max_iter`` steps have run, or
  when the cost becomes non-finite or exceeds ``diverge_at``.
"""

from __future__ import annotations

import numpy as np


# ======================================================================
# Design-matrix audit (Task A)
# ======================================================================
def audit_design(X, names):
    """Audit a design matrix before anything is solved with it.

    Returns a dict with n, p, rank, rank deficiency, cond(X), cond(X'X),
    the number of float64 decimal digits the condition number consumes,
    the names of any constant columns, the names of any columns that
    contain a NaN, the singular values, and whether forming (X'X)^-1 is
    defensible.  Assumes X is two-dimensional; names must match its
    columns.  The rank uses numpy's default singular-value tolerance.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be two-dimensional")
    names = list(names)
    if len(names) != X.shape[1]:
        raise ValueError("names must match the columns of X")
    n, p = X.shape
    sv = np.linalg.svd(X, compute_uv=False)
    rank = int(np.linalg.matrix_rank(X))
    cond_x = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
    return {
        "n": int(n),
        "p": int(p),
        "rank": rank,
        "deficiency": int(p - rank),
        "cond_X": cond_x,
        "cond_XtX": cond_x ** 2,
        "digits_lost": float(np.log10(cond_x)) if np.isfinite(cond_x)
        else float("inf"),
        "constant_columns": [names[j] for j in range(p)
                             if np.all(X[:, j] == X[0, j])],
        "nan_columns": [names[j] for j in range(p)
                        if np.isnan(X[:, j]).any()],
        "singular_values": sv,
        "safe_to_invert": bool(rank == p and cond_x < 1e8),
    }


def dependent_combination(X, names, tol=1e-9):
    """Return the exact linear dependencies among the columns of X.

    Reads the right singular vectors belonging to (near-)zero singular
    values; each is a recipe for a combination of columns that sums to
    zero.  Returns a list of (coefficients, text) pairs, with the
    coefficients normalised so the largest has magnitude 1.  A pairwise
    correlation check cannot find a dependency shared by more than two
    columns; this can.  Assumes X is two-dimensional.
    """
    X = np.asarray(X, dtype=float)
    names = list(names)
    _, sv, vt = np.linalg.svd(X, full_matrices=False)
    cut = sv.max() * tol if sv.size else 0.0
    out = []
    for v in vt[sv <= cut]:
        v = v / np.abs(v).max()
        terms = [f"{c:+.3f}*{name}" for c, name in zip(v, names)
                 if abs(c) > 1e-6]
        out.append((v, " ".join(terms) + "  =  0"))
    return out


def standardise_columns(X):
    """Centre and scale each column of X; return (Xs, mu, sd).

    Uses the population standard deviation (ddof=0).  A constant column
    (the intercept) is left alone, with mu = 0 and sd = 1 recorded, so
    that it survives the division.  Whatever learns mu and sd must learn
    them from training rows only; this function simply applies the
    arithmetic to the rows it is given.
    """
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    constant = sd == 0
    mu = np.where(constant, 0.0, mu)
    sd = np.where(constant, 1.0, sd)
    return (X - mu) / sd, mu, sd


def apply_standardisation(X, mu, sd):
    """Apply previously learned column means and scales to X.

    Assumes mu and sd came from training rows only (see
    standardise_columns); this is the step that keeps test rows from
    leaking into the scaler.
    """
    return (np.asarray(X, dtype=float) - mu) / sd


def back_transform(beta_tilde, mu, sd):
    """Convert coefficients fitted on standardised columns to raw units.

    If Xs_j = (X_j - mu_j) / sd_j and the fit on Xs is beta_tilde, then
    in the original units beta_j = beta_tilde_j / sd_j for j >= 1 and
    beta_0 = beta_tilde_0 - sum_j beta_tilde_j * mu_j / sd_j.  Assumes
    column 0 is the intercept, left unstandardised (mu_0 = 0, sd_0 = 1).
    """
    beta_tilde = np.asarray(beta_tilde, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sd = np.asarray(sd, dtype=float)
    beta = beta_tilde / sd
    beta[0] = beta_tilde[0] - np.sum(beta_tilde[1:] * mu[1:] / sd[1:])
    return beta


# ======================================================================
# Linear regression: five solvers and gradient descent (Task B)
# ======================================================================
def ols_cost(X, y, beta):
    """Linear cost J(beta) = (1 / 2n) * sum((y - X beta) ** 2).

    Assumes X is (n, p), y and beta are one-dimensional and conformable.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    beta = np.asarray(beta, dtype=float)
    resid = y - X @ beta
    return float(resid @ resid / (2.0 * len(y)))


def ols_inv(X, y):
    """OLS by explicitly inverting the normal equations: inv(X'X) X'y.

    Written because Task B asks for it, not because it should be used:
    forming X'X squares the condition number, and inv() on a singular
    X'X returns arithmetic noise without raising.  Prefer ols_qr.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.linalg.inv(X.T @ X) @ X.T @ y


def ols_solve(X, y):
    """OLS by solving the normal equations without forming an inverse.

    Computes solve(X'X, X'y).  Still squares the condition number by
    forming X'X, but avoids the extra rounding of an explicit inverse.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.linalg.solve(X.T @ X, X.T @ y)


def ols_cholesky(X, y):
    """OLS via the Cholesky factorisation X'X = L L' and two solves.

    Solves L z = X'y by forward substitution through numpy's triangular
    solve (via solve on the triangular factor), then L' beta = z.
    Assumes X'X is positive definite, i.e. X has full column rank; on a
    rank-deficient matrix numpy raises LinAlgError, which is itself
    information the other routes do not give.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    lower = np.linalg.cholesky(X.T @ X)
    z = np.linalg.solve(lower, X.T @ y)
    return np.linalg.solve(lower.T, z)


def ols_qr(X, y):
    """OLS via the QR factorisation X = QR, solving R beta = Q'y.

    Never forms X'X, so it works with cond(X) rather than its square;
    this is the route used for every reported linear coefficient in
    this submission.  Assumes X has full column rank for a unique
    answer; on a rank-deficient matrix R has a (near-)zero diagonal and
    the returned coefficients can be enormous while the fit is fine.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    q, r = np.linalg.qr(X)
    return np.linalg.solve(r, q.T @ y)


def ols_svd(X, y, rcond=None):
    """OLS via the SVD pseudo-inverse: beta = V S^-1 U'y.

    Singular values at or below rcond * s_max are treated as zero and
    their directions dropped, which returns the minimum-norm solution
    when the solution is not unique.  rcond defaults to
    max(n, p) * machine epsilon, matching numpy's pinv convention.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    u, sv, vt = np.linalg.svd(X, full_matrices=False)
    if rcond is None:
        rcond = max(X.shape) * np.finfo(float).eps
    cutoff = rcond * sv.max() if sv.size else 0.0
    inv_sv = np.where(sv > cutoff, 1.0 / np.where(sv > cutoff, sv, 1.0), 0.0)
    return vt.T @ (inv_sv * (u.T @ y))


def gd_linear(X, y, eta, max_iter=20000, tol=1e-12, diverge_at=1e30):
    """Batch gradient descent on J(beta) = (1 / 2n) ||y - X beta||^2.

    Starts at beta = 0.  The gradient is -(1/n) X'(y - X beta), so each
    step is beta <- beta + (eta / n) X'(y - X beta).  Stated stopping
    rule: stop when the largest absolute coefficient change in one step
    is below tol, when max_iter steps have run, or when J is non-finite
    or exceeds diverge_at (reported as divergence, with the step count
    at which it was detected).  Returns (beta, history, n_iter, status)
    where history[0] is J at beta = 0 and status is one of
    'converged', 'max_iter' or 'diverged'.  Assumes eta > 0; no claim
    is made that a given eta converges -- that is Task B4's point.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    beta = np.zeros(p)
    history = [ols_cost(X, y, beta)]
    status = "max_iter"
    n_iter = 0
    for step in range(1, max_iter + 1):
        grad = -(X.T @ (y - X @ beta)) / n
        new_beta = beta - eta * grad
        cost = ols_cost(X, y, new_beta)
        history.append(cost)
        change = np.max(np.abs(new_beta - beta)) if p else 0.0
        beta = new_beta
        n_iter = step
        if not np.isfinite(cost) or cost > diverge_at:
            status = "diverged"
            break
        if change < tol:
            status = "converged"
            break
    return beta, history, n_iter, status


def gd_linear_path(X, y, eta, max_iter=2000, tol=1e-12):
    """Gradient descent as in gd_linear, also returning the beta path.

    Returns (beta, path, history, n_iter, status) where path is an
    (n_iter + 1, p) array including the starting point at beta = 0.
    Intended for the two-parameter descent-path figure (Task B5); the
    stopping rule is the same as gd_linear's.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    beta = np.zeros(p)
    path = [beta.copy()]
    history = [ols_cost(X, y, beta)]
    status = "max_iter"
    n_iter = 0
    for step in range(1, max_iter + 1):
        grad = -(X.T @ (y - X @ beta)) / n
        new_beta = beta - eta * grad
        cost = ols_cost(X, y, new_beta)
        change = np.max(np.abs(new_beta - beta)) if p else 0.0
        beta = new_beta
        path.append(beta.copy())
        history.append(cost)
        n_iter = step
        if not np.isfinite(cost):
            status = "diverged"
            break
        if change < tol:
            status = "converged"
            break
    return beta, np.array(path), history, n_iter, status


def coefficient_standard_errors(X, y, beta):
    """Standard errors se = sqrt(diag(sigma^2 (X'X)^-1)) for an OLS fit.

    sigma^2 = SSE / (n - p).  Returns (se, sigma2).  Assumes X has full
    column rank and n > p.  No p-value is computed anywhere in this
    submission, by design (see Task C4).  The inverse here is the
    covariance matrix itself, which is the quantity being reported;
    coefficients elsewhere are obtained by solve/QR, never by inv().
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    beta = np.asarray(beta, dtype=float)
    n, p = X.shape
    resid = y - X @ beta
    sigma2 = float(resid @ resid / (n - p))
    cov = sigma2 * np.linalg.inv(X.T @ X)
    return np.sqrt(np.diag(cov)), sigma2


def ridge(X, y, lam, penalise_intercept=False):
    """Ridge regression beta = (X'X + lam * D)^-1 X'y, solved not inverted.

    D is the identity, except that D[0, 0] = 0 when penalise_intercept
    is False (the usual convention: the intercept is not shrunk).
    Assumes lam >= 0; any lam > 0 makes the system positive definite
    and the solution unique even when X is rank deficient (Task F).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    p = X.shape[1]
    d = np.eye(p)
    if not penalise_intercept:
        d[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + lam * d, X.T @ y)


# ======================================================================
# Regression metrics (Task C)
# ======================================================================
def sse(y, yhat):
    """Sum of squared residuals, sum((y - yhat) ** 2)."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    resid = y - yhat
    return float(resid @ resid)


def sst(y):
    """Total sum of squares, sum((y - mean(y)) ** 2)."""
    y = np.asarray(y, dtype=float)
    centred = y - y.mean()
    return float(centred @ centred)


def r2(y, yhat):
    """Coefficient of determination R^2 = 1 - SSE / SST.

    Can be negative when predictions are worse than predicting the
    mean of y.  Adding a column to an OLS fit on the same rows can
    never decrease it, which is the property Task C2 exploits.
    """
    return 1.0 - sse(y, yhat) / sst(y)


def adj_r2(y, yhat, p):
    """Adjusted R^2 = 1 - (1 - R^2) (n - 1) / (n - p).

    p is the number of fitted parameters including the intercept.  The
    (n - p) denominator charges for each parameter, so unlike R^2 this
    can fall when a useless column is added.  Assumes n > p.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    return 1.0 - (1.0 - r2(y, yhat)) * (n - 1) / (n - p)


def rmse(y, yhat):
    """Root mean squared error, sqrt(mean((y - yhat) ** 2)), in y's units."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def mae(y, yhat):
    """Mean absolute error, mean(|y - yhat|), in y's units."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    return float(np.mean(np.abs(y - yhat)))


def mape(y, yhat):
    """Mean absolute percentage error, mean(|y - yhat| / |y|), as a fraction.

    Assumes no y value is zero; meaningless when y crosses zero.
    """
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    return float(np.mean(np.abs((y - yhat) / y)))


def residual_standard_error(y, yhat, p):
    """Residual standard error sqrt(SSE / (n - p)), in y's units.

    p is the number of fitted parameters including the intercept.
    Assumes n > p.
    """
    y = np.asarray(y, dtype=float)
    return float(np.sqrt(sse(y, yhat) / (len(y) - p)))


def correlation(a, b):
    """Pearson correlation between two one-dimensional arrays.

    Computed from centred sums of squares, not from a library call.
    Assumes both arrays have non-zero variance.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ac = a - a.mean()
    bc = b - b.mean()
    return float((ac @ bc) / np.sqrt((ac @ ac) * (bc @ bc)))


# ======================================================================
# Logistic regression: gradient descent and Newton/IRLS (Task D)
# ======================================================================
def sigmoid(z):
    """Logistic sigmoid 1 / (1 + exp(-z)), evaluated without overflow.

    Uses the exp(z) form for negative z so that large |z| saturates to
    exactly 0 or 1 instead of overflowing.
    """
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def log_loss(X, y, beta):
    """Mean negative log-likelihood of a logistic model.

    Computed in the stable form mean(log(1 + exp(z)) - y z) with
    z = X beta, via np.logaddexp, so saturated predictions give a large
    finite loss rather than inf or nan.  Assumes y is coded 0/1.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    z = X @ np.asarray(beta, dtype=float)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def logistic_gradient(X, y, beta):
    """Gradient of the logistic cost: (1 / n) X' (p - y), p = sigmoid(X beta).

    Assumes y is coded 0/1.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    p = sigmoid(X @ np.asarray(beta, dtype=float))
    return X.T @ (p - y) / len(y)


def gd_logistic(X, y, eta, max_iter=30000, tol=1e-10):
    """Batch gradient descent on the logistic cost, starting at beta = 0.

    Stated stopping rule: stop when the largest absolute coefficient
    change in one step is below tol, or when max_iter steps have run.
    Returns (beta, history, n_iter, status) with history[0] the cost at
    beta = 0 and status 'converged' or 'max_iter'.  Assumes y is 0/1
    and eta > 0; on raw, badly scaled columns a fixed eta can stall or
    oscillate, which Task D2 demonstrates rather than hides.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    beta = np.zeros(X.shape[1])
    history = [log_loss(X, y, beta)]
    status = "max_iter"
    n_iter = 0
    for step in range(1, max_iter + 1):
        grad = logistic_gradient(X, y, beta)
        new_beta = beta - eta * grad
        change = np.max(np.abs(new_beta - beta))
        beta = new_beta
        history.append(log_loss(X, y, beta))
        n_iter = step
        if change < tol:
            status = "converged"
            break
    return beta, history, n_iter, status


def irls_logistic(X, y, max_iter=100, tol=1e-12, beta0=None):
    """Newton-Raphson / IRLS for logistic regression, using solve only.

    Each step is beta <- beta + (X'WX)^-1 X'(y - p) with
    W = diag(p (1 - p)), computed as a linear solve, never an inverse.
    The weights are floored at 1e-10 so that saturated predictions on
    separable data do not make X'WX exactly singular in floating
    point; the floor is declared here and does not bind on the
    screening data, where no fitted probability is that extreme.
    Stated stopping rule: iterate until the largest absolute Newton
    step is below tol; the returned n_iter counts every Newton step
    evaluated, including the final confirming step that falls below
    tol.  Returns (beta, history, n_iter) with history[0] the cost at
    the starting point (beta = 0 unless beta0 is given).  Assumes y is
    0/1 and X'WX stays non-singular; on perfectly separable data the
    weights grow without bound and max_iter is what stops the loop,
    which Task D1 demonstrates on purpose.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    beta = (np.zeros(X.shape[1]) if beta0 is None
            else np.asarray(beta0, dtype=float).copy())
    history = [log_loss(X, y, beta)]
    n_iter = 0
    for step in range(1, max_iter + 1):
        p = sigmoid(X @ beta)
        w = np.maximum(p * (1.0 - p), 1e-10)
        hessian = (X.T * w) @ X
        step_vec = np.linalg.solve(hessian, X.T @ (y - p))
        beta = beta + step_vec
        history.append(log_loss(X, y, beta))
        n_iter = step
        if np.max(np.abs(step_vec)) < tol:
            break
    return beta, history, n_iter


def odds_ratio(beta):
    """Odds ratios exp(beta) for a logistic coefficient vector.

    An odds ratio multiplies odds, p / (1 - p); it is not a probability
    ratio and not a percentage change in risk (Task D4).
    """
    return np.exp(np.asarray(beta, dtype=float))


def probability_from_odds_ratio(p0, or_value):
    """Probability after multiplying the odds at p0 by an odds ratio.

    odds1 = or_value * p0 / (1 - p0), then p1 = odds1 / (1 + odds1).
    The same odds ratio moves different starting probabilities by
    different amounts, which is the point of Task D4's question.
    Assumes 0 < p0 < 1 and or_value > 0.
    """
    odds1 = or_value * p0 / (1.0 - p0)
    return float(odds1 / (1.0 + odds1))


# ======================================================================
# Classification metrics, ROC/AUC and thresholds (Task E)
# ======================================================================
def confusion(y, yhat_label):
    """Confusion counts (tp, fn, fp, tn) for 0/1 truth and 0/1 labels.

    Orientation: tp = predicted 1 and actually 1; fn = predicted 0 and
    actually 1; fp = predicted 1 and actually 0; tn = predicted 0 and
    actually 0.  Assumes both inputs are coded 0/1.
    """
    y = np.asarray(y).astype(int)
    pred = np.asarray(yhat_label).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    return tp, fn, fp, tn


def accuracy(tp, fn, fp, tn):
    """Accuracy (tp + tn) / (tp + fn + fp + tn) from confusion counts."""
    return (tp + tn) / (tp + fn + fp + tn)


def precision(tp, fn, fp, tn):
    """Precision tp / (tp + fp): of those flagged, how many were positive.

    Returns 0.0 when nothing is flagged (tp + fp = 0), the convention
    used in the threshold table of Task E3.
    """
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall(tp, fn, fp, tn):
    """Recall tp / (tp + fn): of the positives, how many were flagged."""
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def specificity(tp, fn, fp, tn):
    """Specificity tn / (tn + fp): of the negatives, how many were cleared."""
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


def f1(tp, fn, fp, tn):
    """F1 score, the harmonic mean of precision and recall.

    Returns 0.0 when precision and recall are both zero.
    """
    prec = precision(tp, fn, fp, tn)
    rec = recall(tp, fn, fp, tn)
    return 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def roc_sweep(y, p):
    """Threshold sweep giving ROC points and precision/recall points.

    Thresholds are +inf (flag nobody) followed by every distinct
    predicted probability in descending order, flagging p >= t; that is
    len(unique(p)) + 1 thresholds.  Returns a dict with thresholds, fpr,
    tpr (recall), precision and the confusion counts at each threshold.
    Assumes y is 0/1 with both classes present.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    thresholds = np.concatenate([[np.inf], np.sort(np.unique(p))[::-1]])
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    rows = []
    for t in thresholds:
        tp, fn, fp, tn = confusion(y, (p >= t).astype(int))
        rows.append((t, tp, fn, fp, tn))
    rows = np.array(rows, dtype=float)
    return {
        "thresholds": rows[:, 0],
        "tp": rows[:, 1], "fn": rows[:, 2],
        "fp": rows[:, 3], "tn": rows[:, 4],
        "tpr": rows[:, 1] / n_pos,
        "fpr": rows[:, 3] / n_neg,
        "recall": rows[:, 1] / n_pos,
        "precision": np.array([precision(int(r[1]), int(r[2]), int(r[3]),
                                        int(r[4])) for r in rows]),
    }


def auc_trapezoid(fpr, tpr):
    """AUC by the trapezoid rule over ROC points sorted by fpr.

    Assumes the points run from (0, 0) to (1, 1), as roc_sweep returns.
    """
    fpr = np.asarray(fpr, dtype=float)
    tpr = np.asarray(tpr, dtype=float)
    order = np.argsort(fpr, kind="stable")
    fpr, tpr = fpr[order], tpr[order]
    widths = np.diff(fpr)
    heights = 0.5 * (tpr[1:] + tpr[:-1])
    return float(np.sum(widths * heights))


def auc_pairs(y, p):
    """AUC by counting concordant positive/negative pairs (Mann-Whitney).

    A pair scores 1 when the positive's predicted probability exceeds
    the negative's, 0.5 on a tie, 0 otherwise; AUC is the mean over
    all positive x negative pairs.  Returns (auc, concordant, total)
    where concordant includes half credit for ties.  Assumes y is 0/1
    with both classes present.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pos = p[y == 1]
    neg = p[y == 0]
    greater = np.sum(pos[:, None] > neg[None, :])
    ties = np.sum(pos[:, None] == neg[None, :])
    concordant = float(greater + 0.5 * ties)
    total = int(len(pos) * len(neg))
    return concordant / total, concordant, total


def threshold_table(y, p, thresholds, cost_fp, cost_fn):
    """Confusion counts, metrics and total cost at each threshold.

    A patient is flagged when p >= t.  Total cost is
    fp * cost_fp + fn * cost_fn, in whatever currency the costs are
    given.  Returns a list of dicts, one per threshold, in the order
    given.  Assumes y is 0/1.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    out = []
    for t in thresholds:
        tp, fn, fp, tn = confusion(y, (p >= t).astype(int))
        out.append({
            "threshold": float(t), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "precision": precision(tp, fn, fp, tn),
            "recall": recall(tp, fn, fp, tn),
            "f1": f1(tp, fn, fp, tn),
            "accuracy": accuracy(tp, fn, fp, tn),
            "specificity": specificity(tp, fn, fp, tn),
            "total_cost": fp * cost_fp + fn * cost_fn,
        })
    return out


def expected_cost(fp, fn, cost_fp, cost_fn):
    """Total cost fp * cost_fp + fn * cost_fn for a confusion outcome."""
    return fp * cost_fp + fn * cost_fn
