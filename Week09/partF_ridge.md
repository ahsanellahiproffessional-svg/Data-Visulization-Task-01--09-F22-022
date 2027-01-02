# Task F (bonus) -- ridge and the singular matrix

Matrix 2 (all four region dummies plus intercept) is
1400 x 14 with rank 13: no unique OLS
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
6,604.9 and R^2 = 0.830681, the
same fit as pinv in Part B; as lambda grows the intercept and the
four region coefficients shrink smoothly towards a shared value
instead of cancelling each other at enormous magnitude, the
coefficient norm falls monotonically, and R^2 falls with it -- the
bias-variance trade made visible on the exact direction OLS could
not identify.

As lambda -> 0 the ridge solution converges to the pseudo-inverse
answer: at lambda = 1e-8, max|beta_ridge - beta_pinv| =
6.714e-01.  That is not a coincidence.
Ridge picks, among near-optimal fits, the one with small ||beta||;
in the limit it picks the smallest-norm exact least-squares solution,
which is precisely what the SVD pseudo-inverse returns by dropping
the zero singular direction.  Ridge is therefore pinv with a dial:
lambda controls how much of the unidentified direction is allowed
back in, and at any lambda > 0 the answer is unique and stable
rather than an accident of floating-point noise.

Choosing lambda by cross-validation (loop written in partF_ridge.py:
five folds from SEED = 9 inside the 979 published training rows,
lambda on a log grid 1e-4 to 1e6, partF_ridge_cv.csv,
partF_ridge.png(b)) gives lambda = 0.3162 with CV RMSE
2,545.9 PKR.  Fitted on all 979 training
rows at that lambda and evaluated once on the 421 test rows:
R^2 = 0.835881, RMSE = 2,536.29 PKR, comparable to the
honest drop-first model of Part C -- as it should be, since both are
fitting the same column space; ridge's contribution here is not a
better score but a unique, reportable coefficient vector on a matrix
where OLS has none.  The individual region coefficients at small
lambda should still be read as a set, not as four separate effects:
the data identify their contrasts, and ridge's split of the shared
level among intercept and dummies is the penalty's choice, stated
here rather than hidden.
