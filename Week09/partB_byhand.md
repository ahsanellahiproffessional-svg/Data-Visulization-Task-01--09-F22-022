# Task B -- linear regression, five ways

Cost function, stated before any solver:
`J(beta) = (1 / 2n) * sum((y_i - x_i'beta)^2)`.  Gradient descent
starts at beta = 0 and stops when the largest absolute coefficient
change in one step is below tol = 1e-12 (stated stopping rule), or at
the stated step cap, or on divergence.  Matrix 1 is
1400 x 13, rank 13,
cond(X) = 2.5180e+06; Matrix 2 is 1400 x
14, rank 13, cond(X) = 1.2421e+20.
No design matrix in this part was solved without its rank and
condition number being reported (Task A).

## B1 -- by hand on ols_six.csv

X has an intercept and the two predictors, 6 x 3.

- X'X = [[6, 0, 0],
  [0, 4, 0],
  [0, 0, 6]]
  = diag(6, 4, 6), exactly.
- X'y = (300, 32, 18).
- (X'X)^-1 = diag(1/6, 1/4, 1/6), written down without a computer.
- beta = (X'X)^-1 X'y = (300/6, 32/4, 18/6) = (50, 8, 3), exactly;
  code returns [50.0, 8.0, 3.0].
- residuals e = [1.0, -1.0, -2.0, 2.0, 1.0, -1.0], i.e.
  (+1, -1, -2, +2, +1, -1).
- sum(e) = -0.0, sum(x1 e) = 0.0,
  sum(x2 e) = 0.0.  All three had to be zero
  because the normal equations say X'e = 0: the residual is orthogonal
  to every column of X, including the intercept column of ones.
- SSE = 12, SST = 322, SSR = 310.
- R^2 = 310/322 = 155/161 = 0.9627329193.
- sigma^2 = SSE/(n - p) = 12/3 = 4, so sigma = 2.
- se(beta) = (0.816497, 1.000000, 0.816497).
- t for beta_1 = 8 / 1 = 8.000000, exactly.

X'X came out diagonal because x1 and x2 are orthogonal: each sums to
zero (so each is orthogonal to the intercept) and their dot product is
zero, so neither predictor can stand in for the other.  Regressing y
on x1 alone gives beta_1 = 8.000000, the same 8 as in the
multiple regression (and x2 alone gives 3.000000, the
same 3).  On clinic_costs.csv the predictors are not orthogonal --
visits and severity correlate at about +0.85 -- so a coefficient will
move, and can change sign, when another column is added; Task C
measures exactly that.  se(beta_1) is exactly 1 because
se(beta_1) = sigma * sqrt((X'X)^-1_11) = 2 * sqrt(1/4) = 2 * 0.5 = 1.

ols_five.csv, one predictor: beta = (20.000000,
10.000000) = (20, 10); R^2 = 10/11 =
0.9090909091; RMSE =
4.472136; MAE =
4.000000.

## B2 -- five solvers on Matrix 1

Coefficients, agreement and timings are in partB_solvers.csv (median
of 50 repeats).  Worst disagreement between any two solvers:
1.555e-09 (checkpoint: below 4e-9).  beta(severity_index) =
2817.22, beta(visits_year) =
-591.49, beta(insured) =
-1353.04, fitted on all 1,400 rows.
The table is boring because Matrix 1 is full rank and only moderately
conditioned.  QR is still preferred: the normal equations form X'X and
therefore work with cond(X'X) = cond(X)^2 = 6.340e+12,
spending twice as many of float64's roughly 16 digits as QR, which
works with cond(X) = 2.518e+06 itself; on a worse matrix
that squaring is the difference between an answer and noise, as B3
shows.

## B3 -- the same five on the singular Matrix 2

| Solver | max\|beta\| | R^2 of its own fit | note |
|---|---|---|---|
| inv | 8.0168e+05 | -4570.565715 |  |
| solve | 1.1445e+06 | 0.830681 |  |
| cholesky | 8.0147e+04 | 0.830681 |  |
| qr | 6.6067e+15 | 0.830639 |  |
| svd_pinv | 6.6056e+03 | 0.830681 |  |

1. The solve, Cholesky and pinv routes fit identically
   (R^2 = 0.830681; QR lands within rounding of
   it) although no unique
   solution exists, because what is unique is the projection of y
   onto the column space of X: infinitely many beta vectors give the
   same fitted values X beta, since they differ only by a multiple of
   the null-space direction (intercept minus the four dummies), which
   X maps to zero.  R^2 depends only on the fitted values, so it is
   definite even when beta is not.
2. R^2 < 0 means the fit is worse than predicting the mean of y on
   the very rows it was fitted on.  Only the inv() route produced it
   (here R^2 = -4570.57; the published reference value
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

| eta | verdict | final J | max\|beta - beta_QR\| |
|---|---|---|---|
| 0.1 | diverged after 2 steps | 1.665102e+48 | 5.4949e+18 |
| 1e-06 | diverged after 3 steps | 2.025426e+38 | 6.0604e+13 |
| 1e-12 | max_iter after 20000 steps | 1.591591e+08 | 8.3746e+03 |
| 1e-14 | max_iter after 20000 steps | 1.591682e+08 | 8.3746e+03 |

The optimum from QR is J = 3148538.297439.  The two stalled runs have
max|beta - beta_QR| equal to the intercept, 8374.56:
after 20,000 steps beta is still essentially zero, its starting
value.  Standardised columns (mu and sd from these same 1,400 rows;
Part B fits all rows, so no split is involved), eta = 0.5:
converged in 619 steps at tol = 1e-12 on the largest
coefficient change, final J = 3148538.29743936 against the exact QR
J = 3148538.29743936, and max|beta_backtransformed - beta_QR| =
2.001e-11.  (The published 617 steps used the reference
stopping rule; the count moves with tol, the J it lands on does not.)

Back-transform, derived: with Xs_j = (X_j - mu_j) / sd_j, the fitted
surface is beta_tilde_0 + sum_j beta_tilde_j (X_j - mu_j) / sd_j
= [beta_tilde_0 - sum_j beta_tilde_j mu_j / sd_j]
  + sum_j (beta_tilde_j / sd_j) X_j,
so beta_j = beta_tilde_j / sd_j and
beta_0 = beta_tilde_0 - sum_j beta_tilde_j mu_j / sd_j, which is
mylib.back_transform; the numerical check against QR is the
2.001e-11 above, so reported coefficients are in PKR per unit,
never per standard deviation.

The memo's claim is wrong in one sentence: what was unsuitable was
not the data but the units -- sd(income) is about 53,027 times sd(bmi),
so no single learning rate fits both axes -- which is Week 8's lesson
(scale before anything that uses variance), now applied to gradient
descent instead of PCA.  Figure: partB_convergence.png, raw and
standardised runs on one log axis with the exact J as target.

## B5 -- the two-parameter picture

cost ~ visits_year alone: exact solution beta_0 = 11488.97,
beta_1 = 1711.87 PKR per visit, descent at eta = 1/L =
2.067e-02 (L the largest eigenvalue of X'X/n, declared here),
5000 steps, figure partB_path.png.  The path crawls along a
narrow valley rather than heading straight at the optimum, which the
loss curve alone cannot show: two runs with identical loss histories
can walk very different routes, and the valley's shape is the
correlation between the intercept and visits made visible.

## B6 -- the oracle

max |sklearn - QR| = 2.874e-10 (checkpoint about 3.8e-9), from
LinearRegression(fit_intercept=False) on Matrix 1.  This is a
comparison only; every coefficient reported above came from mylib.
