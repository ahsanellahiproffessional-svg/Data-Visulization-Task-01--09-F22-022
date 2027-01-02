# Task D -- logistic regression, built twice

Cost function, stated before any solver:
`J(beta) = -(1/n) sum(y log p + (1 - y) log(1 - p))`,
`p = sigmoid(X beta)`.  Split SEED = 9: 1680 train /
720 test.  Features ['age_years', 'bmi', 'glucose_mgdl', 'sbp_mmhg', 'family_history', 'smoker', 'activity_hrs_week'] plus sex with drop_first=True
(sex=M against the F reference) and an intercept.  Gradient descent
stops when the largest coefficient change in one step is below
tol = 1e-10; IRLS stops when the largest Newton step is below
tol = 1e-12, counting the final confirming step, with IRLS weights
floored at 1e-10 as declared in mylib (the floor does not bind on the
screening data).

## D1 -- by hand on logit_four.csv

At w = b = 0 every p is exactly 0.5: p = [0.5, 0.5, 0.5, 0.5].
J = 0.6931471806 = ln 2.  dJ/db = 0.0 exactly, because
dJ/db = mean(p - y) = 0.5 - mean(y) and two of the four students
passed, so mean(y) = 0.5.  dJ/dw = -0.5 exactly.  After one
step at eta = 1: w = 0.5, b = 0.0;
p = [0.622459, 0.731059, 0.817574, 0.880797]; J = 0.6539199902.

The four points are perfectly separable (passed iff hours >= 3), so
running IRLS on does not converge to finite weights:

| IRLS iterations | beta_0 | beta_1 | log-loss | boundary -beta_0/beta_1 |
|---|---|---|---|---|
| 10 | -46.68 | +18.67 | 4.411e-05 | 2.5000000 |
| 40 | -118.29 | +47.32 | 2.658e-11 | 2.5000000 |
| 100 | -125.50 | +50.20 | 6.286e-12 | 2.5000000 |
| 1000 | -138.06 | +55.22 | 5.098e-13 | 2.5000000 |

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

| eta | verdict | train log-loss | max\|beta - beta_IRLS\| |
|---|---|---|---|
| 0.1 | max_iter after 30000 steps | 220.62777424 | 30.68 |
| 0.0001 | max_iter after 30000 steps | 0.32231559 | 10.84 |
| 1e-06 | max_iter after 30000 steps | 0.33158305 | 10.86 |

At eta = 0.1 the raw run oscillates and ends far worse than the
0.693147 of predicting p = 0.5 for everybody; the smaller rates crawl
and are still stalled at the cap.  Standardised columns (mu and sd
learned on the 1,680 training rows only), eta = 0.5: converged in
1046 steps, train log-loss 0.28036271, and after the
back-transform of Part B, max|beta_back - beta_IRLS| =
4.070e-08.  Figure: partD_convergence.png.

## D3 -- Newton-Raphson / IRLS

On the raw, unstandardised columns IRLS converged in 8
iterations to train log-loss 0.28036271, the same value gradient
descent needed standardising and 1046 steps to reach.
beta(intercept) = -10.861764,
beta(glucose_mgdl) = +0.031866,
beta(family_history) = +0.769996,
beta(activity_hrs_week) =
-0.173354.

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
| intercept | -10.861764 | 0.00002 | baseline log-odds when every column is 0 |
| age_years | +0.036499 | 1.03717 | each additional year of age multiplies the odds of diagnosis by this factor, other columns held fixed |
| bmi | +0.069677 | 1.07216 | each additional kg/m^2 multiplies the odds by this factor |
| glucose_mgdl | +0.031866 | 1.03238 | each additional mg/dL of fasting glucose multiplies the odds by this factor |
| sbp_mmhg | +0.014166 | 1.01427 | each additional mmHg of systolic pressure multiplies the odds by this factor |
| family_history | +0.769996 | 2.15976 | having a first-degree relative diagnosed multiplies the odds by this factor |
| smoker | +0.451873 | 1.57125 | being a smoker multiplies the odds by this factor |
| activity_hrs_week | -0.173354 | 0.84084 | each additional hour of weekly activity multiplies the odds by this factor (below 1, so the odds fall) |
| sex=M | +0.238005 | 1.26872 | being recorded M rather than F multiplies the odds by this factor |

A coefficient of +0.77 is not "77% more likely": exp(0.77) = 2.16
multiplies the odds, not the probability.  For a patient whose other
covariates put them at p = 0.05, family history moves the odds from
0.05/0.95 to 2.15976 x 0.05/0.95, giving p = 0.1021.
For a patient at p = 0.40 the same odds ratio gives p = 0.5901.
The same odds ratio moves the two probabilities by different amounts
(+0.0521 against +0.1901), which is why an
odds ratio must never be reported as a probability or a percentage
change in risk.  Full table: partD_coefficients.csv.

## D5 -- the oracle

LogisticRegression(fit_intercept=False, C=1e12, max_iter=5000,
tol=1e-10) on the same training matrix:
max |sklearn - IRLS| = 1.772e-06.  C must be set enormous
because sklearn penalises by default with strength 1/C; only as
C -> infinity does its objective become the unpenalised
log-likelihood mylib minimises, so only then is the comparison fair.
This is a comparison only; no reported coefficient comes from sklearn.
