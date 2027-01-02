# Task C -- is it any good, and the memo's two claims

Split: SEED = 9, 979 train / 421 test, exactly
the published rule.  Coefficients in C4 are fitted on the 979 training
rows and differ slightly from Part B's, which used all 1,400; each
table says which it is reporting.

## C1 -- six metrics from scratch, verified on ols_five.csv

r2 = 0.9090909091 (10/11), adj_r2 = 0.878788,
rmse = 4.472136, mae = 4.000000,
mape = 0.092991, residual standard error =
5.773503, all from mylib on the five students before
any of them is used elsewhere.

The thing about R^2 that C2 exploits, in one line: on the same rows,
adding any column to an OLS fit can never make R^2 fall, however
useless the column is.  Adjusted R^2 exists to charge for parameters:
its (n - p) denominator means a column must earn its place before the
score rises.

## C2 -- the memo's R^2, and the column that should not be there

| Model | train R^2 | test R^2 | adj R^2 (train) | test RMSE |
|---|---|---|---|---|
| Memo's -- honest nine plus cost_outpatient_pkr | 0.930530 | 0.938909 | 0.929594 | 1,547.41 |
| Honest -- nine measured columns | 0.827416 | 0.835934 | 0.825272 | 2,535.87 |

Honest test MAE = 2,018.15 PKR against
sd(annual_cost_pkr) = 6,100.60 PKR, so a typical error is about a
third of the spread of the target.  Full numbers in partC_metrics.csv.

cost_outpatient_pkr is a component of the target: outpatient plus
inpatient plus pharmacy cost is annual_cost_pkr to the rupee, so the
memo's model contains a piece of the answer it claims to predict.
It cannot answer the Ministry's question -- what a patient-year will
cost and what is associated with that cost -- because at the moment
of prediction the outpatient share of that same year's cost is not
known, and because its test R^2 (0.938909) exceeding
its train R^2 shows the number is not even overfitting; it is leakage
that generalises, which is worse.

R^2 cannot fall (full 1,400 rows, honest matrix, noise columns from
default_rng(9).standard_normal, declared here):

| Noise columns added | R^2 | adjusted R^2 |
|---|---|---|
| 0 | 0.830681 | 0.829217 |
| 1 | 0.830718 | 0.829130 |
| 2 | 0.830731 | 0.829020 |
| 3 | 0.830758 | 0.828924 |
| 4 | 0.831013 | 0.829058 |
| 5 | 0.831272 | 0.829197 |

R^2 rose at every step, as it mathematically must, while adjusted
R^2 did not reward the noise.  So "our R^2 went up when we added the
new feature" is, on its own, evidence of nothing: it would have gone
up for columns of pure random numbers too.  (The published noise
sequence used the reference draw; the seed and generator above are
the ones used here, and the qualitative behaviour -- R^2 monotone,
adjusted R^2 not -- is the checkpoint.)

## C3 -- the sign flip

| Model | beta(visits_year) | R^2 |
|---|---|---|
| cost ~ visits | +1,711.87 | 0.484902 |
| cost ~ visits + severity | -572.65 | 0.803884 |

with beta(severity_index) = +2,837.24 and
r(visits_year, severity_index) = +0.854553.  Holding severity fixed
in equal-width bands of one point, all nine slopes are negative:
1-2: n = 96, -406 | 2-3: n = 203, -420 | 3-4: n = 251, -443 | 4-5: n = 225, -745 | 5-6: n = 180, -351 | 6-7: n = 150, -546 | 7-8: n = 102, -256 | 8-9: n = 76, -207 | 9-10: n = 102, -190.  In equal-count deciles, 10
of 10 are negative: D1 -260, D2 -599, D3 -404, D4 -584, D5 -702, D6 -806, D7 -414, D8 -555, D9 -14, D10 -212.  Figure partC_signflip.png draws
the pooled line and each band's own line; this is Week 7's reversal
and Week 8's pooled-vs-within correlation for the third time, now as
a regression coefficient.

What the Ministry should be told: sicker patients both visit more and
cost more, and among patients of similar severity more visits are
associated with lower annual cost, so the pooled +PKR 1,712 is a
statement about severity, not about visits.  Acting on the memo --
cutting visits to bank the supposed saving -- would have withdrawn
care from the sickest patients on the strength of a confounded slope,
and on these numbers would be associated with higher, not lower,
cost for patients of a given severity.  No causal verb is used for
either coefficient: this is observational data.

## C4 -- residual panel and coefficient table

Figure partC_residuals.png (979 training rows).  Coefficients with
se = sqrt(diag(sigma^2 (X'X)^-1)), sigma^2 = SSE/(n - p) =
6,353,911.4:

| Column | beta | se | t |
|---|---|---|---|
| intercept | 8196.6588 | 612.4957 | 13.3824 |
| age_years | 29.5740 | 5.4846 | 5.3922 |
| bmi | 99.1211 | 17.4986 | 5.6645 |
| severity_index | 2756.1647 | 88.2457 | 31.2329 |
| chronic_conditions | 46.6116 | 84.0616 | 0.5545 |
| visits_year | -564.3711 | 62.2455 | -9.0669 |
| days_inpatient | 135.6131 | 94.0286 | 1.4423 |
| distance_km | 29.7162 | 9.2761 | 3.2035 |
| insured | -1323.3634 | 168.6834 | -7.8453 |
| income_household_pkr | 0.0005 | 0.0003 | 1.4359 |
| region=North | -167.4723 | 220.2046 | -0.7605 |
| region=South | 54.7569 | 227.5326 | 0.2407 |
| region=West | -165.4670 | 245.8969 | -0.6729 |

The residual panel shows no strong funnel or curve against fitted
values that would indict the linear form outright; the QQ plot is
close to the diagonal in the middle with heavier tails, so the
standard errors should be read as approximate.  Three columns are
candidates to drop on this evidence: chronic_conditions
(t = 0.55), region=South
(t = 0.24) and region=West
(t = -0.67), with region=North
(t = -0.76) close behind -- region as a
whole carries little once the clinical columns are in.  |t| < 1 for
chronic_conditions means its coefficient is smaller than its own
standard error: after severity, visits and inpatient days are held
fixed, this file cannot distinguish its association from zero, which
is a statement about collinearity and information in these columns,
not proof that chronic conditions do not matter clinically.  No
p-value is reported: this data came from a generator that has not
been seen, and a p-value would be a claim about how it arose.
