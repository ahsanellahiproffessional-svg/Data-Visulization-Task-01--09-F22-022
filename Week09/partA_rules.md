# Task A3 -- what may enter X

A column may enter X only if it was measured before the target was
determined, is not a part of the target, and is not an arithmetic
combination of other columns already in X (or of the target).  In this
file that excludes the three `cost_*_pkr` components, which sum to
`annual_cost_pkr` to the rupee on all 1,400 rows (max gap
0 PKR, R^2 = 1.0000000000): a model
containing them has not predicted cost, it has restated it.  The same
rule excludes a derived column entered alongside its parents, which
makes X singular, and a column recorded after the outcome, which will
not exist at the moment a prediction is wanted.  Where no data
dictionary marks the `kind`, the tests are the same and are applied by
hand: ask when the column was recorded relative to the target, check
whether it (alone or with others) reproduces the target or another
column to rounding, and audit the rank and condition number of X
before solving -- a column that fails any of these stays out, however
much it raises R^2.
