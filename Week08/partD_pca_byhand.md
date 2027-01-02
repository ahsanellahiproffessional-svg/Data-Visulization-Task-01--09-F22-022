# Part D1 — PCA by hand on five patients

Data (`pca_five.csv`, no defects): BMI = 24, 26, 28, 30, 32 kg/m² and
systolic BP = 118, 126, 122, 130, 134 mmHg, in file order. All ten steps
are shown with the arithmetic; `partD_pca.py` then reproduces them with
`edalib.pca_fit()` and with scikit-learn, and all three agree.

**Steps 1–2: centre and standardise.**
BMI mean = (24+26+28+30+32)/5 = 28.0; deviations −4, −2, 0, +2, +4;
variance (ddof=1) = (16+4+0+4+16)/4 = 10, so sd = √10 = 3.162278.
SBP mean = (118+126+122+130+134)/5 = 126.0; deviations −8, 0, −4, +4, +8;
variance = (64+0+16+16+64)/4 = 40, so sd = √40 = 6.324555.
Dividing each deviation by its sd:

- z(BMI) = −1.26491, −0.63246, 0, +0.63246, +1.26491
- z(SBP) = −1.26491, 0, −0.63246, +0.63246, +1.26491

**Step 3: covariance matrix of the standardised columns.**
Each standardised column has variance 1 by construction. The covariance is
Σ z(BMI)·z(SBP) / (5−1) = (1.6 + 0 + 0 + 0.4 + 1.6)/4 = 3.6/4 = 0.9, so

S = [[1.0, 0.9], [0.9, 1.0]] exactly.

**Steps 4–6: eigenvalues.** Solve det(S − λI) = (1−λ)² − 0.81 = 0, so
1 − λ = ±0.9 and λ₁ = 1.9, λ₂ = 0.1 exactly.

**Step 7: eigenvectors.** For λ₁ = 1.9: −0.9a + 0.9b = 0 gives a = b, and
unit length gives w₁ = (0.707107, 0.707107). For λ₂ = 0.1: 0.9a + 0.9b = 0
gives b = −a, so w₂ = (−0.707107, 0.707107) (each up to an overall sign,
which is arbitrary in every implementation).

**Step 8: perpendicular?** w₁ · w₂ = −0.5 + 0.5 = 0. This had to be true:
S is symmetric, and eigenvectors of a symmetric matrix belonging to
different eigenvalues are orthogonal — PCA axes are perpendicular by
construction, not by luck.

**Step 9: scores** (project each standardised patient onto w₁ and w₂;
PC1 = 0.707107·(z_BMI + z_SBP), PC2 = 0.707107·(−z_BMI + z_SBP)):

- PC1 scores, in file order: −1.78885, −0.44721, −0.44721, +0.89443, +1.78885
- PC2 scores: 0, +0.44721, −0.44721, 0, 0

**Step 10: explained variance ratio.** Total variance = 1.9 + 0.1 = 2, so
PC1 explains 1.9/2 = 0.95 and PC2 explains 0.1/2 = 0.05 exactly.
Check: var(PC1 scores, ddof=1) = 1.9 and var(PC2 scores, ddof=1) = 0.1 —
the eigenvalues again, as they must be.

**The two required sentences.**

1. λ₁ + λ₂ = 2, which is also the number of columns, because PCA is a
   rotation: it preserves total variance, and each standardised column
   contributes exactly 1 unit of variance, so the eigenvalues must sum to
   the number of standardised columns.
2. The standardised covariance matrix came out as [[1, 0.9], [0.9, 1]],
   which is the correlation matrix, because covariance and correlation are
   the same matrix exactly when every column has been standardised to unit
   variance (correlation is covariance divided by the two sds, and both
   sds are then 1). Had step 2 been skipped, S would have been
   [[10, 18], [18, 40]] — the raw variances and covariance in mixed units —
   and PC1 would have tilted toward SBP simply because mmHg are larger
   numbers than kg/m², which is the memo's error in miniature (Part D2).
