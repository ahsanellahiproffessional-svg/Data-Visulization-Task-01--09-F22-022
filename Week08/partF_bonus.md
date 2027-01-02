# Part F (bonus, F3) — the leak, as a curve

Configuration identical to Part E3 (31 numeric columns median-filled from
the clean panel, expanded to 496 pairwise products, `SelectKBest(k=10)`,
logistic regression), run at n = 100, 200, 400, 800, 1,600, 3,200 and
9,000 for both targets. Subsamples are nested draws from one seed-42
permutation of the 9,000 clean patients; each point averages
`StratifiedKFold(5, shuffle=True)` over seeds 0–4. The figure is
`partF_leak_curve.png`; the numbers are in `partF_leak_curve.csv`.

| target | n | chance | honest | leaked | gap |
|---|---:|---:|---:|---:|---:|
| questionnaire_arm | 100 | 0.5100 | 0.5500 | 0.6820 | +0.1320 |
| questionnaire_arm | 200 | 0.5400 | 0.5060 | 0.6330 | +0.1270 |
| questionnaire_arm | 400 | 0.5025 | 0.5360 | 0.6225 | +0.0865 |
| questionnaire_arm | 800 | 0.5000 | 0.4915 | 0.5862 | +0.0947 |
| questionnaire_arm | 1,600 | 0.5037 | 0.4973 | 0.5527 | +0.0555 |
| questionnaire_arm | 3,200 | 0.5009 | 0.5043 | 0.5397 | +0.0354 |
| questionnaire_arm | 9,000 | 0.5017 | 0.4984 | 0.5150 | +0.0166 |
| diagnosis | 100 | 0.7900 | 0.8720 | 0.9080 | +0.0360 |
| diagnosis | 200 | 0.7400 | 0.8500 | 0.8540 | +0.0040 |
| diagnosis | 400 | 0.7300 | 0.8565 | 0.8565 | +0.0000 |
| diagnosis | 800 | 0.7275 | 0.8645 | 0.8673 | +0.0028 |
| diagnosis | 1,600 | 0.7406 | 0.8591 | 0.8596 | +0.0005 |
| diagnosis | 3,200 | 0.7447 | 0.8596 | 0.8657 | +0.0061 |
| diagnosis | 9,000 | 0.7410 | 0.8609 | 0.8611 | +0.0002 |

For the randomised `questionnaire_arm` there is no signal at any n, so the
honest curve sits at chance (about 0.498
at n = 9,000 against a majority rate of
0.502) while the leaked curve
starts far above it — gap +0.132 at
n = 100 and +0.127 at n = 200 — and
collapses toward it as n grows, reaching
+0.017 at n = 9,000: smaller, but
not zero. The mechanism is selection overfitting noise: the best 10 of 496
accidental correlations are extreme when each correlation is estimated
from few rows, and they shrink toward their true value of zero as the
rows accumulate, leaving the selector less and less to exploit. For
`diagnosis`, where the panel carries real signal, the honest curve is
already far above its majority baseline at every n and the gap was never
large (+0.004 at n = 200,
+0.000 at n = 9,000), because the selected
features are mostly genuinely predictive in every fold, so seeing the
test labels during selection adds little. Together the two curves say
that a published accuracy from a small study is uninterpretable without
knowing where every learned step was fitted: at small n, leakage alone
can manufacture a publishable-looking effect from pure noise, and it does
so most powerfully exactly where the sample is too small to check it —
while a large honest gap over baseline, sustained as n grows, is what
real signal looks like.
