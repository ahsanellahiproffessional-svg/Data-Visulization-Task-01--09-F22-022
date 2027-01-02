# Task E -- the honest number

Model: mylib IRLS logistic regression fitted on the 1,680 training
rows only (Part D), evaluated on the 720 test rows.  Class balance,
stated beside every metric as required: 55 diagnosed
of 720 test patients, prevalence 0.076389.  The
threshold t = 0.50 below was a choice, not a default to hide behind;
E3 replaces it with a threshold chosen from costs.

## E1 -- metrics from scratch, and the baseline

At t = 0.50: TP/FN/FP/TN = 1/54/5/660.
Accuracy 0.918056, precision
0.166667, recall 0.018182,
specificity 0.992481, F1 0.032787.
Predicting "clear" for everybody scores accuracy 0.923611
on the same rows -- higher than the fitted model -- while finding
none of the 55 diagnosed patients.  Figure
partE_confusion.png; orientation: actual class on rows with actual
positive on the top row, predicted class on columns, which is the
opposite of sklearn.metrics.confusion_matrix.

The two sentences the Ministry needs: the memo's "91.8% accurate"
described a model that, at t = 0.50, flags 6 of 720 patients
and finds 1 of the 55 who are actually diagnosed,
so the number was measuring the rarity of diagnosis, not the quality
of the classifier.  A do-nothing model that clears everybody scores
0.9236 on the same test set, so 91.8% is worse than doing
nothing at all.

## E2 -- ROC and AUC

Hand check on the ten published patients: 16
concordant pairs of 25, AUC = 0.64.  On all 720
test rows the sweep has 721 distinct
thresholds (+inf, then every distinct predicted probability).
AUC by trapezoid = 0.73834586; by concordant pairs
(27,005 of 36,575 pairs) = 0.73834586; by
sklearn.metrics.roc_auc_score as oracle = 0.73834586.  The
trapezoid and pair-counting rules are the same number because each
step right in the ROC curve, as the threshold passes one negative
patient, adds a rectangle whose height is exactly the fraction of
positives scored above that negative -- summing those rectangles
counts every concordant pair once, divided by the total number of
pairs.  Figures partE_roc.png (with chance diagonal) and
partE_pr.png (baseline at the prevalence 0.0764, not 0.5).
The calibration plot, partE_calibration.png, says whether a predicted
probability of, say, 0.2 happens about 20% of the time, which the ROC
cannot say at all: a model can rank perfectly and still report
probabilities that mean nothing.

## E3 -- a threshold from costs, and the price of the leak

False positive PKR 4,000, false negative PKR 180,000.
Total cost = FP x 4,000 + FN x 180,000 on the 720 test rows.

| t | TP | FN | FP | TN | precision | recall | F1 | accuracy | total cost |
|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 50 | 5 | 392 | 273 | 0.1131 | 0.9091 | 0.2012 | 0.4486 | PKR 2,468,000 |
| 0.10 | 37 | 18 | 195 | 470 | 0.1595 | 0.6727 | 0.2578 | 0.7042 | PKR 4,020,000 |
| 0.15 | 22 | 33 | 115 | 550 | 0.1606 | 0.4000 | 0.2292 | 0.7944 | PKR 6,400,000 |
| 0.20 | 14 | 41 | 65 | 600 | 0.1772 | 0.2545 | 0.2090 | 0.8528 | PKR 7,640,000 |
| 0.30 | 8 | 47 | 22 | 643 | 0.2667 | 0.1455 | 0.1882 | 0.9042 | PKR 8,548,000 |
| 0.50 | 1 | 54 | 5 | 660 | 0.1667 | 0.0182 | 0.0328 | 0.9181 | PKR 9,740,000 |
| 0.70 | 0 | 55 | 0 | 665 | 0.0000 | 0.0000 | 0.0000 | 0.9236 | PKR 9,900,000 |
| 0.90 | 0 | 55 | 0 | 665 | 0.0000 | 0.0000 | 0.0000 | 0.9236 | PKR 9,900,000 |

Best F1 on this grid is t = 0.10,
F1 = 0.257840.  Over a declared fine grid t = 0.01..0.99
by 0.01, total cost is minimised at t = 0.04
(TP 53, FN 2, FP 453,
TN 212, precision 0.1047,
recall 0.9636, accuracy 0.3681,
total cost PKR 2,172,000), marked on
partE_threshold.png.  That is the threshold to ship: a missed
diagnosis costs 45 confirmatory tests, so the
cost-minimising rule flags far more patients than t = 0.50 and
accepts many false positives to avoid a small number of very
expensive misses, which is exactly the trade the Ministry's numbers
describe.  Note t = 0.70: the model clears all 720 patients and
records its best accuracy of the sweep, 0.9236, while
finding nobody -- accuracy rewarding the refusal to predict.

The leak: adding meds_dispensed, recorded after the diagnosis, and
refitting gives accuracy 0.966667 (honest
0.918056), F1 0.796610 (honest
0.032787), AUC 0.968530 (honest 0.738346),
beta(meds_dispensed) = +6.42007, odds ratio
614.05.  An odds ratio of 614 is
not a risk factor; it is the diagnosis written twice, because
medication is issued because of the diagnosis.  Without the data
dictionary it would be found by asking when each column is recorded
relative to the outcome, and by suspicion at any single column whose
association is orders of magnitude stronger than every clinical
column -- checked by its cross-tabulation against the target and by
the collapse in score when it is removed.  Deploying such a model
would cost the whole programme: at screening time the column does
not exist yet, so the deployed model would either fail to run or be
fed a placeholder and perform at its honest level while budgets and
clinic capacity had been planned around the leaked score.
