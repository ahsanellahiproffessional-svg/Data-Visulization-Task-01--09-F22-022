# Week 9 -- The model you wrote yourself (Ahsan Ellahi, F22-022)
Place this folder's files beside the course data/, reglib.py, vizlib.py and edalib.py (week9/assignments); raw data is unmodified and not re-committed.
Install requirements.txt, then run the scripts in order A, B, C, D, E, F from this folder; each writes its outputs beside itself.
python3 partA_design.py writes partA_audit.txt and partA_rules.md (design-matrix audit, dummy trap, column rule).
python3 partB_linear.py writes partB_solvers.csv, partB_convergence.png, partB_path.png and partB_byhand.md (five solvers, gradient descent, oracle check B6).
python3 partC_evaluate.py writes partC_metrics.csv, partC_residuals.png, partC_signflip.png and partC_note.md (metrics, memo R^2, sign flip).
python3 partD_logistic.py writes partD_convergence.png, partD_coefficients.csv and partD_byhand.md (gradient descent, IRLS, odds ratios, oracle check D5).
python3 partE_honest.py writes partE_confusion.png, partE_roc.png, partE_pr.png, partE_calibration.png, partE_threshold.png and partE_note.md.
python3 partF_ridge.py (bonus) writes partF_ridge_trace.csv, partF_ridge_cv.csv, partF_ridge.png and partF_ridge.md.
mylib.py holds every solver and metric (no sklearn import); python3 test_mylib.py checks them against the published checkpoints. SEED = 9 throughout.
