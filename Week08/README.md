# Week 8 — The wide file: preprocessing, EDA and dimensionality reduction
Student: Ahsan Ellahi (F22-022). Seed 42 throughout (CV seed 0; leak seeds 0–9).
Raw files are not re-committed: place this folder where `data/` sits beside it, or set `WEEK8_DATA_DIR` to the raw-data folder.
Install: `pip install -r requirements.txt` (Python 3.12; scikit-learn is needed for Parts D–F).
Run in order: `python3 partA_process.py` — audits the raw files, writes `partA_audit.txt` and `clean/` (9,000 patients).
Then `python3 partB_stats.py` — writes `partB_stats.csv` and `partB_imputation.md`.
Then `python3 partC_figures.py` — writes `partC_1.png` … `partC_4.png` (300 dpi) and `partC_notes.md`.
Then `python3 partD_pca.py` — writes `partD_scree.png`, `partD_scores.png`, `partD_loadings.md` (hand derivation: `partD_pca_byhand.md`).
Then `python3 partE_reduce.py` — writes `partE_note.md`; then `python3 partF_bonus.py` — writes the F3 leak curve and `partF_bonus.md`.
Decisions are in `partA_decisions.md`; course toolkits `vizlib.py`, `edalib.py`, `geolib.py` are included unchanged so scripts run as-is.
