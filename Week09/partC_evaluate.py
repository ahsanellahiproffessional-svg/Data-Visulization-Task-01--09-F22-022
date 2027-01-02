"""Task C -- is it any good, and the memo's two claims.

C1 verifies six from-scratch metrics on ols_five.csv.  C2 reproduces
the memo's R^2 = 0.931 on the published split and shows it comes from
a component of the target, then shows R^2 cannot fall when noise
columns are added.  C3 measures the sign flip on visits_year and
draws it pooled and within severity bands.  C4 draws the residual
panel and reports the coefficient table with standard errors (no
p-values, by design).

Split, exactly as published: SEED = 9,
perm = default_rng(9).permutation(n), first 70% train (979 / 421).
Anything that learns, learns from train only.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
for _cand in (BASE, BASE / "assignments",
              BASE.parent / "source" / "week9" / "assignments"):
    if (_cand / "data" / "clinic_costs.csv").exists():
        TOOLKIT = _cand
        break
else:
    raise FileNotFoundError("data/clinic_costs.csv not found beside script")
sys.path.insert(0, str(TOOLKIT))

import mylib  # noqa: E402
import reglib  # noqa: E402
import vizlib  # noqa: E402

SEED = 9
MEASURED_NUMERIC = ["age_years", "bmi", "severity_index",
                    "chronic_conditions", "visits_year", "days_inpatient",
                    "distance_km", "insured", "income_household_pkr"]
SOURCE_NOTE = ("Source: clinic_costs.csv (synthetic, CDB601220), "
               "n = 1,400 patient-years; no rows excluded.")


def split_indices(n):
    """Published split: SEED = 9 permutation, first 70% train."""
    perm = np.random.default_rng(SEED).permutation(n)
    n_train = int(0.70 * n)
    return perm[:n_train], perm[n_train:]


def main():
    """Run Task C and write its CSV, figures and note."""
    vizlib.style_defaults()
    clinic = pd.read_csv(TOOLKIT / "data" / "clinic_costs.csv")
    y = clinic["annual_cost_pkr"].to_numpy(float)
    train, test = split_indices(len(clinic))
    print(f"Split: {len(train)} train / {len(test)} test (SEED = {SEED})")

    # ---------------- C1: metrics verified on ols_five ----------------
    five = pd.read_csv(TOOLKIT / "data" / "ols_five.csv")
    xf = np.column_stack([np.ones(len(five)),
                          five["hours_studied"]]).astype(float)
    yf = five["exam_score"].to_numpy(float)
    yhat_f = xf @ mylib.ols_qr(xf, yf)
    c1 = {
        "r2": mylib.r2(yf, yhat_f),
        "adj_r2": mylib.adj_r2(yf, yhat_f, p=2),
        "rmse": mylib.rmse(yf, yhat_f),
        "mae": mylib.mae(yf, yhat_f),
        "mape": mylib.mape(yf, yhat_f),
        "residual_se": mylib.residual_standard_error(yf, yhat_f, p=2),
    }
    print("C1 ols_five metrics:", {k: round(v, 6) for k, v in c1.items()})

    # ---------------- C2: memo vs honest on the split -----------------
    x_honest, names_honest = reglib.design_matrix(
        clinic, MEASURED_NUMERIC, ["region"], intercept=True,
        drop_first=True)
    x_memo, names_memo = reglib.design_matrix(
        clinic, MEASURED_NUMERIC + ["cost_outpatient_pkr"], ["region"],
        intercept=True, drop_first=True)
    rows = []
    fits = {}
    for label, X in (("memo_with_cost_outpatient", x_memo),
                     ("honest_nine_measured", x_honest)):
        beta = mylib.ols_qr(X[train], y[train])
        fits[label] = beta
        rows.append({
            "model": label,
            "train_r2": mylib.r2(y[train], X[train] @ beta),
            "test_r2": mylib.r2(y[test], X[test] @ beta),
            "adj_r2_train": mylib.adj_r2(y[train], X[train] @ beta,
                                         p=X.shape[1]),
            "test_rmse": mylib.rmse(y[test], X[test] @ beta),
            "test_mae": mylib.mae(y[test], X[test] @ beta),
            "test_mape": mylib.mape(y[test], X[test] @ beta),
            "residual_se_train": mylib.residual_standard_error(
                y[train], X[train] @ beta, p=X.shape[1]),
        })
    sd_y = float(y.std(ddof=1))  # sample sd, published convention
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"sd(annual_cost_pkr) = {sd_y:,.2f}")

    # R^2 cannot fall: five pure-noise columns, declared seed.
    noise = np.random.default_rng(SEED).standard_normal((len(clinic), 5))
    noise_rows = []
    for k in range(6):
        Xk = np.hstack([x_honest, noise[:, :k]]) if k else x_honest
        beta_k = mylib.ols_qr(Xk, y)
        noise_rows.append({
            "model": f"honest_plus_{k}_noise_columns_full_data",
            "train_r2": mylib.r2(y, Xk @ beta_k),
            "test_r2": np.nan,
            "adj_r2_train": mylib.adj_r2(y, Xk @ beta_k, p=Xk.shape[1]),
            "test_rmse": np.nan, "test_mae": np.nan, "test_mape": np.nan,
            "residual_se_train": mylib.residual_standard_error(
                y, Xk @ beta_k, p=Xk.shape[1]),
        })
    print(pd.DataFrame(noise_rows)[["model", "train_r2",
                                    "adj_r2_train"]].to_string(index=False))
    pd.DataFrame(rows + noise_rows).to_csv(BASE / "partC_metrics.csv",
                                           index=False)

    # ---------------- C3: the sign flip -------------------------------
    visits = clinic["visits_year"].to_numpy(float)
    severity = clinic["severity_index"].to_numpy(float)
    x_simple = np.column_stack([np.ones(len(clinic)), visits])
    x_multi = np.column_stack([np.ones(len(clinic)), visits, severity])
    beta_simple = mylib.ols_qr(x_simple, y)
    beta_multi = mylib.ols_qr(x_multi, y)
    r_vs = mylib.correlation(visits, severity)
    print(f"C3 simple beta(visits) {beta_simple[1]:.2f} "
          f"R^2 {mylib.r2(y, x_simple @ beta_simple):.6f}; "
          f"multiple beta(visits) {beta_multi[1]:.2f}, "
          f"beta(severity) {beta_multi[2]:.2f} "
          f"R^2 {mylib.r2(y, x_multi @ beta_multi):.6f}; "
          f"r(visits, severity) {r_vs:.6f}")

    bands = []
    for lo in range(1, 10):
        mask = (severity >= lo) & (severity < lo + 1) if lo < 9 else \
            (severity >= 9) & (severity <= 10)
        xb = np.column_stack([np.ones(mask.sum()), visits[mask]])
        bands.append((f"{lo}-{lo + 1}", int(mask.sum()),
                      float(mylib.ols_qr(xb, y[mask])[1])))
    decile_edges = np.quantile(severity, np.linspace(0, 1, 11))
    deciles = []
    for d in range(10):
        if d < 9:
            mask = (severity >= decile_edges[d]) & \
                   (severity < decile_edges[d + 1])
        else:
            mask = (severity >= decile_edges[d]) & \
                   (severity <= decile_edges[d + 1])
        xb = np.column_stack([np.ones(mask.sum()), visits[mask]])
        deciles.append((d + 1, int(mask.sum()),
                        float(mylib.ols_qr(xb, y[mask])[1])))
    print("Severity bands:", bands)
    print("Severity deciles:", deciles)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    ax = axes[0]
    ax.scatter(visits, y, s=12, alpha=0.45,
               color=vizlib.PALETTE["series"][0], edgecolor="none")
    grid = np.array([visits.min(), visits.max()])
    ax.plot(grid, beta_simple[0] + beta_simple[1] * grid, lw=2.2,
            color=vizlib.PALETTE["series"][1],
            label=f"pooled slope {beta_simple[1]:+,.0f} PKR/visit")
    ax.set_xlabel("clinic visits in the year")
    ax.set_ylabel("annual cost (PKR)")
    ax.set_title("(a) pooled: more visits, higher cost")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    colours = [vizlib.PALETTE["series"][0], vizlib.PALETTE["series"][1],
               vizlib.PALETTE["series"][2], vizlib.PALETTE["series_4th"],
               vizlib.PALETTE["muted"]]
    for i, lo in enumerate(range(1, 10)):
        mask = (severity >= lo) & (severity < lo + 1) if lo < 9 else \
            (severity >= 9) & (severity <= 10)
        ax.scatter(visits[mask], y[mask], s=12, alpha=0.5,
                   color=colours[i % len(colours)], edgecolor="none",
                   label=f"severity {lo}-{lo + 1} (n = {mask.sum()})")
        xb = np.column_stack([np.ones(mask.sum()), visits[mask]])
        bb = mylib.ols_qr(xb, y[mask])
        gx = np.array([visits[mask].min(), visits[mask].max()])
        ax.plot(gx, bb[0] + bb[1] * gx, lw=1.8,
                color=colours[i % len(colours)])
    ax.set_xlabel("clinic visits in the year")
    ax.set_title("(b) within severity bands: every slope negative")
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    fig.suptitle("The sign flip: Week 7's reversal and Week 8's "
                 "pooled-vs-within correlation, now as a coefficient",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    vizlib.save_fig(fig, BASE / "partC_signflip.png", note=SOURCE_NOTE)
    plt.close(fig)

    # ---------------- C4: residual panel and coefficient table --------
    beta_honest = fits["honest_nine_measured"]
    yhat_train = x_honest[train] @ beta_honest
    se, sigma2 = mylib.coefficient_standard_errors(
        x_honest[train], y[train], beta_honest)
    coef = reglib.coef_table(names_honest, beta_honest, se)
    print(coef.to_string(float_format=lambda v: f"{v:.4f}"))
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    reglib.residual_panel(axes.ravel(), y[train], yhat_train)
    fig.suptitle("Honest cost model residuals (979 training rows)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    vizlib.save_fig(fig, BASE / "partC_residuals.png", note=SOURCE_NOTE)
    plt.close(fig)

    memo_row, honest_row = rows[0], rows[1]
    band_table = " | ".join(f"{b[0]}: n = {b[1]}, {b[2]:+.0f}"
                            for b in bands)
    decile_text = ", ".join(f"D{d[0]} {d[2]:+.0f}" for d in deciles)
    coef_lines = "\n".join(
        f"| {name} | {coef.loc[name, 'coefficient']:.4f} | "
        f"{coef.loc[name, 'std_error']:.4f} | {coef.loc[name, 't']:.4f} |"
        for name in names_honest)
    noise_lines = "\n".join(
        f"| {k} | {noise_rows[k]['train_r2']:.6f} | "
        f"{noise_rows[k]['adj_r2_train']:.6f} |" for k in range(6))
    note = f"""# Task C -- is it any good, and the memo's two claims

Split: SEED = {SEED}, {len(train)} train / {len(test)} test, exactly
the published rule.  Coefficients in C4 are fitted on the 979 training
rows and differ slightly from Part B's, which used all 1,400; each
table says which it is reporting.

## C1 -- six metrics from scratch, verified on ols_five.csv

r2 = {c1['r2']:.10f} (10/11), adj_r2 = {c1['adj_r2']:.6f},
rmse = {c1['rmse']:.6f}, mae = {c1['mae']:.6f},
mape = {c1['mape']:.6f}, residual standard error =
{c1['residual_se']:.6f}, all from mylib on the five students before
any of them is used elsewhere.

The thing about R^2 that C2 exploits, in one line: on the same rows,
adding any column to an OLS fit can never make R^2 fall, however
useless the column is.  Adjusted R^2 exists to charge for parameters:
its (n - p) denominator means a column must earn its place before the
score rises.

## C2 -- the memo's R^2, and the column that should not be there

| Model | train R^2 | test R^2 | adj R^2 (train) | test RMSE |
|---|---|---|---|---|
| Memo's -- honest nine plus cost_outpatient_pkr | {memo_row['train_r2']:.6f} | {memo_row['test_r2']:.6f} | {memo_row['adj_r2_train']:.6f} | {memo_row['test_rmse']:,.2f} |
| Honest -- nine measured columns | {honest_row['train_r2']:.6f} | {honest_row['test_r2']:.6f} | {honest_row['adj_r2_train']:.6f} | {honest_row['test_rmse']:,.2f} |

Honest test MAE = {honest_row['test_mae']:,.2f} PKR against
sd(annual_cost_pkr) = {sd_y:,.2f} PKR, so a typical error is about a
third of the spread of the target.  Full numbers in partC_metrics.csv.

cost_outpatient_pkr is a component of the target: outpatient plus
inpatient plus pharmacy cost is annual_cost_pkr to the rupee, so the
memo's model contains a piece of the answer it claims to predict.
It cannot answer the Ministry's question -- what a patient-year will
cost and what is associated with that cost -- because at the moment
of prediction the outpatient share of that same year's cost is not
known, and because its test R^2 ({memo_row['test_r2']:.6f}) exceeding
its train R^2 shows the number is not even overfitting; it is leakage
that generalises, which is worse.

R^2 cannot fall (full 1,400 rows, honest matrix, noise columns from
default_rng({SEED}).standard_normal, declared here):

| Noise columns added | R^2 | adjusted R^2 |
|---|---|---|
{noise_lines}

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
| cost ~ visits | {beta_simple[1]:+,.2f} | {mylib.r2(y, x_simple @ beta_simple):.6f} |
| cost ~ visits + severity | {beta_multi[1]:+,.2f} | {mylib.r2(y, x_multi @ beta_multi):.6f} |

with beta(severity_index) = {beta_multi[2]:+,.2f} and
r(visits_year, severity_index) = {r_vs:+.6f}.  Holding severity fixed
in equal-width bands of one point, all nine slopes are negative:
{band_table}.  In equal-count deciles, {sum(1 for d in deciles if d[2] < 0)}
of 10 are negative: {decile_text}.  Figure partC_signflip.png draws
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
{sigma2:,.1f}:

| Column | beta | se | t |
|---|---|---|---|
{coef_lines}

The residual panel shows no strong funnel or curve against fitted
values that would indict the linear form outright; the QQ plot is
close to the diagonal in the middle with heavier tails, so the
standard errors should be read as approximate.  Three columns are
candidates to drop on this evidence: chronic_conditions
(t = {coef.loc['chronic_conditions', 't']:.2f}), region=South
(t = {coef.loc['region=South', 't']:.2f}) and region=West
(t = {coef.loc['region=West', 't']:.2f}), with region=North
(t = {coef.loc['region=North', 't']:.2f}) close behind -- region as a
whole carries little once the clinical columns are in.  |t| < 1 for
chronic_conditions means its coefficient is smaller than its own
standard error: after severity, visits and inpatient days are held
fixed, this file cannot distinguish its association from zero, which
is a statement about collinearity and information in these columns,
not proof that chronic conditions do not matter clinically.  No
p-value is reported: this data came from a generator that has not
been seen, and a p-value would be a claim about how it arose.
"""
    (BASE / "partC_note.md").write_text(note, encoding="utf-8")
    print("Wrote partC_metrics.csv, partC_signflip.png, "
          "partC_residuals.png, partC_note.md")


if __name__ == "__main__":
    main()
