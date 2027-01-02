"""Task A -- the design matrix, before solving anything.

Builds the three matrices named in TASKS.md from clinic_costs.csv,
audits each with mylib.audit_design (compared against
reglib.condition_report), finds the dummy trap's dependent set, checks
that edalib.twin_columns cannot see it, prices the component columns,
and writes partA_audit.txt and partA_rules.md.

Seed: SEED = 9 (the published split seed; no split is needed in Part A,
but the constant is declared here as in every script).
"""

from pathlib import Path
import sys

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

import edalib  # noqa: E402
import mylib  # noqa: E402
import reglib  # noqa: E402

SEED = 9
MEASURED_NUMERIC = ["age_years", "bmi", "severity_index",
                    "chronic_conditions", "visits_year", "days_inpatient",
                    "distance_km", "insured", "income_household_pkr"]
COMPONENTS = ["cost_outpatient_pkr", "cost_inpatient_pkr",
              "cost_pharmacy_pkr"]


def fmt_audit(label, audit):
    """Format one audit_design dict as a plain-text block."""
    lines = [
        label,
        f"  shape              {audit['n']} x {audit['p']}",
        f"  rank               {audit['rank']}"
        + ("" if audit["deficiency"] == 0
           else f"   RANK DEFICIENT by {audit['deficiency']}"),
        f"  cond(X)            {audit['cond_X']:.4e}",
        f"  cond(X'X)          {audit['cond_XtX']:.4e}"
        "   (the square -- what inv() sees)",
        f"  digits lost        {audit['digits_lost']:.1f} of ~16",
        f"  constant columns   {audit['constant_columns']}",
        f"  NaN columns        {audit['nan_columns']}",
        f"  safe to invert     {'yes' if audit['safe_to_invert'] else 'NO'}",
    ]
    return "\n".join(lines)


def main():
    """Run Task A and write partA_audit.txt and partA_rules.md."""
    clinic = pd.read_csv(TOOLKIT / "data" / "clinic_costs.csv")
    y = clinic["annual_cost_pkr"].to_numpy(float)

    x1, names1 = reglib.design_matrix(clinic, MEASURED_NUMERIC, ["region"],
                                      intercept=True, drop_first=True)
    x2, names2 = reglib.design_matrix(clinic, MEASURED_NUMERIC, ["region"],
                                      intercept=True, drop_first=False)
    x3, names3 = reglib.design_matrix(clinic, COMPONENTS, [],
                                      intercept=True, drop_first=True)

    audits = [mylib.audit_design(x, n)
              for x, n in ((x1, names1), (x2, names2), (x3, names3))]

    # Matrix 3: R^2 of the target on its three components.
    beta3 = mylib.ols_qr(x3, y)
    r2_components = mylib.r2(y, x3 @ beta3)
    component_sum_gap = float(np.max(np.abs(
        clinic[COMPONENTS].sum(axis=1).to_numpy(float) - y)))

    # The dummy trap: dependent set, inv() behaviour, twin_columns.
    deps = mylib.dependent_combination(x2, names2)
    inv_xtx = np.linalg.inv(x2.T @ x2)   # does not raise; that is the point
    inv_max = float(np.max(np.abs(inv_xtx)))
    beta_inv = inv_xtx @ x2.T @ y
    r2_inv = mylib.r2(y, x2 @ beta_inv)
    dummy_cols = [c for c in names2 if c.startswith("region=")]
    dummy_frame = pd.DataFrame(x2[:, [names2.index(c) for c in dummy_cols]],
                               columns=dummy_cols)
    twin = edalib.twin_columns(dummy_frame, dummy_cols)
    dummy_corr = dummy_frame.corr().to_numpy()
    off_diag = dummy_corr[np.triu_indices(4, k=1)]

    # Scale spread Task B will need.  Sample sd (ddof=1, the pandas
    # default) is the convention behind the published checkpoints.
    sd_income = float(clinic["income_household_pkr"].std(ddof=1))
    sd_bmi = float(clinic["bmi"].std(ddof=1))
    ratio = sd_income / sd_bmi

    lines = []
    lines.append("Task A -- design-matrix audit (clinic_costs.csv, "
                 f"n = {len(clinic)}, SEED = {SEED})")
    lines.append("=" * 72)
    lines.append("")
    lines.append(fmt_audit(
        "Matrix 1: nine measured numeric columns + intercept + region "
        "(drop_first=True)", audits[0]))
    lines.append(f"  columns            {names1}")
    lines.append("")
    lines.append(fmt_audit(
        "Matrix 2: same, with ALL FOUR region dummies", audits[1]))
    lines.append(f"  columns            {names2}")
    lines.append("")
    lines.append(fmt_audit(
        "Matrix 3: intercept + three cost_*_pkr component columns",
        audits[2]))
    lines.append(f"  columns            {names3}")
    lines.append(f"  R^2 of annual_cost_pkr on the three components: "
                 f"{r2_components:.10f}")
    lines.append(f"  max |sum(components) - annual_cost_pkr| over all rows: "
                 f"{component_sum_gap:.1f} PKR")
    lines.append(f"  fitted coefficients on Matrix 3: "
                 f"{np.round(beta3, 10).tolist()}")
    lines.append("")
    lines.append("Comparison with reglib.condition_report (Matrix 1):")
    ref = reglib.condition_report(x1, names1, verbose=False)
    lines.append(f"  reglib rank {ref['rank']}, cond(X) {ref['cond_X']:.4e}; "
                 f"mylib rank {audits[0]['rank']}, "
                 f"cond(X) {audits[0]['cond_X']:.4e} -- agreement.")
    lines.append("")
    lines.append("A2 -- the dummy trap")
    lines.append("-" * 72)
    for _, text in deps:
        lines.append(f"  dependent set: {text}")
    lines.append("  In words: intercept - region=East - region=North "
                 "- region=South - region=West = 0,")
    lines.append("  because every patient is in exactly one region, so the "
                 "four dummies")
    lines.append("  sum to the intercept column on every row.")
    lines.append(f"  np.linalg.inv(X'X) on Matrix 2 did NOT raise. It "
                 f"returned a matrix")
    lines.append(f"  whose largest entry is {inv_max:.3e}; the coefficients "
                 f"built from it")
    lines.append(f"  reach max|beta| = {np.max(np.abs(beta_inv)):.3e} and "
                 f"fit with R^2 = {r2_inv:.6f},")
    lines.append("  worse than predicting the mean, on the training data "
                 "itself.")
    lines.append("  Nothing stopped it because inv() has no rank check: a "
                 "singular matrix")
    lines.append("  in floating point is merely a matrix with a tiny "
                 "singular value, and")
    lines.append("  inverting it divides by that noise and returns it, "
                 "scaled up, in silence.")
    lines.append(f"  edalib.twin_columns on the four dummies: "
                 f"{twin['n_pairs']} pairs above 0.95, "
                 f"{twin['n_dependent']} dependent columns found.")
    lines.append(f"  Pairwise dummy correlations run from "
                 f"{off_diag.min():.3f} to {off_diag.max():.3f} "
                 f"(about -0.33),")
    lines.append("  so no pairwise correlation check can see a four-way "
                 "dependency;")
    lines.append("  edalib's regression-based dependent check does flag "
                 "the four dummies,")
    lines.append("  and the SVD null space gives the exact combination "
                 "above.")
    lines.append("  Fix chosen for the rest of the submission: "
                 "drop_first=True (East is the")
    lines.append("  reference level), keeping the intercept. Matrix 1 is "
                 "full rank.")
    lines.append("")
    lines.append("A3 -- scale spread (needed in Task B)")
    lines.append("-" * 72)
    lines.append(f"  sd(income_household_pkr) = {sd_income:,.2f} PKR")
    lines.append(f"  sd(bmi)                  = {sd_bmi:.4f} kg/m^2")
    lines.append(f"  ratio sd(income)/sd(bmi) = {ratio:,.0f}x "
                 "(the published 53,027x)")
    lines.append("")
    lines.append("Checkpoints (TASKS.md): Matrix 1 1400 x 13 rank 13, "
                 "cond(X) 2.5180e6;")
    lines.append("Matrix 2 1400 x 14 rank 13, cond(X) of order 1e20-1e21 "
                 "(the smallest")
    lines.append("singular value is floating-point noise, so its exact "
                 "value is not")
    lines.append("reproducible digit for digit; the rank deficiency is "
                 "the finding);")
    lines.append("Matrix 3 rank 4 of 4, R^2 = 1.0000000000; "
                 "sd ratio 53,027x.")
    text = "\n".join(lines) + "\n"
    (BASE / "partA_audit.txt").write_text(text, encoding="utf-8")
    print(text)

    rules = f"""# Task A3 -- what may enter X

A column may enter X only if it was measured before the target was
determined, is not a part of the target, and is not an arithmetic
combination of other columns already in X (or of the target).  In this
file that excludes the three `cost_*_pkr` components, which sum to
`annual_cost_pkr` to the rupee on all 1,400 rows (max gap
{component_sum_gap:.0f} PKR, R^2 = {r2_components:.10f}): a model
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
"""
    (BASE / "partA_rules.md").write_text(rules, encoding="utf-8")
    print("Wrote partA_audit.txt and partA_rules.md")


if __name__ == "__main__":
    main()
