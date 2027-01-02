# Week 5 — Multivariate Data & Geospatial Visualization

**Ahsan Ellahi** · Practice / portfolio submission

All data are synthetic and generated for CDB601220; every place named is
fictional. Only the provided course data in `data/` were used. Scripts use
relative paths, fix seed 42, and run end to end from this folder:

```bash
pip install pandas numpy matplotlib scipy   # scikit-learn optional (Part B Q3)
python3 partA_charts.py        # 9 rebuild/redesign figures + partA_diagnosis.pdf
python3 partB_decisions.py > partB_output.txt
python3 partC_maps.py          # stimulus maps + protocol/report PDF (results preserved)
python3 partD_bubble.py        # partD_bubble.png (300 dpi)
python3 partD_pcp.py           # partD_pcp.png (300 dpi)
python3 partD_choropleth.py    # partD_choropleth.png (300 dpi)
python3 partE_justification.py # partE_justification.pdf (one page)
```

`vizlib.py` and `geolib.py` are the provided course toolkits, included so the
scripts run from a clean copy. No geopandas is required.

## Contents (brief hand-in names)

| File | What it is |
|---|---|
| `partA_charts.py`, `partA_case01.png` … `partA_case09.png` | Nine rebuilds, each beside its redesign |
| `partA_diagnosis.pdf` | Nine diagnoses: conclusion/decoy, mechanism with number, redesign |
| `partB_decisions.py`, `partB_output.txt` | Five decisions computed; printed output |
| `partB_overplotting.png`, `partB_funnel.png` | Part B Q2 and Q5 figures |
| `partC_maps.py`, `partC_map_A.png`, `partC_map_B.png` | Two stimulus maps, shown separately, in order |
| `partC_two_maps.png` | Combined figure for the report only — never administer from it |
| `partC_reader_results.csv` | Recorded readers R1–R5 (2026-12-31), reasons verbatim |
| `partC_protocol_and_report.pdf` | Protocol, results, completed recording sheet, caveats |
| `partD_bubble.py` + `.png` | Four-variable bubble chart, size legend, outlier declared |
| `partD_pcp.py` + `.png` | Parallel coordinates: rank scaling, greedy \|r\| order, Andara brushed |
| `partD_choropleth.py` + `.png` | Normalized choropleth + count symbols/bars, full caption |
| `partE_justification.pdf` | One page: channels, PCP decisions, spatial decisions, counterfactual |

## Honest status: Parts C and F

- **Part C reader experiment: run 2026-12-31, n = 5.** Overlaps 3, 0, 0, 0, 0
  (mean 0.60 of 3, median 0). R1 repeated the count top-three (Dunmere,
  Grimsby, Pellbrook) on both maps; R2 changed all three (Map A Netherby,
  Pellbrook, Dunmere → Map B Hollowfield, Ironbridge, Grimsby). R3–R5 were
  reported together as giving the same answers as R2, so independence of
  administration cannot be verified for them and strict one-at-a-time
  protocol is not claimed for R3–R5. Reasons are recorded verbatim in Roman
  Urdu in `partC_reader_results.csv` with English glosses; full report and
  caveats in `partC_protocol_and_report.pdf`.
- **Part F bonus: not attempted.** It requires a real, self-sourced dataset
  with cited data and boundary sources. No such dataset was in the provided
  materials, and substituting synthetic data would misrepresent the bonus, so
  it is omitted rather than faked. It is optional and marked separately.

## Verification against the brief's expected values

All self-checks reproduce: 30,564 cases / 57,857,000 population; top count
D17, D13, D09 vs top rate D19, D20, D21 (zero overlap);
r(cases, population) = +0.986, r(rate, population) = -0.000; pooled rate
52.8/100,000; r(healthcare_access, cases_per_100k) = -0.799 with greedy order
access → cases → urban → median age → GDP; district income/rate r = -0.308 vs
zone r = -0.889; Part C r(crimes, population) = +0.935, top-threes disjoint,
7 of 20 counties move ≥3 places; case 5 spread 7.2%; U32 = 40.9 (4.7× pooled
8.72) from 9 cases; five most populous districts = 12.6% of land, 59.9% of
population; radar means 62.3 vs 62.0, areas 9,933 vs 9,433.

One discrepancy in the brief is documented in the Part A diagnosis: for
case 1, `s = pop_m**2` makes the **diameter** ratio 589 (the population ratio);
the **area** ratio is 589² = 346,921, since `s` is area in points². Likewise,
nine countries under 2.0M receive `s < 4` pt², of which three receive
`s < 1` pt².
