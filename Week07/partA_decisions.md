# Part A - decisions table

One row per decision. Repair = true value stated with a reason; drop/exclude = value cannot be stated or row does not belong; missing = code or unfiled, never zero.

| # | What | How detected | Rule applied | Rows affected |
|---|---|---|---|---|
| 1 | District codes filed as 'd13' and 'D 20' | Join to regions.geojson matched only 22/24; the two misses differ only by case/whitespace from D13/D20 | Repair: strip whitespace and upper-case the key (true value is unambiguous; name and coordinates agree) | 2 |
| 2 | Extra register row D00 'Qilabad Capital Territory' | 25 rows for 24 GeoJSON districts; D00 has no boundary, sits inside D17 Qilabad, and keeping it gives population 60,747,000 | Drop: accurate but not one of the 24 districts; including it double-counts D17's people and boardings | 1 |
| 3 | boardings_annual in thousands for D05, D15, D23 | 3 districts read as under 1 boarding per resident per year while the other 21 read 4.7-30.7; values are ~1/1000 of plausible | Repair: multiply by 1,000 (unit error; repaired rates fall inside the range of the other 21 and the total then reconciles with routes.csv to within 700) | 3 |
| 4 | fare_concession_pct as a fraction (0.327) not a percent (32.7) | 4 rows lie in 0.33-0.43 while the other 20 lie in 20.9-42.6 | Repair: multiply the 4 fraction rows by 100 | 4 |
| 5 | road_km = -1 operator code (D06, D16) | Negative road length is impossible; dictionary: a code is not a value | Set to missing (NaN), keep the district; 22/24 usable. Not zero | 2 |
| 6 | Mode labels 'brt' (2) and 'Bus Rapid Transit' (1) beside 'BRT' | value_counts shows 6 mode labels for a 4-mode network | Repair: map both variants to 'BRT' (same vehicle type, typed differently) | 3 |
| 7 | punctuality_pct = 999 operator code (3 routes) | A percentage above 100 cannot occur; dictionary: code, not measurement | Set to missing, keep the route; 33/36 usable, range 62.9-98.8. Never average 999 into a mean | 3 |
| 8 | cost_recovery_pct = 0 operator code (2 routes) | Exactly 0% recovery while carrying millions of boardings is a code for 'not filed', not a measurement | Set to missing, keep the route; 34/36 usable | 2 |
| 9 | districts_served is a list, not a category (28/36 routes multi-district) | dashlib.overlap_factor() on boardings_annual | No repair - structure, not error. Rule: never sum route boardings by district (that credits 2,704,739,571 = 3.096x the network); district boardings come from the register only | 28 |
| 10 | 385 dates filed DD/MM/YYYY among ISO dates | Two string patterns; 230 slash rows have first field >12 so they cannot be month-first; day-first parses all 385 | Repair: parse each format explicitly (ISO as %Y-%m-%d, slash as %d/%m/%Y). Never a single guessed format | 385 |
| 11 | 30 exact re-submitted rows (Bus, May 2026) | Duplicate (date, mode) keys with identical values once dates are parsed - invisible before parsing because the copies mix formats | Drop the 30 duplicate copies, keep one of each day. Left in, Bus May 2026 boardings exactly double (2.00x) | 30 |
| 12 | 7 rows with trips_on_time > trips_operated | Punctuality above 100% cannot happen; excess is 3-21 departures | Set trips_on_time to missing and flag punctuality_usable=False; keep the row and its boardings (boardings are not impossible). Dropping whole rows would break the 12-month boardings total; capping would invent on-time departures | 7 |
| 13 | 63 mode-days never filed, incl. Metro 2026-02-09 to 2026-02-22 (14 days) | Reindexed onto the full 548x4 calendar; gaps are absent rows, not zeros | Keep gaps as missing: no zero-fill, no line drawn through them as data, monthly boardings reported per filed day with n filed shown | 63 |
| 14 | Partial final period: Bus/Ferry stop after 2026-09-21 | Only 18/36 slots filed from 2026-09-22; September 2026 is not a complete month for two modes | Exclude Sep 2026 from every comparison; complete-month window is 2025-04 to 2026-08. Flagged in clean file, not deleted | 18 |
| 15 | 'All tickets' rows are published totals filed among the parts | drilldown_check: summing every row gives exactly 200.0%; parts (Single/Daily/Monthly) match the totals exactly every month/mode | Exclude the 72 total rows from the clean parts file; keep them only as the reconciliation check above. Clean file = 216 part rows | 72 |

Reconciliation notes (findings, not smoothed over):
- Register boardings 873,564,130 vs route boardings 873,564,820: difference 690 boardings (0.00008%).
- Daily returns account for 845,531,940 boardings in the 12 months to 2026-08-31, 96.8% of the register; the missing share is the 63 unfiled mode-days.
- Boardings/journeys = 1.305: about 1,300 boardings per 1,000 journeys (transfers). The two units never share an axis in Parts B-D.
- September 2026 is excluded from comparisons (Bus/Ferry stopped filing after 2026-09-21); complete months are 2025-04 to 2026-08.
