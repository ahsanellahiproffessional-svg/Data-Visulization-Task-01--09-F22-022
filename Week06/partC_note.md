# Week 6, Task C — note for the board figure

**Reader:** the National Grid Authority board, splitting next year's
reliability budget across 24 districts.

**Message in one sentence:** Supply is least reliable per household in
Lashkar (D12, 50.9 interruptions per 1,000 households), Kotla (D11, 50.8)
and Mehrabad (D13, 50.3) — all well above the national pooled rate of 43.7 —
so the budget should go there first, not to the largest cities.

## Parameters, each with a reason

- **Denominator: interruptions per 1,000 households** (billed domestic
  connections), named in words in the legend, the bar axis and the title.
  The board asked where service is worst, and a household is the unit that
  experiences an interruption. Raw counts correlate +0.991 with households,
  so a count map is a population map in disguise; the rate's correlation
  with households is only +0.175, which is what makes it a reliability
  measure rather than a size measure.
- **Class breaks: 5 Jenks natural breaks**, printed in the legend. Jenks
  minimises within-class variance, so districts sharing a shade genuinely
  resemble each other; quantile breaks would force five equal groups and
  invent a gradient, and equal intervals would waste classes on the empty
  top of the range.
- **Projection: equal-area** (geolib's Lambert cylindrical equal-area), so a
  square centimetre of ink is the same number of square kilometres
  everywhere. This matters because the 5 most populous districts hold 59.9%
  of the people on 12.6% of the land: even an honest choropleth gives those
  people about a twelfth of the ink, which is why the same rates are drawn
  again as sorted bars beside the map, where every district gets one row.
- **Colour: one sequential hue (Blues), light to dark** with the rate; no
  rainbow for a quantity. The three worst districts are highlighted in the
  bar panel and labelled with their rates; every district carries its code
  on the map so the two panels cross-reference.
- **No district suppressed or merged.** The smallest denominator is 76,721
  households (D14), so no rate is a small-number artefact; a Poisson funnel
  check against the pooled rate puts the top three far outside the 95%
  limits, and suppressing any district from a budget figure would need a
  stronger reason than noise. District D21's households were repaired in
  Task A (182,000, not 182); without that repair its rate would have been
  a meaningless 47,907 per 1,000 households and it would have topped the
  figure on a typing error.

## The counterfactual: the raw-count figure

The same figure drawn in raw interruption counts would have pointed at
**D17 Qilabad (63,237 interruptions), D13 Mehrabad (55,879) and D24 Zhobara
(43,710)** — the three largest household bases, in size order. Only **one**
district, D13, is on both lists. D13 earns its place on both not because
of how many people live there but because of what it earns: at USD 2,600
per head it is joint-poorest in the federation, its rate (50.3 per 1,000
households) is the third worst, and that genuinely bad service, multiplied
by a large household base, produces a large count. Across all 24 districts
the rate falls as income rises (r = -0.71), so the worst service and the
least ability to pay for alternatives sit in the same places.

Ethically, the count version would have sent the money to Qilabad and
Zhobara, whose rates (40.4 and 42.5 per 1,000 households) are already
*below* the national pooled rate, and taken it away from Lashkar and Kotla,
where a household is interrupted about a quarter more often than in
Qilabad. A count map of outages names the largest city every time, exactly
as a count map of disease or crime would; normalising by households is
what turns this from a map of where people live into a map of where the
service fails them.
