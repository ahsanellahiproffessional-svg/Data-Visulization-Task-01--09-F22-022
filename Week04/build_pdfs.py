"""Build partA_diagnosis.pdf, partC_answers.pdf and partE_justification.pdf
(one page) from the figures/outputs produced by the Part A-D scripts.
Requires reportlab (in addition to the brief's listed packages).
All numbers are from synthetic course data for CDB601220.
"""
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                Table, TableStyle, PageBreak, KeepTogether)
from reportlab.lib import colors

ROOT = Path(__file__).resolve().parent
TITLE = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=15, leading=18)
H = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=11.5, leading=14,
                   spaceBefore=8, spaceAfter=3)
B = ParagraphStyle("b", fontName="Helvetica", fontSize=9.5, leading=13,
                   alignment=TA_LEFT, spaceAfter=4)
SMALL = ParagraphStyle("s", parent=B, fontSize=8.5, leading=11.5)

CASES = [
 ("Case 1 — “Orders peak in Q1 and collapse every year”",
  "The chart invites the reader to see a repeating annual cycle: a climb, a collapse of 958, another climb, a collapse of 978.",
  "Decoy ruled out: a real seasonal/Q1 effect. In calendar order there is no fall at all — orders rise in every one of the 24 months, so no quarter peaks and nothing collapses.",
  "Mechanism: the month column is text in YYYY-M form with no zero padding, and it was sorted as text. Lexicographic order puts 2024-1, 2024-10, 2024-11, 2024-12 before 2024-2, so October–December are plotted in February's place and the line then 'collapses' by 958 back to February (4,301). The same misplacement repeats in 2025 (drop of 978). The cycle is the sort order, not the business.",
  "Redesign: parse to a real month (format %Y-%m), sort chronologically. Orders climb monotonically from 4,200 (Jan 2024) to 6,405 (Dec 2025), +52.5%."),
 ("Case 2 — “Sales grew steadily, 22%, across the quarter”",
  "The chart invites the reader to see smooth, steady growth from 207 to 253 (+22%) with a rising trend line.",
  "Decoy ruled out: ordinary day-to-day noise around a trend, or a weekend pattern. Weekday means are all similar, and the residuals are not noise around a line — January averages about 196 and March about 252, with a level shift between them.",
  "Mechanism: the x-axis is row number, not date. The file has 69 rows spanning 90 calendar days: the shop was closed 3–23 February (21 consecutive missing days), and plotting by row deletes that gap, compressing a three-week closure to zero width and turning a step into a slope. The fitted slope is 1.23 PKR k per row but only 0.90 per calendar day, and neither describes a flat–closed–flat series.",
  "Redesign: plot against the calendar, reindexed so the closure breaks the line and is shaded. The honest story is a step up after reopening, not steady growth — and what changed during the closure is the question to ask."),
 ("Case 3 — “Peak load jumped 43% overnight on 1 July”",
  "The chart invites the reader to see load stepping up by 43% on 1 July (June daily mean about 8,800; July about 12,500).",
  "Decoy ruled out: a real traffic surge. Bytes served per recorded hour actually fall by about 2.3% from June to July, and mean concurrent users fall from about 536 to 523.",
  "Mechanism: concurrent_users is a level (users at an instant), and it was resampled with sum(). A daily sum of a level equals mean level × hours recorded. June recorded only 16.4 hours/day on average; July recorded 24.0. The 43% step is almost exactly the recording-coverage ratio, not load. Summing a level manufactures a jump whenever coverage changes.",
  "Redesign: daily mean of the level (top), with hours recorded per day underneath so coverage is visible. The level is flat to slightly down; the collector, not the load, changed on 1 July."),
 ("Case 4 — “The new checkout flow started working on 7 September”",
  "The chart invites the reader to date the improvement to 7 September, where the 31-day trailing mean bottoms out.",
  "Decoy ruled out: that a shorter/different window would move the turn only by noise. The same 31-day window, centred, turns on 23 August, and a 7-day centred mean on the raw data bottoms on 26 August — both well before 7 September.",
  "Mechanism: a trailing mean at date t averages t−30…t, so its turning point arrives about half a window late: 15 days here (23 August → 7 September). The analyst read an intervention date off a statistic that is structurally delayed; the checkout flow, if it did anything, did it in late August.",
  "Redesign: raw series in grey with the 31-day centred mean for retrospective dating, the trailing mean dashed beside it, and both turns marked so the 15-day lag is explicit. A live dashboard must use the trailing version and caption the delay (Part B.4)."),
 ("Case 5 — “Revenue has fallen for six straight months”",
  "The chart invites the reader to see a business in decline: 158.8 down to 92.2 PKR m (−41.9%) from May to November 2025.",
  "Decoys ruled out: the axis is not truncated (it starts at zero, per the recipe), and the sample is not too small — the file holds 36 complete months; only 7 were plotted.",
  "Mechanism: the window starts at the seasonal peak. Revenue peaks every May–June and troughs every November, so May→November falls in all three years (131.1→75.5 in 2023; 147.5→84.4 in 2024). Meanwhile annual totals rise: 1,254.7 → 1,361.9 → 1,496.3 PKR m. The 'decline' is the seasonal cycle framed as a trend (Part B.5).",
  "Redesign: all 36 months with the published window highlighted. The same fall repeats yearly on a rising business; like-for-like months (May 131.1→158.8; November 75.5→92.2) are up."),
 ("Case 6 — “Orders collapsed in October”",
  "The chart invites the reader to see October orders collapsing to 4,041, 37% of September's 10,805.",
  "Decoy ruled out: a real demand drop. Orders per day in October average 367.4, higher than September's 360.2, and 1–11 October (4,041) beats 1–11 September (3,975).",
  "Mechanism: October is an incomplete final period — the extract ends on 11 October, so its monthly sum covers 11 days against September's 30. Comparing a partial-period total with complete-period totals manufactures a collapse of roughly the missing fraction.",
  "Redesign: mean orders per day within each month, with October hatched and labelled as 11 days. October is the strongest month per day. (Equivalently: plot complete months only and report the partial month separately.)"),
 ("Case 7 — “Product D has been erratic since mid-2024”",
  "The stacked area invites the reader to blame the top band, D, whose upper edge jumps around (total envelope about 548–709).",
  "Decoy ruled out: D's own volatility. D is the steadiest product in the file: coefficient of variation 3.5%, range 94.0–106.3, SD of monthly change 1.97 PKR m.",
  "Mechanism: in a stacked area only the bottom band has a flat baseline; every band above inherits the movement of all bands below it. Product B is genuinely volatile (CV 23.4%, range 83.9–250.6, SD of monthly change 45.8), and its swings leak upward through C into D's moving baseline. The top edge's SD of monthly change is 47.3 — about 24× D's own. D looks erratic because it is drawn on B's weather.",
  "Redesign: unstack into four small multiples on a shared scale. B carries the volatility; D is nearly flat. The stack is legal (parts are exclusive and exhaustive) but only answers 'total and rough composition', never 'how is D doing?'"),
 ("Case 8 — “Paid search drives 43% of our customers”",
  "The pie invites the reader to treat search 42.6%, social 32.3%, email 27.5% and direct 28.6% as shares of one whole.",
  "Decoy ruled out: rounding. The four percentages sum to 131.0% — 31 points of excess is not rounding, and a pie silently rescales them to 100%, shrinking every slice.",
  "Mechanism: the parts are not exclusive. Each customer can carry several touch flags: 1,105 of 4,000 customers (27.6%) were touched by two or more channels, so they are counted two or more times. 'Touched by search' is a reach rate, not a share of customers 'driven' by search, and no pie, stacked bar or treemap of non-exclusive parts is legal (slide 32, Part C.1).",
  "Redesign: sorted bars of '% of customers touched' per channel, labelled as overlapping rates summing to 131.0%. Attribution ('drives') would need an attribution model, not a count of flags."),
 ("Case 9 — “Premium is now 38% of revenue — a record”",
  "The share line invites the reader to celebrate premium strength: 24.0% rising to a record 38.0%.",
  "Decoy ruled out: premium growth. Premium revenue falls slightly, 240 → 228 PKR m (−5%), over the eight quarters; it never rises above its starting level.",
  "Mechanism: a rising share of a falling total. Total revenue falls 1,000 → 600 PKR m (−40%) because 'other' revenue collapses 760 → 372 (−51%). The share rises because the denominator shrinks faster than the numerator. The chart is arithmetically correct and incomplete: a share without its denominator cannot distinguish strength from shrinkage.",
  "Redesign: the share beside stacked absolute premium/other revenue per quarter (no dual axis). Premium is flat-to-down; the story is the collapse of the rest of the business."),
]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#5B6573"))
    canvas.drawString(15*mm, 10*mm,
        "Ahsan Ellahi (F22-022) — Week 4. Synthetic course data (CDB601220); "
        "no number describes a real business.")
    canvas.drawRightString(A4[0]-15*mm, 10*mm, f"Page {doc.page}")
    canvas.restoreState()


def part_a():
    doc = SimpleDocTemplate(str(ROOT/"partA_diagnosis.pdf"), pagesize=A4,
                            leftMargin=15*mm, rightMargin=15*mm,
                            topMargin=14*mm, bottomMargin=14*mm,
                            title="Week 4 Part A diagnosis")
    story = [Paragraph("Part A — Nine charts rebuilt, then taken apart", TITLE),
             Paragraph("Each case: the published rebuild (left) and the honest redesign "
                       "(right), both plotted by partA_charts.py, which asserts every "
                       "self-check number in the brief. Diagnosis follows the brief's "
                       "order: conclusion, decoy ruled out, mechanism with the number "
                       "that proves it, redesign.", B)]
    for i, (title, concl, decoy, mech, redesign) in enumerate(CASES, 1):
        imgs = Table([[Image(str(ROOT/f"partA_figures/case{i:02d}_rebuild.png"),
                             width=88*mm, height=46*mm),
                       Image(str(ROOT/f"partA_figures/case{i:02d}_redesign.png"),
                             width=88*mm, height=46*mm)]],
                     colWidths=[90*mm, 90*mm])
        imgs.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                  ("LEFTPADDING", (0, 0), (-1, -1), 1),
                                  ("RIGHTPADDING", (0, 0), (-1, -1), 1)]))
        block = [Paragraph(title, H), imgs,
                 Paragraph(f"<b>Conclusion invited.</b> {concl}", B),
                 Paragraph(f"<b>{decoy.split(':')[0]}:</b>{':'.join(decoy.split(':')[1:])}", B),
                 Paragraph(f"<b>Mechanism.</b> {mech.removeprefix('Mechanism: ')}", B),
                 Paragraph(f"<b>Redesign.</b> {redesign.removeprefix('Redesign: ')}", B)]
        story.append(KeepTogether(block))
        if i < 9:
            story.append(PageBreak())
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def part_c():
    doc = SimpleDocTemplate(str(ROOT/"partC_answers.pdf"), pagesize=A4,
                            leftMargin=15*mm, rightMargin=15*mm,
                            topMargin=14*mm, bottomMargin=14*mm,
                            title="Week 4 Part C answers")
    story = [Paragraph("Part C — Part-to-whole legality and the ranking instrument", TITLE),
             Paragraph("<b>C1. Legality (slide-32 tests, run in partC_shares.py).</b> "
                       "(a) case08 touch flags: not exclusive (shares sum to 131.0%; "
                       "1,105/4,000 customers touched by 2+ channels), so no pie, stacked "
                       "bar or treemap; sorted bars of '% touched' only. "
                       "(b) shares_eight: exclusive, meaningful whole, sums to exactly "
                       "100.0% — a pie is legal but weak for ranking, because angle ranks "
                       "below length/position (Week 2); bars by default, treemap only "
                       "beside bars with values printed. "
                       "(c) Premium vs other, 2025Q4 (38.0% / 62.0% of PKR 600m): "
                       "exclusive with a meaningful whole, but share alone is not the "
                       "question — it rose as the denominator collapsed — so a lone pie "
                       "is legal arithmetic and the wrong chart; show absolutes beside it.", B),
             Paragraph("<b>C2–C3. Reader experiment: run on 2026-12-31.</b> "
                       "One real reader (recorded as \u201creader 1\u201d) completed both "
                       "stimuli unaided through an in-chat widget: pie first, then "
                       "sorted bars, no values shown, true order not revealed between "
                       "stimuli, first complete answer recorded, each stimulus timed "
                       "from display to answer. Results (pie_ranking_results.csv): "
                       "pie \u2014 ABCDEFGH in 30.9 s, 5 letters wrong; sorted bars \u2014 "
                       "ABCDEFGH in 37.8 s, 5 letters wrong. True order: A B C H G D E F "
                       "(A 24.6%, B 18.4%, C 15.0%, H 13.1%, G 11.2%, D 9.2%, E 6.1%, "
                       "F 2.4%).", B),
             Paragraph("What this shows, honestly: the reader gave the alphabetical "
                       "order on both stimuli. The top three letters are correct only "
                       "because the file order happens to begin with the three largest "
                       "shares; every position from 4 to 8 is wrong, including F, the "
                       "smallest slice, which belongs last and was placed sixth. "
                       "The deck\u2019s prediction "
                       "(top two and bottom one right, middle C/H/G confused) is not "
                       "what happened: instead of confusing the middle, this reader "
                       "appears to have fallen back on the label order itself, on the "
                       "bars as much as on the pie, and took longer on the bars "
                       "(37.8 s vs 30.9 s). With n=1, an alphabetical response on both "
                       "stimuli, and an uncontrolled display, this session cannot "
                       "support any pie-vs-bars claim \u2014 it neither confirms the channel "
                       "ranking nor refutes it. What it does illustrate is a failure "
                       "mode the ranking literature assumes away: a reader who does "
                       "not decode the channel at all gets the same answer from a good "
                       "chart as from a weak one. The stimuli (partC_stimulus_pie.png "
                       "\u2014 file order, startangle=90, counterclock=False, no numbers; "
                       "partC_stimulus_bars.png \u2014 sorted horizontal bars) and the timed "
                       "runner in partC_shares.py "
                       "(<font face='Courier'>--run-reader</font>) are submitted so the "
                       "session can be repeated with more readers.", B),
             Paragraph("<b>C4. My rule.</b> I will draw a pie only when the parts are "
                       "exclusive, the whole is meaningful, there are at most four "
                       "slices, and the question is share-of-whole rather than ranking — "
                       "otherwise bars.", B),
             Spacer(1, 4*mm),
             Image(str(ROOT/"partC_stimulus_pie.png"), width=78*mm, height=78*mm),
             Image(str(ROOT/"partC_stimulus_bars.png"), width=120*mm, height=79*mm)]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def part_e():
    doc = SimpleDocTemplate(str(ROOT/"partE_justification.pdf"), pagesize=A4,
                            leftMargin=13*mm, rightMargin=13*mm,
                            topMargin=11*mm, bottomMargin=11*mm,
                            title="Week 4 Part E justification")
    s = ParagraphStyle("e", parent=B, fontSize=9.6, leading=13.2, spaceAfter=3)
    h = ParagraphStyle("eh", parent=H, fontSize=10.5, leading=12.5,
                       spaceBefore=5, spaceAfter=2)
    story = [
        Paragraph("Part E — Justification of the e-commerce review figure", TITLE),
        Paragraph("1 · What each panel answers (Week 2 channel rule in brackets)", h),
        Paragraph("<b>Panel 1</b> — Is traffic actually growing? Daily sessions (sum/day) in grey with a "
                  "7-day centred rolling mean in colour: position on a common scale, one pop-out, grey "
                  "for context. <b>Panel 2</b> — When in the week does demand arrive? Day-of-week × hour "
                  "heatmap of mean sessions/hour, sequential Blues (no midpoint, Week 3): position in a "
                  "grid plus ordered luminance. <b>Panel 3</b> — Where does the money sit? Treemap of "
                  "category → subcategory net revenue, one hue per parent, values printed because area "
                  "is the weakest channel. <b>Panel 4</b> — By how much does each subcategory lead? The "
                  "same eight as sorted horizontal bars with values: length/position, the strongest "
                  "channels. Panels 3 and 4 use identical numbers to answer different questions (W1).", s),
        Paragraph("2 · Every time decision, named and defended", h),
        Paragraph("Parse: the file mixes ISO timestamps (9,019 rows) with slash dates (3,651). Slash "
                  "dates are day-first — proved, not guessed: the first component reaches 31 (2,151 rows "
                  "&gt; 12) while the second never exceeds 12 — so each format is parsed separately; a "
                  "single mixed parse would silently move dates. Resolution: hourly in, daily out, "
                  "because leadership reviews daily and the weekly cycle is the signal. Aggregation: "
                  "sessions are a flow, so daily = sum (axis says so); never last(). Window: the window "
                  "was fixed at 7 days before plotting, because the cycle being removed is weekly "
                  "(Part B.1: 7 days removes 32.4% of raw variation; 28/91 remove only 35.7%/39.8% while "
                  "discarding 14/45 days at each end). The series is shown from its first recorded day; "
                  "no start date was selected. A 28-day version is in the appendix "
                  "(partD_appendix_28day.png) and does not change the direction. Centred, not trailing, "
                  "because this is a retrospective Monday review; a live dashboard would need the "
                  "trailing mean with its ~15-day turn lag captioned (Part B.4). Part B.5 is why this "
                  "matters: across 60 start/window combinations on this series, 32 slopes rise and 28 "
                  "fall, so an undeclared window could manufacture either story. Symmetry test: yes — "
                  "the 7-day weekly window and full span were fixed by the cycle argument, and I would "
                  "report the same figure if the trend were flat or falling. Aspect ratio: figure "
                  "14 × 9 in at 300 dpi; tslib.banked_figsize() for the panel-1 series at 6.5 in wide "
                  "gives 6.50 × 3.57 in (1.82:1), close to the panel as drawn.", s),
        Paragraph("3 · Every row removed, with rule and count", h),
        Paragraph("Sessions (12,670 rows in): 286 exact duplicate rows removed (same parsed instant and "
                  "measures, some written in the other date format — keeping them double-counts those "
                  "hours); 287 rows with sessions = −1 treated as a sentinel, set missing (a negative "
                  "count is not data; their orders/revenue were not used in this figure). Device labels "
                  "normalised for case/trailing space (6 spellings → Mobile/Desktop/Tablet); rows "
                  "sorted by parsed time. Hourly audit before resampling: 12,696 expected hours, 599 "
                  "without a valid session count (312 never recorded + 287 sentinel), including 13 "
                  "wholly missing days, which break the line rather than plotting as zero; 235 days "
                  "have fewer than 24 valid hours, so their daily sums are slight undercounts and are "
                  "not scaled up silently. September 2025 is a partial month (11 of 30 days): shaded "
                  "in panel 1, excluded from Part B, never compared as a month. Catalogue (345 SKUs): "
                  "1 duplicate SKU removed (SKU-0127/AUDI-04 listed under both Audio and Wearables with "
                  "identical measures; the Audio row kept) — without this, Wearables' share is out by "
                  "about 0.9 points; after it, all eight shares land within 0.24 points of "
                  "shares_eight.csv. Seven SKUs have negative net revenue totalling PKR −1.07m "
                  "(SKU-0058, 0233, 0242, 0272, 0299, 0335, 0344): kept in their subcategory totals "
                  "because returns are real money, never drawn as area; every subcategory total is "
                  "positive, and shares sum to 100% (asserted in code).", s),
        Paragraph("4 · Every level rolled up", h),
        Paragraph("Depth is cut at subcategory: 344 SKUs (after de-duplication) roll into 8 "
                  "subcategories under 4 categories; SKU level is not drawn. There is no 'Other' "
                  "bucket — all eight subcategories are shown, the smallest (Drones, PKR 41m, 2.4%) "
                  "being well above any roll-up threshold, so nothing is hidden. One hue per parent "
                  "category (Okabe–Ito via vizlib; the fourth hue, Lifestyle pink, carries direct "
                  "labels and printed values, as Week 3 requires).", s),
        Paragraph("Data are synthetic course data generated for CDB601220; no figure describes a "
                  "real business. Sources: Wilke ch. 10, 11, 13; Cleveland &amp; McGill (1984); "
                  "Cleveland (1993) on banking; Munzner ch. 9/12.", s),
    ]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    part_a(); print("partA_diagnosis.pdf")
    part_c(); print("partC_answers.pdf")
    part_e(); print("partE_justification.pdf")
