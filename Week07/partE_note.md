# Part E - note

**Message in one sentence:** Punctuality did not improve - every mode got
worse between Q2 2025 and Q2 2026 (network 78.87% to 80.60% is a mix effect,
within -1.10 pts, mix +2.82 pts) - so the board should fund reliability and
place the next corridor by boardings per 1,000 residents, not by raw counts.
**Reader:** the Authority board (Secretary, finance director, journalist),
in that reading order, top-left panel first.

**Parameters, each with a reason.** Window: Q2 2025 vs Q2 2026 complete
quarters for punctuality and Apr 2025-Aug 2026 complete months elsewhere,
because Sep 2026 is partial (Bus/Ferry stopped filing after 21 Sep 2026) and
a partial period must not carry the weight of a complete one. Unit:
boardings in the daily/register panels and journeys in the fare panel,
labelled in words every time, because 1,000 journeys produce about 1,300
boardings (ratio 1.305) and the two must never share an axis. Denominator:
punctuality is summed on-time / summed operated departures (never a mean of
daily percentages); the map denominator is district population, named in the
legend. Aggregation: monthly boardings per filed day, so 63 unfiled
mode-days are missing rather than zero. Breaks/projection: Jenks natural
breaks, 5 classes (4,683-30,655 boardings per 1,000 residents), equal-area
projection, sequential Blues - lightness is the rate, hue is mode everywhere
else (channel plan and CVD report in `partA_audit.txt`; four distinct mode
colours plus marker shapes and direct labels). Fare box: journeys +12.1%
and revenue +26.9% (Apr 2025 to Aug 2026) because the mix shifted to Metro
(27.8% to 49.4% of journeys; 49.2 PKR/journey vs Bus 26.1), lifting mean
fare 36.5 to 41.3 PKR - within-mode fares barely moved, so it is mix, not a
fare rise.

**Counterfactual and ethics clause.** The raw-count version of the map would
be a population map: r(boardings, population) = +0.945, against
r(boardings per 1,000 residents, population) = +0.249. By count the top
three districts are D17 Qilabad, D09 Ilyaspur and D13 Mehrabad; by rate they
are D12 Lashkar (30,655 per 1,000), D21 Ushkan (28,101) and D09 Ilyaspur
(25,546) - only Ilyaspur is on both lists, because it is both large and
genuinely intensively served. The count map would send the corridor to
Qilabad and Mehrabad, the two largest districts, and take it away from
Lashkar and Ushkan, where residents already board most per head; the five
most populous districts hold 59.9% of the people on 12.6% of the land, so a
count map mostly redraws where people live. No district was suppressed or
merged: the smallest population is 468,000, so every district rate rests on
a large denominator and none is small-number unstable; the rule was
"publish all 24, flag none", count suppressed = 0.
