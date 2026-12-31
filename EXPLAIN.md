# The two gain functions, in plain words

Both functions answer one question: if we target only the top part of a ranking, how many extra visits does targeting cause per 1,000 people targeted? Targeted means assigned to the ad. Only 3.6% of treated users were exposed to one (notebook 01). They live in `src/evaluate.py`. Claude wrote them; Min decided what they compute (PLAN.md).

## The shared first step: pick the top group
1. Shuffle everyone with a fixed seed (2026).
2. Sort by score, highest first, with a sort that leaves equal scores in their shuffled order. That is the tie rule: people with the same score are ordered at random, the same way on every run.
3. Keep the first k people, where k = round(fraction × n). With 10 people and a fraction of 0.3, k = 3.

## `simple_gain`
Inside the top group, take the visit rate of the treated people, subtract the visit rate of the control people, and multiply by 1,000. It raises an error if the top group has no treated or no control person, because one of the rates would not exist.

## `adjusted_gain`
Each person already has an adjusted value (from `src/adjust.py`): an estimate of what the ad did for that person, corrected for the features f0 to f11. One person's value is noisy and can be negative or above 1; only averages mean something. The function takes the mean adjusted value in the top group and multiplies by 1,000.

## Why the adjusted measure is needed
The simple difference is fair only if treated and control people in the group are alike. In this data they are not quite: the features differ between the two arms by more than chance, and correcting for them moved the visit effect by 27.5% (notebook 02). So part of the simple difference is the arms being different people, not the ad. The adjusted values remove the part that f0 to f11 can explain. Over everyone, the simple measure reads higher than the adjusted one (on validation, 10.4 against 7.7 extra visits per 1,000).

## Worked example: 10 people, top 30%
| Person | Score | Treated | Visited | Adjusted value |
|---|---|---|---|---|
| A | 0.90 | yes | yes | 0.9 |
| B | 0.80 | yes | no | −0.3 |
| C | 0.70 | no | no | 1.2 |
| D | 0.60 | yes | yes | 0.8 |
| E to J | 0.50 and below | | | |

k = round(0.3 × 10) = 3, so the top group is A, B and C.
- **Simple:** treated are A and B, 1 visit in 2, rate 0.5. Control is C, 0 visits in 1, rate 0. Gain = (0.5 − 0) × 1,000 = **500**.
- **Adjusted:** (0.9 − 0.3 + 1.2) / 3 = 0.6. Gain = 0.6 × 1,000 = **600**.

If C and D had the same score, the seeded shuffle would decide which of them takes third place. With D in place of C, the simple gain could not be computed, because the group would have no control person.

## How to read the main result
The main result is D: the adjusted gain of the uplift ranking minus that of the likelihood-to-visit ranking, both at the top 30%. D = +2 would mean that targeting by uplift brings 2 more extra visits per 1,000 people targeted than targeting by likelihood.

The 95% interval comes from redoing the whole calculation on 1,000 resampled copies of the data and taking the middle 95% of the answers. The rule is fixed in advance: uplift wins only if the whole interval is above 0.

**Final result, test set (run once, 2026-12-31):** D = −1.49, 95% interval −2.42 to −0.62. The T-learner found 22.0 extra visits per 1,000 in its top 30% and the likelihood ranking 23.5. The whole interval is below 0, so **uplift did not win**. Validation had said the same (D = −1.30, −2.10 to −0.32).

Secondary results on the test set, reported and not claimed as the main result (they were chosen after seeing validation):
- At the top 10% both uplift models are ahead of likelihood: T-learner +4.38 (+1.23 to +7.58), DR-learner +6.11 (+2.93 to +9.54).
- At the top 30% the DR-learner is slightly behind: −0.50 (−1.01 to −0.00). This result and the one at 50% are fragile. The upper end at 30% is −0.003, and at 50% more than half of the people share one DR-learner score at the cut-off, so the result depends on the random tie-break.
- Share of all extra visits captured in the top 10%, 30% and 50%: T-learner 76%, 89%, 92%; DR-learner 78%, 93%, 96%; likelihood 70%, 95%, 98%; random order 9%, 29%, 51%.
- Conversions, also shown: the lead at the top 10% does not appear. T-learner minus likelihood −0.72 (−1.47 to +0.10), DR-learner +0.04 (−0.78 to +0.86) extra conversions per 1,000.

What goes wrong (notebook 07, validation): the T-learner is ahead of the likelihood ranking in its top tenth, but it gives negative scores to many likely visitors whom the ad does help, so it reaches them last. Most extra visits come from likely visitors, so ranking by likelihood catches up by the top 30%. The likely cause, not a proven one, is noise in the T-learner's score together with the small control group (15% of users).

Two cautions. The numbers are on Criteo's sampled data, so they compare rankings and are not real ad performance. The interval holds the models and adjusted values fixed, so it leaves out their own noise.
