# First independent review

Reviewed 2026-12-31 at commit 872167d. No project file was edited, no ranking model was retrained and nothing was pushed. Part 7 was added later the same day and fits new adjustment models, inside the test set only. My scripts and recomputed tables are in `review/`.

Note on this public copy: the commit hashes are this repository's. The original named two working files, the project log and the assistant's instruction file, which are not included here. Nothing else in the review was changed.

## Verdict
The main result holds: on the test set D = −1.49 (95% interval −2.42 to −0.62), so by the plan's rule uplift did not win. Every saved number reproduces, the result also holds with adjusted values I computed independently (part 7), and I found no leak between train, validation and test. The problems are in wording, one setting that did not do what the plan says, and the citation.

## Problems, ranked by severity

No problem found changes the main result.

### Medium
1. **The README's headline claims more for the top 10% than the plan allows.** "Both uplift models beat the likelihood ranking" opens the Answer with no caveat. PLAN.md lists the top 10% under "no win or loss is claimed", and promoted it to a secondary result only after validation was seen. The Limits section says only the 30% comparison was planned, but far from the claim. The chart title "beat the likelihood ranking only in the top 10%" also goes too far: only 10%, 30% and 50% were measured, so the crossover point is unknown.
   *Fix:* put the planned 30% result first, call the 10% result secondary and chosen after validation, and name the three cut-offs in the title.
2. **The early-stopping slice is 16.7% of train, not 10%.** `pd.util.hash_pandas_object` ignores `hash_key` for numeric columns, so the split, early-stopping and fold "keys" all give the same hash (checked on all rows). The slice is hash buckets 0 to 999 of train's 6,000, which is one sixth. PLAN.md, `src/models.py` and notebooks 03 and 05 say 10%. Notebook 03's own row counts show the gap (209,492 of 1,257,845 control rows). The comment in `src/adjust.py` that the fold key is independent of the split's is also wrong.
   *Effect:* a departure from the plan, not a leak. The slice lies wholly inside train, applies to all four ranking models, and the AIPW folds are still even (about 20% each). How the scores would differ with a true 10% slice is unknown.
   *Fix:* document it. Do not refit.
3. **EXPLAIN.md: "the T-learner is best at picking the clearest cases" is wrong.** The DR-learner has the higher top-10% gain on validation (63.1 against 58.9) and test (57.8 against 56.0). My interval for DR minus T at 10% is +1.36 to +6.61 on validation and −0.73 to +4.36 on test.
   *Fix:* "better than the likelihood ranking at picking the clearest cases".
4. **EXPLAIN.md describes the effect as "per 1,000 people shown" ads.** Treatment means assigned to be targeted. Only 3.6% of treated users were exposed to an ad (notebook 01). The gains are per 1,000 people targeted, as the README table says.
5. **The README leaves out conversions, where the 10% advantage does not appear.** Test, adjusted, minus likelihood:

   | Targeted | T-learner | DR-learner |
   |---|---|---|
   | Top 10% | −0.72 (−1.47 to +0.10) | +0.04 (−0.78 to +0.86) |
   | Top 30% | −0.42 (−0.64 to −0.20) | −0.10 (−0.25 to +0.07) |

   The models were trained on visits, so this does not contradict the result, but a reader deciding whom to target needs it.

### Low
6. **"Before any model was trained" is too strong** (README, PLAN.md). Notebook 02 had already fitted LightGBM treatment and outcome models on train and validation, about 20 minutes before the plan was committed. True wording: before any *ranking* model was trained or any ranking result was seen.
7. **Test rows were read before the final run.** Notebook 01's simple effects and exposure tables use all rows, and so does notebook 02's balance table, although notebook 02 says "The test set is not touched here". No ranking was involved, and the stop-rule numbers exclude test. "The test set was run once" should say that this means the ranking evaluation.
8. **The cited paper describes an older release.** See "Citation and license".
9. **The DR-learner results at 30% and 50% are fragile.** At 30% the interval's upper end is −0.0026, shown as "−0.00". On test, 57% of people share one DR score at the 50% cut-off, so that result depends on the random tie-break. Across 20 tie seeds the 50% estimate runs from −0.31 to −0.21, and the 30% estimate from −0.60 to −0.43. "Slightly behind" is fair at 30%. The ties should be mentioned.
10. **The rebuild cannot show that it reproduced the published result.** See "Rebuild script".

## 1. Recomputed tables
`review/recompute.py` uses nothing from `src/`.

- **Same seeds, my own code:** all 84 rows of each table match, for estimates, both interval ends and the share of resamples above 0. The largest difference is about 3e-16.
- **Different method:** fresh bootstrap seeds, with tied scores at the cut-off shared proportionally instead of broken at random. All conclusions are the same.

Adjusted extra visits per 1,000, minus likelihood:

| Set | Comparison | Saved, and reproduced | Different method |
|---|---|---|---|
| Test | **T-learner, 30% (main)** | −1.49 (−2.42 to −0.62) | −1.49 (−2.34 to −0.63) |
| Test | T-learner, 10% | +4.38 (+1.23 to +7.58) | +4.38 (+1.03 to +7.38) |
| Test | DR-learner, 10% | +6.11 (+2.93 to +9.54) | +6.21 (+2.81 to +9.29) |
| Test | DR-learner, 30% | −0.50 (−1.01 to −0.00) | −0.51 (−0.98 to −0.04) |
| Validation | **T-learner, 30% (main)** | −1.30 (−2.10 to −0.32) | −1.30 (−2.20 to −0.43) |
| Validation | T-learner, 10% | +3.80 (+0.55 to +7.29) | +3.80 (+0.85 to +7.08) |
| Validation | DR-learner, 10% | +7.98 (+4.78 to +11.46) | +7.88 (+4.54 to +11.16) |
| Validation | DR-learner, 30% | −0.32 (−0.76 to +0.25) | −0.24 (−0.73 to +0.22) |

The saved scores equal the frozen model files' predictions exactly, and the saved labels match the raw data. The tables above use the project's saved AIPW values. Part 7 replaces them with independent ones.

## 2. Order of work and the freeze
Local time, 2026-12-30 and 31.

| Event | Time |
|---|---|
| PLAN.md committed (d091dcc) | 19:24:03 |
| Notebook 03 starts; ranking models fitted from 19:26:47 | 19:26:41 |
| Amendment committed (6ffe1c4) | 23:27:09 |
| Notebook 05 starts; DR-learner fitted from 23:27:38 | 23:27:32 |
| Tag `test-freeze` (942dc46) | 01:04:31 |
| Test notebook starts | 01:04:44 |

- The plan came before the ranking models, and the amendment before the DR-learner. The amendment left the main measure and decision rule unchanged.
- Nothing changed after the tag in `src/`, `tests/`, PLAN.md, `uv.lock`, the validation results or the model checksums. The four model files match those checksums.
- Notebook 08 had no outputs at the tag, and its code is unchanged since. It matches notebook 06 apart from the set name and a final check cell. Notebooks 05 and 07 changed in text only.
- `src/adjust.py` and `src/models.py` had small edits just after the plan commit (an extra output column and a LightGBM argument name). Neither changes the method, and the project's working log mentions them.
- **Limit of this check:** these are local clocks and local history, with no outside timestamp. They fit a single test run but cannot prove there was no other.

## 3. Leaks
None found.

- No group of identical feature rows (12,353,333 groups, compared by value) is in more than one part, or in more than one AIPW fold.
- The models use only f0 to f11. Their row counts equal train minus the early-stopping slice.
- About 69% of rows in both validation and test match a train row when features are rounded to 3 decimals. The data has no user ID, so whether any are the same person cannot be checked. The rate is the same in both sets.
- Visit rate and treated share are nearly equal across the three parts.

## 4. README.md and EXPLAIN.md
**Matched:** every number in the README table and text; EXPLAIN.md's final and validation results, all 12 capture shares, the 27.5% shift, 10.4 against 7.7, the 15% control share and the worked example.

**Supported:** "negative scores to many likely visitors whom the ad helps". The source is validation, which the README does not say, but it holds on test too: 6.2% of people have a negative score and are in the likelihood top 30%, with an uplift of +7.4 per 1,000 (roughly ±4.0). "Likely cause, which was not tested" is worded fairly.

**Stronger than the evidence:** problems 1, 3, 4, 6 and 7.

## 5. Citation and license
- **Citation:** authors, title, year and workshop match the [dataset page](https://huggingface.co/datasets/criteo/criteo-uplift), the [2018 paper](https://lig-aptikal.imag.fr/~amini/Publis/large-scale-benchmark.pdf) and [HAL](https://hal.archives-ouvertes.fr/hal-02515860/). It is the citation the page asks for.
- **Gap:** the 2018 paper describes a 25-million-row release. The 13,979,592-row version, its rebalancing and its label sampling are described in [Diemert et al. 2021](https://arxiv.org/abs/2111.10106), which notebook 02 quotes and the README does not cite. Cite both.
- **License:** the dataset page says CC BY-NC-SA 4.0, as the README does. The 2021 paper's datasheet says CC BY-SA 4.0, without the non-commercial term. Keeping the page's stricter license is the safe choice.
- **File:** the local raw file's SHA-256 and the pinned revision match the dataset page.

## 6. Rebuild script
**Probably works from a clean copy, but not proven.** In a fresh clone with only the raw file, `--check` passed (environment, checksum, step list) and so did all 37 tests. Reading the steps, each one's inputs are made by an earlier step. I did not run it in full, because that retrains the models.

- It needs `uv`, internet access for packages, and `libomp` on macOS. The raw file must be downloaded by hand into `data/raw/`.
- It overwrites the committed results, notebook outputs, figures and model checksums. Notebooks 06 and 08 then check the new models against the new checksums, so the check always passes. Nothing compares the rebuild with the published numbers. Small differences are possible on another machine.
- "A few hours" is fair: the saved run times add up to about 4.
- A message in the script says the raw checksum is in PLAN.md's source. It was in a working file that is not in this repository.

## 7. Independent adjusted values on the test set
`review/aipw_check.py` computes new AIPW visit values without `src/adjust.py`. The ranking scores are the saved ones.

**Design, fixed before any result was seen, with both versions reported:**
- **Logistic:** logistic regression on binned features, a different model type from the project's.
- **Boosted trees:** scikit-learn's version, with different settings (150 trees, 31 leaves, rate 0.08, at least 2,000 rows per leaf).
- Both are cross-fitted inside the test set in 5 new random folds, with identical feature rows in the same fold. Treatment probabilities are clipped to [0.01, 0.99], and no row needed clipping.
- Intervals use 1,000 resamples of groups of identical feature rows. Tied scores at the cut-off are shared proportionally. The third column applies this tie handling to the project's values, so the last two columns should be compared with it.

Adjusted extra visits per 1,000, minus likelihood, test set:

| Comparison | Published | Project's values, my tie handling | Logistic | Boosted trees |
|---|---|---|---|---|
| **T-learner, 30% (main)** | −1.49 (−2.42 to −0.62) | −1.49 (−2.42 to −0.62) | −1.60 (−2.51 to −0.74) | −1.52 (−2.42 to −0.68) |
| DR-learner, 30% | −0.50 (−1.01 to −0.00) | −0.51 (−1.00 to −0.04) | −0.49 (−0.97 to −0.02) | −0.52 (−0.99 to −0.05) |
| T-learner, 10% | +4.38 (+1.23 to +7.58) | +4.38 (+1.23 to +7.58) | +4.22 (+1.02 to +7.45) | +3.69 (+0.54 to +6.80) |
| DR-learner, 10% | +6.11 (+2.93 to +9.54) | +6.21 (+2.97 to +9.60) | +6.40 (+3.03 to +9.81) | +5.85 (+2.64 to +9.11) |

- **The main result holds in both versions.** The whole interval is below 0, so uplift did not win.
- **The other three keep their sign, and no interval includes 0.** The DR-learner at 30% is still close to 0.
- **The T-learner's 10% lead is the most sensitive to the adjustment.** With boosted trees it is 0.70 smaller (interval of the shift −1.30 to −0.11), and its lower end falls to +0.54. This is another reason not to headline it (problem 1).
- The average effect over everyone is 7.28 (logistic) and 7.39 (boosted trees) per 1,000, against the project's 7.39.

**What this does not cover:** all versions adjust only for f0 to f11, so they share the limit about the unreleased advertiser. The intervals still leave out the noise in the adjustment models, although the spread across columns gives some idea of it. This was a check after the test results were known, not a new test.

## Files
- `aipw_check.py`, `aipw_check.csv`: part 7.
- `recompute.py`, `recomputed_test.csv`, `recomputed_validation.csv`: part 1.
- `leak_checks.py`: part 3, model files and score checks.
- `hash_and_ties.py`: problems 2 and 9.
