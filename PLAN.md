# Plan: uplift ranking against likelihood ranking

Written and committed 2026-12-30, before any ranking model was trained and before any ranking result was seen. (Wording corrected 2026-12-31: this line said "before any model was trained". Notebook 02 had already fitted treatment and outcome models on train and validation for the imbalance check.)

## Question
Does ranking people by uplift find more extra visits than ranking them by likelihood to visit?

## Data and split
- Criteo Uplift Prediction Dataset v2.1, all 13,979,592 rows, duplicates kept.
- Split 60% train, 20% validation, 20% test by a hash of f0 to f11 (`src/split.py`), so identical feature rows always land in the same part.
- Train fits the ranking models. Validation is for building and checking the evaluation. **The test set is used once, at the end**, with models, code and settings frozen beforehand.

## Rankings compared
1. **Uplift (T-learner):** two LightGBM classifiers of visit on f0 to f11, one fitted on treated train users and one on control train users. `uplift_score` = P(visit | treated) − P(visit | control).
2. **Likelihood to visit:** one LightGBM classifier of visit on f0 to f11, fitted on all train users, treatment not used. `visit_score` = P(visit).
3. **Random order:** uniform random scores with a fixed seed (2026), one score per person.
4. **Uplift challenger (DR-learner), added 2026-12-30 after the validation results were seen (see the change log):**
   - Step 1: AIPW values for visit for every train user, cross-fitted inside train only with `src/adjust.py` as it stands (5 folds, identical feature rows in the same fold, treatment probabilities clipped to [0.01, 0.99], the AIPW model settings below).
   - Step 2: one LightGBM regression (squared error) of those values on f0 to f11. `dr_score` = its prediction.
   - The regression uses the ranking models' fixed settings below, with boosting stopped early on squared error over the same kind of 10% slice of train. No tuning, and it is fitted once.
   - It goes to the test set whatever it shows on validation.

All the models use the same fixed settings (`src/models.py`), with no tuning: learning rate 0.05, 63 leaves, at least 500 rows per leaf, and up to 2,000 trees. Boosting stops early on log loss over a 10% slice of each model's own train rows (identical feature rows kept together), with a patience of 50 rounds. Validation and test play no part in fitting.

## Adjusted values
- The features are imbalanced between treated and control beyond chance (notebook 02), so every gain is measured on adjusted (AIPW) values per person (`src/adjust.py`).
- They are cross-fitted **inside the set being evaluated only**: 5 folds, identical feature rows kept in the same fold, each fold scored by models fitted on the other 4. They never reuse the ranking models or anything fitted on train.
- The predicted treatment probabilities are clipped to [0.01, 0.99]. Their range and the number clipped are reported for each set.
- The models are LightGBM with fixed settings: learning rate 0.1, 63 leaves, at least 500 rows per leaf, 300 trees.

## Measures
`src/evaluate.py` (bodies written by Claude; signatures, tie rule and method decided by Min):
- `adjusted_gain(score, adjusted_value, fraction)`: the mean adjusted value in the top fraction × 1,000.
- `simple_gain(score, treatment, outcome, fraction)`: the treated rate minus the control rate in the top fraction, × 1,000.

Both rank by score, highest first, and the top group is round(fraction × n) people.

**Tie rule:** identical features get identical scores, so ties are broken at random with a fixed seed, `TIE_SEED = 2026`. Every call uses the same seed.

### Main measure
Adjusted extra visits per 1,000 people in the top 30%, **uplift ranking (the T-learner) minus likelihood-to-visit ranking**, on the test set:

    D = adjusted_gain(uplift_score, adj_visit, 0.3) − adjusted_gain(visit_score, adj_visit, 0.3)

- **95% bootstrap interval for D:**
  - 1,000 resamples of the test set, seed 2026, resampling groups of identical feature rows with replacement.
  - Both gains are recomputed on each resample, so the ranking is redone too. The model scores and adjusted values stay fixed.
  - The interval is the percentile one (2.5% to 97.5%).
  - Resample number b uses seed [2026, b], so the resamples can be computed in parallel.
- **Decision rule:** uplift wins only if the whole interval is above 0. Otherwise we report that it did not win, whether the interval includes 0 or lies below it.

### Secondary (added 2026-12-30 after the validation results were seen; reported, not claimed as the main result)
- DR-learner minus likelihood at the top 30%, adjusted visits.
- T-learner minus likelihood and DR-learner minus likelihood at the top 10%, adjusted visits.
- The share of all extra visits each ranking captures at the top 10%, 30% and 50%: the sum of adjusted visit values in the top group divided by the sum over everyone in the set, which equals (k / n) × adjusted_gain(top fraction) / adjusted_gain(everyone). A random order captures about the fraction itself.
- All with bootstrap intervals computed the same way.

### Also shown (descriptive; no win or loss is claimed from these)
- The same measure at the top 10% and 50%.
- Each ranking's own adjusted gain at 10%, 30% and 50%, random order included.
- The simple measure (`simple_gain`) for the same rankings and fractions.
- Adjusted extra conversions (`adj_conversion`) for the same rankings, which were trained on visit.
- Bootstrap intervals for these as well, computed the same way.

## Limits stated with the results
- The adjustment covers only f0 to f11. The advertiser behind each test is not released, so imbalance that runs through the advertiser and not through the features is not corrected.
- Criteo applied non-uniform negative sampling to the labels, so the rates, lifts and gains are on the sampled data and are not real ad performance. They are only valid for comparing rankings on this dataset.
- The bootstrap holds the models and the adjusted values fixed, so it does not count their own estimation noise.

## Change log
- **2026-12-30, the main measure changed before any ranking result was seen.** The first plan used the simple treated-minus-control gain. The imbalance check (notebook 02) found the features predict treatment only weakly (validation AUC 0.509), but adjusting for them moved the visit effect by −27.5% and the conversion effect by −13.9%, past the 10% stop rule. So the main measure is now the adjusted gain, and the simple gain is kept as a secondary measure. The AIPW models were also made independent of the ranking models: they are cross-fitted inside each evaluation set.
- **2026-12-30, who writes the functions changed; the method did not.** The plan said the bodies of `simple_gain` and `adjusted_gain` would be written by Min. Min decided that Claude writes them. They follow the docstrings and known-answer tests that were committed with this plan, before any ranking result was seen. The measures, the tie rule, the main measure, the bootstrap and the decision rule are unchanged.
- **2026-12-30, amended after seeing the validation results (notebook 04) and before any new model was fitted. The test set was still untouched.** On validation the T-learner was behind the likelihood ranking at the top 30% (D = −1.30, 95% interval −2.10 to −0.32) and ahead at the top 10% (+3.80, +0.55 to +7.29). What was added, knowing this:
  - One challenger, a DR-learner (ranking 4), which goes to the test set whatever it shows on validation.
  - Secondary results: DR-learner minus likelihood at 30%, both uplift models minus likelihood at 10%, and the share of all extra visits each ranking captures at 10%, 30% and 50%.
  - The "also shown" items now cover the DR-learner as well.
  - Unchanged: the main measure (T-learner minus likelihood, top 30%, adjusted visits), its bootstrap and its decision rule. Because the secondary results were chosen after seeing validation, they are reported and not claimed as the main result.
  - Also written down here, having been used on validation and confirmed by Min: the random order's seed, one random score per person, and the per-resample bootstrap seeds.

## Notes added after the test run
The text above is kept as it was written, apart from the corrected first line. Nothing was refitted or rerun because of these notes.

- **2026-12-31, the early-stopping slice was 16.7% of train, not 10%.** Found by the independent review (`review/first_review.md`, problem 2). `pd.util.hash_pandas_object` ignores `hash_key` for numeric columns, so the early-stopping hash is the same as the split hash. Train is hash buckets 0 to 5,999 of 10,000, and the slice is buckets 0 to 999, which is one sixth of train. The plan above, `src/models.py` and notebooks 03 and 05 say 10%. The slice lies wholly inside train and was the same for all four ranking models, so this is a departure from the plan and not a leak. How the scores would differ with a true 10% slice is unknown. The code is left as frozen at `test-freeze`.
- **2026-12-31, the fold key is not independent of the split's.** For the same reason the AIPW folds in `src/adjust.py` come from the same hash as the split, although a comment there says otherwise. The folds are still even, about 20% of each set, and no group of identical feature rows is in more than one fold.
- **2026-12-31, what "the test set is used once" covers.** The rankings were scored on the test set once. Descriptive tables in notebook 01 (simple effects, exposure, feature balance) and notebook 02 (split shares, the duplicate check, feature balance) use all rows, test included. No ranking was involved, and the stop-rule numbers leave the test set out.
