# Uplift ranking against likelihood ranking on the Criteo uplift data

## Question
An advertiser can show ads to only part of its audience. Does ranking people by uplift, the extra visits an ad causes, find more extra visits than ranking them by likelihood to visit?

## Answer
On this data the likelihood model is enough in most cases. At the top 30%, the comparison fixed in advance, the likelihood ranking found 1.49 more extra visits per 1,000 people targeted than the T-learner (95% interval 0.62 to 2.42). By the rule set before any ranking model was trained, uplift did not win. Uplift found more extra visits only at the smallest share tested, the top 10%. That is a secondary result, chosen after the validation results were seen, and it did not carry over to conversions.

![Uplift models minus the likelihood ranking at the top 10%, 30% and 50%, test set](figures/test_uplift_minus_likelihood.png)

## Results (test set)
Adjusted extra visits per 1,000 people targeted, with 95% bootstrap intervals on the differences.

| Targeted | T-learner | DR-learner | Likelihood | Random | T-learner minus likelihood | DR-learner minus likelihood |
|---|---|---|---|---|---|---|
| Top 10% | 56.04 | 57.77 | 51.66 | 6.76 | +4.38 (+1.23 to +7.58) | +6.11 (+2.93 to +9.54) |
| Top 30% | 22.02 | 23.02 | 23.52 | 7.13 | −1.49 (−2.42 to −0.62) | −0.50 (−1.01 to −0.00) |
| Top 50% | 13.53 | 14.24 | 14.54 | 7.54 | −1.01 (−1.55 to −0.48) | −0.30 (−0.51 to +0.03) |

Adjusted extra conversions per 1,000 people targeted, each uplift model minus the likelihood ranking. All the models were trained on visits.

| Targeted | T-learner minus likelihood | DR-learner minus likelihood |
|---|---|---|
| Top 10% | −0.72 (−1.47 to +0.10) | +0.04 (−0.78 to +0.86) |
| Top 30% | −0.42 (−0.64 to −0.20) | −0.10 (−0.25 to +0.07) |
| Top 50% | −0.24 (−0.36 to −0.11) | −0.05 (−0.15 to +0.03) |

The likelihood ranking captures 95% of all extra visits in its top 30%, against 89% for the T-learner. The T-learner gives negative scores to many likely visitors whom the ad helps. The likely cause, which was not tested, is noise in its score together with the small control group (15% of users).

The DR-learner results at 30% and 50% are fragile. At 30% the upper end of the interval is −0.003. At 50%, 57% of people share one DR-learner score at the cut-off, so the result depends on the random tie-break. Across 20 tie seeds the 50% estimate runs from −0.31 to −0.21 and the 30% estimate from −0.60 to −0.43.

## Independent check
A separate AI review session reproduced the results tables with its own code, and recomputed the test set's adjusted values with 2 other models, a logistic regression and boosted trees with different settings. All 4 visit comparisons, both uplift models at 10% and 30%, kept their direction. This was done after the results were known, so it is a check and not a new test. The review and its scripts are in `review/`.

## How to run
Requires uv and Python 3.12. On macOS, LightGBM also needs `brew install libomp`.

```
uv run pytest                 # the tests, on tiny made-up data
bash scripts/rebuild_all.sh   # everything, from the raw download, into rebuild/
```

The rebuild expects the raw file at `data/raw/criteo-research-uplift-v2.1.csv.gz` and takes a few hours on a laptop. It works in a copy of the code under `rebuild/` and never overwrites the published results, notebooks or figures. Its last step, `scripts/compare_rebuild.py`, compares the rebuilt tables and model checksums with the published ones and prints the largest differences. Only the `--check` mode and the comparison step have been run for this repository, because a full run trains the models again. The data, predictions and models are not in this repository.

## Limits
- The adjustment covers only the 12 released features, so imbalance that runs through the unreleased advertiser is not corrected.
- Criteo sampled the labels, so the gains compare rankings on this dataset and are not real ad performance.
- The intervals hold the models and adjusted values fixed and leave out their estimation noise.
- The DR-learner and the top 10% comparisons were added after the validation results were seen. Only the T-learner comparison at the top 30% was a planned test.
- Only the top 10%, 30% and 50% were measured, so the share at which the likelihood ranking overtakes the uplift models is unknown.
- Early stopping used 16.7% of train, where the plan says 10% (dated note in `PLAN.md`). The slice lies inside train and applies to all four models. Nothing was refitted.

## Method
- Data: Criteo Uplift Prediction Dataset v2.1, split 60/20/20 with identical feature rows kept together.
- Rankings: a T-learner, a DR-learner, a likelihood-to-visit model and a random order. All models are LightGBM with fixed settings.
- Measure: treated and control users differ on the features, so gains use adjusted (AIPW) values cross-fitted inside the set being evaluated.
- Intervals: 1,000 bootstrap resamples of groups of identical feature rows, with the ranking redone on each.
- Order of work: `PLAN.md` was committed before any ranking model was trained. The rankings were scored on the test set once, at the tag `test-freeze`. Descriptive tables in notebooks 01 and 02 (simple effects, exposure and feature balance) include test rows.
- Authorship: Designed and run by Min Ihm with Claude Code.

`PLAN.md` holds the full plan, `EXPLAIN.md` explains the two gain functions and `notebooks/README.md` lists the notebooks in order.

## Data and license
- Diemert, Betlei, Renaudin and Amini (2018), "A Large Scale Benchmark for Uplift Modeling", AdKDD 2018. This is the citation the dataset page asks for.
- Diemert et al. (2021), "A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling", arXiv:2111.10106. It describes the 13,979,592-row version used here, its rebalancing and its label sampling.
- Data: https://huggingface.co/datasets/criteo/criteo-uplift (revision 2424920019e49d52d72c13ac1143ec5d53af276b), file `criteo-research-uplift-v2.1.csv.gz`, SHA-256 2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc.
- License of the data: CC BY-NC-SA 4.0, as the dataset page states. The 2021 paper's datasheet says CC BY-SA 4.0, and this repository follows the stricter one.
- The code in this repository is under the MIT license (`LICENSE`).
