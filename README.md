# Uplift ranking against likelihood ranking on the Criteo uplift data

## Question
An advertiser can show ads to only part of its audience. Does ranking people by uplift, the extra visits an ad causes, find more extra visits than ranking them by likelihood to visit?

## Answer
Which model wins depends on how many people you can target. On the test set, both uplift models beat the likelihood ranking when only the top 10% are targeted. At the top 30%, the comparison fixed in advance, the likelihood ranking is ahead of the T-learner by 1.49 extra visits per 1,000 people (95% interval 0.62 to 2.42). By the rule set before any model was trained, uplift did not win.

![Uplift models minus the likelihood ranking, test set](figures/test_uplift_minus_likelihood.png)

## Results (test set)
Adjusted extra visits per 1,000 people targeted, with 95% bootstrap intervals on the differences.

| Targeted | T-learner | DR-learner | Likelihood | Random | T-learner minus likelihood | DR-learner minus likelihood |
|---|---|---|---|---|---|---|
| Top 10% | 56.04 | 57.77 | 51.66 | 6.76 | +4.38 (+1.23 to +7.58) | +6.11 (+2.93 to +9.54) |
| Top 30% | 22.02 | 23.02 | 23.52 | 7.13 | −1.49 (−2.42 to −0.62) | −0.50 (−1.01 to −0.00) |
| Top 50% | 13.53 | 14.24 | 14.54 | 7.54 | −1.01 (−1.55 to −0.48) | −0.30 (−0.51 to +0.03) |

The likelihood ranking captures 95% of all extra visits in its top 30%, against 89% for the T-learner. The T-learner gives negative scores to many likely visitors whom the ad helps. The likely cause, which was not tested, is noise in its score together with the small control group (15% of users).

## How to run
Requires uv and Python 3.12. On macOS, LightGBM also needs `brew install libomp`.

```
uv run pytest                 # the tests, on tiny made-up data
bash scripts/rebuild_all.sh   # everything, from the raw download
```

The rebuild expects the raw file at `data/raw/criteo-research-uplift-v2.1.csv.gz` and takes a few hours on a laptop. The data, predictions and models are not in this repository.

## Limits
- The adjustment covers only the 12 released features, so imbalance that runs through the unreleased advertiser is not corrected.
- Criteo sampled the labels, so the gains compare rankings on this dataset and are not real ad performance.
- The intervals hold the models and adjusted values fixed and leave out their estimation noise.
- The DR-learner was added after the validation results were seen. Only the T-learner comparison at the top 30% was a planned test.

## Method
- Data: Criteo Uplift Prediction Dataset v2.1, split 60/20/20 with identical feature rows kept together.
- Rankings: a T-learner, a DR-learner, a likelihood-to-visit model and a random order. All models are LightGBM with fixed settings.
- Measure: treated and control users differ on the features, so gains use adjusted (AIPW) values cross-fitted inside the set being evaluated.
- Intervals: 1,000 bootstrap resamples of groups of identical feature rows, with the ranking redone on each.
- Order of work: `PLAN.md` was committed before training. The test set was run once, at the tag `test-freeze`.
- Authorship: Min Ihm set the question, the plan and each decision. Claude, Anthropic's AI model, wrote the code.

`PLAN.md` holds the full plan, `EXPLAIN.md` explains the two gain functions and `notebooks/README.md` lists the notebooks in order.

## Data and license
Diemert, Betlei, Renaudin and Amini (2018), "A Large Scale Benchmark for Uplift Modeling", AdKDD 2018. Data: https://huggingface.co/datasets/criteo/criteo-uplift, license CC BY-NC-SA 4.0. The code in this repository is under the MIT license (`LICENSE`).
