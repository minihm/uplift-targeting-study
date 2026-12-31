"""Uplift evaluation: extra outcomes per 1,000 people when targeting the top of a ranking.

Claude wrote the bodies of simple_gain and adjusted_gain (Min's change of plan, 2026-12-30),
as well as the docstrings and the tests in tests/test_evaluate.py. Min decided the two
signatures, the tie rule and the method (PLAN.md).
"""

import numpy as np

TIE_SEED = 2026  # fixed seed for breaking ties in score at random (PLAN.md)


def _top_group(score, fraction, seed):
    """Positions of the top round(fraction * n) people by score, ties broken at random."""
    score = np.asarray(score, dtype=float)
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    k = max(1, round(fraction * len(score)))
    shuffled = np.random.default_rng(seed).permutation(len(score))
    # A stable sort keeps tied scores in their shuffled order, which is the random tie-break.
    return shuffled[np.argsort(-score[shuffled], kind="stable")][:k]


def simple_gain(score, treatment, outcome, fraction, seed=TIE_SEED):
    """Extra outcomes per 1,000 people in the top `fraction`, from a simple treated-minus-control difference.

    Ranking: people are ordered by `score`, highest first. Ties in `score` (identical
    features give identical scores) are broken at random, reproducibly, using
    np.random.default_rng(seed): the same inputs and seed always give the same answer.
    The top group is the first k = round(fraction * n) people, and at least 1.

    Gain: inside the top group,
        (mean outcome of treated people - mean outcome of control people) * 1000

    Parameters
    ----------
    score : array-like of float, length n. Higher means target first.
    treatment : array-like of 0/1, length n. 1 = treated, 0 = control.
    outcome : array-like of 0/1, length n (for example visit or conversion).
    fraction : float in (0, 1]. Share of people targeted, for example 0.3.
    seed : int. Seed for the random tie-break; keep the default except in tests.

    Returns
    -------
    float. Extra outcomes per 1,000 people in the top group if they were all treated
    rather than none, estimated by the simple difference. Can be negative.

    Raises
    ------
    ValueError if the inputs differ in length, if fraction is not in (0, 1], or if the
    top group has no treated or no control person.
    """
    score, treatment, outcome = np.asarray(score), np.asarray(treatment), np.asarray(outcome)
    if not len(score) == len(treatment) == len(outcome):
        raise ValueError("score, treatment and outcome must have the same length")
    top = _top_group(score, fraction, seed)
    treated = treatment[top] == 1
    if treated.all() or not treated.any():
        raise ValueError("the top group needs at least one treated and one control person")
    return float(outcome[top][treated].mean() - outcome[top][~treated].mean()) * 1000


def adjusted_gain(score, adjusted_value, fraction, seed=TIE_SEED):
    """Extra outcomes per 1,000 people in the top `fraction`, from adjusted (AIPW) values.

    Ranking: exactly as in simple_gain. People are ordered by `score`, highest first,
    ties broken at random with np.random.default_rng(seed), and the top group is the
    first k = round(fraction * n) people, at least 1.

    Gain: inside the top group,
        mean of adjusted_value * 1000
    Each adjusted_value is one person's AIPW value (src/adjust.py): its mean over any
    group estimates the treatment effect in that group, corrected for f0..f11.

    Parameters
    ----------
    score : array-like of float, length n. Higher means target first.
    adjusted_value : array-like of float, length n (for example adj_visit). Can be
        negative or above 1 for one person; only group means are meaningful.
    fraction : float in (0, 1]. Share of people targeted, for example 0.3.
    seed : int. Seed for the random tie-break; keep the default except in tests.

    Returns
    -------
    float. Adjusted extra outcomes per 1,000 people in the top group. Can be negative.

    Raises
    ------
    ValueError if the inputs differ in length or if fraction is not in (0, 1].
    """
    score, adjusted_value = np.asarray(score), np.asarray(adjusted_value)
    if len(score) != len(adjusted_value):
        raise ValueError("score and adjusted_value must have the same length")
    return float(adjusted_value[_top_group(score, fraction, seed)].mean()) * 1000
