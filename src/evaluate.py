"""Uplift evaluation: extra outcomes per 1,000 people when targeting the top of a ranking.

Min writes the bodies of simple_gain and adjusted_gain by hand. Claude wrote only the
names, inputs, outputs and docstrings here, and the tests in tests/test_evaluate.py.
"""

import numpy as np

TIE_SEED = 2026  # fixed seed for breaking ties in score at random (PLAN.md)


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
    raise NotImplementedError("Min writes this body")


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
    raise NotImplementedError("Min writes this body")
