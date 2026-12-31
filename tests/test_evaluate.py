"""Known-answer tests for src/evaluate.py on tiny made-up data. They fail until Min writes the bodies."""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import adjusted_gain, simple_gain

# 8 people, distinct scores, alternating treated / control
SCORE = np.array([8, 7, 6, 5, 4, 3, 2, 1], dtype=float)
TREAT = np.array([1, 0, 1, 0, 1, 0, 1, 0])
OUT = np.array([1, 0, 1, 0, 0, 0, 0, 1])


# ---------- simple_gain ----------

def test_simple_top_half():
    # top 4: treated rate (1+1)/2 = 1, control rate 0/2 = 0 -> 1000 per 1,000
    assert simple_gain(SCORE, TREAT, OUT, 0.5) == pytest.approx(1000)


def test_simple_everyone():
    # all 8: treated 2/4 = 0.5, control 1/4 = 0.25 -> 250
    assert simple_gain(SCORE, TREAT, OUT, 1.0) == pytest.approx(250)


def test_simple_highest_score_first():
    # reversed scores: top 4 are the last 4 people: treated 0/2, control 1/2 -> -500
    assert simple_gain(-SCORE, TREAT, OUT, 0.5) == pytest.approx(-500)


def test_simple_row_order_does_not_matter():
    p = np.random.default_rng(0).permutation(8)
    assert simple_gain(SCORE[p], TREAT[p], OUT[p], 0.5) == pytest.approx(1000)


def test_simple_top_group_size_is_rounded():
    # n = 10, fraction 0.3 -> k = 3: treated 1/2 = 0.5, control 0/1 -> 500 (k = 4 would give 0)
    score = np.arange(10, 0, -1, dtype=float)
    treat = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    out = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    assert simple_gain(score, treat, out, 0.3) == pytest.approx(500)


def test_simple_ties_inside_the_top_group_do_not_matter():
    # the cut falls between the two tied blocks, so any tie-break gives 1000
    score = np.array([2, 2, 2, 2, 1, 1, 1, 1], dtype=float)
    assert simple_gain(score, TREAT, OUT, 0.5) == pytest.approx(1000)


def test_simple_ties_are_random_but_repeatable():
    score = np.ones(8)
    assert simple_gain(score, TREAT, OUT, 0.5, seed=7) == simple_gain(score, TREAT, OUT, 0.5, seed=7)
    values = set()
    for s in range(30):
        try:
            values.add(round(simple_gain(score, TREAT, OUT, 0.5, seed=s), 6))
        except ValueError:  # a draw can leave one arm empty in the top 4
            pass
    assert len(values) > 1


def test_simple_accepts_pandas_and_lists():
    assert simple_gain(pd.Series(SCORE), list(TREAT), pd.Series(OUT), 0.5) == pytest.approx(1000)


def test_simple_raises_without_control_in_top_group():
    treat = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    with pytest.raises(ValueError):
        simple_gain(SCORE, treat, OUT, 0.25)  # top 2 are both treated


@pytest.mark.parametrize("fraction", [0, -0.1, 1.5])
def test_simple_raises_on_bad_fraction(fraction):
    with pytest.raises(ValueError):
        simple_gain(SCORE, TREAT, OUT, fraction)


def test_simple_raises_on_length_mismatch():
    with pytest.raises(ValueError):
        simple_gain(SCORE, TREAT[:7], OUT, 0.5)


# ---------- adjusted_gain ----------

A_SCORE = np.array([4, 3, 2, 1], dtype=float)
ADJ = np.array([0.2, 0.1, -0.1, 0.0])


@pytest.mark.parametrize("fraction, expected", [(0.25, 200), (0.5, 150), (1.0, 50)])
def test_adjusted_known_answers(fraction, expected):
    # mean adjusted value in the top group * 1000
    assert adjusted_gain(A_SCORE, ADJ, fraction) == pytest.approx(expected)


def test_adjusted_highest_score_first():
    # reversed: top 2 are the last two people, mean (-0.1 + 0.0) / 2 -> -50
    assert adjusted_gain(-A_SCORE, ADJ, 0.5) == pytest.approx(-50)


def test_adjusted_row_order_does_not_matter():
    p = np.array([2, 0, 3, 1])
    assert adjusted_gain(A_SCORE[p], ADJ[p], 0.5) == pytest.approx(150)


def test_adjusted_ties_inside_the_top_group_do_not_matter():
    score = np.array([2, 2, 1, 1], dtype=float)
    adj = np.array([0.3, 0.1, 0.5, 0.5])
    assert adjusted_gain(score, adj, 0.5) == pytest.approx(200)


def test_adjusted_ties_are_random_but_repeatable():
    score = np.ones(8)
    adj = np.arange(1, 9) / 10
    assert adjusted_gain(score, adj, 0.5, seed=3) == adjusted_gain(score, adj, 0.5, seed=3)
    assert len({round(adjusted_gain(score, adj, 0.5, seed=s), 6) for s in range(30)}) > 1


@pytest.mark.parametrize("fraction", [0, 1.01])
def test_adjusted_raises_on_bad_fraction(fraction):
    with pytest.raises(ValueError):
        adjusted_gain(A_SCORE, ADJ, fraction)


def test_adjusted_raises_on_length_mismatch():
    with pytest.raises(ValueError):
        adjusted_gain(A_SCORE, ADJ[:3], 0.5)
