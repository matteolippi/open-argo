"""Scorer math: Bradley-Terry, KL, agreement. The heart of the system."""

import math

import pytest

from open_argo.scoring.metrics import (
    agreement_accuracy,
    bradley_terry,
    kl_bernoulli,
    sigmoid,
)


def test_sigmoid_symmetry_and_center():
    assert sigmoid(0.0) == pytest.approx(0.5)
    assert sigmoid(10.0) + sigmoid(-10.0) == pytest.approx(1.0, abs=1e-6)


def test_sigmoid_stable_at_extremes():
    # Must not overflow for large-magnitude inputs.
    assert sigmoid(1000.0) == pytest.approx(1.0)
    assert sigmoid(-1000.0) == pytest.approx(0.0)


def test_bradley_terry_tie_is_half():
    assert bradley_terry(3.0, 3.0) == pytest.approx(0.5)


def test_bradley_terry_prefers_higher_score():
    assert bradley_terry(5.0, 1.0) > 0.5
    assert bradley_terry(1.0, 5.0) < 0.5


def test_bradley_terry_beta_sharpens():
    # Larger beta pushes the probability toward the extreme.
    mild = bradley_terry(2.0, 1.0, beta=0.5)
    sharp = bradley_terry(2.0, 1.0, beta=5.0)
    assert sharp > mild > 0.5


def test_kl_zero_when_equal():
    assert kl_bernoulli(0.3, 0.3) == pytest.approx(0.0, abs=1e-9)


def test_kl_nonnegative_and_matches_closed_form():
    p, q = 0.7, 0.4
    expected = p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))
    assert kl_bernoulli(p, q) == pytest.approx(expected)
    assert kl_bernoulli(p, q) > 0


def test_kl_clamps_extremes():
    # p or q at 0/1 must not raise (log(0)); clamping keeps it finite.
    assert math.isfinite(kl_bernoulli(1.0, 0.0))
    assert math.isfinite(kl_bernoulli(0.0, 1.0))


def test_agreement_accuracy():
    assert agreement_accuracy(0.8, 0.7) == 1.0  # both prefer y1
    assert agreement_accuracy(0.8, 0.3) == 0.0  # disagree
    assert agreement_accuracy(0.2, 0.1) == 1.0  # both prefer y2
    assert agreement_accuracy(0.5, 0.9) == 0.5  # tie counts as half
