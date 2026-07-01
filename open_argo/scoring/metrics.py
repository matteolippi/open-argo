"""Pure functions for Bradley-Terry probabilities and agreement metrics.

Kept dependency-light (numpy only) and side-effect free so they are trivial to
unit-test — the scorer math is the heart of the system.
"""

from __future__ import annotations

import math

_EPS = 1e-7


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def bradley_terry(score_a: float, score_b: float, beta: float = 1.0) -> float:
    """P(a > b) under the Bradley-Terry model: ``sigmoid(beta * (score_a - score_b))``.

    Used identically on both sides — the RM turns its two scalar scores into a
    preference probability, and the judge turns its two grades into one the same
    way. ``beta`` is a temperature; grades on a 0-10 scale saturate the sigmoid
    quickly, so ``beta`` is exposed as a knob.
    """
    return sigmoid(beta * (score_a - score_b))


def kl_bernoulli(p: float, q: float) -> float:
    """KL( Bernoulli(p) || Bernoulli(q) ) in nats.

    This is the per-pair term in ARGO's objective: p is the RM's soft preference
    P(y1 > y2), q is the judge's. Both are clamped away from 0/1 for stability.
    """
    p = min(max(p, _EPS), 1 - _EPS)
    q = min(max(q, _EPS), 1 - _EPS)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def agreement_accuracy(p_rm: float, p_judge: float) -> float:
    """1 if the RM and judge agree on the argmax preference, else 0.

    Ties (either probability exactly 0.5) count as 0.5. This is the "does the
    judge reproduce the RM's choice" metric reported over the held-out set.
    """
    if p_rm == 0.5 or p_judge == 0.5:
        return 0.5
    return 1.0 if (p_rm > 0.5) == (p_judge > 0.5) else 0.0
