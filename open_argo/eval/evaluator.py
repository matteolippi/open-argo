"""Held-out agreement: does the judge-with-rubric reproduce the RM's choices?

This is the paper's headline metric (Figure 2). We always evaluate agreement
against the **RM** (``p_rm``) — that is the black box being interpreted —
regardless of which label source the rubric was trained on. That is what makes
the RM-labels-vs-human-labels ablation meaningful: both rubrics are judged by how
well they predict the RM, and RM soft labels should win (~76% vs ~64%, SPEC §8).

Agreement is a proportion, so it is reported with a Wilson score interval.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from open_argo.data.schema import Pair
from open_argo.rubric import Rubric
from open_argo.scoring.metrics import agreement_accuracy
from open_argo.scoring.scorer import Scorer


@dataclass
class AgreementResult:
    """Held-out agreement accuracy with a Wilson 95% CI."""

    accuracy: float
    n: int
    ci_low: float
    ci_high: float

    def __str__(self) -> str:
        return (
            f"{self.accuracy:.1%} agreement "
            f"(95% CI [{self.ci_low:.1%}, {self.ci_high:.1%}], n={self.n})"
        )


def wilson_interval(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    ``successes`` may be fractional (ties count as 0.5), which the Wilson formula
    handles fine via the observed proportion.
    """
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def held_out_agreement(
    scorer: Scorer, rubric: Rubric, eval_pairs: list[Pair]
) -> AgreementResult:
    """Fraction of held-out pairs where judge (under ``rubric``) and RM agree."""
    prefs = scorer.judge_prefs(rubric, eval_pairs)
    successes = 0.0
    n = 0
    for pair, p_judge in zip(eval_pairs, prefs, strict=True):
        if pair.p_rm is None:
            continue
        successes += agreement_accuracy(pair.p_rm, p_judge)
        n += 1
    accuracy = successes / n if n else 0.0
    ci_low, ci_high = wilson_interval(successes, n)
    return AgreementResult(accuracy=accuracy, n=n, ci_low=ci_low, ci_high=ci_high)
