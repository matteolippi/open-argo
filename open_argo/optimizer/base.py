"""The optimizer interface.

An optimizer proposes and retains rubrics, using only the :class:`Scorer` to
evaluate them. ``step`` runs one round and returns the candidates it scored plus
the best rubric seen so far.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from open_argo.data.schema import Pair
from open_argo.rubric import Rubric
from open_argo.scoring.scorer import Scorer


@dataclass
class StepResult:
    """The outcome of one optimizer step."""

    step: int
    candidates: list[tuple[Rubric, float]]  # (rubric, score) proposed this step
    best: tuple[Rubric, float]  # best (rubric, score) seen so far
    extra: dict = field(default_factory=dict)  # optimizer-specific diagnostics

    @property
    def best_rubric(self) -> Rubric:
        return self.best[0]

    @property
    def best_score(self) -> float:
        return self.best[1]


@runtime_checkable
class Optimizer(Protocol):
    """Proposes rubrics and improves them against the Scorer."""

    def step(self, scorer: Scorer, batch: list[Pair]) -> StepResult:
        """Run one optimization round on ``batch`` and return the result."""
        ...
