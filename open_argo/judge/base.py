"""The judge interface.

The judge is frozen. Conditioned on a rubric, it grades a completion pointwise
to a scalar, and two grades become a preference via Bradley-Terry — mirroring
the RM side exactly (SPEC §5, "pointwise + Bradley-Terry"). Symmetry with the RM
is the whole point: agreement is then a like-for-like comparison.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

from open_argo.rubric import Rubric
from open_argo.scoring.metrics import bradley_terry


@runtime_checkable
class Judge(Protocol):
    """Structural interface every judge satisfies."""

    def grade(self, prompt: str, completion: str, rubric: Rubric) -> float:
        """Apply the rubric's scoring scheme to ONE completion → scalar grade."""
        ...

    def pref_prob(
        self, prompt: str, y1: str, y2: str, rubric: Rubric, beta: float = 1.0
    ) -> float:
        """The judge's soft preference P(y1 > y2) under the rubric."""
        ...


class BaseJudge(ABC):
    """Convenience base that derives preferences from :meth:`grade`."""

    @abstractmethod
    def grade(self, prompt: str, completion: str, rubric: Rubric) -> float: ...

    def pref_prob(
        self, prompt: str, y1: str, y2: str, rubric: Rubric, beta: float = 1.0
    ) -> float:
        return bradley_terry(
            self.grade(prompt, y1, rubric), self.grade(prompt, y2, rubric), beta=beta
        )
