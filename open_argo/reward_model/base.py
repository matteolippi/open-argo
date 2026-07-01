"""The reward-model interface.

The RM is a black box: given a prompt and a completion it returns one scalar.
ARGO never sees inside it — it only observes the *preferences* the RM induces
over completion pairs via Bradley-Terry. The RM is frozen and scored offline
once over the whole pool (see ``open_argo/data/precompute.py``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

from open_argo.scoring.metrics import bradley_terry


@runtime_checkable
class RewardModel(Protocol):
    """Structural interface every reward model satisfies."""

    def score(self, prompt: str, completion: str) -> float:
        """Return the RM's scalar reward for one completion."""
        ...

    def pref_prob(self, prompt: str, y1: str, y2: str, beta: float = 1.0) -> float:
        """Return the RM's soft preference P(y1 > y2)."""
        ...


class BaseRewardModel(ABC):
    """Convenience base that derives preferences from :meth:`score`.

    Subclasses implement only ``score``; Bradley-Terry preference logic lives
    here so it is shared and tested once.
    """

    @abstractmethod
    def score(self, prompt: str, completion: str) -> float: ...

    def pref_prob(self, prompt: str, y1: str, y2: str, beta: float = 1.0) -> float:
        return bradley_terry(
            self.score(prompt, y1), self.score(prompt, y2), beta=beta
        )

    @staticmethod
    def pref_prob_from_scores(s1: float, s2: float, beta: float = 1.0) -> float:
        """Bradley-Terry from two already-computed scores (used by precompute)."""
        return bradley_terry(s1, s2, beta=beta)
