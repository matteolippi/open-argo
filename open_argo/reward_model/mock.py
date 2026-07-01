"""A deterministic mock reward model — no GPU, no network.

Used by the test suite and by ``--mock`` smoke runs so the whole ARGO loop can
be exercised end to end offline. It rewards a legible, learnable signal
(thoroughness: longer answers that contain a concrete example), which a rubric
about "completeness / worked examples" can then recover.
"""

from __future__ import annotations

from open_argo.reward_model.base import BaseRewardModel

_EXAMPLE_MARKERS = ("example", "for instance", "step-by-step", "e.g.")


class MockRewardModel(BaseRewardModel):
    """Scores completions by a simple, inspectable heuristic."""

    def __init__(self, length_weight: float = 0.01, example_bonus: float = 1.0) -> None:
        self.length_weight = length_weight
        self.example_bonus = example_bonus

    def score(self, prompt: str, completion: str) -> float:
        text = completion.lower()
        length_term = self.length_weight * len(completion.split())
        example_term = self.example_bonus * any(m in text for m in _EXAMPLE_MARKERS)
        return length_term + example_term
