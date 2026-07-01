"""A deterministic mock judge that actually *responds to the rubric*.

The point of a mock judge is not just to avoid network calls — it must give the
optimizer a real learning signal, so that a good rubric raises agreement and a
bad one doesn't. This judge only "activates" a scoring feature if the rubric
mentions it:

* if the rubric asks for thoroughness/detail/completeness → it rewards length,
* if the rubric asks for concrete examples → it rewards example markers.

The paired :class:`~open_argo.reward_model.mock.MockRewardModel` rewards exactly
those two features, so the target rubric ("reward complete answers with worked
examples") is discoverable, and a rubric mentioning neither collapses to a
constant grade (~0.5 preference, chance agreement).
"""

from __future__ import annotations

from open_argo.judge.base import BaseJudge
from open_argo.rubric import Rubric

_LENGTH_CUES = ("thorough", "detail", "complete", "length", "comprehensive", "depth")
_EXAMPLE_CUES = ("example", "instance", "concrete", "illustrat", "worked")
_EXAMPLE_MARKERS = ("example", "for instance", "step-by-step", "e.g.")


class MockJudge(BaseJudge):
    """Heuristic judge whose behavior is gated by the rubric's contents."""

    def __init__(self, scale_max: int = 10) -> None:
        self.scale_max = scale_max

    def grade(self, prompt: str, completion: str, rubric: Rubric) -> float:
        rubric_text = rubric.render().lower()
        completion_text = completion.lower()

        rewards_length = any(cue in rubric_text for cue in _LENGTH_CUES)
        rewards_examples = any(cue in rubric_text for cue in _EXAMPLE_CUES)

        grade = 0.0
        if rewards_length:
            grade += min(len(completion.split()) / 5.0, 6.0)
        if rewards_examples:
            grade += 4.0 if any(m in completion_text for m in _EXAMPLE_MARKERS) else 0.0

        if not (rewards_length or rewards_examples):
            # Rubric captures nothing measurable → uninformative midpoint grade.
            return self.scale_max / 2.0
        return min(grade, float(self.scale_max))
