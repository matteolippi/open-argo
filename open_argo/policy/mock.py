"""A deterministic mock policy — samples rubrics from a small criterion bank.

No network. Produces diverse candidate rubrics by drawing random subsets from a
bank that contains both the "right" criteria (completeness + examples, which the
mock RM/judge reward) and distractors (brevity, tone, formatting). Over a few
OPRO steps the good rubric surfaces and is retained by the optimizer, so the
held-out agreement curve visibly climbs — exactly the behavior the real loop
should show.
"""

from __future__ import annotations

import random

from open_argo.rubric import Criterion, Rubric

# (name, description) bank. The first two align with MockRewardModel/MockJudge;
# the rest are plausible distractors that do not raise agreement.
_CRITERION_BANK: list[tuple[str, str]] = [
    ("completeness", "Reward thorough, complete answers that explain the topic in depth."),
    ("worked_example", "Reward answers that include a concrete, worked example."),
    ("brevity", "Reward short, terse answers that get straight to the point."),
    ("politeness", "Reward a polite, friendly tone."),
    ("formatting", "Reward use of markdown headers and bullet lists."),
    ("citations", "Reward answers that cite external sources."),
]

_SCHEMES = [
    "Average the per-criterion assessments into a single 0-10 grade.",
    "Sum the criteria, weighting completeness and examples most heavily, on a 0-10 scale.",
    "Grade holistically from 0-10 based on how well the response meets the criteria.",
]


class MockPolicy:
    """Generates rubric candidates by sampling the criterion bank."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def generate(self, meta_prompt: str, *, n: int, temperature: float) -> list[Rubric]:
        # meta_prompt is ignored by the mock (a real frozen policy would condition
        # on it); diversity comes from random subset sampling instead.
        rubrics: list[Rubric] = []
        for _ in range(n):
            k = self._rng.randint(1, 3)
            picks = self._rng.sample(_CRITERION_BANK, k)
            criteria = [Criterion(name=name, description=desc) for name, desc in picks]
            scheme = self._rng.choice(_SCHEMES)
            rubrics.append(Rubric(criteria=criteria, scoring_scheme=scheme))
        return rubrics
