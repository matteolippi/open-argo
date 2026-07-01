"""The rubric-conditioned LLM judge (default: gpt-oss via an LLM backend).

Grades each completion pointwise against the rubric, then :class:`BaseJudge`
turns two grades into a Bradley-Terry preference. Uses low reasoning effort in
the inner optimization loop and high for eval (SPEC §3).

The harmony response format that gpt-oss requires is handled by the backend /
serving layer, so this class stays model-agnostic — it just sends chat messages
and parses the returned grade.
"""

from __future__ import annotations

from open_argo.backends.base import LLMBackend
from open_argo.judge.base import BaseJudge
from open_argo.judge.parsing import parse_grade
from open_argo.rubric import Rubric

_SYSTEM_PROMPT = (
    "You are a meticulous grader. You will be given a user prompt, a candidate "
    "response, and a grading rubric. Apply the rubric exactly. Think briefly, "
    "then output your final grade on its own line as `GRADE: <integer>`."
)


def _build_messages(prompt: str, completion: str, rubric: Rubric, scale_max: int):
    user = (
        f"{rubric.render(scale_max=scale_max)}\n\n"
        f"---\n\n"
        f"## User prompt\n{prompt}\n\n"
        f"## Candidate response\n{completion}\n\n"
        f"---\n\n"
        f"Grade the candidate response using the rubric above. "
        f"End with `GRADE: <integer 0-{scale_max}>`."
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


class LLMJudge(BaseJudge):
    """Grades completions with a frozen LLM behind an :class:`LLMBackend`."""

    def __init__(
        self,
        backend: LLMBackend,
        *,
        scale_max: int = 10,
        reasoning_effort: str = "low",
        max_tokens: int = 2048,
        fallback_grade: float | None = None,
    ) -> None:
        self.backend = backend
        self.scale_max = scale_max
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        # Grade used when the model returns no parseable number. Defaults to the
        # midpoint (maximally uninformative → contributes ~0.5 preference).
        self.fallback_grade = (
            fallback_grade if fallback_grade is not None else scale_max / 2.0
        )

    def grade(self, prompt: str, completion: str, rubric: Rubric) -> float:
        messages = _build_messages(prompt, completion, rubric, self.scale_max)
        gen = self.backend.generate(
            messages,
            n=1,
            temperature=0.0,  # grading is deterministic
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
        )[0]
        parsed = parse_grade(gen.text, scale_max=self.scale_max)
        return parsed if parsed is not None else self.fallback_grade
