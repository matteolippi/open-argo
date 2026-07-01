"""LLM policy: generate rubrics as structured JSON from a frozen model.

The OPRO optimizer builds the *semantic* meta-prompt (task + trajectory of past
rubrics and scores + a diversity nudge). This class wraps it with the strict
output-format contract and parses each generation into a :class:`Rubric`,
skipping any that fail to validate.
"""

from __future__ import annotations

import json

from open_argo.backends.base import LLMBackend
from open_argo.rubric import Criterion, Rubric

_SYSTEM_PROMPT = (
    "You are a reward-model interpretability researcher. You design grading "
    "rubrics that make an LLM judge reproduce a target reward model's "
    "preferences. You always respond with a single valid JSON object and "
    "nothing else."
)

_FORMAT_INSTRUCTION = (
    "\n\nRespond with ONE rubric as a JSON object with this exact shape:\n"
    "{\n"
    '  "criteria": [\n'
    '    {"name": "<short handle>", "description": "<what to look for>", '
    '"weight": <number or null>}\n'
    "  ],\n"
    '  "scoring_scheme": "<how to combine criteria into a single 0-10 grade>"\n'
    "}\n"
    "Output ONLY the JSON object, no prose, no code fences."
)


class LLMPolicy:
    """Frozen rubric generator behind an :class:`LLMBackend`."""

    def __init__(
        self,
        backend: LLMBackend,
        *,
        max_tokens: int = 1024,
        reasoning_effort: str = "medium",
    ) -> None:
        self.backend = backend
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort

    def generate(self, meta_prompt: str, *, n: int, temperature: float) -> list[Rubric]:
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": meta_prompt + _FORMAT_INSTRUCTION},
        ]
        gens = self.backend.generate(
            messages,
            n=n,
            temperature=temperature,
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
        )
        rubrics: list[Rubric] = []
        for gen in gens:
            rubric = _parse_rubric(gen.text)
            if rubric is not None:
                rubrics.append(rubric)
        return rubrics


def _parse_rubric(text: str) -> Rubric | None:
    """Extract the first JSON object from ``text`` and validate it as a Rubric."""
    obj = _extract_json_object(text)
    if obj is None:
        return None
    try:
        criteria = [
            Criterion(
                name=str(c["name"]),
                description=str(c["description"]),
                weight=c.get("weight"),
            )
            for c in obj["criteria"]
        ]
        return Rubric(criteria=criteria, scoring_scheme=str(obj["scoring_scheme"]))
    except (KeyError, TypeError, ValueError):
        return None


def _extract_json_object(text: str) -> dict | None:
    """Find the outermost ``{...}`` and parse it, tolerating surrounding prose."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None
