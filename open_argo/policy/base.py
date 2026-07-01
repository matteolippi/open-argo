"""The policy interface: propose candidate rubrics given a meta-prompt.

In v1 (OPRO) the policy is a frozen LLM and improvement comes entirely from the
meta-prompt (the trajectory of past rubrics + scores). In v2 (GRPO) the same
interface is backed by a policy whose weights are updated by RL. The optimizer
only ever calls :meth:`generate`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from open_argo.rubric import Rubric


@runtime_checkable
class Policy(Protocol):
    """Generates rubric candidates."""

    def generate(self, meta_prompt: str, *, n: int, temperature: float) -> list[Rubric]:
        """Return up to ``n`` candidate rubrics.

        May return fewer than ``n`` if some generations fail to parse into a
        valid rubric — callers handle a short list gracefully.
        """
        ...
