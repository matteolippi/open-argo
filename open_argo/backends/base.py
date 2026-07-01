"""The minimal LLM backend interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class Generation:
    """One completion from the backend.

    ``reasoning`` holds chain-of-thought when the model is reasoning-native
    (e.g. gpt-oss exposes an analysis channel; vLLM surfaces it as
    ``reasoning_content``). It is informational only — grading and rubric parsing
    read ``text`` (the final channel).
    """

    text: str
    reasoning: str | None = None


@runtime_checkable
class LLMBackend(Protocol):
    """A chat-completion transport. Implementations must be safe to call often."""

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        n: int = 1,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        reasoning_effort: str | None = None,
    ) -> list[Generation]:
        """Return ``n`` completions for a chat ``messages`` list.

        ``reasoning_effort`` (``"low"``/``"medium"``/``"high"``) is forwarded to
        reasoning-native models and ignored otherwise.
        """
        ...
