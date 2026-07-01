"""LLM backends — the transport the judge and policy use to talk to a model.

Both the rubric-conditioned judge and the rubric-generating policy need to call
an LLM. They depend only on the small :class:`LLMBackend` interface, so the same
loop runs against a locally served model (vLLM) or a hosted OpenAI-compatible
API without any other code change.
"""

from open_argo.backends.base import Generation, LLMBackend
from open_argo.backends.openai_compat import OpenAICompatBackend

__all__ = ["Generation", "LLMBackend", "OpenAICompatBackend"]
