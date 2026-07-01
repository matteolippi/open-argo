"""An OpenAI-compatible chat backend.

Works against:

* a local vLLM server (``vllm serve gpt-oss-120b`` → ``http://localhost:8000/v1``),
* any OpenAI-compatible endpoint (set ``base_url`` + ``api_key``).

**Harmony format.** gpt-oss requires the harmony response format. When the model
is served through vLLM's OpenAI-compatible endpoint, vLLM performs the harmony
encoding/decoding internally: we send ordinary chat messages and read the final
channel from ``message.content`` and the analysis channel from
``message.reasoning_content``. So harmony handling lives in the serving layer,
not here — see NOTES.md.
"""

from __future__ import annotations

import os

from tenacity import retry, stop_after_attempt, wait_exponential

from open_argo.backends.base import Generation


class OpenAICompatBackend:
    """Thin wrapper over the ``openai`` client with retry/backoff."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        max_retries: int = 4,
        timeout: float = 120.0,
    ) -> None:
        try:
            from openai import OpenAI  # noqa: PLC0415
        except ImportError as e:  # pragma: no cover
            raise ImportError("Install the openai client: pip install openai") from e

        self.model = model
        self._max_retries = max_retries
        # For local vLLM the api_key is unused but the client requires a value.
        self._client = OpenAI(
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
            api_key=api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY",
            timeout=timeout,
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        n: int = 1,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        reasoning_effort: str | None = None,
    ) -> list[Generation]:
        @retry(
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential(multiplier=1, min=1, max=30),
            reraise=True,
        )
        def _call():
            extra_body = {}
            if reasoning_effort is not None:
                # Forwarded to reasoning-native models (gpt-oss, Qwen3 thinking).
                extra_body["reasoning_effort"] = reasoning_effort
            return self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                n=n,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=extra_body or None,
            )

        resp = _call()
        out: list[Generation] = []
        for choice in resp.choices:
            msg = choice.message
            reasoning = getattr(msg, "reasoning_content", None)
            out.append(Generation(text=msg.content or "", reasoning=reasoning))
        return out
