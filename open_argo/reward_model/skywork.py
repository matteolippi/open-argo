"""Skywork-Reward-Llama-3.1-8B wrapper.

The published/reproducible placeholder RM from the SPEC. It is a sequence
classifier that emits a single scalar reward for a (prompt, completion) chat.
Requires the ``rm`` extra (``pip install 'open-argo[rm]'``).

If Skywork is ever superseded on the RewardBench leaderboard, this class is a
template: any ``AutoModelForSequenceClassification`` RM with a single output
works by changing ``model_name``.
"""

from __future__ import annotations

from open_argo.reward_model.base import BaseRewardModel

_DEFAULT_MODEL = "Skywork/Skywork-Reward-Llama-3.1-8B"


class SkyworkRewardModel(BaseRewardModel):
    """Local Hugging Face reward model scored on GPU."""

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        *,
        device_map: str = "auto",
        dtype: str = "bfloat16",
        max_length: int = 4096,
    ) -> None:
        try:
            import torch  # noqa: PLC0415
            from transformers import (  # noqa: PLC0415
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )
        except ImportError as e:  # pragma: no cover
            raise ImportError("Install the RM extra: pip install 'open-argo[rm]'") from e

        self._torch = torch
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            device_map=device_map,
            dtype=getattr(torch, dtype),
            num_labels=1,
        )
        self.model.eval()

    def score(self, prompt: str, completion: str) -> float:
        conv = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ]
        inputs = self.tokenizer.apply_chat_template(
            conv,
            tokenize=True,
            return_dict=True,  # transformers 5.x returns a BatchEncoding, not a bare tensor
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to(self.model.device)
        with self._torch.no_grad():
            logits = self.model(**inputs).logits  # shape [1, 1]
        return float(logits[0][0].item())
