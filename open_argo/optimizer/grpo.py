"""GRPO optimizer (v2) — real RL weight updates on the policy.

Same :class:`~open_argo.optimizer.base.Optimizer` interface as OPRO; nothing else
in the repo changes when you swap it in. This is a documented stub: the design is
fixed but the training loop is left for v2 (SPEC §7, §11).

Plan (documented so the stub is unambiguous to implement):

* Policy = Qwen3 dense (14B/32B) *thinking* + LoRA (via ``peft``). Dense for
  trainability; MoE + harmony + MXFP4 make gpt-oss awkward to LoRA.
* Trainer = TRL's ``GRPOTrainer`` — no value model, group-relative advantages,
  and it handles the non-differentiable reward (the scorer runs a full judge
  pass; there is no gradient through it).
* Reward = ``scorer.score_rubric(rubric, batch)`` — the IDENTICAL scorer as v1.
  The reward function decodes each sampled generation into a Rubric (reusing the
  LLMPolicy JSON parser) and returns the scorer's scalar.
* Runs alongside the OPRO meta-prompt (the meta-prompt still primes generations).
* Ablation falls out for free: OPRO vs GRPO at equal scorer budget.

Requires the ``grpo`` extra: ``pip install 'open-argo[grpo]'``.
"""

from __future__ import annotations

from open_argo.data.schema import Pair
from open_argo.optimizer.base import StepResult
from open_argo.scoring.scorer import Scorer


class GRPOOptimizer:
    """GRPO is implemented as a training run, not a per-step meta-prompt optimizer.

    Unlike OPRO, GRPO runs its own TRL training loop, so it lives in
    ``open_argo.grpo.run_grpo`` rather than the per-step ``Optimizer`` interface.
    Use the CLI: ``open-argo -c <config> grpo``. It still depends only on the
    Scorer (the reward function calls ``scorer.score_rubric``).
    """

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "GRPO runs as a training loop, not a per-step optimizer. "
            "Use `open-argo -c <config> grpo` (open_argo.grpo.run_grpo)."
        )

    def step(self, scorer: Scorer, batch: list[Pair]) -> StepResult:  # pragma: no cover
        raise NotImplementedError
