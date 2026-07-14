"""OPRO optimizer (v1) — the meta-prompt *is* the optimizer.

The policy is frozen. Improvement comes entirely from step 4 of the paper's
loop: past (rubric, score) attempts are fed back to shape the next round
(OPRO-style). Canonical OPRO meta-prompt conventions we follow (SPEC §6):

* trajectory sorted ASCENDING by score (best last, nearest the generation point);
* scores shown as INTEGERS (score × 100), not long decimals;
* an explicit "write a NEW rubric, different from those above, that scores
  higher than {best}" diversity nudge, plus moderate temperature.

Full rubrics are long, so the trajectory stores the compact form (criteria names
+ scoring-scheme summary + score) rather than full rubric text — the one forced
deviation from vanilla OPRO, where candidates are one-liners.
"""

from __future__ import annotations

from open_argo.data.schema import Pair
from open_argo.optimizer.base import StepResult
from open_argo.optimizer.selection import SelectionStrategy, make_selection_strategy
from open_argo.policy.base import Policy
from open_argo.rubric import Rubric
from open_argo.scoring.scorer import Scorer

_HEADER = (
    "You are optimizing a grading RUBRIC. A frozen LLM judge will read your "
    "rubric and grade responses with it; we then check whether the judge's "
    "resulting preferences match a target reward model's preferences. Your rubric "
    "is scored by that agreement — HIGHER IS BETTER. Below are previous rubrics "
    "and their agreement scores, ordered worst to best."
)


def _display_score(score: float) -> str:
    """Present an objective score as score × 100 with one decimal.

    Vanilla OPRO shows integers, but our KL objective lives in a narrow band
    (e.g. -0.030 to -0.020, and residual-boosting stages move it by ~0.002), so
    pure integers would render every candidate identically and give the
    meta-prompt no gradient. One decimal keeps the OPRO "small readable numbers"
    property while preserving the differences that matter.
    """
    return f"{score * 100:.1f}"


def build_meta_prompt(
    trajectory: list[tuple[Rubric, float]],
    best_score: float,
    preamble: str | None = None,
) -> str:
    """Assemble the OPRO meta-prompt from the retained trajectory.

    ``trajectory`` must already be sorted ascending by score (best last), as the
    selection strategy returns it. ``preamble`` is optional task context injected
    right after the header — the residual-boosting driver uses it to describe
    the already-committed rubrics and show pairs the ensemble gets wrong. Pure
    function — unit-tested directly.
    """
    lines = [_HEADER, ""]
    if preamble:
        lines += [preamble, ""]
    if not trajectory:
        lines.append("(No previous rubrics yet — propose a strong first attempt.)")
    else:
        for rubric, score in trajectory:
            lines.append(f"## Rubric — agreement score: {_display_score(score)}")
            lines.append(rubric.compact())
            lines.append("")
    lines.append(
        f"Write a NEW rubric, DIFFERENT from all of those above, that scores "
        f"higher than {_display_score(best_score)}. Focus on what the target "
        f"reward model seems to actually value."
    )
    return "\n".join(lines)


class OPROOptimizer:
    """Frozen-policy OPRO optimizer implementing the :class:`Optimizer` interface."""

    def __init__(
        self,
        policy: Policy,
        *,
        selection_strategy: str = "global_topk",
        n_rubrics: int = 8,
        top_k: int = 12,
        temperature: float = 0.8,
        elite_size: int = 4,
        recent_size: int = 8,
        preamble: str | None = None,
    ) -> None:
        self.policy = policy
        self.n_rubrics = n_rubrics
        self.temperature = temperature
        self.preamble = preamble
        self.selection: SelectionStrategy = make_selection_strategy(
            selection_strategy,
            k=top_k,
            elite_size=elite_size,
            recent_size=recent_size,
        )
        self._step_idx = 0

    def step(self, scorer: Scorer, batch: list[Pair]) -> StepResult:
        best = self.selection.best()
        best_score = best[1] if best is not None else 0.0

        meta_prompt = build_meta_prompt(
            self.selection.trajectory(), best_score, preamble=self.preamble
        )
        candidates = self.policy.generate(
            meta_prompt, n=self.n_rubrics, temperature=self.temperature
        )

        scored = [(r, scorer.score_rubric(r, batch)) for r in candidates]
        self.selection.add(scored)

        best = self.selection.best()
        if best is None:
            # Policy produced no parseable rubric this step and none ever before.
            best = (
                candidates[0] if candidates else _empty_rubric(),
                float("-inf"),
            )

        self._step_idx += 1
        return StepResult(
            step=self._step_idx - 1,
            candidates=scored,
            best=best,
            extra={"n_candidates": len(candidates), "meta_prompt": meta_prompt},
        )


def _empty_rubric() -> Rubric:
    from open_argo.rubric import Criterion

    return Rubric(
        criteria=[Criterion(name="placeholder", description="no rubric produced")],
        scoring_scheme="grade 0-10",
    )
