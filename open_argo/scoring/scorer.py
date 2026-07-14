"""The Scorer: how well does a rubric make the judge reproduce the RM?

This is the heart of the system. Both optimizers (OPRO in v1, GRPO in v2) depend
ONLY on the Scorer — they never touch the judge or RM directly. Swapping
optimizers therefore changes nothing here.

For each pair the judge produces a soft preference ``p_judge`` under the rubric,
which is compared to the target preference (the RM's ``p_rm`` by default, or the
raw human label for the RM-vs-human ablation). The scalar the optimizer
maximizes is either negative mean KL (the paper's objective) or mean agreement
accuracy.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

from open_argo.data.schema import Pair
from open_argo.rubric import Rubric

if TYPE_CHECKING:  # type-only: importing Judge at runtime would be circular
    # (judge.base needs scoring.metrics, whose package init imports this module)
    from open_argo.judge.base import Judge
from open_argo.scoring.metrics import agreement_accuracy, bradley_terry, kl_bernoulli


class ScoreObjective(str, Enum):
    """What the optimizer maximizes."""

    KL_SOFTLABELS = "kl_softlabels"  # maximize -mean KL(target || judge); the paper's objective
    ACCURACY = "accuracy"  # maximize mean argmax-agreement


class LabelSource(str, Enum):
    """Which target the rubric is fit against (SPEC §8 ablation)."""

    RM = "rm"  # p_rm — soft RM preferences (default; the paper's headline)
    HUMAN = "human"  # raw human labels (the weaker baseline)


class Scorer:
    """Scores rubrics by judge-vs-target agreement over a batch of pairs."""

    def __init__(
        self,
        judge: Judge,
        *,
        objective: ScoreObjective = ScoreObjective.KL_SOFTLABELS,
        label_source: LabelSource = LabelSource.RM,
        judge_beta: float = 0.2,
        mode: str = "pointwise",
        max_concurrency: int = 16,
    ) -> None:
        if mode not in ("pointwise", "pairwise"):
            raise ValueError(f"mode must be 'pointwise' or 'pairwise', got {mode!r}")
        self.judge = judge
        self.objective = ScoreObjective(objective)
        self.label_source = LabelSource(label_source)
        self.judge_beta = judge_beta
        self.mode = mode
        # Judge calls are network-bound (HTTP to a served model); grading many
        # completions concurrently keeps the judge busy instead of one-at-a-time.
        self.max_concurrency = max(1, max_concurrency)

    # ------------------------------------------------------------------ #
    # Judge preferences
    # ------------------------------------------------------------------ #
    def judge_prefs(self, rubric: Rubric, pairs: list[Pair]) -> list[float]:
        """Return the judge's P(y1 > y2) under ``rubric`` for each pair.

        In ``pointwise`` mode (default) each unique (prompt, completion) is
        graded once per step, then combined with Bradley-Terry — a completion
        appearing in several pairs is not re-graded (SPEC §5). Unique completions
        are graded concurrently (up to ``max_concurrency``) since judge calls are
        network-bound.
        """
        if self.mode == "pairwise":
            return self._map(
                pairs,
                lambda p: self.judge.pref_prob(
                    p.prompt, p.y1, p.y2, rubric, beta=self.judge_beta
                ),
            )

        # Dedup completions across the batch, grade the unique ones concurrently.
        items = [(p.prompt, p.y1) for p in pairs] + [(p.prompt, p.y2) for p in pairs]
        grades = self.grade_completions(rubric, items)
        n = len(pairs)
        return [
            bradley_terry(g1, g2, beta=self.judge_beta)
            for g1, g2 in zip(grades[:n], grades[n:], strict=True)
        ]

    def grade_completions(
        self, rubric: Rubric, items: list[tuple[str, str]]
    ) -> list[float]:
        """Grade ``(prompt, completion)`` items under ``rubric``, one grade each.

        Duplicates are graded once (pointwise dedup, SPEC §5) and grading runs
        concurrently. This is the raw-grade primitive: ``judge_prefs`` builds
        Bradley-Terry preferences on top of it, and the boosting ensemble
        (``scoring/ensemble.py``) uses it directly with its own cross-step cache.
        """
        unique = list(dict.fromkeys(items))
        grades = self._map(unique, lambda k: self.judge.grade(k[0], k[1], rubric))
        lookup = dict(zip(unique, grades, strict=True))
        return [lookup[it] for it in items]

    def _map(self, items: list, fn):
        """Apply ``fn`` over ``items``, concurrently when it helps, preserving order."""
        if self.max_concurrency == 1 or len(items) <= 1:
            return [fn(x) for x in items]
        from concurrent.futures import ThreadPoolExecutor

        workers = min(self.max_concurrency, len(items))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(fn, items))

    # ------------------------------------------------------------------ #
    # The scalar the optimizer maximizes
    # ------------------------------------------------------------------ #
    def score_rubric(self, rubric: Rubric, batch: list[Pair]) -> float:
        """Mean agreement between the judge (under ``rubric``) and the target.

        Higher is always better. Pairs missing the required target label are
        skipped; if none remain the score is 0.0.
        """
        prefs = self.judge_prefs(rubric, batch)
        terms: list[float] = []
        for pair, p_judge in zip(batch, prefs, strict=True):
            target = self.target(pair)
            if target is None:
                continue
            if self.objective is ScoreObjective.KL_SOFTLABELS:
                terms.append(-kl_bernoulli(target, p_judge))
            else:  # ACCURACY
                terms.append(agreement_accuracy(target, p_judge))
        if not terms:
            return 0.0
        return sum(terms) / len(terms)

    def target(self, pair: Pair) -> float | None:
        """The soft preference the rubric is fit against (p_rm or human label)."""
        if self.label_source is LabelSource.RM:
            return pair.p_rm
        return None if pair.human_label is None else float(pair.human_label)
