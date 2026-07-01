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

from open_argo.data.schema import Pair
from open_argo.judge.base import Judge
from open_argo.rubric import Rubric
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
    ) -> None:
        if mode not in ("pointwise", "pairwise"):
            raise ValueError(f"mode must be 'pointwise' or 'pairwise', got {mode!r}")
        self.judge = judge
        self.objective = ScoreObjective(objective)
        self.label_source = LabelSource(label_source)
        self.judge_beta = judge_beta
        self.mode = mode

    # ------------------------------------------------------------------ #
    # Judge preferences
    # ------------------------------------------------------------------ #
    def judge_prefs(self, rubric: Rubric, pairs: list[Pair]) -> list[float]:
        """Return the judge's P(y1 > y2) under ``rubric`` for each pair.

        In ``pointwise`` mode (default) each unique (prompt, completion) is
        graded once per step via a dedup dict, then combined with Bradley-Terry
        — a completion appearing in several pairs is not re-graded (SPEC §5).
        """
        if self.mode == "pairwise":
            return [
                self.judge.pref_prob(p.prompt, p.y1, p.y2, rubric, beta=self.judge_beta)
                for p in pairs
            ]

        grade_cache: dict[tuple[str, str], float] = {}

        def grade(prompt: str, completion: str) -> float:
            key = (prompt, completion)
            if key not in grade_cache:
                grade_cache[key] = self.judge.grade(prompt, completion, rubric)
            return grade_cache[key]

        return [
            bradley_terry(
                grade(p.prompt, p.y1), grade(p.prompt, p.y2), beta=self.judge_beta
            )
            for p in pairs
        ]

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
            target = self._target(pair)
            if target is None:
                continue
            if self.objective is ScoreObjective.KL_SOFTLABELS:
                terms.append(-kl_bernoulli(target, p_judge))
            else:  # ACCURACY
                terms.append(agreement_accuracy(target, p_judge))
        if not terms:
            return 0.0
        return sum(terms) / len(terms)

    def _target(self, pair: Pair) -> float | None:
        if self.label_source is LabelSource.RM:
            return pair.p_rm
        return None if pair.human_label is None else float(pair.human_label)
