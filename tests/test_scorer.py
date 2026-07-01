"""Scorer behavior with the mock judge, including pointwise dedup."""

from open_argo.data.schema import Pair
from open_argo.judge.base import BaseJudge
from open_argo.rubric import Criterion, Rubric
from open_argo.scoring.scorer import ScoreObjective, Scorer


def _good_rubric():
    return Rubric(
        criteria=[
            Criterion(name="completeness", description="Reward thorough, complete answers."),
            Criterion(name="example", description="Reward a concrete worked example."),
        ],
        scoring_scheme="Grade 0-10 by completeness and worked examples.",
    )


def _empty_signal_rubric():
    return Rubric(
        criteria=[Criterion(name="tone", description="Reward a polite tone.")],
        scoring_scheme="Grade 0-10 on tone.",
    )


def _pairs():
    good = "Here is a thorough step-by-step explanation with a concrete example."
    bad = "It depends."
    return [
        Pair(prompt="q1", y1=good, y2=bad, p_rm=0.95, human_label=1),
        Pair(prompt="q2", y1=good, y2=bad, p_rm=0.90, human_label=1),
    ]


def test_good_rubric_scores_higher_than_empty():
    from open_argo.judge.mock import MockJudge

    scorer = Scorer(MockJudge(), objective=ScoreObjective.ACCURACY)
    good = scorer.score_rubric(_good_rubric(), _pairs())
    empty = scorer.score_rubric(_empty_signal_rubric(), _pairs())
    assert good > empty
    assert good == 1.0  # aligned rubric reproduces the RM's choice on every pair


def test_kl_objective_is_higher_for_aligned_rubric():
    from open_argo.judge.mock import MockJudge

    scorer = Scorer(MockJudge(), objective=ScoreObjective.KL_SOFTLABELS)
    good = scorer.score_rubric(_good_rubric(), _pairs())
    empty = scorer.score_rubric(_empty_signal_rubric(), _pairs())
    assert good > empty  # -mean KL: closer to 0 is better


def test_pointwise_dedup_grades_each_completion_once():
    class CountingJudge(BaseJudge):
        def __init__(self):
            self.calls = 0

        def grade(self, prompt, completion, rubric):
            self.calls += 1
            return float(len(completion))

    judge = CountingJudge()
    scorer = Scorer(judge, mode="pointwise")
    # Same two completions reused across both pairs → 2 unique, not 4 grades.
    same_good, same_bad = "aaaa", "bb"
    pairs = [
        Pair(prompt="q", y1=same_good, y2=same_bad, p_rm=0.8),
        Pair(prompt="q", y1=same_good, y2=same_bad, p_rm=0.8),
    ]
    scorer.judge_prefs(_good_rubric(), pairs)
    assert judge.calls == 2


def test_missing_target_pairs_are_skipped():
    from open_argo.judge.mock import MockJudge

    scorer = Scorer(MockJudge(), objective=ScoreObjective.ACCURACY)
    pairs = [Pair(prompt="q", y1="a thorough example", y2="no", p_rm=None)]
    assert scorer.score_rubric(_good_rubric(), pairs) == 0.0
