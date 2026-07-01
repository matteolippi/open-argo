"""OPRO meta-prompt assembly and selection-strategy retention."""

from open_argo.optimizer.opro import build_meta_prompt
from open_argo.optimizer.selection import GlobalTopK, TwoPool, make_selection_strategy
from open_argo.rubric import Criterion, Rubric


def _rubric(name: str) -> Rubric:
    return Rubric(
        criteria=[Criterion(name=name, description=f"look for {name}")],
        scoring_scheme="grade 0-10",
    )


def test_meta_prompt_orders_ascending_best_last():
    traj = [(_rubric("low"), 0.40), (_rubric("high"), 0.80)]
    prompt = build_meta_prompt(traj, best_score=0.80)
    # best (high) must appear AFTER low — nearest the generation point.
    assert prompt.index("high") > prompt.index("low")


def test_meta_prompt_scores_are_integers():
    traj = [(_rubric("a"), 0.764)]
    prompt = build_meta_prompt(traj, best_score=0.764)
    assert "agreement score: 76" in prompt
    assert "0.764" not in prompt  # no long decimals


def test_meta_prompt_has_diversity_nudge():
    prompt = build_meta_prompt([(_rubric("a"), 0.5)], best_score=0.5)
    assert "DIFFERENT" in prompt
    assert "higher than 50" in prompt


def test_meta_prompt_empty_trajectory():
    prompt = build_meta_prompt([], best_score=0.0)
    assert "No previous rubrics" in prompt


def test_global_topk_keeps_best_and_dedups():
    strat = GlobalTopK(k=2)
    strat.add([(_rubric("a"), 0.3), (_rubric("b"), 0.9)])
    strat.add([(_rubric("b"), 0.9), (_rubric("c"), 0.5)])  # b is a duplicate
    traj = strat.trajectory()
    assert len(traj) == 2  # bounded by k
    scores = [s for _, s in traj]
    assert scores == sorted(scores)  # ascending
    assert strat.best()[1] == 0.9


def test_two_pool_tracks_all_time_best():
    strat = TwoPool(elite_size=2, recent_size=2)
    strat.add([(_rubric("a"), 0.9)])
    strat.add([(_rubric("b"), 0.2)])
    strat.add([(_rubric("c"), 0.4)])
    # 'a' has scrolled out of the recent FIFO but must survive in the elite pool.
    assert strat.best()[1] == 0.9
    assert any(r.criteria[0].name == "a" for r, _ in strat.trajectory())


def test_factory_forwards_only_accepted_kwargs():
    # global_topk ignores elite_size/recent_size without error.
    strat = make_selection_strategy("global_topk", k=5, elite_size=3, recent_size=7)
    assert isinstance(strat, GlobalTopK)
    assert strat.k == 5
