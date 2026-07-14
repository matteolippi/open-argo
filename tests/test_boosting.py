"""Tests for the residual-boosting ensemble (scoring/ensemble.py, boosting.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from open_argo.data.schema import Pair
from open_argo.judge.mock import MockJudge
from open_argo.rubric import Criterion, Rubric
from open_argo.scoring.ensemble import EnsembleScorer, fit_alphas
from open_argo.scoring.scorer import Scorer


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# --------------------------------------------------------------------------- #
# fit_alphas
# --------------------------------------------------------------------------- #
def test_fit_alphas_recovers_true_weights():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    true = np.array([1.5, -0.8])
    p = _sigmoid(X @ true)  # exact soft labels -> recoverable
    a = fit_alphas(p, X, ridge=1e-6)
    assert np.allclose(a, true, atol=0.05)


def test_fit_alphas_offset_fits_only_residual():
    rng = np.random.default_rng(1)
    d1 = rng.normal(size=400)
    d2 = rng.normal(size=400)
    p = _sigmoid(2.0 * d1 + 1.0 * d2)
    # With stage 1's contribution frozen as an offset, the candidate fit should
    # recover stage 2's weight only.
    a = fit_alphas(p, d2, offset=2.0 * d1, ridge=1e-6)
    assert math.isclose(a[0], 1.0, abs_tol=0.05)


def test_fit_alphas_degenerate_diffs_give_zero():
    p = np.full(50, 0.7)
    a = fit_alphas(p, np.zeros(50))
    assert a[0] == 0.0


def test_fit_alphas_negative_weight_for_anti_preferred_feature():
    rng = np.random.default_rng(2)
    d = rng.normal(size=300)
    p = _sigmoid(-1.2 * d)  # the RM DISLIKES what this rubric grades highly
    a = fit_alphas(p, d, ridge=1e-6)
    assert a[0] < -1.0


# --------------------------------------------------------------------------- #
# EnsembleScorer against the mock judge/RM feature structure
# --------------------------------------------------------------------------- #
_LENGTH_RUBRIC = Rubric(
    criteria=[Criterion(name="completeness", description="thorough complete answers")],
    scoring_scheme="Grade 0-10 by thoroughness.",
)
_EXAMPLE_RUBRIC = Rubric(
    criteria=[Criterion(name="worked_example", description="has a concrete example")],
    scoring_scheme="Grade 0-10 by presence of worked examples.",
)


def _mock_pairs(n=60, seed=0):
    """Pairs whose 'RM' rewards length + examples (matching MockJudge's features)."""
    import random

    rng = random.Random(seed)
    judge = MockJudge()
    both = Rubric(
        criteria=[
            Criterion(name="completeness", description="thorough detail"),
            Criterion(name="worked_example", description="concrete example"),
        ],
        scoring_scheme="Sum on 0-10.",
    )
    pairs = []
    for i in range(n):
        n1, n2 = rng.randint(3, 60), rng.randint(3, 60)
        y1 = "word " * n1 + ("for instance, consider this. " if rng.random() < 0.5 else "")
        y2 = "word " * n2 + ("for instance, consider this. " if rng.random() < 0.5 else "")
        g1, g2 = judge.grade("q", y1, both), judge.grade("q", y2, both)
        p_rm = _sigmoid(0.8 * (g1 - g2))
        pairs.append(Pair(prompt=f"q{i}", y1=y1, y2=y2, p_rm=float(p_rm)))
    return pairs


def test_ensemble_residual_stage_improves_fit():
    scorer = Scorer(MockJudge(), max_concurrency=1)
    ens = EnsembleScorer(scorer)
    pairs = _mock_pairs()

    s1 = ens.score_rubric(_LENGTH_RUBRIC, pairs)  # candidate vs empty ensemble
    ens.commit(_LENGTH_RUBRIC, pairs)
    kl_after_1 = -_ensemble_objective(ens, pairs)

    # The residual candidate (examples) must beat re-proposing the committed
    # criterion — the whole point of boosting.
    s_residual = ens.score_rubric(_EXAMPLE_RUBRIC, pairs)
    s_repeat = ens.score_rubric(_LENGTH_RUBRIC, pairs)
    assert s_residual > s_repeat

    ens.commit(_EXAMPLE_RUBRIC, pairs)
    kl_after_2 = -_ensemble_objective(ens, pairs)
    assert kl_after_2 < kl_after_1  # adding the missing feature reduces KL
    assert s1 <= 0.0  # objective is -KL, bounded above by 0


def _ensemble_objective(ens: EnsembleScorer, pairs) -> float:
    from open_argo.scoring.metrics import kl_bernoulli

    t = ens.targets(pairs)
    q = ens.ensemble_prefs(pairs)
    return -float(np.mean([kl_bernoulli(ti, qi) for ti, qi in zip(t, q)]))


def test_ensemble_caches_committed_grades():
    calls = {"n": 0}

    class CountingJudge(MockJudge):
        def grade(self, prompt, completion, rubric):
            calls["n"] += 1
            return super().grade(prompt, completion, rubric)

    scorer = Scorer(CountingJudge(), max_concurrency=1)
    ens = EnsembleScorer(scorer)
    pairs = _mock_pairs(n=20)

    ens.commit(_LENGTH_RUBRIC, pairs)
    first = calls["n"]
    ens.ensemble_prefs(pairs)  # same rubric, same completions -> all cached
    assert calls["n"] == first


def test_ensemble_requires_pointwise_mode():
    with pytest.raises(ValueError, match="pointwise"):
        EnsembleScorer(Scorer(MockJudge(), mode="pairwise"))


# --------------------------------------------------------------------------- #
# Driver pieces
# --------------------------------------------------------------------------- #
def test_residual_preamble_mentions_committed_and_examples():
    from open_argo.boosting import build_residual_preamble

    scorer = Scorer(MockJudge(), max_concurrency=1)
    ens = EnsembleScorer(scorer)
    pairs = _mock_pairs(n=30)
    ens.commit(_LENGTH_RUBRIC, pairs)

    text = build_residual_preamble(ens, pairs, n_examples=3, example_chars=100)
    assert "completeness" in text
    assert "RESIDUAL" in text
    assert text.count("### Example") == 3
    assert "RM prefers" in text


def test_paired_bootstrap_delta_sign():
    from open_argo.boosting import paired_bootstrap_delta

    old = np.zeros(200)
    new = np.zeros(200)
    new[:80] = 1.0  # clear improvement on matched samples
    delta, lo, hi = paired_bootstrap_delta(new, old, seed=0)
    assert delta == pytest.approx(0.4)
    assert lo > 0.0 < hi


def test_run_boost_mock_end_to_end(tmp_path):
    from open_argo.boosting import run_boost
    from open_argo.config.schema import RunConfig

    cfg = RunConfig(mock=True, output_dir=str(tmp_path / "boost"))
    cfg.data.source = "synthetic"
    cfg.data.pool_size = 200
    cfg.data.batch_B = 24
    cfg.data.eval_size = 60
    cfg.boost.stages = 2
    cfg.boost.steps_per_stage = 2
    cfg.boost.probe_size = 100
    cfg.boost.n_residual_examples = 2

    summary = run_boost(cfg)
    assert len(summary["stage_results"]) == 2
    assert (tmp_path / "boost" / "ensemble.json").exists()
    assert (tmp_path / "boost" / "stages" / "stage_2_preamble.txt").exists()
    assert summary["stage_results"][1]["delta_ci"][0] <= summary["stage_results"][1][
        "delta_vs_prev"
    ] <= summary["stage_results"][1]["delta_ci"][1]
