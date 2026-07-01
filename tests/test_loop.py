"""End-to-end offline loop: OPRO with mocks should raise held-out agreement."""

from open_argo.config.schema import RunConfig
from open_argo.data.loaders import load_pairs
from open_argo.data.precompute import precompute_p_rm
from open_argo.data.splits import train_eval_split
from open_argo.eval.evaluator import held_out_agreement
from open_argo.judge.mock import MockJudge
from open_argo.optimizer.opro import OPROOptimizer
from open_argo.policy.mock import MockPolicy
from open_argo.reward_model.mock import MockRewardModel
from open_argo.scoring.scorer import ScoreObjective, Scorer


def test_opro_improves_agreement_over_random_start():
    rm = MockRewardModel()
    pairs = load_pairs("synthetic", limit=300)
    pairs = precompute_p_rm(pairs, rm, show_progress=False)
    pool, eval_pairs = train_eval_split(pairs, eval_size=80, seed=0)

    scorer = Scorer(MockJudge(), objective=ScoreObjective.KL_SOFTLABELS)
    opt = OPROOptimizer(MockPolicy(seed=1), selection_strategy="two_pool", n_rubrics=8)

    best = None
    for _ in range(12):
        result = opt.step(scorer, pool.sample_batch(32))
        best = result.best_rubric

    agree = held_out_agreement(scorer, best, eval_pairs)
    # The aligned rubric is discoverable; agreement should be well above chance.
    assert agree.accuracy > 0.8
    assert agree.ci_low <= agree.accuracy <= agree.ci_high


def test_runner_mock_smoke(tmp_path):
    from open_argo.runner import run

    cfg = RunConfig(mock=True)
    cfg.data.source = "synthetic"
    cfg.data.pool_size = 200
    cfg.data.batch_B = 32
    cfg.data.eval_size = 60
    cfg.optimizer.steps = 5
    cfg.output_dir = str(tmp_path / "run")

    summary = run(cfg)
    assert summary["best_held_out_accuracy"] > 0.5
    assert (tmp_path / "run" / "final_rubric.json").exists()
    assert (tmp_path / "run" / "trajectory.jsonl").exists()
