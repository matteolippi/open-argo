"""Build ARGO components from config and run the OPRO loop end to end.

This is the orchestration glue: it constructs the (swappable) RM, judge, policy,
scorer, and optimizer from a :class:`RunConfig`, prepares data (offline RM
precompute + train/eval split), runs the optimization loop, and writes all
artifacts (trajectory, per-step best-rubric dumps, the accuracy-over-steps plot).
"""

from __future__ import annotations

import json
from pathlib import Path

from open_argo.config.schema import RunConfig
from open_argo.data.loaders import load_jsonl, load_pairs, save_jsonl
from open_argo.data.precompute import precompute_p_rm
from open_argo.data.schema import Pair
from open_argo.data.splits import train_eval_split
from open_argo.eval.evaluator import AgreementResult, held_out_agreement
from open_argo.judge.base import Judge
from open_argo.optimizer.opro import OPROOptimizer
from open_argo.policy.base import Policy
from open_argo.reward_model.base import RewardModel
from open_argo.scoring.scorer import LabelSource, ScoreObjective, Scorer


# --------------------------------------------------------------------------- #
# Component builders (each swappable piece constructed from its config block)
# --------------------------------------------------------------------------- #
def build_reward_model(cfg: RunConfig) -> RewardModel:
    kind = "mock" if cfg.mock else cfg.rm.type
    if kind == "mock":
        from open_argo.reward_model.mock import MockRewardModel

        return MockRewardModel()
    from open_argo.reward_model.skywork import SkyworkRewardModel

    return SkyworkRewardModel(cfg.rm.name)


def build_judge(cfg: RunConfig) -> Judge:
    kind = "mock" if cfg.mock else cfg.judge.type
    if kind == "mock":
        from open_argo.judge.mock import MockJudge

        return MockJudge(scale_max=cfg.judge.scale_max)
    from open_argo.backends.openai_compat import OpenAICompatBackend
    from open_argo.judge.llm import LLMJudge

    backend = OpenAICompatBackend(
        cfg.judge.name,
        base_url=cfg.judge.backend.base_url,
        api_key=cfg.judge.backend.api_key,
    )
    return LLMJudge(
        backend,
        scale_max=cfg.judge.scale_max,
        reasoning_effort=cfg.judge.reasoning_effort,
    )


def build_policy(cfg: RunConfig) -> Policy:
    kind = "mock" if cfg.mock else cfg.policy.type
    if kind == "mock":
        from open_argo.policy.mock import MockPolicy

        return MockPolicy(seed=cfg.seed)
    from open_argo.backends.openai_compat import OpenAICompatBackend
    from open_argo.policy.llm import LLMPolicy

    # reuse_judge: the frozen policy is the judge's own model+endpoint (OPRO-first,
    # one server). Otherwise use the policy's own model+backend (separate, e.g. a
    # dense Qwen3 model for GRPO).
    name = cfg.judge.name if cfg.policy.reuse_judge else cfg.policy.name
    backend_cfg = cfg.judge.backend if cfg.policy.reuse_judge else cfg.policy.backend
    backend = OpenAICompatBackend(
        name, base_url=backend_cfg.base_url, api_key=backend_cfg.api_key
    )
    return LLMPolicy(backend, reasoning_effort=cfg.policy.reasoning_effort)


def build_scorer(cfg: RunConfig, judge: Judge) -> Scorer:
    return Scorer(
        judge,
        objective=ScoreObjective(cfg.scorer.objective),
        label_source=LabelSource(cfg.scorer.label_source),
        judge_beta=cfg.judge.beta,
        mode=cfg.scorer.mode,
        max_concurrency=cfg.scorer.max_concurrency,
    )


def build_optimizer(cfg: RunConfig, policy: Policy) -> OPROOptimizer:
    if cfg.optimizer.type == "grpo":
        from open_argo.optimizer.grpo import GRPOOptimizer

        return GRPOOptimizer()  # raises NotImplementedError (v2 stub)
    o = cfg.optimizer
    return OPROOptimizer(
        policy,
        selection_strategy=o.selection_strategy,
        n_rubrics=o.n_rubrics,
        top_k=o.top_k,
        temperature=o.temperature,
        elite_size=o.elite_size,
        recent_size=o.recent_size,
    )


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def prepare_pairs(cfg: RunConfig, rm: RewardModel | None = None) -> list[Pair]:
    """Load pairs and ensure ``p_rm`` is filled (offline precompute if needed).

    The reward model is loaded lazily: if a precompute file with raw scores (or
    p_rm) already exists, the RM is never built — so a cached run does not pull
    the 8B RM onto the GPUs the judge is serving on. ``rm`` may be a callable that
    returns a RewardModel, built only when precompute is actually required.
    """
    if cfg.data.precompute_path and Path(cfg.data.precompute_path).exists():
        pairs = load_jsonl(cfg.data.precompute_path)
        if pairs and pairs[0].rm_score1 is not None:
            # Raw scores stored -> recompute p_rm at the config's beta cheaply,
            # so beta is a live calibration knob without re-running the RM.
            from open_argo.data.precompute import recompute_p_rm

            return recompute_p_rm(pairs, cfg.rm.beta)
        if pairs and pairs[0].p_rm is not None:
            return pairs
        # Precompute file lacks p_rm and raw scores — fall through and compute it.

    pairs = load_pairs(cfg.data.source, limit=cfg.data.pool_size, path=cfg.data.path)
    if rm is None:
        rm = build_reward_model(cfg)  # only now do we need the RM on a GPU
    elif callable(rm) and not hasattr(rm, "score"):
        rm = rm()
    pairs = precompute_p_rm(pairs, rm, beta=cfg.rm.beta)
    if cfg.data.precompute_path:
        save_jsonl(pairs, cfg.data.precompute_path)
    return pairs


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #
def run(cfg: RunConfig) -> dict:
    """Run the full OPRO loop and write artifacts. Returns a summary dict."""
    out_dir = Path(cfg.output_dir)
    (out_dir / "rubrics").mkdir(parents=True, exist_ok=True)

    judge = build_judge(cfg)
    policy = build_policy(cfg)
    scorer = build_scorer(cfg, judge)
    optimizer = build_optimizer(cfg, policy)

    # RM is built lazily inside prepare_pairs, only if precompute is missing.
    pairs = prepare_pairs(cfg)
    pool, eval_pairs = train_eval_split(pairs, cfg.data.eval_size, seed=cfg.data.seed)
    print(f"[open-argo] pool={len(pool)} eval={len(eval_pairs)} pairs", flush=True)

    wandb_run = _maybe_init_wandb(cfg)

    steps: list[int] = []
    accuracies: list[float] = []
    ci_low: list[float] = []
    ci_high: list[float] = []
    trajectory_log = out_dir / "trajectory.jsonl"
    best_overall: tuple[float, AgreementResult | None] = (float("-inf"), None)

    with open(trajectory_log, "w", encoding="utf-8") as log_f:
        for step in range(cfg.optimizer.steps):
            batch = pool.sample_batch(cfg.data.batch_B, resample=cfg.data.resample_B)
            result = optimizer.step(scorer, batch)

            record = {
                "step": step,
                "best_train_score": result.best_score,
                "n_candidates": result.extra.get("n_candidates"),
            }

            if step % cfg.eval_every == 0 or step == cfg.optimizer.steps - 1:
                agree = held_out_agreement(scorer, result.best_rubric, eval_pairs)
                steps.append(step)
                accuracies.append(agree.accuracy)
                ci_low.append(agree.ci_low)
                ci_high.append(agree.ci_high)
                record.update(
                    held_out_accuracy=agree.accuracy,
                    held_out_ci=[agree.ci_low, agree.ci_high],
                )
                print(
                    f"[open-argo] step {step:>3} | "
                    f"train {result.best_score:+.3f} | held-out {agree}",
                    flush=True,
                )
                if agree.accuracy > best_overall[0]:
                    best_overall = (agree.accuracy, agree)
                    _dump_rubric(out_dir / "final_rubric.json", result.best_rubric)

            _dump_rubric(out_dir / "rubrics" / f"step_{step:03d}.json", result.best_rubric)
            log_f.write(json.dumps(record) + "\n")
            if wandb_run is not None:
                wandb_run.log(record)

    _write_plot(out_dir, steps, accuracies, ci_low, ci_high)
    _dump_config(out_dir, cfg)
    if wandb_run is not None:
        wandb_run.finish()

    summary = {
        "best_held_out_accuracy": best_overall[0],
        "best_held_out_ci": (
            [best_overall[1].ci_low, best_overall[1].ci_high] if best_overall[1] else None
        ),
        "steps_run": cfg.optimizer.steps,
        "output_dir": str(out_dir),
    }
    print(f"[open-argo] done. best held-out agreement: {best_overall[0]:.1%}")
    return summary


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _dump_rubric(path: Path, rubric) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rubric.model_dump_json(indent=2), encoding="utf-8")


def _dump_config(out_dir: Path, cfg: RunConfig) -> None:
    import yaml

    (out_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(), sort_keys=False), encoding="utf-8"
    )


def _write_plot(out_dir, steps, accuracies, ci_low, ci_high) -> None:
    if not steps:
        return
    try:
        from open_argo.eval.plots import plot_agreement_over_steps

        plot_agreement_over_steps(
            steps, accuracies, out_dir / "agreement.png", ci_low=ci_low, ci_high=ci_high
        )
    except ImportError as e:
        print(f"[open-argo] skipping plot ({e})")


def _maybe_init_wandb(cfg: RunConfig):
    if not cfg.wandb:
        return None
    try:
        import wandb

        return wandb.init(project="open-argo", config=cfg.model_dump())
    except ImportError:
        print("[open-argo] wandb requested but not installed; skipping.")
        return None
