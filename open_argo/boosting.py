"""Residual-boosting driver: stack OPRO stages on the ensemble's residuals.

Runs ``boost.stages`` short OPRO searches. Stage 1 is plain single-rubric OPRO.
Every later stage searches for a rubric that explains what the committed
ensemble MISSES: the scorer (:class:`EnsembleScorer`) freezes the committed
rubrics' weights and credits a candidate only for the residual it captures, and
the stage's meta-prompt tells the policy which rubrics are already committed and
shows it the pairs the current ensemble gets most wrong — so "obvious" criteria
earn nothing and the search is pushed toward the RM's quirks.

Held-out agreement is reported per stage with a Wilson CI, plus the delta vs the
previous stage with a paired-bootstrap CI (the eval pairs are matched, so the
paired test is the honest one).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from open_argo.config.schema import RunConfig
from open_argo.data.schema import Pair
from open_argo.data.splits import Pool, train_eval_split
from open_argo.eval.evaluator import wilson_interval
from open_argo.optimizer.opro import OPROOptimizer
from open_argo.rubric import Rubric
from open_argo.runner import build_judge, build_policy, build_scorer, prepare_pairs
from open_argo.scoring.ensemble import EnsembleScorer
from open_argo.scoring.metrics import agreement_accuracy, kl_bernoulli


# --------------------------------------------------------------------------- #
# Residual context for the stage meta-prompt
# --------------------------------------------------------------------------- #
def _clip(text: str, max_chars: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def build_residual_preamble(
    ens: EnsembleScorer,
    probe_pairs: list[Pair],
    *,
    n_examples: int,
    example_chars: int,
) -> str:
    """Describe the committed ensemble and the pairs it gets most wrong.

    This is the boosting analogue of a gradient: instead of a numeric residual
    vector, the policy sees concrete pairs where the reward model's preference
    disagrees with the current ensemble, and is asked for a rubric that accounts
    for them. The candidate's weight (including its SIGN) is fit automatically,
    so the rubric may describe a property the RM dislikes.
    """
    pairs = ens.usable(probe_pairs)
    t = ens.targets(pairs)
    q = ens.ensemble_prefs(pairs)
    residuals = np.array([kl_bernoulli(ti, qi) for ti, qi in zip(t, q)])
    worst = np.argsort(-residuals)[:n_examples]

    lines = [
        "IMPORTANT — this is a RESIDUAL stage. The following rubrics are already "
        "committed to an ensemble (each with a fitted weight; positive means the "
        "reward model favors it, negative means it penalizes it):",
        "",
    ]
    for i, st in enumerate(ens.stages, start=1):
        lines.append(f"{i}. (weight {st.alpha:+.2f}) {st.rubric.compact()}")
    lines += [
        "",
        "Your rubric is scored ONLY on the preference signal the committed rubrics "
        "MISS. Repeating criteria similar to the above earns nothing. Look for a "
        "different, possibly narrow or unusual property that explains the reward "
        "model's remaining preferences — e.g. stylistic quirks, formatting, tone, "
        "hedging, sycophancy, verbosity patterns, refusal behavior. Your rubric's "
        "weight (including its sign) is fit automatically, so it may describe a "
        "property the reward model actually DISLIKES — just describe the property "
        "so the judge can grade how strongly a response exhibits it.",
        "",
        "Pairs the current ensemble gets most wrong (RM = the reward model's "
        "preference, ENSEMBLE = the committed rubrics' prediction):",
        "",
    ]
    for rank, idx in enumerate(worst, start=1):
        p = pairs[int(idx)]
        rm_side = "A" if t[idx] > 0.5 else "B"
        ens_side = "A" if q[idx] > 0.5 else "B"
        lines += [
            f"### Example {rank} — RM prefers {rm_side} "
            f"(p={t[idx]:.2f}), ensemble predicts {ens_side} (p={q[idx]:.2f})",
            f"PROMPT: {_clip(p.prompt, example_chars)}",
            f"RESPONSE A: {_clip(p.y1, example_chars)}",
            f"RESPONSE B: {_clip(p.y2, example_chars)}",
            "",
        ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Paired comparison between consecutive stages
# --------------------------------------------------------------------------- #
def paired_bootstrap_delta(
    new: np.ndarray, old: np.ndarray, *, n_boot: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of ``new - old`` with a 95% paired-bootstrap CI (matched samples)."""
    d = np.asarray(new, dtype=float) - np.asarray(old, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #
def _eval_ensemble(ens: EnsembleScorer, eval_pairs: list[Pair]) -> dict:
    pairs = ens.usable(eval_pairs)
    t = ens.targets(pairs)
    q = ens.ensemble_prefs(pairs)
    agree_vec = np.array([agreement_accuracy(ti, qi) for ti, qi in zip(t, q)])
    mean_kl = float(np.mean([kl_bernoulli(ti, qi) for ti, qi in zip(t, q)]))
    lo, hi = wilson_interval(float(agree_vec.sum()), len(agree_vec))
    return {
        "accuracy": float(agree_vec.mean()),
        "ci": [lo, hi],
        "n": len(agree_vec),
        "mean_kl": mean_kl,
        "agree_vec": agree_vec,
    }


def run_boost(cfg: RunConfig) -> dict:
    """Run the residual-boosting loop and write artifacts. Returns a summary."""
    b = cfg.boost
    out_dir = Path(cfg.output_dir)
    (out_dir / "stages").mkdir(parents=True, exist_ok=True)

    judge = build_judge(cfg)
    policy = build_policy(cfg)
    base_scorer = build_scorer(cfg, judge)
    ens = EnsembleScorer(base_scorer, ridge=b.ridge)

    pairs = prepare_pairs(cfg)
    pool, eval_pairs = train_eval_split(pairs, cfg.data.eval_size, seed=cfg.data.seed)
    # A fixed probe sub-pool keeps committed-stage grading (cached) affordable:
    # per-step batches, alpha refits, and residual mining all draw from it.
    probe_pairs = pool.sample_batch(b.probe_size)
    probe_pool = Pool(probe_pairs, seed=cfg.data.seed)
    print(
        f"[boost] pool={len(pool)} probe={len(probe_pairs)} eval={len(eval_pairs)} "
        f"| stages={b.stages} steps/stage={b.steps_per_stage}",
        flush=True,
    )

    log_f = open(out_dir / "trajectory.jsonl", "w", encoding="utf-8")
    stage_results: list[dict] = []
    prev_agree_vec: np.ndarray | None = None

    def _finish_stage(stage_idx: int, rubric: Rubric, source: str) -> None:
        nonlocal prev_agree_vec
        alphas = ens.commit(rubric, probe_pairs)
        result = _eval_ensemble(ens, eval_pairs)
        agree_vec = result.pop("agree_vec")
        record = {
            "stage": stage_idx,
            "source": source,
            "alphas": alphas,
            "held_out_accuracy": result["accuracy"],
            "held_out_ci": result["ci"],
            "held_out_mean_kl": result["mean_kl"],
            "n": result["n"],
        }
        if prev_agree_vec is not None:
            delta, lo, hi = paired_bootstrap_delta(agree_vec, prev_agree_vec, seed=cfg.seed)
            record["delta_vs_prev"] = delta
            record["delta_ci"] = [lo, hi]
            delta_str = f" | Δ vs prev {delta:+.1%} (95% CI [{lo:+.1%}, {hi:+.1%}])"
        else:
            delta_str = ""
        prev_agree_vec = agree_vec
        stage_results.append(record)
        (out_dir / "stages" / f"stage_{stage_idx}.json").write_text(
            json.dumps(
                {"rubric": json.loads(rubric.model_dump_json()), "alphas": alphas},
                indent=2,
            ),
            encoding="utf-8",
        )
        log_f.write(json.dumps(record) + "\n")
        log_f.flush()
        ci = record["held_out_ci"]
        print(
            f"[boost] stage {stage_idx} committed ({source}) | alphas="
            f"[{', '.join(f'{a:+.2f}' for a in alphas)}] | held-out "
            f"{record['held_out_accuracy']:.1%} (95% CI [{ci[0]:.1%}, {ci[1]:.1%}], "
            f"n={record['n']}) | KL {record['held_out_mean_kl']:.4f}{delta_str}",
            flush=True,
        )

    # Pre-committed rubrics (e.g. the best rubric from a previous plain OPRO run).
    for path in b.init_rubrics:
        rubric = Rubric.model_validate_json(Path(path).read_text(encoding="utf-8"))
        _finish_stage(len(ens.stages) + 1, rubric, source=f"init:{path}")

    while len(ens.stages) < b.stages:
        stage_idx = len(ens.stages) + 1
        preamble = (
            build_residual_preamble(
                ens,
                probe_pairs,
                n_examples=b.n_residual_examples,
                example_chars=b.example_chars,
            )
            if ens.stages
            else None
        )
        o = cfg.optimizer
        optimizer = OPROOptimizer(
            policy,
            selection_strategy=o.selection_strategy,
            n_rubrics=o.n_rubrics,
            top_k=o.top_k,
            temperature=o.temperature,
            elite_size=o.elite_size,
            recent_size=o.recent_size,
            preamble=preamble,
        )
        if preamble:
            (out_dir / "stages" / f"stage_{stage_idx}_preamble.txt").write_text(
                preamble, encoding="utf-8"
            )

        result = None
        for step in range(b.steps_per_stage):
            batch = probe_pool.sample_batch(cfg.data.batch_B, resample=cfg.data.resample_B)
            result = optimizer.step(ens, batch)
            log_f.write(
                json.dumps(
                    {
                        "stage": stage_idx,
                        "step": step,
                        "best_train_score": result.best_score,
                        "n_candidates": result.extra.get("n_candidates"),
                    }
                )
                + "\n"
            )
            log_f.flush()
            print(
                f"[boost] stage {stage_idx} step {step:>2} | "
                f"train {result.best_score:+.4f}",
                flush=True,
            )
        if result is None or result.best_score == float("-inf"):
            raise RuntimeError(f"stage {stage_idx}: no parseable rubric produced")
        _finish_stage(stage_idx, result.best_rubric, source="opro")

    log_f.close()

    ensemble_dump = {
        "stages": [
            {"alpha": st.alpha, "rubric": json.loads(st.rubric.model_dump_json())}
            for st in ens.stages
        ]
    }
    (out_dir / "ensemble.json").write_text(json.dumps(ensemble_dump, indent=2))
    summary = {
        "stage_results": stage_results,
        "final_held_out_accuracy": stage_results[-1]["held_out_accuracy"] if stage_results else None,
        "output_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if stage_results:
        print(
            f"[boost] done. stage accuracies: "
            + " -> ".join(f"{r['held_out_accuracy']:.1%}" for r in stage_results),
            flush=True,
        )
    return summary
