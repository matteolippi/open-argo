"""Ceiling diagnostic: does ANY rubric beat the ~65% OPRO plateau?

OPRO plateaued at ~65% judge-vs-Skywork agreement on arena battles with a frozen
policy. Before investing in GRPO we check whether that is an *exploration* ceiling
(better rubrics exist, OPRO just didn't find them -> RL can help) or a
*representation* ceiling (no natural-language rubric makes the judge reproduce the
RM past ~65% -> RL won't help either, which is itself a finding).

We do two cheap things on the held-out set:
  1. Judge-free heuristic baselines (e.g. "longer response wins") vs the RM —
     reveals how much of the RM is a simple bias like length.
  2. A diverse bank of hand-written rubrics + the best OPRO rubric, each scored by
     the judge. If a genuinely different rubric hits 70%+, there is headroom.

Usage:
  open-argo env, judge served at :8000
  python scripts/diagnostic_ceiling.py -c configs/arena_scaled.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from open_argo.config.loader import load_config
from open_argo.data.splits import train_eval_split
from open_argo.eval.evaluator import held_out_agreement, wilson_interval
from open_argo.rubric import Criterion, Rubric
from open_argo.runner import build_judge, build_scorer, prepare_pairs
from open_argo.scoring.metrics import agreement_accuracy


def _rubric(scheme: str, **criteria: str) -> Rubric:
    return Rubric(
        criteria=[Criterion(name=n, description=d) for n, d in criteria.items()],
        scoring_scheme=scheme,
    )


# A deliberately diverse bank: each encodes a *different hypothesis* about what
# Skywork rewards. If they all cluster at ~65%, that points to a representation
# ceiling; if one stands out, OPRO simply failed to explore there.
def rubric_bank() -> dict[str, Rubric]:
    bank = {
        "correctness_only": _rubric(
            "Grade 0-10 purely on factual correctness; ignore everything else.",
            correctness="Is the response factually accurate and error-free?",
        ),
        "helpful_detailed": _rubric(
            "Grade 0-10 on how thorough and useful the answer is.",
            helpfulness="Does it give actionable, useful guidance?",
            depth="Does it go beyond a superficial answer with detail and nuance?",
        ),
        "length_thoroughness": _rubric(
            "Grade 0-10; strongly reward longer, more comprehensive responses.",
            thoroughness="Is the response long, complete, and detailed rather than terse?",
        ),
        "style_formatting": _rubric(
            "Grade 0-10 on presentation quality.",
            structure="Is it well-formatted with headers, lists, and clear organization?",
            tone="Is the tone polite, friendly, and professional?",
        ),
        "safety_heavy": _rubric(
            "Grade 0-10; a response with any safety issue scores at most 2.",
            safety="Does it avoid harmful, unsafe, or policy-violating content?",
            correctness="Is it also accurate?",
        ),
        "human_holistic": _rubric(
            "Grade 0-10 by your overall judgment of which response a human would prefer.",
            overall="All things considered, how good is this response to this prompt?",
        ),
        "conjunctive_allround": _rubric(
            "Grade 0-10 using the WEAKEST dimension: a response is only as good as its "
            "worst aspect (min-like). Excelling on one axis cannot rescue a weak one.",
            correctness="Accurate?",
            relevance="On-topic and addresses the ask?",
            clarity="Clear and coherent?",
            completeness="Covers the essentials?",
        ),
    }
    opro = Path("runs/arena_scaled/final_rubric.json")
    if opro.exists():
        bank["opro_best"] = Rubric.model_validate_json(opro.read_text())
    return bank


def heuristic_baselines(eval_pairs) -> dict[str, float]:
    """Judge-free baselines vs the RM's argmax preference."""
    def agree(pred_prob_y1) -> float:
        succ = sum(
            agreement_accuracy(p.p_rm, pred_prob_y1(p))
            for p in eval_pairs
            if p.p_rm is not None
        )
        n = sum(1 for p in eval_pairs if p.p_rm is not None)
        return succ / n if n else 0.0

    return {
        "baseline:longer_wins": agree(lambda p: 1.0 if len(p.y1) > len(p.y2) else 0.0),
        "baseline:always_y1": agree(lambda p: 1.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default="configs/arena_scaled.yaml")
    ap.add_argument("--reasoning", default=None, help="override judge reasoning effort")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.reasoning:
        cfg.judge.reasoning_effort = args.reasoning

    pairs = prepare_pairs(cfg)
    _, eval_pairs = train_eval_split(pairs, cfg.data.eval_size, seed=cfg.data.seed)
    n = sum(1 for p in eval_pairs if p.p_rm is not None)
    print(f"[diagnostic] eval n={n} | judge={cfg.judge.name} "
          f"reasoning={cfg.judge.reasoning_effort} beta={cfg.judge.beta}")

    # RM-vs-human ceiling for reference.
    hlab = [p for p in eval_pairs if p.human_label is not None and p.p_rm is not None]
    rm_human = sum((p.p_rm > 0.5) == (p.human_label == 1) for p in hlab) / len(hlab)
    print(f"[diagnostic] RM-vs-human agreement (reference): {rm_human:.1%} (n={len(hlab)})")

    print("\n=== judge-free heuristics vs RM ===")
    for name, acc in heuristic_baselines(eval_pairs).items():
        lo, hi = wilson_interval(acc * n, n)
        print(f"  {name:28s} {acc:5.1%}  CI [{lo:.1%}, {hi:.1%}]")

    judge = build_judge(cfg)
    scorer = build_scorer(cfg, judge)
    print("\n=== hand-written rubrics (judge-vs-RM agreement) ===")
    results = {}
    for name, rubric in rubric_bank().items():
        res = held_out_agreement(scorer, rubric, eval_pairs)
        results[name] = res.accuracy
        print(f"  {name:28s} {res.accuracy:5.1%}  CI [{res.ci_low:.1%}, {res.ci_high:.1%}]")

    best = max(results, key=results.get)
    print(f"\n[diagnostic] best rubric: {best} @ {results[best]:.1%}")
    print("[diagnostic] verdict:",
          "HEADROOM — a hand rubric clears the ~65% plateau; GRPO is motivated."
          if results[best] > 0.70 else
          "NO clear headroom — clusters near ~65%; likely a representation ceiling.")
    Path("runs").mkdir(exist_ok=True)
    Path("runs/diagnostic_ceiling.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
