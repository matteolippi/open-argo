"""open-argo command-line interface.

Three entrypoints mirroring the pipeline:

* ``precompute`` — offline RM scoring of a preference pool → jsonl of pairs+p_rm.
* ``run``        — the OPRO loop (precompute is run automatically if needed).
* ``eval``       — held-out agreement for a single saved rubric.

All are config-driven (one YAML per experiment). ``--mock`` forces the offline
mock RM/judge/policy so the whole loop runs with no GPU or network.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from open_argo.config.loader import load_config
from open_argo.config.schema import RunConfig


def _load(config_path: str | None, mock: bool) -> RunConfig:
    cfg = load_config(config_path) if config_path else RunConfig()
    if mock:
        cfg.mock = True
    return cfg


def _cmd_precompute(args: argparse.Namespace) -> int:
    from open_argo.data.loaders import load_pairs, save_jsonl
    from open_argo.data.precompute import precompute_p_rm
    from open_argo.runner import build_reward_model

    cfg = _load(args.config, args.mock)
    out = args.out or cfg.data.precompute_path
    if not out:
        print("error: provide --out or set data.precompute_path in the config", file=sys.stderr)
        return 2
    rm = build_reward_model(cfg)
    pairs = load_pairs(cfg.data.source, limit=cfg.data.pool_size, path=cfg.data.path)
    pairs = precompute_p_rm(pairs, rm, beta=cfg.rm.beta)
    save_jsonl(pairs, out)
    print(f"[open-argo] wrote {len(pairs)} pairs with p_rm to {out}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from open_argo.runner import run

    cfg = _load(args.config, args.mock)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.steps:
        cfg.optimizer.steps = args.steps
    summary = run(cfg)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_grpo(args: argparse.Namespace) -> int:
    from open_argo.grpo import run_grpo

    cfg = _load(args.config, args.mock)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.steps:
        cfg.grpo.max_steps = args.steps
    summary = run_grpo(cfg)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_boost(args: argparse.Namespace) -> int:
    from open_argo.boosting import run_boost

    cfg = _load(args.config, args.mock)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.stages:
        cfg.boost.stages = args.stages
    summary = run_boost(cfg)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from open_argo.data.loaders import load_jsonl
    from open_argo.data.splits import train_eval_split
    from open_argo.eval.evaluator import held_out_agreement
    from open_argo.rubric import Rubric
    from open_argo.runner import build_judge, build_scorer, prepare_pairs

    cfg = _load(args.config, args.mock)
    rubric = Rubric.model_validate_json(Path(args.rubric).read_text(encoding="utf-8"))

    judge = build_judge(cfg)
    scorer = build_scorer(cfg, judge)

    if args.pairs:
        eval_pairs = load_jsonl(args.pairs)
    else:
        pairs = prepare_pairs(cfg)  # RM built lazily only if precompute is missing
        _, eval_pairs = train_eval_split(pairs, cfg.data.eval_size, seed=cfg.data.seed)

    result = held_out_agreement(scorer, rubric, eval_pairs)
    print(result)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="open-argo", description=__doc__)
    p.add_argument("--config", "-c", help="Path to a YAML experiment config.")
    p.add_argument("--mock", action="store_true", help="Force offline mock components.")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("precompute", help="Offline RM precompute of the pool.")
    sp.add_argument("--out", help="Output jsonl path (default: data.precompute_path).")
    sp.set_defaults(func=_cmd_precompute)

    sr = sub.add_parser("run", help="Run the OPRO optimization loop.")
    sr.add_argument("--output-dir", help="Override output_dir.")
    sr.add_argument("--steps", type=int, help="Override optimizer.steps.")
    sr.set_defaults(func=_cmd_run)

    sg = sub.add_parser("grpo", help="Run v2 GRPO training of the policy.")
    sg.add_argument("--output-dir", help="Override output_dir.")
    sg.add_argument("--steps", type=int, help="Override grpo.max_steps.")
    sg.set_defaults(func=_cmd_grpo)

    sb = sub.add_parser("boost", help="Residual boosting: stack rubrics on residuals.")
    sb.add_argument("--output-dir", help="Override output_dir.")
    sb.add_argument("--stages", type=int, help="Override boost.stages.")
    sb.set_defaults(func=_cmd_boost)

    se = sub.add_parser("eval", help="Held-out agreement for a saved rubric.")
    se.add_argument("--rubric", required=True, help="Path to a rubric JSON file.")
    se.add_argument("--pairs", help="Optional jsonl of eval pairs (with p_rm).")
    se.set_defaults(func=_cmd_eval)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
