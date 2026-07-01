# open-argo

**Open reimplementation of OpenAI's ARGO — distilling black-box reward models into interpretable rubrics.**

> **Disclaimer.** Unofficial community reimplementation of OpenAI's ARGO
> (Sodhi et al., "Interpreting Black Box Reward Models", OpenAI Alignment blog,
> March 2026). **Not affiliated with, authored by, or endorsed by OpenAI.** Built
> from the public blog write-up; there is no official code, arXiv paper, or
> dataset release. All implementation details not specified in that post are our
> own choices and are flagged as such — see [`NOTES.md`](NOTES.md) ("Fidelity
> notes").

---

## What ARGO does

<p align="center">
  <img src="docs/figures/argo_overview.png" alt="ARGO loop: an RL policy proposes candidate rubrics; an LLM judge scores each rubric by how well it reproduces the black-box RM's preferences over a batch of pairs; past (rubric, score) attempts feed back to the policy." width="80%">
</p>

<p align="center"><sub>
The ARGO loop (Figure 1 from Sodhi et al., 2026). © OpenAI — reproduced here for
reference/illustration only; not covered by this repository's Apache-2.0 license.
</sub></p>

A reward model (RM) is a black box: given `(prompt, y1, y2)` it prefers one
completion. ARGO explains *what the RM rewards* by searching for a natural-language
**rubric** that, when handed to a frozen rubric-conditioned **LLM judge**, makes
the judge reproduce the RM's preferences.

- A **policy** generates candidate rubrics.
- A **judge** (conditioned on a rubric) grades completions; two grades become a
  soft preference via Bradley-Terry.
- The **scorer** measures how well the judge's preferences agree with the RM's.
- An **optimizer** pushes toward higher-agreement rubrics.

The output is a human-readable rubric that predicts — and thereby interprets — the
RM. The objective is to minimize the KL between the RM's and the judge's soft
preference distributions:

```
min_rubric  E_{(x, y1, y2)} [ KL( p_rm(y1 > y2) || p_judge(y1 > y2 | rubric) ) ]
```

## Design

One shared core — the **Scorer** — with **RewardModel**, **Judge**, **Policy**, and
**Optimizer** as swappable components behind thin `Protocol` interfaces. The
contract that keeps it clean: **optimizers only ever touch the Scorer**, never the
judge or RM directly. Swapping OPRO → GRPO changes nothing else.

```
open_argo/
  data/          load preference pairs, normalize, offline RM precompute, splits
  reward_model/  RM wrapper: (prompt, completion) -> score -> Bradley-Terry pref. Frozen.
  judge/         rubric-conditioned judge: grade completions -> scores -> BT prob
  scoring/       agreement metric (KL / accuracy). THE shared core.
  rubric/        structured rubric schema + render/serialize + fingerprint
  policy/        rubric generator (frozen LLM in v1)
  optimizer/     base interface + OPRO (v1) + GRPO (v2 stub)
  backends/      OpenAI-compatible LLM transport (works with local vLLM)
  eval/          held-out agreement (+Wilson CI), accuracy-over-steps plot
  config/        pydantic configs + YAML loading
  runner.py      build components from config + run the loop
  cli.py         entrypoints: precompute, run, eval
```

## Install

```bash
pip install -e .                 # core (OPRO loop against a served judge)
pip install -e '.[rm]'           # + load a local HF reward model (Skywork) on GPU
pip install -e '.[serve]'        # + vLLM to serve the judge/policy locally
pip install -e '.[eval]'         # + datasets & matplotlib (data loaders, plots)
pip install -e '.[grpo]'         # + trl & peft for the v2 GRPO optimizer
pip install -e '.[dev]'          # + pytest, ruff, mypy
```

## Quickstart — offline smoke test (no GPU, no network)

```bash
open-argo -c configs/mock_smoke.yaml run
# or: open-argo --mock run
```

Runs the entire loop with mock RM/judge/policy in seconds. **This is a plumbing
harness, not a result.** There is no LLM in the loop: the mock judge is a
deterministic keyword-matcher that only rewards a feature when the rubric
literally names it (e.g. "completeness", "example"), and the mock RM rewards
exactly those features — so a rubric that names them makes the judge reproduce
the RM, and agreement jumps. It exercises `policy → scorer → selection → eval →
artifacts` end to end for tests/CI. It does **not** demonstrate interpreting a
real reward model — that needs a real semantic judge (below). The synthetic task
is trivially separable, so agreement saturates immediately rather than showing a
learning curve.

## Quickstart — real run (Skywork RM + gpt-oss judge)

1. Serve the judge/policy (any OpenAI-compatible endpoint works):

   ```bash
   pip install -e '.[rm,serve,eval]'
   vllm serve openai/gpt-oss-120b --port 8000
   ```

2. Offline-precompute the RM preferences over the pool (one-time data prep):

   ```bash
   open-argo -c configs/skywork_opro.yaml precompute
   ```

3. Run the OPRO loop:

   ```bash
   open-argo -c configs/skywork_opro.yaml run
   ```

Artifacts land in `runs/skywork_opro/`: `trajectory.jsonl`, per-step best-rubric
dumps under `rubrics/`, the accuracy-over-steps plot `agreement.png`, and
`final_rubric.json`. Evaluate any saved rubric on the held-out set with:

```bash
open-argo -c configs/skywork_opro.yaml eval --rubric runs/skywork_opro/final_rubric.json
```

## Reproduction targets

From the paper (sanity checks, see [`NOTES.md`](NOTES.md)):

- **~76%** held-out agreement (Population A, RM labels).
- **RM labels beat raw human labels** (~76% vs ~64%). Toggle
  `scorer.label_source: rm | human` to reproduce the comparison.

## Fidelity notes

The paper is a prose write-up; wherever it underspecifies a detail we made an
explicit choice (RL algorithm = GRPO, judge→preference = pointwise + Bradley-Terry,
model identities, hyperparameters, OPRO trajectory format, …). Every such decision
is logged in [`NOTES.md`](NOTES.md). That separation of *reproduction* from
*invention* is the point.

## Development

```bash
pytest            # scorer math, Bradley-Terry, meta-prompt assembly, rubric serde, e2e loop
ruff check .
mypy open_argo
```

## Citation

```bibtex
@misc{sodhi2026argo,
  title  = {Interpreting Black Box Reward Models},
  author = {Sodhi and others},
  year   = {2026},
  howpublished = {OpenAI Alignment blog},
  url    = {https://alignment.openai.com/argo/}
}
```

## License

Apache-2.0. See [`LICENSE`](LICENSE).
