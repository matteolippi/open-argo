# NOTES — objective, targets, and fidelity decisions

This file is the record of *what ARGO specifies* vs *what we chose*. Keeping the
two clearly separated is the main signal that this is a faithful reimplementation
rather than an invention. Source: OpenAI Alignment blog, "Interpreting Black Box
Reward Models" (Sodhi et al., March 2026), <https://alignment.openai.com/argo/>.
There is no official code, arXiv paper, or dataset release — everything here is
reconstructed from the prose write-up.

## The objective

ARGO searches for a natural-language rubric that, handed to a frozen
rubric-conditioned LLM judge, makes the judge reproduce a black-box reward
model's preferences. Formally, minimize over rubrics:

```
min_rubric  E_{(x, y1, y2)} [ KL( p_rm(y1 > y2 | x) || p_judge(y1 > y2 | x, rubric) ) ]
```

Both sides are **soft** preference probabilities. We deliberately do **not**
harden RM scores into binary labels — the paper optimizes against soft scores,
and its appendix shows soft RM labels beat raw human labels.

Implemented in [`open_argo/scoring`](open_argo/scoring): `kl_bernoulli` is the
per-pair term; `Scorer.score_rubric` returns `-mean KL` (higher = better) or, as
an alternative, mean argmax-agreement.

## The loop (paper's Figure 1)

1. Policy generates N candidate rubrics.
2. Judge scores each rubric's agreement with the RM over a batch → one scalar.
3. Optimizer updates toward higher-scoring rubrics.
4. Prior (rubric, score) attempts feed back to shape the next round (OPRO-style).

In **v1 (OPRO)** the policy is frozen and step 3 collapses into step 4 (the
meta-prompt *is* the optimizer). In **v2 (GRPO)** step 3 is a real RL weight
update. See [`open_argo/optimizer`](open_argo/optimizer).

## Reproduction targets (to sanity-check against the paper)

- ~**76%** held-out agreement (Population A, RM labels).
- **RM labels beat raw human labels** (~76% vs ~64%) — cheap, striking; run it
  via `scorer.label_source: rm` vs `human`.

## Fidelity decisions — paper underspecifies X, we chose Y

| # | Paper says | We chose | Where |
|---|------------|----------|-------|
| 1 | "RL" for step 3 | **GRPO** | `optimizer/grpo.py` |
| 2 | Silent on LoRA vs full FT | **LoRA by default**; full FT a flag | `optimizer/grpo.py` |
| 3 | No model identities/sizes | RM = **Skywork-Reward-Llama-3.1-8B**; judge/policy = **gpt-oss-120b** (20b fast tier) | `config/schema.py` defaults |
| 4 | Judge → preference prob unspecified | **pointwise grade + Bradley-Terry** (pairwise/logprob mode optional) | `judge/`, `scoring/scorer.py` |
| 5 | Hyperparameters (N, B, K, LR, β) absent | Ours: N=8, B=64, K=12, β=1.0, temp=0.8 | `config/schema.py` |
| 6 | Step 4 described only qualitatively | Instantiated as **OPRO** (global top-K meta-prompt) | `optimizer/opro.py` |
| 7 | Batch fixed vs resampled unspecified | **Resample B from a fixed pool** (config flag) | `data/splits.py` |
| 8 | OPRO trajectory format for long rubrics | Store a **compact form** (criteria names + scheme summary + score), not full text — the one forced deviation from vanilla OPRO | `rubric/schema.py::compact`, `optimizer/opro.py` |
| 9 | Judge output format | gpt-oss **harmony format** handled by the serving layer (vLLM), parsed via final/analysis channels | `backends/openai_compat.py`, `judge/llm.py` |

## Deliberate non-choices

- **No persistent judge cache.** The rubric is part of every cache key and the
  policy samples a fresh rubric each step, so cross-step hit rate is ~0. We keep
  only (a) the offline RM precompute and (b) the in-step pointwise dedup dict.
  `diskcache` is intentionally not a dependency (SPEC §5, §9).

## Selection strategies (SPEC §6)

`global_topk` (vanilla OPRO, the v1 default) is prone to **collapse** — the buffer
fills with paraphrases of the current best and improvement stalls. `two_pool`
(elite + recent FIFO) is the targeted fix, so "baseline collapses → variant
recovers" is a clean ablation. `recent` is also implemented; `quality_diversity`
is left as a stub (raises `NotImplementedError`). We implemented `recent` even
though the SPEC listed it as a stub — it is a one-liner and useful as the
max-exploration extreme.

## What to watch in rubric dumps (paper's Figure 5 drift)

Early rubrics lean on brittle gates/caps and explicit weights; later ones
simplify and delegate aggregation to the judge. Rubric dumps are written per step
to `runs/<name>/rubrics/step_XXX.json` for exactly this qualitative inspection.

## Empirical results (our runs: Skywork-Reward-Llama-3.1-8B ← gpt-oss-120b judge)

RM = Skywork, judge/policy = gpt-oss-120b (OPRO) / Qwen3-14B+LoRA (GRPO), data =
LMArena-55k battles (`beta=0.05` soft RM labels), held-out n=600.

**Dataset choice matters a lot.** On Skywork-80K chosen/rejected pairs the RM
prefers "chosen" 100% of the time by ~50 logits → judge agreement is pinned at
~95% with nothing to interpret. On LMArena battles the RM's preference is
non-trivial (prefers A ~48%, agrees with human votes ~67%) — the regime ARGO
needs.

**There is an intrinsic ~69% ceiling, and neither optimizer beats it.**

| method | held-out agreement (best) | notes |
|--------|---------------------------|-------|
| baseline: "longer response wins" (no judge) | 52.9% | length bias ruled out |
| hand rubric: "which would a human prefer?" | **69.5%** | ≈ RM-vs-human agreement (68.8%) |
| OPRO (frozen gpt-oss, 20 steps) | 66.5% | train-KL flat; ~65% plateau |
| GRPO (Qwen3-14B + LoRA, 200 steps) | 67.1% | reward flat ~−0.03; ~64% plateau |

Reading: a natural-language rubric explains Skywork's arena preferences to about
the same degree that *human preference itself* does (~69%); the residual ~31% is
RM idiosyncrasy/noise no rubric captures. This is a **representation ceiling**,
not an optimization failure — so neither prompt-optimization (OPRO) nor RL (GRPO)
exceeds it, and GRPO ≈ OPRO within CIs (the ~0.6-pt gap is noise). RL's reward
signal is also weak here because the base policy already sits near the ceiling
(reward ~−0.03 KL from step 0). See `scripts/diagnostic_ceiling.py`.

This is the key methodological lesson: **run the ceiling diagnostic first.** The
achievable agreement is bounded by how predictable the RM is from *any* rubric
(here ≈ its agreement with humans); optimizer choice only matters if that bound
leaves headroom.

## Residual boosting (v3) — surfacing non-obvious rubrics

Single-rubric search converges to "obvious" rubrics (accuracy, relevance,
helpfulness) because those explain most of the preference mass; a candidate
capturing a subtle RM quirk but dropping an obvious criterion scores worse and
is never retained. v3 borrows gradient boosting: fit rubric 1 as usual, then
search for rubric 2 **on the residuals** (the preferences rubric 1 fails to
predict), and so on. See `open_argo/scoring/ensemble.py` and
`open_argo/boosting.py`; run with `open-argo -c configs/arena_boost.yaml boost`.

Mechanics (all our choices — the paper has no ensemble concept):

- The ensemble is **additive in Bradley-Terry logit space**:
  `logit p_ens = Σ_k α_k · (g_k(y1) − g_k(y2))`, with `g_k` the judge's grade
  under rubric k. Stagewise additive logistic regression, LogitBoost-style.
- While stage k is searched, committed α's are **frozen** and only the
  candidate's α is fit per batch (soft-label logistic regression, damped
  Newton, small ridge). On commit, all α's are refit jointly.
- **The sign of α is part of the fit** — the policy is told to describe any
  property that explains the residual, including ones the RM *dislikes*
  (negative weight = an anti-preference, itself a finding).
- Each residual stage's meta-prompt gets a **preamble**: the committed rubrics
  with their fitted weights, plus the probe pairs the current ensemble gets
  most wrong (the textual analogue of a gradient).
- Two honest-evaluation details: candidate α's are fit on train batches, never
  on eval; stage-over-stage deltas are reported with a **paired bootstrap** CI
  (matched eval pairs), next to the per-stage Wilson CI.
- `_display_score` now shows one decimal (score×100) instead of pure OPRO
  integers — residual-stage KL improvements (~0.002) would otherwise render
  every candidate identically and give the meta-prompt no gradient.

Why this can beat the ~69% "ceiling": the diagnostic only bounded *single*
rubrics. An ensemble with fitted weights is a strictly richer class, so
boosting is also the cleanest test of whether the unexplained ~31% is
structured (stages keep helping) or noise (α's shrink to ~0 and deltas sit
inside the paired CI) — either outcome is informative.

**Result (run `runs/arena_boost`, full write-up in
[results/arena_boost_rubrics.md](results/arena_boost_rubrics.md)):** one
residual layer helps, then the legible residual is exhausted. Stage 1 (seeded
best-OPRO rubric) 64.2% → stage 2 **66.9%**, paired Δ **+2.7pp [95% CI +0.1,
+5.2]** — the first statistically significant optimizer gain in the project.
Stage 2's rubric is exactly the "non-obvious" payoff: explicit chain-of-thought
display, depth, worked examples, and correct-refusal behavior — quirks the
generalist rubric misses. Stage 3's α shrank to ~0 (Δ +0.0 [−0.5, +0.5], the
noise signature); stage 4 earned probe weight but not held-out (Δ −0.9 [−2.2,
+0.3]) — mild probe overfit, correctly flagged by the paired gate. So Skywork's
arena preferences ≈ human preference + a reasoning-display/refusal bonus +
rubric-illegible noise.
