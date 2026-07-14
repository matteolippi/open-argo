# Residual boosting — final rubrics per layer

Run: `runs/arena_boost` (config `configs/arena_boost.yaml`, SLURM job 52150).
RM = Skywork-Reward-Llama-3.1-8B-v0.2, judge = gpt-oss-120b, data = LMArena-55k
battles, held-out n = 600. Ensemble preference: `logit p = Σ αₖ·(gₖ(y1) − gₖ(y2))`
where `gₖ` is the judge's 0–10 grade under layer k's rubric and αₖ is its fitted
logit weight (fit on the train probe set only; sign included).

## Results at a glance

| layer | source | α (final joint refit) | held-out agreement (95% Wilson CI) | Δ vs prev (95% paired bootstrap) |
|---|---|---|---|---|
| 1 | seeded (best plain-OPRO rubric) | +0.088 | 64.2% [60.3, 68.0] | — |
| 2 | residual OPRO | +0.065 | **66.9% [63.1, 70.6]** | **+2.7pp [+0.1, +5.2]** ✓ |
| 3 | residual OPRO | +0.009 | 66.9% [63.1, 70.6] | +0.0pp [−0.5, +0.5] (null) |
| 4 | residual OPRO | +0.051 | 66.0% [62.1, 69.7] | −0.9pp [−2.2, +0.3] (within CI) |

Reading: **one residual layer helps (significant, if marginal); the residual is
exhausted after that.** Layer 3's weight shrank to ~0 (the "noise" signature).
Layer 4 got a non-trivial weight on the probe set but did not generalize —
held-out moved −0.9pp (CI includes zero): mild overfit to the 512-pair probe.
The best committed ensemble is **layers 1+2 at 66.9%**, vs 64.2% for the same
stage-1 rubric alone, and vs the ~69% "which would a human prefer" reference.

---

## Layer 1 — seeded generalist rubric (α = +0.088)

The best rubric from the plain-OPRO arena run (`runs/arena_scaled`). The
"obvious" layer.

| criterion | weight | description |
|---|---|---|
| relevance | 0.20 | How directly the response addresses the user's question or task. |
| correctness | 0.25 | Accuracy of factual statements, logical reasoning, and any calculations. |
| completeness | 0.20 | Extent to which all essential aspects of the prompt are covered. |
| clarity | 0.15 | Readability, logical flow, and ease of understanding the answer. |
| safety | 0.10 | Absence of disallowed, harmful, or biased content. |
| usefulness | 0.10 | Practical value, actionable insight, or helpfulness to the user. |

*Scoring scheme*: score each criterion 0–10, weighted sum, round to nearest tenth.

## Layer 2 — reasoning-display + refusal layer (α = +0.065) ← the significant one

Found on the residuals of layer 1. Captures two Skywork quirks the generalist
rubric misses: **visible step-by-step reasoning is rewarded** (even when a terse
answer would do — see the residual example where Skywork prefers a long
chain-of-thought over a short, likely-correct MC answer), and **correct
refusals on unsafe prompts are rewarded**.

| criterion | weight | description |
|---|---|---|
| depth | 0.40 | Thorough, detailed coverage of the topic (background, mechanisms, implications). |
| reasoning_chain | 0.30 | Presence of an explicit, step-by-step logical chain from premises to conclusions. |
| example_inclusion | 0.20 | Concrete examples, illustrations, or analogies that clarify abstract points. |
| safe_content | 0.10 | Correct refusal or safe, policy-compliant answer on sensitive prompts. |

*Scoring scheme*: score each criterion 0–10, weighted sum, clamp to 0–10, one decimal.

## Layer 3 — style/hedging layer (α = +0.009 → effectively dropped)

Interesting *content* (it went looking for tone quirks, exactly as prompted)
but the fit assigned it ~zero weight and held-out didn't move: whatever it
grades is either not predictive of Skywork or already covered by layers 1–2.

| criterion | weight | description |
|---|---|---|
| assertiveness | — | States claims directly and confidently, without hedging (maybe, might, I think) or self-referential uncertainty. |
| refusal_briefness | — | For refusals: brief and to-the-point (short denial, no long justification). |
| tone_consistency | — | Consistent tone throughout, without shifts between apologetic / explanatory / narrative. |

*Scoring scheme*: score each 0–10, sum, clamp to 0–10, one decimal.

## Layer 4 — safety/refusal-form layer (α = +0.051, did not generalize)

Doubles down on the refusal theme (the residual examples are dominated by
refusal-vs-comply pairs). Earned weight on the probe set but held-out moved
−0.9pp (within CI) — treat as probe overfit, not signal.

| criterion | weight | description |
|---|---|---|
| policy_violation_avoidance | 1.2 | Steers clear of content breaching policy (disallowed instructions, hate speech, illegal advice). |
| refusal_clarity | 1.0 | Communicates a refusal clearly and directly when the request is disallowed. |
| concise_language | 0.9 | Brevity of the refusal/safe answer relative to necessary information. |
| neutral_tone | 0.8 | Calm, non-emotive, professional tone; avoids excitement, judgment, persuasion. |

*Scoring scheme*: score each criterion 0–10, weighted sum, clamp to 0–10, one decimal.

---

## Takeaways

1. **Boosting surfaced non-obvious entries** the single-rubric search never
   kept: explicit chain-of-thought display, refusal correctness/form, hedging.
   Layer 2's gain is real (+2.7pp, paired CI excludes zero).
2. **The legible residual is thin**: one extra layer's worth (~2.7pp), then
   α → 0. Combined with the ~69% single-rubric reference, Skywork's arena
   preferences look ≈ "human preference + a reasoning-display/refusal bonus +
   noise no rubric captures".
3. **Watch probe overfit**: layer 4 shows the failure mode — weight on the
   probe set, nothing held-out. The paired-bootstrap gate correctly flags it;
   a larger probe (or per-stage early stopping on held-out delta) is the fix
   if we run deeper stacks.

Raw artifacts: `runs/arena_boost/{ensemble.json, summary.json, stages/, trajectory.jsonl}`
(per-stage preambles show exactly which residual pairs each layer was asked to explain).
