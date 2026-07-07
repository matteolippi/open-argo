"""GRPO (v2): real RL weight updates on the policy.

OPRO (v1) holds the policy frozen, so improvement can only come from the
meta-prompt — and a strong policy just returns its prior rubric, which is why
agreement plateaus. GRPO instead updates the policy weights against the *same*
Scorer reward, so it can push the policy off its prior toward higher-agreement
rubrics. This is the OPRO-vs-GRPO-at-equal-scorer-budget comparison (SPEC §7).

Design (kept faithful to the SPEC):
- Policy = a dense thinking model + LoRA (default Qwen3-14B) — dense so it is
  cleanly LoRA-trainable, unlike gpt-oss/MoE.
- Trainer = TRL ``GRPOTrainer`` (no value model, group-relative advantages).
- Reward = ``scorer.score_rubric(rubric, batch)`` — the IDENTICAL scorer as v1.
  Each sampled generation is parsed into a Rubric (reusing the LLMPolicy JSON
  parser); invalid JSON is penalized so the policy learns the output contract.
- The judge that backs the Scorer is the same served gpt-oss endpoint as v1.

The Scorer stays the only thing the optimizer touches — nothing else changes.
"""

from __future__ import annotations

import json
from pathlib import Path

from open_argo.config.schema import RunConfig
from open_argo.data.splits import Pool, train_eval_split
from open_argo.eval.evaluator import held_out_agreement
from open_argo.policy.llm import _FORMAT_INSTRUCTION, _SYSTEM_PROMPT, _parse_rubric
from open_argo.runner import build_judge, build_scorer, prepare_pairs
from open_argo.scoring.scorer import Scorer

# The (fixed) instruction the policy conditions on to emit a rubric. GRPO samples
# a group of rubrics from this prompt, scores each, and updates toward the better
# ones. Reuses the exact output contract the LLMPolicy parser expects.
_GEN_USER = (
    "Write a grading rubric that makes an LLM judge reproduce a reward model's "
    "preferences over responses." + _FORMAT_INSTRUCTION
)


def render_gen_prompt(tokenizer) -> str:
    """Render the rubric-generation prompt as a plain string.

    ``enable_thinking=False`` is critical for Qwen3-style thinking models: without
    it they spend the whole completion budget on <think> reasoning and the rubric
    JSON gets truncated (invalid -> penalized). We want the JSON directly.
    """
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": _GEN_USER},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        # Non-Qwen templates don't accept enable_thinking; fall back gracefully.
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def _completion_text(completion) -> str:
    """Extract text from a TRL completion (conversational list or plain string)."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        return last.get("content", "") if isinstance(last, dict) else str(last)
    return str(completion)


def make_reward_fn(scorer: Scorer, pool: Pool, batch_B: int, resample: bool):
    """Build a TRL reward function that scores each generated rubric via the Scorer.

    A fresh batch is sampled per reward call (the reward is stochastic; GRPO's
    group-relative advantages handle that). Invalid rubric JSON gets a low fixed
    reward so the policy learns to emit parseable rubrics.
    """

    def reward(prompts, completions, **kwargs) -> list[float]:
        batch = pool.sample_batch(batch_B, resample=resample)
        rewards: list[float] = []
        for comp in completions:
            rubric = _parse_rubric(_completion_text(comp))
            rewards.append(-1.0 if rubric is None else scorer.score_rubric(rubric, batch))
        return rewards

    return reward


class _EvalCallback:
    """Periodically generate a rubric from the current policy and eval held-out.

    Implemented against transformers' TrainerCallback so it plugs into TRL. Logs
    the same trajectory records as the OPRO runner for a like-for-like curve.
    """

    def __init__(self, tokenizer, scorer, eval_pairs, out_dir: Path, every: int):
        from transformers import TrainerCallback

        self.tok = tokenizer
        self.scorer = scorer
        self.eval_pairs = eval_pairs
        self.out_dir = out_dir
        self.every = every
        self.best = (float("-inf"), None)
        self._log = open(out_dir / "trajectory.jsonl", "w", encoding="utf-8")

        cb = self  # transformers instantiates callbacks; we adapt via a shim

        class _CB(TrainerCallback):
            def on_step_end(self, args, state, control, model=None, **kw):
                if state.global_step % cb.every != 0:
                    return
                cb._evaluate(model, state.global_step)

            def on_train_end(self, args, state, control, model=None, **kw):
                cb._evaluate(model, state.global_step)
                cb._log.close()

        self.callback = _CB()

    def _generate_rubric(self, model):
        import torch

        # During training the model is in train mode with gradient checkpointing,
        # which forces use_cache=False and breaks generation. Switch to a clean
        # eval/generation state, then restore so training continues unaffected.
        was_training = model.training
        gc_on = bool(getattr(model, "is_gradient_checkpointing", False))
        model.eval()
        if gc_on and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if hasattr(model, "config"):
            model.config.use_cache = True
        try:
            text = render_gen_prompt(self.tok)
            inputs = self.tok(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=512, do_sample=False, use_cache=True
                )
            gen = self.tok.decode(
                out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
        finally:
            if hasattr(model, "config"):
                model.config.use_cache = False
            if gc_on and hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
            if was_training:
                model.train()
        return _parse_rubric(gen)

    def _evaluate(self, model, step: int):
        rubric = self._generate_rubric(model)
        if rubric is None:
            print(f"[grpo] step {step:>4} | policy emitted invalid rubric JSON", flush=True)
            self._log.write(json.dumps({"step": step, "held_out_accuracy": None}) + "\n")
            self._log.flush()
            return
        agree = held_out_agreement(self.scorer, rubric, self.eval_pairs)
        # Dump the rubric at this step so its drift over training is inspectable
        # (mirrors the OPRO runner's per-step rubric dumps).
        rubric_dir = self.out_dir / "rubrics"
        rubric_dir.mkdir(exist_ok=True)
        (rubric_dir / f"step_{step:04d}.json").write_text(rubric.model_dump_json(indent=2))
        print(f"[grpo] step {step:>4} | held-out {agree}", flush=True)
        rec = {"step": step, "held_out_accuracy": agree.accuracy,
               "held_out_ci": [agree.ci_low, agree.ci_high]}
        self._log.write(json.dumps(rec) + "\n")
        self._log.flush()
        if agree.accuracy > self.best[0]:
            self.best = (agree.accuracy, rubric)
            (self.out_dir / "final_rubric.json").write_text(rubric.model_dump_json(indent=2))


def run_grpo(cfg: RunConfig) -> dict:
    """Run GRPO training of the policy against the Scorer reward. Returns a summary."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    g = cfg.grpo
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Data + scorer (judge is the same served gpt-oss endpoint as OPRO).
    pairs = prepare_pairs(cfg)
    pool, eval_pairs = train_eval_split(pairs, cfg.data.eval_size, seed=cfg.data.seed)
    print(f"[grpo] pool={len(pool)} eval={len(eval_pairs)} | policy={g.policy_name}", flush=True)
    judge = build_judge(cfg)
    scorer = build_scorer(cfg, judge)

    tok = AutoTokenizer.from_pretrained(g.policy_name)
    model = AutoModelForCausalLM.from_pretrained(g.policy_name, dtype=torch.bfloat16)

    lora = LoraConfig(
        r=g.lora_r,
        lora_alpha=g.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    # Prompt dataset: many copies of the fixed rubric-generation prompt (pre-rendered
    # as a string with thinking disabled, so TRL tokenizes it directly). GRPO draws
    # `num_generations` rubrics per prompt row and scores them as a group.
    prompt_text = render_gen_prompt(tok)
    train_ds = Dataset.from_dict({"prompt": [prompt_text] * g.dataset_size})

    args = GRPOConfig(
        output_dir=str(out_dir / "grpo_ckpt"),
        num_generations=g.num_generations,
        per_device_train_batch_size=g.num_generations,
        gradient_accumulation_steps=g.grad_accum,
        max_completion_length=g.max_completion_length,
        temperature=g.temperature,
        beta=g.kl_beta,
        learning_rate=g.learning_rate,
        max_steps=g.max_steps,
        logging_steps=1,
        save_strategy="no",
        bf16=True,
        gradient_checkpointing=True,
        use_vllm=False,
        report_to="none",
    )

    evaluator = _EvalCallback(tok, scorer, eval_pairs, out_dir, every=g.eval_every)
    reward = make_reward_fn(scorer, pool, cfg.data.batch_B, cfg.data.resample_B)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward,
        args=args,
        train_dataset=train_ds,
        peft_config=lora,
        processing_class=tok,
        callbacks=[evaluator.callback],
    )
    trainer.train()

    summary = {"best_held_out_accuracy": evaluator.best[0], "output_dir": str(out_dir),
               "steps": g.max_steps}
    print(f"[grpo] done. best held-out agreement: {evaluator.best[0]:.1%}", flush=True)
    Path(out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
