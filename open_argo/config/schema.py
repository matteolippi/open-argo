"""Typed experiment configuration.

Every knob lives here with a default, so a YAML file only needs to override what
it changes. Components are chosen by a ``type`` discriminator (e.g. ``skywork``
vs ``mock``) so one config can drive real or offline runs.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class BackendConfig(BaseModel):
    """Where an LLM (judge or policy) is served."""

    base_url: str | None = None  # e.g. http://localhost:8000/v1 for local vLLM
    api_key: str | None = None  # falls back to env; "EMPTY" for local vLLM


class RewardModelConfig(BaseModel):
    type: Literal["skywork", "mock"] = "skywork"
    name: str = "Skywork/Skywork-Reward-Llama-3.1-8B"
    beta: float = 1.0  # Bradley-Terry temperature for RM preferences


class JudgeConfig(BaseModel):
    type: Literal["llm", "mock"] = "llm"
    name: str = "gpt-oss-120b"
    # BT temperature. Grades on a 0-10 scale saturate the sigmoid fast, so the
    # default is calibrated to the scale rather than left at 1.0: a maximal
    # 0->10 grade gap then maps to a ~0.9 preference (sigmoid(0.2*10)=0.88)
    # instead of ~1.0. Tune per RM so the judge's confidence matches the RM's.
    beta: float = 0.2
    reasoning_effort: str = "low"  # low for the inner loop, high for eval
    scale_max: int = 10
    backend: BackendConfig = Field(default_factory=BackendConfig)


class PolicyConfig(BaseModel):
    type: Literal["llm", "mock"] = "llm"
    name: str = "gpt-oss-120b"  # v1 frozen; v2 GRPO: Qwen3-32B dense + LoRA
    reasoning_effort: str = "medium"
    backend: BackendConfig = Field(default_factory=BackendConfig)
    # If true, the policy reuses the judge's model+endpoint as a frozen rubric
    # generator (one vLLM server, no extra GPU). This is the OPRO-first path.
    # Set false and point `backend` at a separate dense model (e.g. Qwen3-14B/32B
    # thinking) when you want a distinct, LoRA-trainable policy for GRPO (v2).
    reuse_judge: bool = False


class DataConfig(BaseModel):
    source: str = "ultrafeedback"  # or helpsteer2 / skywork / jsonl / synthetic
    path: str | None = None  # required for source=jsonl
    pool_size: int = 4000
    batch_B: int = 64  # per-step batch; main cost dial
    resample_B: bool = True  # fresh subset each step from a fixed pool
    eval_size: int = 800  # held-out set, scored only for reporting
    seed: int = 0
    # If set, load pairs (with p_rm already filled) from this jsonl instead of
    # running the offline RM precompute — that is the CLI `precompute` output.
    precompute_path: str | None = None


class OptimizerConfig(BaseModel):
    type: Literal["opro", "grpo"] = "opro"
    selection_strategy: Literal[
        "global_topk", "recent", "two_pool", "quality_diversity"
    ] = "global_topk"
    n_rubrics: int = 8  # candidates generated per step
    top_k: int = 12  # trajectory buffer size (bounded by context)
    temperature: float = 0.8
    elite_size: int = 4  # two_pool only
    recent_size: int = 8  # two_pool only
    steps: int = 30


class ScorerConfig(BaseModel):
    objective: Literal["kl_softlabels", "accuracy"] = "kl_softlabels"
    label_source: Literal["rm", "human"] = "rm"  # rm=soft RM labels; human=raw labels
    mode: Literal["pointwise", "pairwise"] = "pointwise"
    # Concurrent judge calls per scoring step (judge calls are network-bound).
    max_concurrency: int = 16


class GrpoConfig(BaseModel):
    """v2 GRPO settings. Policy = a dense thinking model + LoRA (SPEC §7)."""

    policy_name: str = "Qwen/Qwen3-14B"  # dense -> cleanly LoRA-trainable
    num_generations: int = 8  # group size G (rubrics sampled per prompt)
    grad_accum: int = 1
    max_completion_length: int = 768  # rubric JSON (+ any thinking) fits here
    temperature: float = 1.0  # sampling temperature for rollouts
    kl_beta: float = 0.04  # KL penalty to the reference policy (GRPO default)
    learning_rate: float = 1e-5
    max_steps: int = 200
    dataset_size: int = 512  # copies of the fixed rubric-generation prompt
    eval_every: int = 10  # held-out eval cadence (in optimizer steps)
    lora_r: int = 16
    lora_alpha: int = 32


class BoostConfig(BaseModel):
    """Residual boosting: stack OPRO stages on the ensemble's residuals.

    Each stage runs a short OPRO search whose scorer freezes the committed
    rubrics and fits only the candidate's logit weight, so a stage is rewarded
    exclusively for explaining what the previous stages MISS (see
    ``scoring/ensemble.py``).
    """

    stages: int = 3  # total committed rubrics (incl. any init_rubrics)
    steps_per_stage: int = 6  # OPRO steps per stage
    probe_size: int = 512  # sub-pool for batches, alpha fits, residual mining
    n_residual_examples: int = 6  # worst-residual pairs shown in the stage preamble
    example_chars: int = 500  # truncation per prompt/response in those examples
    ridge: float = 1e-3  # L2 on the alphas (joint refit is mildly collinear)
    # Paths to rubric JSONs committed as the first stages (e.g. the best rubric
    # from a previous plain OPRO run) so stage 1 compute is not re-spent.
    init_rubrics: list[str] = Field(default_factory=list)


class RunConfig(BaseModel):
    """Top-level experiment config."""

    rm: RewardModelConfig = Field(default_factory=RewardModelConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    scorer: ScorerConfig = Field(default_factory=ScorerConfig)
    grpo: GrpoConfig = Field(default_factory=GrpoConfig)
    boost: BoostConfig = Field(default_factory=BoostConfig)

    output_dir: str = "runs/argo"
    eval_every: int = 1  # evaluate held-out agreement every N steps
    wandb: bool = False
    seed: int = 0
    # Convenience switch: force RM+judge+policy to their mock variants so the
    # whole loop runs offline (tests, smoke runs, CI).
    mock: bool = False
