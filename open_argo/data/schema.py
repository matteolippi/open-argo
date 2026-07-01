"""The preference-pair schema shared across the whole pipeline."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Pair(BaseModel):
    """A single preference pair, normalized from whatever source dataset.

    ``p_rm`` is filled once by the offline RM precompute step (the RM is frozen,
    so it is scored a single time over the whole pool; see
    ``open_argo/data/precompute.py``). ``human_label`` is optional and only used
    for the RM-labels-vs-human-labels ablation (SPEC §8).
    """

    prompt: str
    y1: str
    y2: str
    human_label: int | None = Field(
        default=None,
        description="1 if a human preferred y1 over y2, 0 otherwise. Optional.",
    )
    p_rm: float | None = Field(
        default=None,
        description="RM's soft preference P(y1 > y2), filled by offline precompute.",
    )
    # Raw RM scores are stored so p_rm can be recomputed at any Bradley-Terry beta
    # WITHOUT re-running the (expensive) RM. Real RMs emit large logit gaps that
    # saturate the sigmoid at beta=1, so beta must be calibrated per RM to keep
    # the soft labels ARGO relies on — this makes that calibration cheap.
    rm_score1: float | None = Field(default=None, description="Raw RM score for y1.")
    rm_score2: float | None = Field(default=None, description="Raw RM score for y2.")

    def with_p_rm(
        self, p_rm: float, *, rm_score1: float | None = None, rm_score2: float | None = None
    ) -> Pair:
        """Return a copy with the RM preference probability (and raw scores) attached."""
        return self.model_copy(
            update={"p_rm": p_rm, "rm_score1": rm_score1, "rm_score2": rm_score2}
        )
