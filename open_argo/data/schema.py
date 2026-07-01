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

    def with_p_rm(self, p_rm: float) -> Pair:
        """Return a copy with the RM preference probability attached."""
        return self.model_copy(update={"p_rm": p_rm})
