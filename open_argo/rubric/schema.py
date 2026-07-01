"""Structured rubric schema.

A rubric is *structured*, not free text. That structure is what makes ARGO's
output interpretable and what the judge renders into its grading prompt. A
rubric is a list of weighted criteria plus a natural-language scoring scheme
that says how to combine them into one grade.

Serialization is kept stable and deterministic because the rendered rubric text
is hashed for dedup and stored in the OPRO trajectory (see
``open_argo/optimizer/opro.py``).
"""

from __future__ import annotations

import hashlib

from pydantic import BaseModel, Field


class Criterion(BaseModel):
    """One dimension the judge should assess a completion on."""

    name: str = Field(..., description="Short handle, e.g. 'correctness' or 'structure'.")
    description: str = Field(..., description="What to look for, in natural language.")
    weight: float | None = Field(
        default=None,
        description=(
            "Optional relative importance. Later/better rubrics often drop explicit "
            "weights and delegate aggregation to the judge (see NOTES.md, Figure 5)."
        ),
    )

    model_config = {"frozen": True}


class Rubric(BaseModel):
    """A complete rubric: criteria + how to combine them into a single grade."""

    criteria: list[Criterion] = Field(..., min_length=1)
    scoring_scheme: str = Field(
        ...,
        description=(
            "Natural-language instructions for combining the per-criterion "
            "assessments into one scalar grade on a fixed scale (default 0-10)."
        ),
    )

    model_config = {"frozen": True}

    def render(self, scale_max: int = 10) -> str:
        """Render the rubric into the string injected into the judge prompt.

        Deterministic: the same rubric always renders to the same text, so
        ``fingerprint()`` is stable across runs.
        """
        lines = ["# Grading rubric", "", "## Criteria"]
        for i, c in enumerate(self.criteria, start=1):
            weight = f" (weight: {c.weight:g})" if c.weight is not None else ""
            lines.append(f"{i}. **{c.name}**{weight}: {c.description}")
        lines += [
            "",
            "## Scoring scheme",
            self.scoring_scheme.strip(),
            "",
            f"Output a single integer grade from 0 to {scale_max}.",
        ]
        return "\n".join(lines)

    def compact(self) -> str:
        """A short one-line-ish summary for OPRO trajectory entries.

        Full rubric text can overflow the meta-prompt context when we keep the
        top-K, so the trajectory stores this compact form (criteria names +
        scoring-scheme summary) instead. See SPEC §6.
        """
        names = ", ".join(c.name for c in self.criteria)
        scheme = " ".join(self.scoring_scheme.split())
        if len(scheme) > 200:
            scheme = scheme[:197] + "..."
        return f"criteria=[{names}] | scheme={scheme}"

    def fingerprint(self) -> str:
        """Stable content hash, used for dedup within/across optimizer steps."""
        payload = self.model_dump_json()  # pydantic gives deterministic key order
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
