"""Residual boosting: an additive ensemble of rubrics in preference-logit space.

Motivation: single-rubric search (OPRO or GRPO) converges to "obvious" rubrics —
accuracy, relevance, helpfulness — because those explain most of the RM's
preference mass. Whatever the RM cares about *beyond* that is invisible to the
search: a candidate that captures a subtle quirk but drops an obvious criterion
scores strictly worse, so it is never retained.

The fix is gradient boosting's: fit rubric 1 as usual, then search for a rubric
2 that explains the RESIDUAL (the part of the RM's preferences rubric 1 does
not predict), and so on. Concretely the ensemble is additive in Bradley-Terry
logit space:

    logit p_ens(y1 > y2)  =  sum_k  alpha_k * ( g_k(y1) - g_k(y2) )

where ``g_k`` is the judge's grade under rubric k and ``alpha_k`` is a fitted
scalar. The sign is part of the fit — a rubric describing something the RM
*anti*-prefers gets a negative weight, which is itself an interpretability
finding. While stage k is being searched, the committed alphas are frozen and
only the candidate's alpha is fit per batch (classic stagewise boosting); when a
stage is committed, all alphas are refit jointly on the probe pool (with a small
ridge, since later rubrics partially overlap earlier ones).

This keeps ARGO's artifact interpretable: the output is still a short list of
natural-language rubrics, plus k scalars saying how much — and in which
direction — each one matters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from open_argo.data.schema import Pair
from open_argo.rubric import Rubric
from open_argo.scoring.metrics import agreement_accuracy, kl_bernoulli
from open_argo.scoring.scorer import ScoreObjective, Scorer

_EPS = 1e-7


def fit_alphas(
    targets,
    diffs,
    *,
    offset=None,
    init=None,
    ridge: float = 1e-3,
    max_iter: int = 100,
) -> np.ndarray:
    """Soft-label logistic regression of target preferences on grade diffs.

    Minimizes ``mean CE(p_target, sigmoid(offset + X @ alpha)) + ridge/2 |alpha|^2``
    by damped Newton — equivalent (up to a constant) to minimizing the mean KL
    objective the Scorer reports. ``offset`` holds the frozen committed-stage
    logits during stagewise candidate fitting; omit it for the joint refit.

    Pure numpy, deterministic, and safe on degenerate input (all-zero diffs
    return alpha = 0 thanks to the ridge).
    """
    X = np.asarray(diffs, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n, k = X.shape
    p = np.clip(np.asarray(targets, dtype=float), _EPS, 1 - _EPS)
    off = np.zeros(n) if offset is None else np.asarray(offset, dtype=float)
    a = np.zeros(k) if init is None else np.asarray(init, dtype=float).copy()

    for _ in range(max_iter):
        z = off + X @ a
        q = 1.0 / (1.0 + np.exp(-z))
        grad = X.T @ (q - p) / n + ridge * a
        w = np.maximum(q * (1.0 - q), 1e-6)
        hess = (X.T * w) @ X / n + ridge * np.eye(k)
        step = np.linalg.solve(hess, grad)
        # Trust region: near-saturated soft labels make the Hessian tiny and the
        # raw Newton step huge; capping keeps the iteration stable.
        norm = float(np.linalg.norm(step))
        if norm > 5.0:
            step *= 5.0 / norm
        a -= step
        if norm < 1e-9:
            break
    return a


@dataclass
class Stage:
    """One committed boosting stage: a rubric and its fitted logit weight."""

    rubric: Rubric
    alpha: float


class EnsembleScorer:
    """Scores CANDIDATE rubrics by how much they improve the committed ensemble.

    Drop-in for :class:`Scorer` from the optimizer's point of view — OPRO only
    calls ``score_rubric``, and here that means: freeze the committed stages,
    fit the candidate's alpha on the batch, and return the ensemble objective.
    With no committed stages this reduces to (calibrated) single-rubric scoring,
    so stage 1 of a boosting run is an ordinary OPRO run.

    Judge grades are cached by ``(rubric fingerprint, prompt, completion)``, so
    committed stages are graded at most once per completion across all later
    stages, evals, and residual mining.
    """

    def __init__(self, base: Scorer, *, ridge: float = 1e-3) -> None:
        if base.mode != "pointwise":
            raise ValueError("boosting needs pointwise grades (scorer.mode='pointwise')")
        self.base = base
        self.ridge = ridge
        self.stages: list[Stage] = []
        self._cache: dict[tuple[str, str, str], float] = {}

    # ------------------------------------------------------------------ #
    # Cached grading
    # ------------------------------------------------------------------ #
    def _grades(self, rubric: Rubric, items: list[tuple[str, str]]) -> list[float]:
        fp = rubric.fingerprint()
        missing = [it for it in dict.fromkeys(items) if (fp, *it) not in self._cache]
        if missing:
            grades = self.base.grade_completions(rubric, missing)
            for it, g in zip(missing, grades, strict=True):
                self._cache[(fp, *it)] = g
        return [self._cache[(fp, *it)] for it in items]

    def grade_diffs(self, rubric: Rubric, pairs: list[Pair]) -> np.ndarray:
        """Per-pair judge grade difference ``g(y1) - g(y2)`` under ``rubric``."""
        items = [(p.prompt, p.y1) for p in pairs] + [(p.prompt, p.y2) for p in pairs]
        g = np.asarray(self._grades(rubric, items), dtype=float)
        n = len(pairs)
        return g[:n] - g[n:]

    # ------------------------------------------------------------------ #
    # Ensemble state
    # ------------------------------------------------------------------ #
    def usable(self, pairs: list[Pair]) -> list[Pair]:
        """Pairs that carry the target label the scorer is fit against."""
        return [p for p in pairs if self.base.target(p) is not None]

    def targets(self, pairs: list[Pair]) -> np.ndarray:
        return np.asarray([self.base.target(p) for p in pairs], dtype=float)

    def committed_logits(self, pairs: list[Pair]) -> np.ndarray:
        """The frozen ensemble's preference logit per pair (0 with no stages)."""
        z = np.zeros(len(pairs))
        for st in self.stages:
            z += st.alpha * self.grade_diffs(st.rubric, pairs)
        return z

    def ensemble_prefs(self, pairs: list[Pair]) -> np.ndarray:
        """P(y1 > y2) under the committed ensemble."""
        return 1.0 / (1.0 + np.exp(-self.committed_logits(pairs)))

    # ------------------------------------------------------------------ #
    # Scorer-compatible surface (what the optimizer calls)
    # ------------------------------------------------------------------ #
    def score_rubric(self, rubric: Rubric, batch: list[Pair]) -> float:
        """Ensemble objective with ``rubric`` added at its best-fit alpha.

        Committed alphas stay frozen; only the candidate's scalar is fit on the
        batch. Higher is better, same scale as ``Scorer.score_rubric`` (mean
        -KL or mean agreement), so trajectories remain comparable.
        """
        pairs = self.usable(batch)
        if not pairs:
            return 0.0
        t = self.targets(pairs)
        off = self.committed_logits(pairs)
        d = self.grade_diffs(rubric, pairs)
        alpha = float(fit_alphas(t, d, offset=off, ridge=self.ridge)[0])
        q = 1.0 / (1.0 + np.exp(-(off + alpha * d)))
        if self.base.objective is ScoreObjective.KL_SOFTLABELS:
            return -float(np.mean([kl_bernoulli(ti, qi) for ti, qi in zip(t, q)]))
        return float(np.mean([agreement_accuracy(ti, qi) for ti, qi in zip(t, q)]))

    # ------------------------------------------------------------------ #
    # Committing a stage
    # ------------------------------------------------------------------ #
    def commit(self, rubric: Rubric, fit_pairs: list[Pair]) -> list[float]:
        """Append ``rubric`` as a stage and refit ALL alphas jointly.

        The joint refit (rather than keeping the stagewise alphas) matters
        because later rubrics partially overlap earlier ones; the ridge keeps
        the collinear directions tame. Returns the refit alphas.
        """
        self.stages.append(Stage(rubric=rubric, alpha=0.0))
        pairs = self.usable(fit_pairs)
        if not pairs:
            raise ValueError("commit() needs at least one pair with a target label")
        t = self.targets(pairs)
        X = np.column_stack([self.grade_diffs(st.rubric, pairs) for st in self.stages])
        init = [st.alpha for st in self.stages]
        alphas = fit_alphas(t, X, init=init, ridge=self.ridge)
        for st, a in zip(self.stages, alphas, strict=True):
            st.alpha = float(a)
        return [st.alpha for st in self.stages]
