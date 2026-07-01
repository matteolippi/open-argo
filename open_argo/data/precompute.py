"""Offline RM precompute — a one-time data-prep step, NOT a cache.

The RM is frozen, so we score the whole pool once and store
``p_rm = sigmoid(beta * (rm(y1) - rm(y2)))`` on each pair. This is exactly the
``rm(y1 > y2)`` already attached to the batch in the paper's Figure 1. It is a
data-prep step, not a runtime cache (there is deliberately no persistent judge
cache; see SPEC §5).
"""

from __future__ import annotations

from tqdm import tqdm

from open_argo.data.schema import Pair
from open_argo.reward_model.base import RewardModel


def precompute_p_rm(
    pairs: list[Pair],
    rm: RewardModel,
    *,
    beta: float = 1.0,
    show_progress: bool = True,
) -> list[Pair]:
    """Return a new list of pairs with ``p_rm`` filled in by the reward model.

    The RM scores each unique completion once (a per-call dedup dict), then
    ``p_rm`` is the Bradley-Terry probability. Input pairs are not mutated.
    """
    score_cache: dict[tuple[str, str], float] = {}

    def score(prompt: str, completion: str) -> float:
        key = (prompt, completion)
        if key not in score_cache:
            score_cache[key] = rm.score(prompt, completion)
        return score_cache[key]

    out: list[Pair] = []
    for pair in tqdm(pairs, desc="RM precompute", disable=not show_progress):
        s1 = score(pair.prompt, pair.y1)
        s2 = score(pair.prompt, pair.y2)
        p_rm = rm.pref_prob_from_scores(s1, s2, beta=beta)
        out.append(pair.with_p_rm(p_rm, rm_score1=s1, rm_score2=s2))
    return out


def recompute_p_rm(pairs: list[Pair], beta: float) -> list[Pair]:
    """Recompute ``p_rm`` at a new ``beta`` from stored raw scores (no RM needed).

    Lets you retune the Bradley-Terry temperature to keep soft labels without
    re-running the reward model. Pairs must already carry ``rm_score1/2``.
    """
    from open_argo.scoring.metrics import bradley_terry

    out: list[Pair] = []
    for p in pairs:
        if p.rm_score1 is None or p.rm_score2 is None:
            raise ValueError("recompute_p_rm needs stored rm_score1/rm_score2 on every pair")
        p_rm = bradley_terry(p.rm_score1, p.rm_score2, beta)
        out.append(p.with_p_rm(p_rm, rm_score1=p.rm_score1, rm_score2=p.rm_score2))
    return out
