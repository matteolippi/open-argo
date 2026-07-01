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
        p_rm = rm.pref_prob_from_scores(
            score(pair.prompt, pair.y1), score(pair.prompt, pair.y2), beta=beta
        )
        out.append(pair.with_p_rm(p_rm))
    return out
