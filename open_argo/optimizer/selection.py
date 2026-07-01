"""Trajectory-retention strategies for OPRO.

The retention strategy is what shapes the meta-prompt across steps, and it is
where OPRO's known failure mode lives: a single global top-K buffer tends to
*collapse* — it fills with paraphrases of the current best and improvement
stalls. Making retention a swappable knob (SPEC §6) lets "baseline collapses →
variant recovers" be a clean ablation without touching the loop.

Each strategy owns its buffer state and exposes three things:

* ``add(scored)``       — ingest this step's (rubric, score) candidates,
* ``trajectory()``      — the (rubric, score) list to render into the meta-prompt,
                          returned ASCENDING by score (best last, nearest the
                          generation point — this ordering matters for OPRO),
* ``best()``            — the best (rubric, score) seen so far, all-time.

Content-based dedup-on-entry (by rubric fingerprint) is shared by all strategies
so paraphrase-duplicates never crowd the buffer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque

from open_argo.rubric import Rubric

Scored = tuple[Rubric, float]


def _dedup(scored: list[Scored]) -> list[Scored]:
    """Drop exact-content duplicates, keeping the highest score per fingerprint."""
    best: dict[str, Scored] = {}
    for rubric, score in scored:
        fp = rubric.fingerprint()
        if fp not in best or score > best[fp][1]:
            best[fp] = (rubric, score)
    return list(best.values())


def _top_k(scored: list[Scored], k: int) -> list[Scored]:
    return sorted(scored, key=lambda rs: rs[1], reverse=True)[:k]


class SelectionStrategy(ABC):
    """Base class tracking the all-time best across every ingested candidate."""

    def __init__(self) -> None:
        self._best: Scored | None = None

    def _track_best(self, scored: list[Scored]) -> None:
        for cand in scored:
            if self._best is None or cand[1] > self._best[1]:
                self._best = cand

    def best(self) -> Scored | None:
        return self._best

    @abstractmethod
    def add(self, scored: list[Scored]) -> None: ...

    @abstractmethod
    def trajectory(self) -> list[Scored]:
        """Return retained (rubric, score) ascending by score (best last)."""


class GlobalTopK(SelectionStrategy):
    """Vanilla OPRO: one global top-K buffer, deduped on entry. The v1 default.

    Faithful baseline — and the one prone to collapse.
    """

    def __init__(self, k: int = 12) -> None:
        super().__init__()
        self.k = k
        self._memory: list[Scored] = []

    def add(self, scored: list[Scored]) -> None:
        self._track_best(scored)
        self._memory = _top_k(_dedup(self._memory + scored), self.k)

    def trajectory(self) -> list[Scored]:
        return sorted(self._memory, key=lambda rs: rs[1])


class RecentOnly(SelectionStrategy):
    """Maximum exploration: keep only the top-K from the most recent step."""

    def __init__(self, k: int = 12) -> None:
        super().__init__()
        self.k = k
        self._memory: list[Scored] = []

    def add(self, scored: list[Scored]) -> None:
        self._track_best(scored)
        self._memory = _top_k(_dedup(scored), self.k)

    def trajectory(self) -> list[Scored]:
        return sorted(self._memory, key=lambda rs: rs[1])


class TwoPool(SelectionStrategy):
    """Elite (small global top-K) + recent (FIFO of each step's best).

    The targeted fix for collapse: the elite pool preserves the best rubrics
    ever found, while the recent FIFO keeps injecting fresh exploration so the
    meta-prompt does not converge to paraphrases of one rubric (SPEC §6).
    """

    def __init__(self, elite_size: int = 4, recent_size: int = 8) -> None:
        super().__init__()
        self.elite_size = elite_size
        self._elite: list[Scored] = []
        self._recent: deque[Scored] = deque(maxlen=recent_size)

    def add(self, scored: list[Scored]) -> None:
        self._track_best(scored)
        deduped = _dedup(scored)
        self._elite = _top_k(_dedup(self._elite + deduped), self.elite_size)
        if deduped:
            self._recent.append(max(deduped, key=lambda rs: rs[1]))  # this step's best

    def trajectory(self) -> list[Scored]:
        combined = _dedup(self._elite + list(self._recent))
        return sorted(combined, key=lambda rs: rs[1])


class QualityDiversity(SelectionStrategy):
    """MAP-Elites-style retention (kept for score AND mutual difference).

    Stub — left unimplemented on purpose (SPEC §6). Implement by binning rubrics
    into behavior cells (e.g. #criteria, uses-explicit-weights) and keeping the
    elite per cell.
    """

    def __init__(self, *args, **kwargs) -> None:  # pragma: no cover - stub
        raise NotImplementedError(
            "quality_diversity selection is a stub; use global_topk, recent, or two_pool."
        )

    def add(self, scored: list[Scored]) -> None:  # pragma: no cover - stub
        raise NotImplementedError

    def trajectory(self) -> list[Scored]:  # pragma: no cover - stub
        raise NotImplementedError


_REGISTRY = {
    "global_topk": GlobalTopK,
    "recent": RecentOnly,
    "two_pool": TwoPool,
    "quality_diversity": QualityDiversity,
}


def make_selection_strategy(name: str, **kwargs) -> SelectionStrategy:
    """Factory: build a selection strategy by name, passing through kwargs."""
    if name not in _REGISTRY:
        raise ValueError(
            f"unknown selection_strategy {name!r}; known: {sorted(_REGISTRY)}"
        )
    # Only forward kwargs the chosen strategy actually accepts, so a single
    # config block can carry knobs for several strategies.
    cls = _REGISTRY[name]
    import inspect

    accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
    return cls(**{k: v for k, v in kwargs.items() if k in accepted})
