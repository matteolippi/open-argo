"""The fixed pool and the train/eval split.

Per the paper's setup (SPEC §5):

* Per-iteration batches ``B`` are sampled fresh each step from a **fixed pool**.
* A separate **held-out** eval set (~500-1000 pairs) is scored only for
  reporting — this is where the ~76% agreement target is reproduced.

The split is deterministic given a seed so runs are reproducible.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from open_argo.data.schema import Pair


@dataclass
class Pool:
    """A fixed pool of preference pairs to sample training batches from."""

    pairs: list[Pair]
    seed: int = 0

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def __len__(self) -> int:
        return len(self.pairs)

    def sample_batch(self, batch_size: int, *, resample: bool = True) -> list[Pair]:
        """Sample ``batch_size`` pairs.

        With ``resample=True`` (default) a fresh random subset is drawn each
        call — the paper's setup is unspecified here, this is our documented
        choice (SPEC §10). With ``resample=False`` the first ``batch_size``
        pairs are returned every time (a fixed batch), useful for debugging.
        """
        if batch_size >= len(self.pairs):
            return list(self.pairs)
        if not resample:
            return self.pairs[:batch_size]
        return self._rng.sample(self.pairs, batch_size)


def train_eval_split(
    pairs: list[Pair], eval_size: int, seed: int = 0
) -> tuple[Pool, list[Pair]]:
    """Split pairs into a training :class:`Pool` and a fixed held-out eval list.

    Deterministic given ``seed``. The eval set is a plain list (never resampled).
    """
    rng = random.Random(seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    eval_size = min(eval_size, len(shuffled))
    eval_pairs = shuffled[:eval_size]
    train_pairs = shuffled[eval_size:]
    return Pool(train_pairs, seed=seed), eval_pairs
