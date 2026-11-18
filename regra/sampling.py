"""Configurable four-mode episode sampling without test-set-derived ratios."""

from __future__ import annotations

import numpy as np
from .utils.retrieval_prior import MODES


def allocate_counts(ratios: dict[str, float], batch_size: int) -> dict[str, int]:
    if set(ratios) != set(MODES) or type(batch_size) is not int or batch_size < 1:
        raise ValueError("Specify all four episode ratios and a positive batch size")
    weights = np.asarray([ratios[name] for name in MODES], dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Episode ratios must be finite, nonnegative, and not all zero")
    exact = weights / weights.sum() * batch_size
    counts = np.floor(exact).astype(np.int64)
    remainder = batch_size - int(counts.sum())
    order = np.argsort(-(exact - counts), kind="stable")
    counts[order[:remainder]] += 1
    return dict(zip(MODES, counts.tolist(), strict=True))


class EpisodeSampler:
    def __init__(
        self,
        feasible: np.ndarray,
        ratios: dict[str, float],
        batch_size: int,
        rng: np.random.Generator,
        replace_if_insufficient: bool = False,
    ) -> None:
        if feasible.ndim != 2 or feasible.shape[1] != len(MODES):
            raise ValueError("Expected an [N, 4] feasibility matrix")
        self.counts = allocate_counts(ratios, batch_size)
        pair, mode = np.where(feasible)
        self.lookup = np.full(feasible.shape, -1, dtype=np.int64)
        self.lookup[pair, mode] = np.arange(len(pair))
        self.pools = [np.flatnonzero(feasible[:, mode]) for mode in range(len(MODES))]
        for mode, name in enumerate(MODES):
            if self.counts[name] and not len(self.pools[mode]):
                raise ValueError(f"{name} has no feasible episodes")
            if self.counts[name] > len(self.pools[mode]) and not replace_if_insufficient:
                raise ValueError(
                    f"{name} requests {self.counts[name]} unique episodes, "
                    f"but only {len(self.pools[mode])} are feasible"
                )
        self.replace_if_insufficient = replace_if_insufficient
        self.rng = rng

    def sample(self) -> np.ndarray:
        indices = [
            self.lookup[
                self.rng.choice(
                    pool,
                    self.counts[name],
                    replace=self.replace_if_insufficient and self.counts[name] > len(pool),
                ),
                mode,
            ]
            for mode, (name, pool) in enumerate(zip(MODES, self.pools, strict=True))
            if self.counts[name]
        ]
        return self.rng.permutation(np.concatenate(indices))
