"""Paths and numbered seed slots for the released checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from .utils.config import FOLDS


class CheckpointSlot(NamedTuple):
    group: str
    fold: int
    seed: int

    @property
    def path(self) -> Path:
        return (
            Path(self.group) / f"fold_{self.fold}" / f"seed_{self.seed}"
            / f"{self.group}_fold{self.fold}_seed{self.seed}.pt"
        )


def checkpoint_slots() -> list[CheckpointSlot]:
    return [
        CheckpointSlot(group, fold, seed)
        for group, folds in FOLDS.items()
        for fold in folds
        for seed in (1, 2, 3)
    ]
