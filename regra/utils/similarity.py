from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .io import read_json, sha256_file
from .paths import PREPARED_DIR, SIMILARITY_DIR


@dataclass(frozen=True)
class SimilarityTable:
    train_ids: tuple[str, ...]
    query_ids: tuple[str, ...]
    train_train: np.ndarray
    query_train: np.ndarray

    def score(self, entity_id: str) -> np.ndarray:
        if entity_id in self.train_ids:
            return self.train_train[self.train_ids.index(entity_id)]
        if entity_id in self.query_ids:
            return self.query_train[self.query_ids.index(entity_id)]
        raise KeyError(f"No precomputed similarity row for {entity_id}")


def load_similarity(
    kind: str, output_dir: Path = SIMILARITY_DIR, prepared_dir: Path = PREPARED_DIR
) -> SimilarityTable:
    path = output_dir / kind
    manifest = read_json(path / "manifest.json")
    if sha256_file(path / "scores.npz") != manifest["scores_sha256"]:
        raise ValueError(f"Similarity cache hash differs: {kind}")
    filename = "rna_entities.parquet" if kind == "rna" else "ligand_entities.parquet"
    if sha256_file(prepared_dir / filename) != manifest["entity_file_sha256"]:
        raise ValueError(f"Similarity cache entities differ: {kind}")
    with np.load(path / "scores.npz", allow_pickle=False) as data:
        table = SimilarityTable(
            tuple(manifest["train_entity_ids"]),
            tuple(manifest["query_entity_ids"]),
            data["train_train"],
            data["query_train"],
        )
    if table.train_train.shape != tuple(manifest["shape_train_train"]):
        raise ValueError("Train similarity shape differs")
    if table.query_train.shape != tuple(manifest["shape_query_train"]):
        raise ValueError("Query similarity shape differs")
    return table


def load_all_similarity(
    kind: str, output_dir: Path, prepared_dir: Path
) -> tuple[tuple[str, ...], np.ndarray]:
    path = output_dir / kind
    manifest = read_json(path / "manifest.json")
    filename = "rna_entities.parquet" if kind == "rna" else "ligand_entities.parquet"
    if sha256_file(prepared_dir / filename) != manifest["entity_file_sha256"]:
        raise ValueError(f"Full similarity cache entities differ: {kind}")
    if sha256_file(path / "scores.npz") != manifest["scores_sha256"]:
        raise ValueError(f"Full similarity cache hash differs: {kind}")
    with np.load(path / "scores.npz", allow_pickle=False) as arrays:
        scores = arrays["all_all"].copy()
    ids = tuple(manifest["entity_ids"])
    if scores.shape != (len(ids), len(ids)) or list(scores.shape) != manifest["shape"]:
        raise ValueError(f"Full similarity cache shape differs: {kind}")
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError(f"Full similarity scores are invalid: {kind}")
    return ids, scores
