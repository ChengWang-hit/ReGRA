"""Fold-local retrieval priors."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

MODES = ("warm", "rna_cold", "ligand_cold", "double")
SPEC = {"name": "S227", "score": "product", "ligand_threshold": 0.10,
        "pair_top_k": 10, "double_cold_ligand_threshold": None}
SINGLE_TOP5_NAME = "single_top5_plus_S227"


@dataclass(frozen=True)
class PriorCache:
    train_entry_ids: np.ndarray
    test_entry_ids: np.ndarray
    train_base: np.ndarray
    train_feasible: np.ndarray
    train_count: np.ndarray
    test_base: np.ndarray
    test_mode: np.ndarray
    test_count: np.ndarray
    fingerprint: str

def _predict(
    query_rna: np.ndarray,
    query_ligand: np.ndarray,
    donor_rna: np.ndarray,
    donor_ligand: np.ndarray,
    donor_y: np.ndarray,
    rna_scores: np.ndarray,
    ligand_scores: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return pKd, selected-donor count, and whether the support mode is realizable."""
    same_rna = query_rna[:, None] == donor_rna[None, :]
    same_ligand = query_ligand[:, None] == donor_ligand[None, :]
    if mode == "warm":
        eligible = ~(same_rna & same_ligand)
        feasible = (eligible & same_rna).any(axis=1) & (eligible & same_ligand).any(axis=1)
    elif mode == "rna_cold":
        eligible = ~same_rna
        feasible = (eligible & same_ligand).any(axis=1)
    elif mode == "ligand_cold":
        eligible = ~same_ligand
        feasible = (eligible & same_rna).any(axis=1)
    elif mode == "double":
        eligible = ~(same_rna | same_ligand)
        feasible = eligible.any(axis=1)
    else:
        raise ValueError(f"Unknown support mode: {mode}")

    score = rna_scores * ligand_scores
    valid = eligible & (rna_scores > 0)
    if mode != "double":
        valid &= ligand_scores >= SPEC["ligand_threshold"]
    order = np.argsort(-score, axis=1, kind="stable")
    ranked_valid = np.take_along_axis(valid, order, axis=1)
    selected = ranked_valid & (np.cumsum(ranked_valid, axis=1) <= SPEC["pair_top_k"])
    count = selected.sum(axis=1).astype(np.int16)
    ranked_score = np.take_along_axis(score, order, axis=1)
    weights = selected * ranked_score
    ranked_y = donor_y[order]
    total = weights.sum(axis=1)

    eligible_count = eligible.sum(axis=1)
    fallback = np.divide(
        eligible @ donor_y,
        eligible_count,
        out=np.full(len(query_rna), float(donor_y.mean()), dtype=np.float64),
        where=eligible_count > 0,
    )
    prediction = np.divide((weights * ranked_y).sum(axis=1), total, out=fallback, where=total > 0)
    return prediction, count, feasible

def build_prior_from_data(data, prior_name: str) -> PriorCache:
    """Build the prior from a fold’s training library."""
    if prior_name not in {"S227", SINGLE_TOP5_NAME}:
        raise ValueError(f"Unsupported subset prior: {prior_name}")
    train, test = data.train, data.test
    donor_rna = train.rna_entity_id.to_numpy(dtype=str)
    donor_ligand = train.ligand_entity_id.to_numpy(dtype=str)
    donor_y = train.pKd.to_numpy(dtype=np.float64)
    rna_columns = [data.rna_similarity.train_ids.index(key) for key in donor_rna]
    ligand_columns = [data.ligand_similarity.train_ids.index(key) for key in donor_ligand]

    def scores(records):
        rna = np.stack([
            data.rna_similarity.score(key)[rna_columns] for key in records.rna_entity_id
        ])
        ligand = np.stack([
            data.ligand_similarity.score(key)[ligand_columns] for key in records.ligand_entity_id
        ])
        return rna, ligand

    train_rna_score, train_ligand_score = scores(train)
    test_rna_score, test_ligand_score = scores(test)
    query_rna = test.rna_entity_id.to_numpy(dtype=str)
    query_ligand = test.ligand_entity_id.to_numpy(dtype=str)
    train_values = [
        _predict(donor_rna, donor_ligand, donor_rna, donor_ligand, donor_y,
                 train_rna_score, train_ligand_score, mode)
        for mode in MODES
    ]
    test_values = [
        _predict(query_rna, query_ligand, donor_rna, donor_ligand, donor_y,
                 test_rna_score, test_ligand_score, mode)
        for mode in MODES
    ]
    train_base = np.stack([item[0] for item in train_values], axis=1)
    train_count = np.stack([item[1] for item in train_values], axis=1)
    train_feasible = np.stack([item[2] for item in train_values], axis=1)
    test_mode = np.select(
        (np.isin(query_rna, donor_rna) & np.isin(query_ligand, donor_ligand),
         ~np.isin(query_rna, donor_rna) & np.isin(query_ligand, donor_ligand),
         np.isin(query_rna, donor_rna) & ~np.isin(query_ligand, donor_ligand)),
        (0, 1, 2), default=3,
    ).astype(np.int8)
    row = np.arange(len(test))
    test_base = np.stack([item[0] for item in test_values], axis=1)[row, test_mode]
    test_count = np.stack([item[1] for item in test_values], axis=1)[row, test_mode]
    if prior_name == SINGLE_TOP5_NAME:
        for mode_index, mode in ((1, "rna_cold"), (2, "ligand_cold")):
            train_base[:, mode_index], train_count[:, mode_index] = _fixed_endpoint_top5(
                donor_rna, donor_ligand, donor_rna, donor_ligand, donor_y,
                train_rna_score, train_ligand_score, mode,
            )
            positions = np.flatnonzero(test_mode == mode_index)
            if len(positions):
                test_base[positions], test_count[positions] = _fixed_endpoint_top5(
                    query_rna[positions], query_ligand[positions], donor_rna, donor_ligand,
                    donor_y, test_rna_score[positions], test_ligand_score[positions], mode,
                )
    fingerprint = hashlib.sha256(json.dumps({
        "retrieval_variant": "double_cold_no_ligand_floor",
        "prior": prior_name,
        "train_entry_ids": train.entry_id.astype(str).tolist(),
        "test_entry_ids": test.entry_id.astype(str).tolist(),
    }, sort_keys=True).encode()).hexdigest()
    return PriorCache(
        train.entry_id.to_numpy(dtype=str), test.entry_id.to_numpy(dtype=str),
        train_base.astype(np.float32), train_feasible, train_count,
        test_base.astype(np.float32), test_mode, test_count, fingerprint,
    )

def _fixed_endpoint_top5(
    query_rna: np.ndarray,
    query_ligand: np.ndarray,
    donor_rna: np.ndarray,
    donor_ligand: np.ndarray,
    donor_y: np.ndarray,
    rna_scores: np.ndarray,
    ligand_scores: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    if mode == "rna_cold":
        eligible = (query_ligand[:, None] == donor_ligand[None, :]) & (
            query_rna[:, None] != donor_rna[None, :]
        )
        scores = rna_scores
    elif mode == "ligand_cold":
        eligible = (query_rna[:, None] == donor_rna[None, :]) & (
            query_ligand[:, None] != donor_ligand[None, :]
        )
        scores = ligand_scores
    else:
        raise ValueError(f"Expected a single-cold mode, got {mode}")
    valid = eligible & (scores > 0)
    order = np.argsort(-scores, axis=1, kind="stable")
    ranked_valid = np.take_along_axis(valid, order, axis=1)
    selected = ranked_valid & (np.cumsum(ranked_valid, axis=1) <= 5)
    count = selected.sum(axis=1).astype(np.int16)
    weights = selected * np.take_along_axis(scores, order, axis=1)
    ranked_y = donor_y[order]
    total = weights.sum(axis=1)
    eligible_count = eligible.sum(axis=1)
    prediction = np.divide(
        eligible @ donor_y,
        eligible_count,
        out=np.full(len(query_rna), float(donor_y.mean()), dtype=np.float64),
        where=eligible_count > 0,
    )
    np.divide((weights * ranked_y).sum(axis=1), total, out=prediction, where=total > 0)
    return prediction, count
