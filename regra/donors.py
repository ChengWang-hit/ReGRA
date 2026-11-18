"""One retrieval plan shared by the fixed pKd prior and learned edge memory."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from .utils.relation_transfer import PairRelationTopology
from .utils.retrieval_prior import MODES, SINGLE_TOP5_NAME, SPEC
from .utils.retrieval_policy import (
    MAX_K, WARM_PRODUCT, RetrievalRule, parse_retrieval_rules, select_policy_donors,
)


@dataclass(frozen=True)
class DonorPlan:
    edge: torch.Tensor
    weight: torch.Tensor
    query_rna_node: torch.Tensor
    query_ligand_node: torch.Tensor
    mode: torch.Tensor
    base: torch.Tensor

    def select(self, rows: torch.Tensor) -> DonorPlan:
        return DonorPlan(
            *(
                value[rows]
                for value in (
                    self.edge,
                    self.weight,
                    self.query_rna_node,
                    self.query_ligand_node,
                    self.mode,
                    self.base,
                )
            )
        )


def audit_label_isolation(topology: PairRelationTopology, plan: DonorPlan) -> None:
    """Assert that no donor edge carries a hidden query label."""
    valid = plan.weight > 0
    donor_rna = topology.edge_rna[plan.edge]
    donor_ligand = topology.edge_ligand[plan.edge]
    qr = plan.query_rna_node[:, None]
    ql = plan.query_ligand_node[:, None]
    mode = plan.mode[:, None]
    forbidden = (
        ((mode == 0) & (donor_rna == qr) & (donor_ligand == ql))
        | (((mode == 1) | (mode == 3)) & (donor_rna == qr))
        | (((mode == 2) | (mode == 3)) & (donor_ligand == ql))
    )
    if (valid & forbidden).any():
        raise ValueError("Query label leakage through a donor edge")


def build_donor_plan(
    data,
    topology: PairRelationTopology,
    records: pd.DataFrame,
    modes: np.ndarray,
    prior_base: np.ndarray,
    prior_count: np.ndarray,
    prior_name: str,
    device: torch.device,
    policy_by_mode: tuple[RetrievalRule, ...] | None = None,
    match_prior: bool = True,
    warm_strategy: str = WARM_PRODUCT,
) -> DonorPlan:
    if prior_name not in {"S227", SINGLE_TOP5_NAME}:
        raise ValueError(f"Unsupported prior: {prior_name}")
    if not (len(records) == len(modes) == len(prior_base) == len(prior_count)):
        raise ValueError("Query rows, modes, and prior values are misaligned")
    width = MAX_K if policy_by_mode is not None else SPEC["pair_top_k"]
    if policy_by_mode is None:
        policy_by_mode = parse_retrieval_rules(
            dict.fromkeys(MODES, {"use_base_prior": True}), warm_strategy
        )
    if len(policy_by_mode) != len(MODES):
        raise ValueError("Expected four mode-aware retrieval policies")
    train_rna = data.train.rna_entity_id.to_numpy(dtype=str)
    train_ligand = data.train.ligand_entity_id.to_numpy(dtype=str)
    train_y = data.train.pKd.to_numpy(dtype=np.float64)
    rna_columns = np.asarray(
        [data.rna_similarity.train_ids.index(key) for key in train_rna], dtype=np.int64
    )
    ligand_columns = np.asarray(
        [data.ligand_similarity.train_ids.index(key) for key in train_ligand], dtype=np.int64
    )
    rna_nodes = {key: i for i, key in enumerate(topology.rna_ids)}
    ligand_nodes = {key: i for i, key in enumerate(topology.ligand_ids)}
    donor_edge = np.zeros((len(records), width), dtype=np.int64)
    donor_weight = np.zeros_like(donor_edge, dtype=np.float32)
    query_rna = np.empty(len(records), dtype=np.int64)
    query_ligand = np.empty(len(records), dtype=np.int64)
    rna_scores: dict[str, np.ndarray] = {}
    ligand_scores: dict[str, np.ndarray] = {}
    for row, (rna_id, ligand_id, mode) in enumerate(
        zip(records.rna_entity_id, records.ligand_entity_id, modes, strict=True)
    ):
        mode = int(mode)
        if mode not in range(4):
            raise ValueError(f"Invalid episode mode {mode}")
        query_rna[row] = rna_nodes.get(rna_id, len(rna_nodes))
        query_ligand[row] = ligand_nodes.get(ligand_id, len(ligand_nodes))
        if rna_id not in rna_scores:
            rna_scores[rna_id] = data.rna_similarity.score(rna_id)[rna_columns]
        if ligand_id not in ligand_scores:
            ligand_scores[ligand_id] = data.ligand_similarity.score(ligand_id)[ligand_columns]
        rs, ls = rna_scores[rna_id], ligand_scores[ligand_id]
        rule = policy_by_mode[mode]
        if not rule.use_base_prior:
            predicted, selected, weights = select_policy_donors(
                rna_id, ligand_id, train_rna, train_ligand, train_y,
                rs, ls, mode, rule, warm_strategy=warm_strategy,
            )
            if match_prior and (
                len(selected) != int(prior_count[row])
                or not np.isclose(predicted, prior_base[row], rtol=0, atol=1e-5)
            ):
                raise ValueError(f"Policy donors differ from pKd prior at query {row}")
            donor_edge[row, : len(selected)] = selected
            donor_weight[row, : len(selected)] = weights
            continue
        same_rna, same_ligand = train_rna == rna_id, train_ligand == ligand_id
        if prior_name == SINGLE_TOP5_NAME and mode in (1, 2):
            score = rs if mode == 1 else ls
            valid = (
                (~same_rna & same_ligand & (score > 0))
                if mode == 1
                else (same_rna & ~same_ligand & (score > 0))
            )
            top_k = 5
        else:
            score = rs * ls
            if mode == 0:
                eligible = ~(same_rna & same_ligand)
            elif mode == 1:
                eligible = ~same_rna
            elif mode == 2:
                eligible = ~same_ligand
            else:
                eligible = ~(same_rna | same_ligand)
            valid = eligible & (rs > 0)
            if mode != 3:
                valid &= ls >= SPEC["ligand_threshold"]
            top_k = SPEC["pair_top_k"]
        ranked = np.argsort(-score, kind="stable")
        selected = ranked[valid[ranked]][:top_k]
        if match_prior and len(selected) != int(prior_count[row]):
            raise ValueError(f"Prior donor count mismatch at query {row}")
        if len(selected):
            weights = score[selected].astype(np.float64)
            if weights.sum() > 0:
                weights /= weights.sum()
                predicted = float(weights @ train_y[selected])
            else:
                weights.fill(0)
                predicted = float(train_y[eligible].mean() if eligible.any() else train_y.mean())
            if match_prior and not np.isclose(predicted, prior_base[row], rtol=0, atol=1e-5):
                raise ValueError(f"Prior donor pKd mismatch at query {row}")
            donor_edge[row, : len(selected)] = selected
            donor_weight[row, : len(selected)] = weights
    return DonorPlan(
        torch.as_tensor(donor_edge, dtype=torch.long, device=device),
        torch.as_tensor(donor_weight, dtype=torch.float32, device=device),
        torch.as_tensor(query_rna, dtype=torch.long, device=device),
        torch.as_tensor(query_ligand, dtype=torch.long, device=device),
        torch.as_tensor(modes, dtype=torch.long, device=device),
        torch.as_tensor(prior_base, dtype=torch.float32, device=device),
    )
