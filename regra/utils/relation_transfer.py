"""Training-library topology used by the retrieval and learning branches."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .dataset import CachedGraphs, FoldData


@dataclass(frozen=True)
class PairRelationTopology:
    rna_ids: tuple[str, ...]
    ligand_ids: tuple[str, ...]
    rna_content_index: torch.Tensor
    ligand_content_index: torch.Tensor
    edge_rna: torch.Tensor
    edge_ligand: torch.Tensor
    adjacency: torch.Tensor
    edge_pKd: torch.Tensor | None = None

def build_relation_topology(
    data: FoldData, graphs: CachedGraphs, device: torch.device
) -> PairRelationTopology:
    rna_ids = tuple(dict.fromkeys(data.train.rna_entity_id))
    ligand_ids = tuple(dict.fromkeys(data.train.ligand_entity_id))
    rna_lookup = {entity_id: i for i, entity_id in enumerate(rna_ids)}
    ligand_lookup = {entity_id: i for i, entity_id in enumerate(ligand_ids)}
    rna_content = {uid: i for i, uid in enumerate(graphs.rna_uids)}
    ligand_content = {uid: i for i, uid in enumerate(graphs.ligand_uids)}
    edge_rna = np.asarray([rna_lookup[key] for key in data.train.rna_entity_id], dtype=np.int64)
    edge_ligand = np.asarray(
        [ligand_lookup[key] for key in data.train.ligand_entity_id], dtype=np.int64
    )
    adjacency = np.zeros((len(rna_ids) + 1, len(ligand_ids) + 1), dtype=np.float32)
    np.add.at(adjacency, (edge_rna, edge_ligand), 1)
    return PairRelationTopology(
        rna_ids,
        ligand_ids,
        torch.tensor(
            [rna_content[data.rna_to_uid[key]] for key in rna_ids], device=device
        ),
        torch.tensor(
            [ligand_content[data.ligand_to_uid[key]] for key in ligand_ids], device=device
        ),
        torch.tensor(edge_rna, device=device),
        torch.tensor(edge_ligand, device=device),
        torch.tensor(adjacency, device=device),
        torch.tensor(data.train.pKd.to_numpy(dtype=np.float32), device=device),
    )
