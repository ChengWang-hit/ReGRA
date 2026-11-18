from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch, Data

from .graphs import load_graphs
from .io import read_json
from .similarity import SimilarityTable, load_all_similarity, load_similarity


@dataclass
class CachedGraphs:
    rna_batch: Batch
    ligand_batch: Batch
    rna_uids: tuple[str, ...]
    ligand_uids: tuple[str, ...]


def feature_family(group: str) -> str:
    if group == "BB":
        return "rsim_bb"
    if group == "TAR":
        return "tar_v2"
    return "rsim_bl"


def _batch_graphs(
    rna: dict[str, Data],
    ligand: dict[str, Data],
    rna_uids: list[str],
    ligand_uids: list[str],
    device: torch.device,
) -> CachedGraphs:
    rna_order = tuple(dict.fromkeys(rna_uids))
    ligand_order = tuple(dict.fromkeys(ligand_uids))
    return CachedGraphs(
        Batch.from_data_list([rna[uid] for uid in rna_order]).to(device),
        Batch.from_data_list([ligand[uid] for uid in ligand_order]).to(device),
        rna_order,
        ligand_order,
    )


@lru_cache(maxsize=1)
def _load_feature_graphs(prepared_dir: Path, feature_dir: Path, rna_prior: str,
                         rna_cls: bool, molecule_cls: bool):
    return load_graphs(
        prepared_dir=prepared_dir,
        rna_dir=feature_dir / "rna_graph",
        molecule_dir=feature_dir / "molecule_graph",
        contrafold_dir=feature_dir / "contrafold",
        atomic_dir=feature_dir / "unimol2_atoms",
        rinalmo_dir=feature_dir / "rinalmo_giga",
        unimol_cls_dir=feature_dir / "unimol2_cls",
        rna_prior=rna_prior,
        rna_cls=rna_cls,
        molecule_cls=molecule_cls,
    )


def fold_records(group: str, fold: int, splits: Path):
    directory = splits / ("rsim_bl" if group.startswith("RNA_") else
                          "tar" if group == "TAR" else f"rsim_{group.lower()}")
    manifest = read_json(directory / "split_manifest.json")
    if group.startswith("RNA_"):
        manifest = read_json(splits / "subtypes.json")[group.removeprefix("RNA_")][fold - 1]
    elif group != "TAR":
        manifest = manifest["folds"][fold - 1]
    if manifest.get("fold", 0) != fold:
        raise ValueError(f"Unexpected fold order in {directory}")
    records = pd.read_parquet(directory / "affinity_records.parquet").set_index(
        "entry_id", drop=False, verify_integrity=True
    )
    train_ids, test_ids = manifest["train_entry_ids"], manifest["test_entry_ids"]
    if (not train_ids or not test_ids or len(set(train_ids + test_ids)) != len(train_ids) + len(test_ids)):
        raise ValueError(f"Empty, overlapping or repeated entries in {group}/{fold}")
    return (
        records.loc[train_ids].assign(split="train").reset_index(drop=True),
        records.loc[test_ids].assign(split="test").reset_index(drop=True),
    )


def _fold_similarity(kind, train_ids, query_ids, similarity_dir, prepared_dir) -> SimilarityTable:
    all_ids, scores = load_all_similarity(kind, similarity_dir, prepared_dir)
    index = {entity_id: position for position, entity_id in enumerate(all_ids)}
    train_index = [index[entity_id] for entity_id in train_ids]
    query_index = [index[entity_id] for entity_id in query_ids]
    return SimilarityTable(
        train_ids, query_ids, scores[np.ix_(train_index, train_index)],
        scores[np.ix_(query_index, train_index)],
    )


class FoldData:
    def __init__(self, config: dict, splits: Path, features: Path, device: torch.device,
                 *, training: bool):
        group, fold = config["group"], config["fold"]
        self.train, self.test = fold_records(group, fold, splits)
        family = feature_family(group)
        prepared = splits / ("tar" if group == "TAR" else family)
        feature_dir = features / family
        train_rna_ids = tuple(dict.fromkeys(self.train.rna_entity_id))
        train_ligand_ids = tuple(dict.fromkeys(self.train.ligand_entity_id))
        rna_entities = pd.read_parquet(prepared / "rna_entities.parquet")
        ligand_entities = pd.read_parquet(prepared / "ligand_entities.parquet")
        self.rna_to_uid = dict(zip(rna_entities.rna_entity_id, rna_entities.rna_uid))
        self.ligand_to_uid = dict(zip(ligand_entities.ligand_entity_id, ligand_entities.ligand_uid))
        similarity_dir = feature_dir / "similarity"
        for kind, train_ids in (("rna", train_rna_ids), ("ligand", train_ligand_ids)):
            if group == "TAR":
                table = load_similarity(kind, similarity_dir, prepared)
                if set(table.train_ids) != set(train_ids):
                    raise ValueError(f"TAR {kind} similarity training IDs differ from the split")
            else:
                query_ids = tuple(dict.fromkeys(self.test[f"{kind}_entity_id"]))
                table = _fold_similarity(kind, train_ids, query_ids, similarity_dir, prepared)
            setattr(self, f"{kind}_similarity", table)
        rna, ligand, self.prior_dim = _load_feature_graphs(
            prepared, feature_dir, config["rna_prior"], config["rna_cls"], config["molecule_cls"]
        )
        rna_example, ligand_example = next(iter(rna.values())), next(iter(ligand.values()))
        self.rna_prior_dim = rna_example.node_embedding.shape[1]
        self.rna_cls_dim = rna_example.cls_embedding.shape[1] if config["rna_cls"] else None
        self.molecule_cls_dim = (
            ligand_example.cls_embedding.shape[1] if config["molecule_cls"] else None
        )
        train_rna = [self.rna_to_uid[x] for x in train_rna_ids]
        train_ligand = [self.ligand_to_uid[x] for x in train_ligand_ids]
        self.train_graphs = (
            _batch_graphs(rna, ligand, train_rna, train_ligand, device) if training else None
        )
        self.eval_graphs = _batch_graphs(
            rna, ligand, train_rna + self.test.rna_uid.tolist(),
            train_ligand + self.test.ligand_uid.tolist(), device,
        )
        self.targets = torch.tensor(self.train.pKd.to_numpy(dtype=np.float32), device=device)
        self.test_targets = self.test.pKd.to_numpy(dtype=np.float64)
