from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from .io import read_json, sha256_file
from .paths import (
    ATOMIC_DIR,
    CONTRAFOLD_DIR,
    MOLECULE_GRAPH_DIR,
    PREPARED_DIR,
    RINALMO_DIR,
    RNA_GRAPH_DIR,
    UNIMOL_CLS_DIR,
)


def _load_npz_graph(path: Path, fields: tuple[str, ...]) -> Data:
    with np.load(path, allow_pickle=False) as arrays:
        if set(fields) - set(arrays.files):
            raise ValueError(f"Graph cache misses fields: {path}")
        tensors = {field: torch.from_numpy(arrays[field].copy()) for field in fields}
    graph = Data(**tensors)
    graph.num_nodes = (
        graph.node_embedding.shape[0] if "node_embedding" in fields else graph.atomic_reprs.shape[0]
    )
    if not torch.isfinite(
        graph.node_embedding if "node_embedding" in fields else graph.atomic_reprs
    ).all():
        raise ValueError(f"Nonfinite graph prior: {path}")
    return graph


def load_graphs(
    prepared_dir: Path = PREPARED_DIR,
    rna_dir: Path = RNA_GRAPH_DIR,
    molecule_dir: Path = MOLECULE_GRAPH_DIR,
    rna_prior: str = "rinalmo",
    rna_cls: bool = False,
    molecule_cls: bool = False,
    contrafold_dir: Path = CONTRAFOLD_DIR,
    atomic_dir: Path = ATOMIC_DIR,
    rinalmo_dir: Path = RINALMO_DIR,
    unimol_cls_dir: Path = UNIMOL_CLS_DIR,
) -> tuple[dict[str, Data], dict[str, Data], int]:
    if rna_prior != "rinalmo":
        raise ValueError(f"Unsupported RNA prior: {rna_prior}")
    rna_entities = pd.read_parquet(prepared_dir / "rna_entities.parquet")
    ligand_entities = pd.read_parquet(prepared_dir / "ligand_entities.parquet")
    rna_manifest = read_json(rna_dir / "manifest.json")
    mol_manifest = read_json(molecule_dir / "manifest.json")
    if rna_manifest["contrafold_manifest_sha256"] != sha256_file(
        contrafold_dir / "manifest.json"
    ):
        raise ValueError("RNA graph cache was built from a different CONTRAfold export")
    if rna_manifest["rinalmo_manifest_sha256"] != sha256_file(rinalmo_dir / "manifest.json"):
        raise ValueError("RNA graph cache was built from a different RiNALMo export")
    if mol_manifest["atomic_manifest_sha256"] != sha256_file(atomic_dir / "manifest.json"):
        raise ValueError("Molecule graph cache was built from a different Uni-Mol2 export")
    for directory, manifest, id_key, hash_key in (
        (rna_dir, rna_manifest, "rna_uid", "graph_sha256"),
        (molecule_dir, mol_manifest, "ligand_uid", "graph_sha256"),
    ):
        items = {item[id_key]: item for item in manifest["items"]}
        required = (
            set(rna_entities["rna_uid"])
            if id_key == "rna_uid"
            else set(ligand_entities["ligand_uid"])
        )
        if set(items) != required:
            raise ValueError(f"Graph cache coverage differs: {directory}")
        for uid, item in items.items():
            if sha256_file(directory / f"{uid}.npz") != item[hash_key]:
                raise ValueError(f"Graph cache hash differs: {uid}")
    rna_fields = (
        "node_embedding",
        "base",
        "position",
        "position_fraction",
        "context",
        "pseudoknot",
        "edge_index",
        "edge_role",
        "edge_direction",
        "edge_pair_type",
        "edge_pseudoknot",
    )
    mol_fields = ("atomic_reprs", "atom_features", "edge_index", "bond_features")
    rna = {
        uid: _load_npz_graph(rna_dir / f"{uid}.npz", rna_fields)
        for uid in rna_entities["rna_uid"].unique()
    }
    rna_items = {item["rna_uid"]: item for item in rna_manifest["items"]}
    for uid, graph in rna.items():
        fallback = rna_items[uid].get("annotation_status") == "excess_pseudoknot_fallback"
        if fallback and not bool((graph.context == -1).all()):
            raise ValueError(f"RNA fallback context is not fully missing: {uid}")
        if not fallback and bool((graph.context == -1).any()):
            raise ValueError(f"Unmarked missing RNA context: {uid}")
    molecule = {
        uid: _load_npz_graph(molecule_dir / f"{uid}.npz", mol_fields)
        for uid in ligand_entities["ligand_uid"].unique()
    }
    if rna_prior == "rinalmo" or rna_cls:
        manifest = read_json(rinalmo_dir / "manifest.json")
        if manifest["prepared_rna_sha256"] != sha256_file(prepared_dir / "rna_entities.parquet"):
            raise ValueError("RiNALMo cache was exported from a different prepared RNA table")
        items = {item["rna_uid"]: item for item in manifest["items"]}
        if set(items) != set(rna):
            raise ValueError("RiNALMo cache coverage differs from the RNA graph cache")
        sequences = dict(zip(rna_entities.rna_uid, rna_entities.normalized_sequence))
        for uid, graph in rna.items():
            path = rinalmo_dir / f"{uid}.npz"
            if sha256_file(path) != items[uid]["file_sha256"]:
                raise ValueError(f"RiNALMo cache hash differs: {uid}")
            with np.load(path, allow_pickle=False) as arrays:
                token = arrays["node_embedding"].copy()
                cls = arrays["cls_embedding"].copy()
                sequence = str(arrays["sequence"])
            if (
                sequence != sequences[uid]
                or token.shape != (graph.num_nodes, manifest["node_dim"])
                or cls.shape != (manifest["cls_dim"],)
                or not np.isfinite(token).all()
                or not np.isfinite(cls).all()
            ):
                raise ValueError(f"RiNALMo graph alignment differs: {uid}")
            if rna_prior == "rinalmo":
                graph.node_embedding = torch.from_numpy(token)
            if rna_cls:
                graph.cls_embedding = torch.from_numpy(cls[None, :])
    if molecule_cls:
        manifest = read_json(unimol_cls_dir / "manifest.json")
        if manifest["reference_atomic_manifest_sha256"] != sha256_file(
            atomic_dir / "manifest.json"
        ):
            raise ValueError("Uni-Mol2 CLS cache does not match the atomic cache")
        items = {item["ligand_uid"]: item for item in manifest["items"]}
        if set(items) != set(molecule):
            raise ValueError("Uni-Mol2 CLS cache coverage differs from molecule graphs")
        for uid, graph in molecule.items():
            path = unimol_cls_dir / f"{uid}.npz"
            if sha256_file(path) != items[uid]["file_sha256"]:
                raise ValueError(f"Uni-Mol2 CLS cache hash differs: {uid}")
            with np.load(path, allow_pickle=False) as arrays:
                cls = arrays["cls_repr"].copy()
            if cls.shape != (items[uid]["cls_dim"],) or not np.isfinite(cls).all():
                raise ValueError(f"Invalid Uni-Mol2 CLS cache: {uid}")
            graph.cls_embedding = torch.from_numpy(cls[None, :])
    dims = {graph.atomic_reprs.shape[1] for graph in molecule.values()}
    if len(dims) != 1:
        raise ValueError("Uni-Mol2 atomic dimension varies across molecule caches")
    return rna, molecule, dims.pop()
