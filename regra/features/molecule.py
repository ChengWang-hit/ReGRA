from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from ..utils.io import read_json, sha256_file, write_json
from ..utils.paths import ATOMIC_DIR, MOLECULE_GRAPH_DIR, PREPARED_DIR

GRAPH_DIR = MOLECULE_GRAPH_DIR


def _rescue_2d_conformer(smiles: str, max_atoms: int, seed: int) -> tuple[dict, int]:
    from unimol_tools.data.conformer import mol2unimolv2

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Cannot rescue an invalid SMILES")
    mol = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol, randomSeed=seed, useRandomCoords=True) != 0:
        raise RuntimeError("Random-coordinate 3D embedding failed")
    mmff_status = AllChem.MMFFOptimizeMolecule(mol, maxIters=1000)
    mmff_steps = 1000
    if mmff_status == 1:
        mmff_status = AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        mmff_steps = 3000
    if mmff_status != 0:
        raise RuntimeError(f"3D conformer MMFF optimization did not converge: {mmff_status}")
    coordinates = mol.GetConformer().GetPositions()
    if not np.isfinite(coordinates).all() or np.ptp(coordinates[:, 2]) <= 1e-3:
        raise RuntimeError("Rescued conformer is not finite 3D")
    return mol2unimolv2(mol, max_atoms=max_atoms, remove_hs=True), mmff_steps


def export_unimol2(
    prepared_dir: Path,
    output_dir: Path,
    cls_dir: Path,
    weight_dir: Path,
) -> dict:
    batch_size, max_atoms = 1, 256
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Uni-Mol2 GPU export requested, but PyTorch cannot access CUDA")

    from unimol_tools import UniMolRepr
    from unimol_tools.data import DataHub
    from unimol_tools.data.conformer import get_graph, get_graph_features
    from unimol_tools.predictor import MolDataset
    from unimol_tools.tasks import Trainer

    entities = pd.read_parquet(prepared_dir / "ligand_entities.parquet").drop_duplicates(
        "ligand_uid"
    )
    if entities["atom_count"].max() > max_atoms:
        raise ValueError("Uni-Mol2 would crop a molecule")
    invalid = entities["parse_status"] != "sanitized"
    output_dir.mkdir(parents=True, exist_ok=True)
    cls_dir.mkdir(parents=True, exist_ok=True)
    weight_dir.mkdir(parents=True, exist_ok=True)
    os.environ["UNIMOL_WEIGHT_DIR"] = str(weight_dir)
    model = UniMolRepr(
        model_name="unimolv2",
        model_size="84m",
        max_atoms=max_atoms,
        batch_size=batch_size,
        use_cuda=True,
        use_ddp=False,
        remove_hs=True,
    )
    params = {
        **model.params,
        "seed": 42,
        "mode": "fast",
        "multi_process": False,
        "smi_strict": True,
    }
    valid = entities.loc[~invalid].reset_index(drop=True)
    if valid.empty:
        raise ValueError("At least one sanitized molecule is needed to infer Uni-Mol2 dimensions")
    smiles = valid["canonical_smiles"].tolist()
    datahub = DataHub(data=smiles, task="repr", is_train=False, **params)
    inputs = datahub.data["unimol_input"]
    if len(inputs) != len(smiles) or datahub.data["smiles"] != smiles:
        raise ValueError("Uni-Mol2 preprocessing altered ligand order or coverage")
    rescued = {}
    for index, original in enumerate(inputs):
        if not np.all(np.asarray(original["src_coord"])[:, 2] == 0):
            continue
        print(f"Uni-Mol2 retrying conformer {index + 1}/{len(inputs)}", flush=True)
        replacement, mmff_steps = _rescue_2d_conformer(smiles[index], max_atoms, 42)
        for key in (
            "src_tokens",
            "atom_feat",
            "edge_feat",
            "degree",
            "shortest_path",
            "pair_type",
        ):
            if not np.array_equal(original[key], replacement[key]):
                raise ValueError(
                    f"Rescued conformer changed molecule graph: {valid.iloc[index].ligand_uid}"
                )
        inputs[index] = replacement
        rescued[index] = mmff_steps
    trainer = Trainer(task="repr", **params)
    representations = trainer.inference(
        model.model,
        MolDataset(inputs),
        model_name="unimolv2",
        return_repr=True,
        return_atomic_reprs=True,
    )
    valid_index = {uid: index for index, uid in enumerate(valid["ligand_uid"])}
    atomic_dim = int(np.asarray(representations["atomic_reprs"][0]).shape[1])
    cls_dim = int(np.asarray(representations["cls_repr"][0]).shape[0])
    weight_path = Path(model.model.pretrain_path)
    items = []
    for row in entities.itertuples(index=False):
        zero_prior = row.parse_status != "sanitized"
        rdkit_mol = Chem.MolFromSmiles(
            row.raw_smiles if zero_prior else row.canonical_smiles,
            sanitize=not zero_prior,
        )
        if rdkit_mol is None:
            raise ValueError(f"RDKit cannot parse {row.ligand_uid}")
        if zero_prior:
            rdkit_mol.UpdatePropertyCache(strict=False)
        atom_count = rdkit_mol.GetNumAtoms()
        atomic_numbers = np.asarray(
            [a.GetAtomicNum() for a in rdkit_mol.GetAtoms()], dtype=np.int64
        )
        if atom_count != row.atom_count or atom_count > max_atoms:
            raise ValueError(f"Molecule atom count changed: {row.ligand_uid}")
        if zero_prior:
            embedded = np.zeros((atom_count, atomic_dim), dtype=np.float32)
            coordinates = np.zeros((atom_count, 3), dtype=np.float32)
            coordinate_status = "not_generated"
        else:
            index = valid_index[row.ligand_uid]
            preprocessed = inputs[index]
            output_numbers = np.asarray(representations["atomic_symbol"][index], dtype=np.int64)
            embedded = np.asarray(representations["atomic_reprs"][index], dtype=np.float32)
            coordinates = np.asarray(representations["atomic_coords"][index], dtype=np.float32)
            if embedded.shape != (atom_count, atomic_dim) or coordinates.shape != (atom_count, 3):
                raise ValueError(f"Uni-Mol2 atomic output was cropped: {row.ligand_uid}")
            if not np.array_equal(np.asarray(preprocessed["src_tokens"]), atomic_numbers):
                raise ValueError(f"Uni-Mol2 input atom order differs from RDKit: {row.ligand_uid}")
            if not np.array_equal(output_numbers, atomic_numbers):
                raise ValueError(f"Uni-Mol2 output atom order differs from RDKit: {row.ligand_uid}")
            node_attr, edge_index, edge_attr = get_graph(rdkit_mol)
            expected = get_graph_features(
                edge_attr, edge_index, node_attr, 0, np.ones(atom_count, dtype=bool)
            )
            for key in ("atom_feat", "edge_feat", "degree", "shortest_path", "pair_type"):
                if not np.array_equal(preprocessed[key], expected[key]):
                    raise ValueError(f"Uni-Mol2 {key} graph alignment differs: {row.ligand_uid}")
            if not np.isfinite(embedded).all() or not np.isfinite(coordinates).all():
                raise ValueError(f"Nonfinite Uni-Mol2 output: {row.ligand_uid}")
            if np.all(coordinates == 0):
                raise ValueError(f"Zero-coordinate Uni-Mol2 fallback: {row.ligand_uid}")
            coordinate_status = "2d_fallback" if np.all(coordinates[:, 2] == 0) else "3d"
        path = output_dir / f"{row.ligand_uid}.npz"
        cls_repr = (
            np.zeros(cls_dim, dtype=np.float32)
            if zero_prior
            else np.asarray(representations["cls_repr"][valid_index[row.ligand_uid]], dtype=np.float32)
        )
        if cls_repr.shape != (cls_dim,) or not np.isfinite(cls_repr).all():
            raise ValueError(f"Invalid Uni-Mol2 CLS representation: {row.ligand_uid}")
        np.savez_compressed(cls_dir / path.name, cls_repr=cls_repr)
        np.savez_compressed(
            path, atomic_reprs=embedded, atomic_numbers=atomic_numbers, coordinates=coordinates
        )
        items.append(
            {
                "ligand_uid": row.ligand_uid,
                "atom_count": atom_count,
                "coordinate_status": coordinate_status,
                "conformer_source": (
                    "zero_prior"
                    if zero_prior
                    else "random_coords_rescue"
                    if valid_index[row.ligand_uid] in rescued
                    else "official_fast"
                ),
                **(
                    {"rescue_mmff_steps": rescued[valid_index[row.ligand_uid]]}
                    if not zero_prior and valid_index[row.ligand_uid] in rescued
                    else {}
                ),
                "representation_status": "invalid_smiles_zero_prior" if zero_prior else "unimol2",
                "file_sha256": sha256_file(path),
            }
        )
        print(
            f"Uni-Mol2 audit {len(items)}/{len(entities)} atoms={atom_count} {coordinate_status}",
            flush=True,
        )
    manifest = {
        "model": "unimolv2",
        "model_size": "84m",
        "package_version": importlib.metadata.version("unimol-tools"),
        "rdkit_version": rdBase.rdkitVersion,
        "torch_version": torch.__version__,
        "checkpoint": weight_path.name,
        "checkpoint_sha256": sha256_file(weight_path),
        "batch_size": batch_size,
        "inference_device": "cuda",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "max_atoms": max_atoms,
        "zero_prior_count": int(invalid.sum()),
        "seed": 42,
        "conformer_mode": "fast",
        "rescue_2d_with_3d": True,
        "rescue_method": "random_coords_then_mmff",
        "rescue_count": len(rescued),
        "remove_hs": True,
        "representation": "atomic",
        "entity_file_sha256": sha256_file(prepared_dir / "ligand_entities.parquet"),
        "items": items,
    }
    write_json(output_dir / "manifest.json", manifest)
    write_json(cls_dir / "manifest.json", {
        **manifest,
        "representation": "cls",
        "reference_atomic_manifest_sha256": sha256_file(output_dir / "manifest.json"),
        "items": [
            {**item, "cls_dim": cls_dim,
             "file_sha256": sha256_file(cls_dir / f"{item['ligand_uid']}.npz")}
            for item in items
        ],
    })
    return manifest


def _atom_features(mol: Chem.Mol) -> np.ndarray:
    return np.asarray(
        [
            [
                atom.GetAtomicNum() / 118,
                atom.GetTotalDegree() / 8,
                atom.GetFormalCharge() / 4,
                float(atom.GetIsAromatic()),
                int(atom.GetHybridization()) / 8,
                int(atom.GetChiralTag()) / 4,
                atom.GetTotalNumHs() / 8,
                atom.GetMass() / 250,
            ]
            for atom in mol.GetAtoms()
        ],
        dtype=np.float32,
    )


def _bond_features(bond: Chem.Bond) -> np.ndarray:
    types = (
        Chem.BondType.SINGLE,
        Chem.BondType.DOUBLE,
        Chem.BondType.TRIPLE,
        Chem.BondType.AROMATIC,
    )
    return np.asarray(
        [
            *(float(bond.GetBondType() == value) for value in types),
            float(bond.GetBondType() not in types),
            float(bond.GetIsConjugated()),
            float(bond.IsInRing()),
            int(bond.GetStereo()) / 6,
        ],
        dtype=np.float32,
    )


def build_molecule_graphs(
    prepared_dir: Path = PREPARED_DIR, atomic_dir: Path = ATOMIC_DIR, output_dir: Path = GRAPH_DIR
) -> dict:
    entities = pd.read_parquet(prepared_dir / "ligand_entities.parquet").drop_duplicates(
        "ligand_uid"
    )
    atomic_manifest = read_json(atomic_dir / "manifest.json")
    audited = {item["ligand_uid"]: item for item in atomic_manifest["items"]}
    if set(audited) != set(entities["ligand_uid"]):
        raise ValueError("Uni-Mol2 atomic prior coverage is incomplete")
    output_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for row in entities.itertuples(index=False):
        path = atomic_dir / f"{row.ligand_uid}.npz"
        if sha256_file(path) != audited[row.ligand_uid]["file_sha256"]:
            raise ValueError(f"Uni-Mol2 cache hash differs: {row.ligand_uid}")
        with np.load(path, allow_pickle=False) as arrays:
            prior = arrays["atomic_reprs"].copy()
            atomic_numbers = arrays["atomic_numbers"].copy()
        zero_prior = row.parse_status != "sanitized"
        mol = Chem.MolFromSmiles(
            row.raw_smiles if zero_prior else row.canonical_smiles,
            sanitize=not zero_prior,
        )
        if mol is not None and zero_prior:
            mol.UpdatePropertyCache(strict=False)
        if mol is None or not np.array_equal(
            atomic_numbers, [atom.GetAtomicNum() for atom in mol.GetAtoms()]
        ):
            raise ValueError(f"Molecule graph atom order differs: {row.ligand_uid}")
        edges, features = [], []
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            encoded = _bond_features(bond)
            edges.extend(((i, j), (j, i)))
            features.extend((encoded, encoded))
        graph_path = output_dir / f"{row.ligand_uid}.npz"
        np.savez_compressed(
            graph_path,
            atomic_reprs=prior,
            atom_features=_atom_features(mol),
            edge_index=np.asarray(edges, dtype=np.int64).T.reshape(2, -1),
            bond_features=np.asarray(features, dtype=np.float32).reshape(-1, 8),
        )
        items.append(
            {
                "ligand_uid": row.ligand_uid,
                "atom_count": mol.GetNumAtoms(),
                "representation_status": audited[row.ligand_uid].get(
                    "representation_status", "unimol2"
                ),
                "graph_sha256": sha256_file(graph_path),
            }
        )
    manifest = {"atomic_manifest_sha256": sha256_file(atomic_dir / "manifest.json"), "items": items}
    write_json(output_dir / "manifest.json", manifest)
    return manifest
