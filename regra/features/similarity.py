from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from ..utils.io import sha256_file, write_json
from ..utils.paths import PREPARED_DIR, RSIM_BB_FEATURE_DIR, RSIM_BB_PREPARED_DIR, SIMILARITY_DIR


def _rna_aligner(allow_ambiguous: bool = False) -> PairwiseAligner:
    aligner = PairwiseAligner()
    aligner.mode = "local"
    if allow_ambiguous:
        alphabet = "ACGUN"
        matrix = substitution_matrices.Array(alphabet=alphabet, dims=2)
        for left in alphabet:
            for right in alphabet:
                matrix[left, right] = 0 if "N" in (left, right) else 2 if left == right else -1
        aligner.substitution_matrix = matrix
    else:
        aligner.match_score = 2
        aligner.mismatch_score = -1
    aligner.open_gap_score = -2
    aligner.extend_gap_score = -0.5
    return aligner


def _calculate(
    kind: str, values: list[str], allow_ambiguous: bool = False
) -> tuple[np.ndarray, dict]:
    unique = list(dict.fromkeys(values))
    if kind == "rna":
        allowed = "ACGUN" if allow_ambiguous else "ACGU"
        if any(set(value) - set(allowed) for value in unique):
            raise ValueError("RNA similarity v0 does not define ambiguous-base scoring")
        aligner = _rna_aligner(allow_ambiguous)
        self_scores = {v: aligner.score(v, v) for v in unique}

        def score(a: str, b: str) -> float:
            return float(aligner.score(a, b) / np.sqrt(self_scores[a] * self_scores[b]))

        method = {
            "name": "normalized_smith_waterman",
            "match": 2,
            "mismatch": -1,
            "gap_open": -2,
            "gap_extend": -0.5,
            **({"ambiguous_N": "zero_substitution"} if allow_ambiguous else {}),
        }
    elif kind == "ligand":
        generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=2048, includeChirality=True
        )
        fingerprints = {}
        for smiles in unique:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"Fingerprint requires sanitized SMILES: {smiles}")
            fingerprints[smiles] = generator.GetFingerprint(mol)

        def score(a: str, b: str) -> float:
            return float(DataStructs.TanimotoSimilarity(fingerprints[a], fingerprints[b]))

        method = {
            "name": "morgan_tanimoto",
            "radius": 2,
            "bits": 2048,
            "include_chirality": True,
            "rdkit": rdBase.rdkitVersion,
        }
    else:
        raise ValueError(f"Unknown similarity kind: {kind}")

    lookup = {}
    for i, a in enumerate(unique):
        for b in unique[i:]:
            result = float(np.clip(score(a, b), 0, 1))
            lookup[a, b] = result
            lookup[b, a] = result
    matrix = np.asarray([[lookup[a, b] for b in values] for a in values], dtype=np.float32)
    return matrix, method


def precompute_similarity(
    prepared_dir: Path = PREPARED_DIR, output_dir: Path = SIMILARITY_DIR
) -> dict:
    sources = {
        "rna": ("rna_entities.parquet", "rna_entity_id", "normalized_sequence"),
        "ligand": ("ligand_entities.parquet", "ligand_entity_id", "canonical_smiles"),
    }
    outputs = {}
    for kind, (filename, id_field, content_field) in sources.items():
        entities = pd.read_parquet(prepared_dir / filename)
        train = entities.loc[entities["split"] == "train"]
        query = entities.loc[entities["split"] == "test"]
        if entities[content_field].isna().any():
            raise ValueError(f"Missing canonical content for {kind} similarity")
        train_ids = train[id_field].tolist()
        query_ids = query[id_field].tolist()
        values = train[content_field].tolist() + query[content_field].tolist()
        full, method = _calculate(kind, values)
        n_train = len(train_ids)
        path = output_dir / kind
        path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path / "scores.npz",
            train_train=full[:n_train, :n_train],
            query_train=full[n_train:, :n_train],
        )
        manifest = {
            "kind": kind,
            "method": method,
            "threshold": 0.0,
            "top_k": 5,
            "train_entity_ids": train_ids,
            "query_entity_ids": query_ids,
            "entity_file_sha256": sha256_file(prepared_dir / filename),
            "scores_sha256": sha256_file(path / "scores.npz"),
            "shape_train_train": [n_train, n_train],
            "shape_query_train": [len(query_ids), n_train],
        }
        write_json(path / "manifest.json", manifest)
        outputs[kind] = manifest
    return outputs


def precompute_similarity_all(
    prepared_dir: Path = RSIM_BB_PREPARED_DIR,
    output_dir: Path = RSIM_BB_FEATURE_DIR / "similarity",
) -> dict:
    sources = {
        "rna": ("rna_entities.parquet", "rna_entity_id", "normalized_sequence"),
        "ligand": ("ligand_entities.parquet", "ligand_entity_id", "canonical_smiles"),
    }
    outputs = {}
    for kind, (filename, id_field, content_field) in sources.items():
        entities = pd.read_parquet(prepared_dir / filename)
        ids = entities[id_field].tolist()
        if kind == "ligand":
            # Invalid source SMILES retain the same identity string used for their graph.
            values = entities[content_field].fillna(entities["raw_smiles"]).tolist()
            invalid = entities["parse_status"] != "sanitized"
            if invalid.any():
                valid_values = entities.loc[~invalid, content_field].tolist()
                valid_matrix, method = _calculate(kind, valid_values)
                matrix = np.zeros((len(ids), len(ids)), dtype=np.float32)
                valid_indices = np.flatnonzero(~invalid.to_numpy())
                matrix[np.ix_(valid_indices, valid_indices)] = valid_matrix
                invalid_indices = np.flatnonzero(invalid.to_numpy())
                for left in invalid_indices:
                    for right in invalid_indices:
                        if values[left] == values[right]:
                            matrix[left, right] = 1.0
                np.fill_diagonal(matrix, 1.0)
                method["invalid_smiles"] = "identity_only_otherwise_zero"
            else:
                matrix, method = _calculate(kind, values)
        else:
            values = entities[content_field].tolist()
            matrix, method = _calculate(kind, values, allow_ambiguous=True)
        path = output_dir / kind
        path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path / "scores.npz", all_all=matrix)
        manifest = {
            "kind": kind,
            "method": method,
            "entity_ids": ids,
            "entity_file_sha256": sha256_file(prepared_dir / filename),
            "scores_sha256": sha256_file(path / "scores.npz"),
            "shape": list(matrix.shape),
        }
        write_json(path / "manifest.json", manifest)
        outputs[kind] = manifest
    return outputs
