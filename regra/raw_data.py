"""Normalize raw benchmark records for optional split generation."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from rdkit import Chem

from .utils.io import sha256_text, write_json
from .utils.paths import TAR_TEST_RNA


def normalize_rna(raw: str) -> str:
    sequence = "".join(raw.upper().split()).replace("-", "").replace("T", "U")
    sequence = sequence.replace("X", "N").replace("Y", "N")
    invalid = set(sequence) - set("ACGUN")
    if not sequence or invalid:
        raise ValueError(f"Invalid RNA sequence: {sorted(invalid)}")
    return sequence

def parse_molecule(smiles: str) -> dict[str, str | int | None]:
    mol = Chem.MolFromSmiles(smiles)
    status = "sanitized"
    if mol is None:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            raise ValueError(f"SMILES cannot be parsed: {smiles}")
        mol.UpdatePropertyCache(strict=False)
        status = "unsanitized_fallback"
    canonical = (
        Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if status == "sanitized"
        else None
    )
    identity = canonical if canonical is not None else "".join(smiles.split())
    return {
        "ligand_uid": sha256_text(identity),
        "canonical_smiles": canonical,
        "parse_status": status,
        "inchi_key": Chem.MolToInchiKey(mol) if status == "sanitized" else None,
        "atom_count": mol.GetNumAtoms(),
    }

def _add_entity(entities: dict, key: str, value: dict, uid_field: str) -> None:
    if key in entities:
        if entities[key][uid_field] != value[uid_field]:
            raise ValueError(f"One entity ID maps to multiple contents: {key}")
        entities[key]["source_entry_count"] += 1
    else:
        entities[key] = {**value, "source_entry_count": 1}

def prepare_tar(raw_dir: Path, output_dir: Path) -> dict:
    train_source = raw_dir / "Viral_RNA_independent_dataset_v1.csv"
    test_source = raw_dir / "independent_data.csv"
    train = pd.read_csv(train_source, sep="\t", dtype=str, keep_default_na=False)
    test = pd.read_csv(test_source, sep=",", dtype=str, keep_default_na=False)
    if len(train) != 141 or len(test) != 48:
        raise ValueError(f"Expected TAR 141/48, found {len(train)}/{len(test)}")
    required_train = {
        "Entry_ID",
        "SMILES",
        "Target_RNA_sequence",
        "Molecule_ID",
        "Target_RNA_ID",
        "pKd",
    }
    required_test = {"Name", "SMILES", "KD"}
    if not required_train <= set(train.columns) or not required_test <= set(test.columns):
        raise ValueError("Required TAR source columns are missing")

    rna_entities: dict[str, dict] = {}
    ligand_entities: dict[str, dict] = {}
    records: list[dict] = []
    seen_entries: set[str] = set()

    for index, row in train.iterrows():
        sequence = normalize_rna(row["Target_RNA_sequence"])
        rna_id = f"rna:{row['Target_RNA_ID']}"
        ligand_id = f"ligand:{row['Molecule_ID']}"
        rna_uid = sha256_text(sequence)
        molecule = parse_molecule(row["SMILES"])
        entry_id = f"train:{row['Entry_ID']}"
        if entry_id in seen_entries:
            raise ValueError(f"Duplicate training entry ID: {entry_id}")
        seen_entries.add(entry_id)
        _add_entity(
            rna_entities,
            rna_id,
            {
                "rna_entity_id": rna_id,
                "rna_uid": rna_uid,
                "original_rna_id": row["Target_RNA_ID"],
                "raw_sequence": row["Target_RNA_sequence"],
                "normalized_sequence": sequence,
                "length": len(sequence),
                "subtype": "viral_rna",
                "contains_ambiguous_base": "N" in sequence,
                "split": "train",
            },
            "rna_uid",
        )
        _add_entity(
            ligand_entities,
            ligand_id,
            {
                "ligand_entity_id": ligand_id,
                "original_molecule_id": row["Molecule_ID"],
                "raw_smiles": row["SMILES"],
                "split": "train",
                **molecule,
            },
            "ligand_uid",
        )
        pkd = float(row["pKd"])
        if not math.isfinite(pkd):
            raise ValueError(f"Invalid training pKd at row {index}")
        records.append(
            {
                "entry_id": entry_id,
                "split": "train",
                "rna_entity_id": rna_id,
                "ligand_entity_id": ligand_id,
                "rna_uid": rna_uid,
                "ligand_uid": molecule["ligand_uid"],
                "KD_raw": None,
                "pKd_raw": row["pKd"],
                "pKd": pkd,
                "subtype": "viral_rna",
                "original_rna_id": row["Target_RNA_ID"],
                "original_molecule_id": row["Molecule_ID"],
                "source_file": train_source.name,
                "source_row": int(index),
            }
        )

    test_sequence = normalize_rna(TAR_TEST_RNA)
    rna_id = "rna:tar_test_rna"
    test_rna_uid = sha256_text(test_sequence)
    for index, row in test.iterrows():
        molecule = parse_molecule(row["SMILES"])
        ligand_id = f"ligand:tar_test:{index:03d}:{sha256_text(row['SMILES'])[:8]}"
        _add_entity(
            rna_entities,
            rna_id,
            {
                "rna_entity_id": rna_id,
                "rna_uid": test_rna_uid,
                "original_rna_id": None,
                "raw_sequence": TAR_TEST_RNA,
                "normalized_sequence": test_sequence,
                "length": len(test_sequence),
                "subtype": "TAR",
                "contains_ambiguous_base": False,
                "split": "test",
            },
            "rna_uid",
        )
        _add_entity(
            ligand_entities,
            ligand_id,
            {
                "ligand_entity_id": ligand_id,
                "original_molecule_id": row["Name"],
                "raw_smiles": row["SMILES"],
                "split": "test",
                **molecule,
            },
            "ligand_uid",
        )
        kd = float(row["KD"])
        if not math.isfinite(kd) or kd <= 0:
            raise ValueError(f"Invalid test KD at row {index}: {row['KD']}")
        records.append(
            {
                "entry_id": f"test:{index:03d}",
                "split": "test",
                "rna_entity_id": rna_id,
                "ligand_entity_id": ligand_id,
                "rna_uid": test_rna_uid,
                "ligand_uid": molecule["ligand_uid"],
                "KD_raw": row["KD"],
                "pKd_raw": None,
                "pKd": -math.log10(kd),
                "subtype": "TAR",
                "original_rna_id": None,
                "original_molecule_id": row["Name"],
                "source_file": test_source.name,
                "source_row": int(index),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(records).to_parquet(
        output_dir / "affinity_records.parquet", index=False
    )
    pd.DataFrame.from_records(list(rna_entities.values())).to_parquet(
        output_dir / "rna_entities.parquet", index=False
    )
    pd.DataFrame.from_records(list(ligand_entities.values())).to_parquet(
        output_dir / "ligand_entities.parquet", index=False
    )
    manifest = {
        "protocol": "tar_141_48",
        "train_entry_ids": [r["entry_id"] for r in records if r["split"] == "train"],
        "test_entry_ids": [r["entry_id"] for r in records if r["split"] == "test"],
    }
    write_json(output_dir / "split_manifest.json", manifest)
    return manifest
