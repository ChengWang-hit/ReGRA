"""Generate new split manifests and entity tables from the original benchmark CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer

from .raw_data import normalize_rna, parse_molecule, prepare_tar
from .utils.config import SUBTYPES
from .utils.io import read_json, sha256_text, write_json
from .utils.paths import CONFIG_DIR, PROJECT_ROOT, RAW_DIR


def rsim_table(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    raw["entry_id"] = "rsim:" + raw.Entry_ID
    raw["pKd"] = pd.to_numeric(raw.pKd)
    return raw


def rsim_entities(raw: pd.DataFrame):
    rna = raw[["Target_RNA_ID", "Target_RNA_sequence"]].drop_duplicates("Target_RNA_ID").rename(
        columns={"Target_RNA_ID": "original_rna_id", "Target_RNA_sequence": "raw_sequence"}
    )
    rna["rna_entity_id"] = "rna:" + rna.original_rna_id
    rna["normalized_sequence"] = rna.raw_sequence.map(normalize_rna)
    rna["length"] = rna.normalized_sequence.str.len()
    rna["rna_uid"] = rna.normalized_sequence.map(sha256_text)

    corrections = read_json(CONFIG_DIR / "rsim_smiles_corrections.json")
    ligands = []
    for row in raw.drop_duplicates("Molecule_ID").itertuples(index=False):
        smiles = corrections.get(row.Molecule_ID, row.SMILES)
        ligands.append({
            "ligand_entity_id": f"ligand:{row.Molecule_ID}",
            "raw_smiles": row.SMILES,
            **parse_molecule(smiles),
        })
    ligand = pd.DataFrame(ligands)
    records = raw[["entry_id", "pKd"]].copy()
    records["rna_entity_id"] = "rna:" + raw.Target_RNA_ID
    records["ligand_entity_id"] = "ligand:" + raw.Molecule_ID
    records["rna_uid"] = records.rna_entity_id.map(rna.set_index("rna_entity_id").rna_uid)
    records["ligand_uid"] = records.ligand_entity_id.map(
        ligand.set_index("ligand_entity_id").ligand_uid
    )
    return records, rna, ligand


def stratified_folds(records: pd.DataFrame, folds: int, seed: int):
    labels = records.pKd.to_numpy()[:, None]
    strata = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="uniform").fit_transform(labels)
    return StratifiedKFold(folds, shuffle=True, random_state=seed).split(records, strata.ravel())


def group_assignments(records: pd.DataFrame, groups: pd.Series, seed: int) -> np.ndarray:
    assignment = np.empty(len(records), dtype=int)
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (_, test_rows) in enumerate(splitter.split(records, groups=groups)):
        assignment[test_rows] = fold
    return assignment


def cold_folds(records: pd.DataFrame, group: str, seed: int):
    if group == "BR":
        assignment = group_assignments(records, records.rna_uid, seed)
    elif group == "BL":
        assignment = group_assignments(records, records.ligand_uid, seed)
    else:
        rng = np.random.default_rng(seed)
        rna = group_assignments(records, records.rna_uid, seed)
        for _ in range(32):
            ligand_seed = int(rng.integers(2**31))
            ligand = group_assignments(records, records.ligand_uid, ligand_seed)
            diagonal = rna == ligand
            folds = [
                (
                    np.flatnonzero(diagonal & (rna != fold)),
                    np.flatnonzero(diagonal & (rna == fold)),
                )
                for fold in range(5)
            ]
            if all(len(train) > 0 and len(test) > 0 for train, test in folds):
                return iter(folds)
        raise RuntimeError("Could not form five non-empty double cold-start folds")
    return (
        (np.flatnonzero(assignment != fold), np.flatnonzero(assignment == fold))
        for fold in range(5)
    )


def manifests(records: pd.DataFrame, assignments):
    return [
        {"fold": fold, "train_entry_ids": records.entry_id.iloc[train].tolist(),
         "test_entry_ids": records.entry_id.iloc[test].tolist()}
        for fold, (train, test) in enumerate(assignments, start=1)
    ]


def generate_splits(raw: Path, output: Path, seed: int) -> None:
    output.mkdir(parents=True, exist_ok=False)
    rsim = raw / "R-SIM"
    records, rna, ligand = rsim_entities(rsim_table(rsim / "All_sf_dataset_v1.csv"))
    for group in ("CV", "BR", "BL", "BB"):
        directory = output / f"rsim_{group.lower()}"
        directory.mkdir()
        folds = stratified_folds(records, 5, seed) if group == "CV" else cold_folds(
            records, group, seed
        )
        write_json(directory / "split_manifest.json",
                   {"protocol": group, "folds": manifests(records, folds)})
        for name, table in (("affinity_records", records), ("rna_entities", rna),
                            ("ligand_entities", ligand)):
            table.to_parquet(directory / f"{name}.parquet", index=False)
    subtypes = {}
    for subtype in SUBTYPES:
        table = rsim_table(rsim / f"{subtype}_dataset_v1.csv")
        subtypes[subtype] = manifests(table, stratified_folds(table, 10, seed))
    write_json(output / "subtypes.json", subtypes)
    prepare_tar(raw / "TAR", output / "tar")
    print(f"Generated CV, BR, BL, BB, six RNA subtypes and TAR under {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "data" / "generated_splits")
    parser.add_argument("--seed", type=int, default=2)
    args = parser.parse_args()
    generate_splits(args.raw, args.output, args.seed)


if __name__ == "__main__":
    main()
