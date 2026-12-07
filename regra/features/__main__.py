"""Build structures, molecular representations, graphs, and similarities from split data."""

from __future__ import annotations

import argparse
import fcntl
import subprocess
from pathlib import Path

import pandas as pd
import torch

from .molecule import build_molecule_graphs, export_unimol2
from .predict_contrafold import predict_all
from .rna_graph import build_rna_graphs
from .similarity import precompute_similarity, precompute_similarity_all
from ..utils.io import read_json, sha256_file, write_json
from ..utils.paths import FEATURE_DIR, PROJECT_ROOT, SPLIT_DIR, TOOLS_DIR, WEIGHT_DIR

FAMILIES = {"rsim_bl": "rsim_bl", "rsim_bb": "rsim_bb", "tar_v2": "tar"}


def build(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Feature generation requires CUDA. See the README environment setup.")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    checks = {
        "CONTRAfold": args.contrafold,
        "bpRNA": args.bprna,
        "RiNALMo Python": args.rinalmo_python,
        "RiNALMo source": args.rinalmo_source / "rinalmo" / "model" / "model.py",
        "RiNALMo weights": args.rinalmo_weights,
        "Uni-Mol2 weights": args.unimol2_weights_dir / "modelzoo" / "84M" / "checkpoint.pt",
    }
    for name, path in checks.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name}: {path}. Run scripts/setup_feature_tools.sh first.")
    subprocess.run(["perl", "-MGraph", "-MHeap", "-MSet::Object", "-e", "1"], check=True)
    subprocess.run([str(args.contrafold.resolve()), "predict", "--version"], check=True)
    subprocess.run([
        str(args.rinalmo_python.absolute()), "-c",
        "import torch, flash_attn; assert torch.cuda.is_available(), 'No CUDA for RiNALMo'",
    ], check=True)
    output = args.output.resolve()
    families = list(dict.fromkeys(args.dataset or FAMILIES))
    for family in families:
        if not (args.splits / FAMILIES[family] / "affinity_records.parquet").is_file():
            raise FileNotFoundError(f"No prepared dataset for {family} in {args.splits}")
    output.mkdir(parents=True, exist_ok=True)
    for family in families:
        prepared = (args.splits / FAMILIES[family]).resolve()
        with (output / f".{family}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (output / family).exists():
                print(f"Already built: {output / family}", flush=True)
                continue
            print(f"Building {family} from {prepared}", flush=True)
            staging = output / f".{family}.building"
            staging.mkdir(exist_ok=True)
            reuse = output / "rsim_bl" / "contrafold"
            manifest = reuse / "manifest.json"
            same_binary = (
                manifest.is_file()
                and read_json(manifest)["binary_sha256"] == sha256_file(args.contrafold)
            )
            predict_all(prepared, staging / "contrafold", args.contrafold, reuse if same_binary else None)
            entities = pd.read_parquet(
                prepared / "rna_entities.parquet", columns=["rna_uid", "normalized_sequence", "length"]
            ).drop_duplicates("rna_uid").sort_values(["length", "rna_uid"], kind="stable")
            entities_path = staging / "rna_entities.json"
            write_json(entities_path, entities.to_dict(orient="records"))
            subprocess.run([
                str(args.rinalmo_python.absolute()), "-m", "regra.features.export_rinalmo",
                "--source-dir", str(args.rinalmo_source.resolve()),
                "--checkpoint", str(args.rinalmo_weights.resolve()),
                "--prepared-dir", str(prepared), "--entities", str(entities_path),
                "--output-dir", str(staging / "rinalmo_giga"),
            ], cwd=PROJECT_ROOT, check=True)
            entities_path.unlink()
            build_rna_graphs(
                prepared, staging / "contrafold", staging / "rinalmo_giga",
                staging / "rna_graph", args.bprna.resolve(), deterministic_extended_bprna=True,
            )
            export_unimol2(
                prepared, staging / "unimol2_atoms", staging / "unimol2_cls",
                args.unimol2_weights_dir.resolve(),
            )
            build_molecule_graphs(
                prepared_dir=prepared, atomic_dir=staging / "unimol2_atoms",
                output_dir=staging / "molecule_graph",
            )
            similarity = precompute_similarity if family == "tar_v2" else precompute_similarity_all
            similarity(prepared, staging / "similarity")
            staging.rename(output / family)
        print(f"Ready: {output / family}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=SPLIT_DIR)
    parser.add_argument("--output", type=Path, default=FEATURE_DIR)
    parser.add_argument("--dataset", choices=FAMILIES, action="append")
    parser.add_argument("--contrafold", type=Path, default=TOOLS_DIR / "bin" / "contrafold")
    parser.add_argument("--bprna", type=Path, default=TOOLS_DIR / "bpRNA.pl")
    parser.add_argument("--rinalmo-python", type=Path, default=TOOLS_DIR / "rinalmo-env/bin/python")
    parser.add_argument("--rinalmo-source", type=Path, default=TOOLS_DIR / "RiNALMo")
    parser.add_argument("--rinalmo-weights", type=Path,
                        default=TOOLS_DIR / "pretrained/rinalmo_giga_pretrained.pt")
    parser.add_argument("--unimol2-weights-dir", type=Path, default=WEIGHT_DIR)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
