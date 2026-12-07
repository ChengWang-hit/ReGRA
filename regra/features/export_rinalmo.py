from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from ..utils.io import sha256_file, write_json
from ..utils.paths import PREPARED_DIR, RINALMO_DIR


def export_rinalmo(
    source_dir: Path,
    checkpoint: Path,
    device_name: str,
    prepared_dir: Path,
    entities_path: Path,
    output_dir: Path,
) -> dict:
    source_dir = source_dir.resolve()
    checkpoint = checkpoint.resolve()
    if not (source_dir / "rinalmo/model/model.py").is_file() or not checkpoint.is_file():
        raise FileNotFoundError("A RiNALMo source checkout and pretrained giga checkpoint are required")
    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The official RiNALMo flash-attention model requires an available CUDA device")

    sys.path.insert(0, str(source_dir))
    from rinalmo.config import model_config
    from rinalmo.data.alphabet import Alphabet
    from rinalmo.model.model import RiNALMo

    config = model_config("giga")
    alphabet = Alphabet(**config["alphabet"])
    model = RiNALMo(config)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    model = model.to(device).eval()

    entities = json.loads(entities_path.read_text())
    if not entities:
        raise ValueError("Prepared RNA table has no RNA contents")
    output_dir.mkdir(parents=True, exist_ok=True)
    exported = []
    for row in entities:
        uid, sequence = row["rna_uid"], row["normalized_sequence"]
        if len(sequence) != row["length"] or set(sequence) - set("ACGUN"):
            raise ValueError(f"Invalid or misaligned RNA sequence: {uid}")
        token_ids = alphabet.encode(sequence)
        if (
            len(token_ids) != len(sequence) + 2
            or token_ids[0] != alphabet.cls_idx
            or token_ids[-1] != alphabet.eos_idx
            or alphabet.unk_idx in token_ids
        ):
            raise ValueError(f"RiNALMo token alignment failed: {uid}")
        tokens = torch.tensor([token_ids], dtype=torch.int64, device=device)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            representation = model(tokens)["representation"][0].float().cpu().numpy()
        if representation.shape != (len(sequence) + 2, 1280) or not np.isfinite(
            representation
        ).all():
            raise ValueError(f"Invalid RiNALMo representation: {uid}")
        path = output_dir / f"{uid}.npz"
        np.savez_compressed(
            path,
            sequence=np.asarray(sequence),
            node_embedding=representation[1:-1],
            cls_embedding=representation[0],
        )
        exported.append(
            {"rna_uid": uid, "length": len(sequence), "file_sha256": sha256_file(path)}
        )
        print(f"RiNALMo audit {len(exported)}/{len(entities)} length={len(sequence)}", flush=True)

    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=source_dir, text=True, capture_output=True, check=True
    ).stdout.strip()
    manifest = {
        "model": "giga-v1",
        "source_commit": revision,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": sha256_file(checkpoint),
        "prepared_rna_sha256": sha256_file(prepared_dir / "rna_entities.parquet"),
        "node_dim": 1280,
        "cls_dim": 1280,
        "autocast": "float16",
        "items": exported,
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepared-dir", type=Path, default=PREPARED_DIR)
    parser.add_argument("--entities", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=RINALMO_DIR)
    args = parser.parse_args()
    result = export_rinalmo(
        args.source_dir, args.checkpoint, args.device, args.prepared_dir, args.entities, args.output_dir
    )
    print(f"Exported {len(result['items'])} aligned RNA representations")
