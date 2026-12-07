"""Predict full-length RNA structures with the pinned CONTRAfold binary."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from ..utils.io import sha256_file, write_json


def _parse_bpseq(path: Path, sequence: str) -> np.ndarray:
    rows = [line.split() for line in path.read_text(encoding="ascii").splitlines() if line.strip()]
    if len(rows) != len(sequence):
        raise ValueError(f"CONTRAfold length mismatch: {path}")
    partner = np.zeros(len(sequence), dtype=np.int32)
    for position, (index, base, paired) in enumerate(rows):
        if int(index) != position + 1 or base.upper().replace("T", "U") != sequence[position]:
            raise ValueError(f"CONTRAfold sequence mismatch: {path}:{position + 1}")
        partner[position] = int(paired)
    if np.any(partner < 0) or np.any(partner > len(sequence)):
        raise ValueError(f"CONTRAfold pair index out of range: {path}")
    for position, paired in enumerate(partner):
        if paired and (paired == position + 1 or partner[paired - 1] != position + 1):
            raise ValueError(f"CONTRAfold asymmetric pair: {path}:{position + 1}")
    pairs = np.asarray(
        [(i, int(j) - 1) for i, j in enumerate(partner) if j > i + 1], dtype=np.int32
    ).reshape(-1, 2)
    if len(pairs) > 1 and np.any(
        (pairs[:, None, 0] < pairs[None, :, 0])
        & (pairs[None, :, 0] < pairs[:, None, 1])
        & (pairs[:, None, 1] < pairs[None, :, 1])
    ):
        raise ValueError(f"CONTRAfold unexpectedly produced crossing pairs: {path}")
    return pairs


def predict_all(
    prepared_dir: Path, output_dir: Path, binary: Path, reuse_dir: Path | None = None
) -> dict:
    binary = binary.resolve()
    if not binary.is_file():
        raise FileNotFoundError(binary)
    version_result = subprocess.run(
        [str(binary), "predict", "--version"], text=True, capture_output=True, check=True
    )
    version = (version_result.stdout or version_result.stderr).splitlines()[0]
    entities = (
        pd.read_parquet(prepared_dir / "rna_entities.parquet")
        .drop_duplicates("rna_uid")
        .sort_values(["length", "rna_uid"], kind="stable")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for row in entities.itertuples(index=False):
        uid, sequence = row.rna_uid, row.normalized_sequence
        bpseq = output_dir / f"{uid}.bpseq"
        cached = False
        if not bpseq.is_file() and reuse_dir is not None:
            source = reuse_dir / bpseq.name
            if source.is_file():
                _parse_bpseq(source, sequence)
                bpseq.write_bytes(source.read_bytes())
        if bpseq.is_file():
            try:
                pairs = _parse_bpseq(bpseq, sequence)
                cached = True
            except (ValueError, OSError):
                pass
        if not cached:
            with tempfile.TemporaryDirectory(prefix="regra_contrafold_") as tmp:
                fasta = Path(tmp) / "query.fa"
                predicted = Path(tmp) / "query.bpseq"
                fasta.write_text(f">{uid}\n{sequence}\n", encoding="ascii")
                result = subprocess.run(
                    [str(binary), "predict", "--bpseq", str(predicted), str(fasta)],
                    text=True,
                    capture_output=True,
                    check=False,
                )
                if result.returncode or not predicted.is_file():
                    raise RuntimeError(
                        f"CONTRAfold failed for {uid} ({len(sequence)} nt): {result.stderr.strip()}"
                    )
                pairs = _parse_bpseq(predicted, sequence)
                bpseq.write_bytes(predicted.read_bytes())
        items.append(
            {
                "rna_uid": uid,
                "length": len(sequence),
                "pairs": len(pairs),
                "bpseq_sha256": sha256_file(bpseq),
            }
        )
        print(
            f"CONTRAfold {len(items)}/{len(entities)} length={len(sequence)}"
            f" pairs={len(pairs)} cached={cached}",
            flush=True,
        )
    manifest = {
        "predictor": "CONTRAfold",
        "package": "bioconda::contrafold=2.02=h9948957_4",
        "binary_sha256": sha256_file(binary),
        "reported_version": version,
        "command": "contrafold predict --bpseq OUTFILE INFILE",
        "options": "defaults (posterior decoding, gamma=6, canonical pairs)",
        "prepared_rna_sha256": sha256_file(prepared_dir / "rna_entities.parquet"),
        "items": items,
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest
