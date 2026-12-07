from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.io import read_json, sha256_file, write_json
from ..utils.paths import PREPARED_DIR, RINALMO_DIR, RNA_GRAPH_DIR, TOOLS_DIR
from .bprna_deterministic import ANNOTATOR_VERSION, annotate, patched_source
from .predict_contrafold import _parse_bpseq

DEFAULT_BPRNA = TOOLS_DIR / "bpRNA.pl"
CONTRAFOLD_DIR = RNA_GRAPH_DIR.parent / "contrafold"
DEFAULT_OUTPUT_DIR = RNA_GRAPH_DIR
BASES = "ACGUN"
CONTEXTS = "SHIBMXE"
UNKNOWN_CONTEXT = "?"
PAIR_TYPES = ("AU", "UA", "GC", "CG", "GU", "UG", "other", "not_applicable")
EDGE_ROLES = ("stem_backbone", "loop_backbone", "stem_loop_junction", "base_pair")
EXCESS_PSEUDOKNOT_ERROR = "too many (n>29) PKs to represent in dotbracket"


def _annotation_text(
    text: str, sequence: str, source: str
) -> tuple[str, np.ndarray, np.ndarray]:
    lines = text.splitlines()
    body = [line for line in lines if line and not line.startswith("#")]
    if len(body) < 4 or body[0] != sequence:
        raise ValueError(f"bpRNA annotation sequence mismatch: {source}")
    context, pseudoknot = body[2], body[3]
    if len(context) != len(sequence) or len(pseudoknot) != len(sequence):
        raise ValueError(f"bpRNA annotation length mismatch: {source}")
    if set(context) - set(CONTEXTS) or set(pseudoknot) - set("NK"):
        raise ValueError(f"Unexpected bpRNA labels: {source}")
    stem_id = np.full(len(sequence), -1, dtype=np.int16)
    for line in body[4:]:
        match = re.match(r'^S(\d+) (\d+)\.\.(\d+) "[^"]*" (\d+)\.\.(\d+)', line)
        if match:
            number, a, b, c, d = map(int, match.groups())
            stem_id[a - 1 : b] = number
            stem_id[c - 1 : d] = number
    return context, np.fromiter((char == "K" for char in pseudoknot), dtype=np.int8), stem_id


def _annotation(path: Path, sequence: str) -> tuple[str, np.ndarray, np.ndarray]:
    return _annotation_text(path.read_text(encoding="utf-8"), sequence, str(path))


def _deterministic_annotation(
    bpseq: Path, sequence: str, source: str, source_sha256: str
) -> tuple[str, np.ndarray, np.ndarray, int, Path]:
    annotation_path = bpseq.with_suffix(".annotation.npz")
    marker_path = bpseq.with_suffix(".annotation.json")
    bpseq_sha256 = sha256_file(bpseq)
    if annotation_path.is_file() and marker_path.is_file():
        marker = read_json(marker_path)
        if (
            marker.get("bpseq_sha256") == bpseq_sha256
            and marker.get("annotator_version") == ANNOTATOR_VERSION
            and marker.get("patched_source_sha256") == source_sha256
            and marker.get("annotation_sha256") == sha256_file(annotation_path)
        ):
            with np.load(annotation_path, allow_pickle=False) as data:
                context = str(data["context"])
                pseudoknot = data["pseudoknot"]
                stem_id = data["stem_id"]
            if (
                len(context) == len(sequence)
                and pseudoknot.shape == (len(sequence),)
                and stem_id.shape == (len(sequence),)
                and not set(context) - set(CONTEXTS)
            ):
                return context, pseudoknot, stem_id, int(marker["page_count"]), annotation_path
    annotation_text, page_count = annotate(bpseq, source)
    context, pseudoknot, stem_id = _annotation_text(annotation_text, sequence, bpseq.name)
    np.savez_compressed(
        annotation_path,
        context=np.asarray(context),
        pseudoknot=pseudoknot,
        stem_id=stem_id,
    )
    write_json(
        marker_path,
        {
            "bpseq_sha256": bpseq_sha256,
            "annotator_version": ANNOTATOR_VERSION,
            "patched_source_sha256": source_sha256,
            "annotation_sha256": sha256_file(annotation_path),
            "page_count": page_count,
            "dot_bracket_exported": False,
        },
    )
    return context, pseudoknot, stem_id, page_count, annotation_path


def _graph(
    sequence: str,
    embedding: np.ndarray,
    pairs: np.ndarray,
    context: str,
    pseudoknot: np.ndarray,
    stem_id: np.ndarray,
) -> dict[str, np.ndarray]:
    length = len(sequence)
    if embedding.ndim != 2 or embedding.shape[0] != length or not np.isfinite(embedding).all():
        raise ValueError("RNA node prior is not aligned with the sequence")
    partner = np.full(length, -1, dtype=np.int32)
    edges = []
    roles = []
    directions = []
    pair_types = []
    edge_pk = []
    for i, j in pairs:
        i, j = int(i), int(j)
        if not (0 <= i < j < length) or partner[i] >= 0 or partner[j] >= 0:
            raise ValueError("Invalid or conflicting decoded pair")
        partner[i], partner[j] = j, i

    def add(i: int, j: int, role: int, direction: int, pair_type: int) -> None:
        edges.append((i, j))
        roles.append(role)
        directions.append(direction)
        pair_types.append(pair_type)
        edge_pk.append(int(pseudoknot[i] or pseudoknot[j]))

    for i in range(length - 1):
        j = i + 1
        if context[i] == context[j] == "S" and stem_id[i] >= 0 and stem_id[i] == stem_id[j]:
            role = 0
        elif context[i] != "S" and context[j] != "S":
            role = 1
        else:
            role = 2
        add(i, j, role, 0, 7)
        add(j, i, role, 1, 7)
    for i, j in pairs:
        pair_type = sequence[i] + sequence[j]
        add(int(i), int(j), 3, 2, PAIR_TYPES.index(pair_type) if pair_type in PAIR_TYPES else 6)
        pair_type = sequence[j] + sequence[i]
        add(int(j), int(i), 3, 2, PAIR_TYPES.index(pair_type) if pair_type in PAIR_TYPES else 6)
    return {
        "node_embedding": embedding.astype(np.float32),
        "base": np.asarray([BASES.index(char) for char in sequence], dtype=np.int64),
        "position": np.arange(length, dtype=np.int64),
        "position_fraction": np.linspace(0, 1, length, dtype=np.float32),
        "context": np.asarray(
            [-1 if char == UNKNOWN_CONTEXT else CONTEXTS.index(char) for char in context],
            dtype=np.int64,
        ),
        "pseudoknot": pseudoknot.astype(np.float32),
        "edge_index": np.asarray(edges, dtype=np.int64).T.reshape(2, -1),
        "edge_role": np.asarray(roles, dtype=np.int64),
        "edge_direction": np.asarray(directions, dtype=np.int64),
        "edge_pair_type": np.asarray(pair_types, dtype=np.int64),
        "edge_pseudoknot": np.asarray(edge_pk, dtype=np.int64),
    }


def build_rna_graphs(
    prepared_dir: Path = PREPARED_DIR,
    contrafold_dir: Path = CONTRAFOLD_DIR,
    rinalmo_dir: Path = RINALMO_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    bprna: Path = DEFAULT_BPRNA,
    allow_excess_pseudoknot_fallback: bool = False,
    deterministic_extended_bprna: bool = False,
) -> dict:
    if allow_excess_pseudoknot_fallback and deterministic_extended_bprna:
        raise ValueError("Deterministic bpRNA annotation cannot use the fallback")
    if not bprna.is_file():
        raise FileNotFoundError(f"bpRNA script is missing: {bprna}")
    check = subprocess.run(
        ["perl", "-MGraph", "-MHeap", "-MSet::Object", "-e", "1"],
        capture_output=True,
        text=True,
        check=False,
    )
    if check.returncode:
        raise RuntimeError(f"bpRNA requires Perl Graph.pm: {check.stderr.strip()}")
    source, source_sha256 = patched_source(bprna) if deterministic_extended_bprna else (None, None)
    entities = (
        pd.read_parquet(prepared_dir / "rna_entities.parquet")
        .drop_duplicates("rna_uid")
        .sort_values("length", kind="stable")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for row in entities.itertuples(index=False):
        pairs = _parse_bpseq(
            contrafold_dir / f"{row.rna_uid}.bpseq", row.normalized_sequence
        )
        with np.load(rinalmo_dir / f"{row.rna_uid}.npz", allow_pickle=False) as data:
            if str(data["sequence"]) != row.normalized_sequence:
                raise ValueError("RiNALMo sequence mismatch")
            embedding = data["node_embedding"]
        bpseq = output_dir / f"{row.rna_uid}.bpseq"
        annotation_path = output_dir / f"{row.rna_uid}.st"
        fallback_path = output_dir / f"{row.rna_uid}.annotation.json"
        graph_path = output_dir / f"{row.rna_uid}.npz"
        partner = np.zeros(len(row.normalized_sequence), dtype=np.int32)
        for i, j in pairs:
            partner[i], partner[j] = j + 1, i + 1
        bpseq_text = "".join(
            f"{i + 1} {base} {partner[i]}\n" for i, base in enumerate(row.normalized_sequence)
        )
        bpseq_cached = bpseq.is_file() and bpseq.read_text(encoding="ascii") == bpseq_text
        if deterministic_extended_bprna:
            if not bpseq_cached:
                bpseq.write_text(bpseq_text, encoding="ascii")
            context, pseudoknot, stem_id, page_count, annotation_npz = _deterministic_annotation(
                bpseq, row.normalized_sequence, source, source_sha256
            )
            annotation_status = (
                "bprna_extended_pages" if page_count > 30 else "bprna_deterministic"
            )
            annotation_sha256 = sha256_file(annotation_npz)
            fallback_marker_sha256 = None
        else:
            fallback_cached = False
            if allow_excess_pseudoknot_fallback and bpseq_cached and fallback_path.is_file():
                fallback_marker = read_json(fallback_path)
                fallback_cached = (
                    fallback_marker.get("reason") == EXCESS_PSEUDOKNOT_ERROR
                    and fallback_marker.get("bpseq_sha256") == sha256_file(bpseq)
                )
            annotation_cached = bpseq_cached and annotation_path.is_file() and not fallback_cached
            if not annotation_cached and not fallback_cached:
                bpseq.write_text(bpseq_text, encoding="ascii")
                result = subprocess.run(
                    ["perl", str(bprna), str(bpseq.resolve())],
                    cwd=output_dir,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if result.returncode or not annotation_path.is_file():
                    if allow_excess_pseudoknot_fallback and EXCESS_PSEUDOKNOT_ERROR in result.stderr:
                        write_json(
                            fallback_path,
                            {
                                "rna_uid": row.rna_uid,
                                "bpseq_sha256": sha256_file(bpseq),
                                "reason": EXCESS_PSEUDOKNOT_ERROR,
                                "annotation_source": "contrafold_pairs_without_bprna_context",
                            },
                        )
                        fallback_cached = True
                    else:
                        raise RuntimeError(f"bpRNA failed for {row.rna_uid}: {result.stderr.strip()}")
                else:
                    annotation_cached = True
            if annotation_cached:
                context, pseudoknot, stem_id = _annotation(annotation_path, row.normalized_sequence)
                annotation_status = "bprna"
            else:
                context = UNKNOWN_CONTEXT * len(row.normalized_sequence)
                pseudoknot = np.zeros(len(context), dtype=np.int8)
                stem_id = np.full(len(context), -1, dtype=np.int16)
                annotation_status = "excess_pseudoknot_fallback"
            annotation_sha256 = sha256_file(annotation_path) if annotation_cached else None
            fallback_marker_sha256 = sha256_file(fallback_path) if fallback_cached else None
            page_count = None
        graph = _graph(row.normalized_sequence, embedding, pairs, context, pseudoknot, stem_id)
        graph_cached = False
        if graph_path.is_file():
            try:
                with np.load(graph_path, allow_pickle=False) as existing:
                    graph_cached = set(existing.files) == set(graph) and all(
                        np.array_equal(existing[key], value) for key, value in graph.items()
                    )
            except (OSError, ValueError, KeyError):
                pass
        if not graph_cached:
            np.savez_compressed(graph_path, **graph)
        items.append(
            {
                "rna_uid": row.rna_uid,
                "length": len(row.normalized_sequence),
                "decoded_pairs": len(pairs),
                "annotation_status": annotation_status,
                "annotation_sha256": annotation_sha256,
                "fallback_marker_sha256": fallback_marker_sha256,
                "annotation_page_count": page_count,
                "graph_sha256": sha256_file(graph_path),
            }
        )
        print(
            f"RNA graph {len(items)}/{len(entities)} length={len(row.normalized_sequence)}"
            f" cached={graph_cached}",
            flush=True,
        )
    manifest = {
        "bprna_script": bprna.name,
        "bprna_sha256": sha256_file(bprna),
        "contrafold_manifest_sha256": sha256_file(contrafold_dir / "manifest.json"),
        "rinalmo_manifest_sha256": sha256_file(rinalmo_dir / "manifest.json"),
        "excess_pseudoknot_fallback_enabled": allow_excess_pseudoknot_fallback,
        "deterministic_extended_bprna": deterministic_extended_bprna,
        "annotator_version": ANNOTATOR_VERSION if deterministic_extended_bprna else None,
        "patched_source_sha256": source_sha256,
        "fallback_count": sum(
            item["annotation_status"] == "excess_pseudoknot_fallback" for item in items
        ),
        "items": items,
        "edge_roles": EDGE_ROLES,
        "contexts": CONTEXTS,
        "missing_context_index": -1,
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest
