"""Download and extract the precomputed ReGRA feature caches."""

from __future__ import annotations

import argparse
import filecmp
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("rsim_bl", "rsim_bb", "tar_v2", "malat1")
GRAPH_DIRS = (
    "contrafold",
    "rinalmo_giga",
    "rna_graph",
    "unimol2_atoms",
    "unimol2_cls",
    "molecule_graph",
)


def required_files() -> set[Path]:
    files = {
        Path(family) / directory / "manifest.json"
        for family in FAMILIES
        for directory in GRAPH_DIRS
    }
    files.update(
        Path(family) / "similarity" / kind / filename
        for family in FAMILIES[:-1]
        for kind in ("rna", "ligand")
        for filename in ("manifest.json", "scores.npz")
    )
    files.update(
        Path("malat1/entities") / filename
        for filename in (
            "rna_entities.parquet",
            "ligand_entities.parquet",
            "query_pairs.parquet",
        )
    )
    files.add(Path("malat1/query_similarity.npz"))
    return files


def download(url: str, archive: Path) -> None:
    if urlparse(url).scheme not in {"http", "https"}:
        raise ValueError("Use a public HTTP(S) archive URL")
    if archive.is_file():
        return
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_name(archive.name + ".part")
    subprocess.run(
        [
            "curl",
            "--fail",
            "--location",
            "--retry",
            "3",
            "--continue-at",
            "-",
            "--output",
            str(partial),
            url,
        ],
        check=True,
    )
    partial.replace(archive)


def unpack(archive: Path, target: Path) -> int:
    """Import four complete caches without replacing different existing files."""
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".feature_import_", dir=target.parent) as temporary:
        staging = Path(temporary)
        seen = set()
        with tarfile.open(archive, mode="r|gz") as contents:
            for member in contents:
                if member.isdir():
                    continue
                path = PurePosixPath(member.name)
                if (
                    not member.isfile()
                    or member.name != path.as_posix()
                    or len(path.parts) < 4
                    or path.parts[:2] != ("data", "features")
                    or path.parts[2] not in FAMILIES
                    or ".." in path.parts
                ):
                    raise ValueError(f"Unexpected feature archive member: {member.name}")
                relative = Path(*path.parts[2:])
                if relative in seen:
                    raise ValueError(f"Repeated feature archive member: {member.name}")
                seen.add(relative)
                destination = staging / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with contents.extractfile(member) as source, destination.open("wb") as out:
                    shutil.copyfileobj(source, out)
        missing = required_files() - seen
        if missing:
            raise ValueError(f"Feature archive is incomplete: missing {min(missing)}")
        # Check the complete import before writing anything into the destination.
        for path in sorted(seen):
            destination = target / path
            if not destination.resolve().is_relative_to(target):
                raise ValueError(f"Feature path escapes the destination: {destination}")
            if destination.exists() and not filecmp.cmp(staging / path, destination, shallow=False):
                raise FileExistsError(f"A different feature file already exists: {destination}")
        for path in sorted(seen):
            destination = target / path
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                (staging / path).replace(destination)
    return len(seen)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", help="Public Cloudflare URL for ReGRA_features.tar.gz.")
    source.add_argument("--archive", type=Path, help="Extract an already downloaded archive.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/features",
        help="Feature directory (default: data/features/).",
    )
    args = parser.parse_args()
    archive = args.archive
    if archive is None:
        archive = ROOT / "artifacts/ReGRA_features.tar.gz"
        download(args.url, archive)
    count = unpack(archive, args.output)
    print(f"Ready: {count} feature files under {args.output}")


if __name__ == "__main__":
    main()
