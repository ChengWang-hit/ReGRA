"""Download and extract one of the ReGRA checkpoint archives."""

from __future__ import annotations

import argparse
import filecmp
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from regra.checkpoints import checkpoint_slots  # noqa: E402


def download(url: str, archive: Path) -> None:
    if urlparse(url).scheme not in {"https", "http"}:
        raise ValueError("Use a public HTTP(S) archive URL")
    if archive.is_file():
        return
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_name(archive.name + ".part")
    subprocess.run([
        "curl", "--fail", "--location", "--retry", "3", "--continue-at", "-",
        "--output", str(partial), url,
    ], check=True)
    partial.replace(archive)


def unpack(archive: Path, target: Path, bundle: str) -> int:
    if bundle == "malat1":
        paths = [Path("MALAT1") / f"seed_{seed}" / f"MALAT1_seed{seed}.pt"
                 for seed in (1, 2, 3)]
    elif bundle in {"benchmarks", "subtypes"}:
        paths = [slot.path for slot in checkpoint_slots()
                 if slot.group.startswith("RNA_") == (bundle == "subtypes")]
    else:
        raise ValueError(f"Unknown checkpoint bundle: {bundle}")
    files = {f"checkpoints/{path.as_posix()}": path for path in paths}
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".checkpoint_import_", dir=target.parent) as path:
        staging = Path(path)
        seen = set()
        with tarfile.open(archive, mode="r|gz") as contents:
            for member in contents:
                if member.isdir():
                    continue
                if not member.isfile() or member.name not in files or member.name in seen:
                    raise ValueError(f"Unexpected archive member: {member.name}")
                seen.add(member.name)
                destination = staging / files[member.name]
                destination.parent.mkdir(parents=True, exist_ok=True)
                with contents.extractfile(member) as source, destination.open("wb") as out:
                    shutil.copyfileobj(source, out)
        if seen != files.keys():
            raise ValueError(f"Archive is missing {len(files.keys() - seen)} expected checkpoints")
        for path in files.values():
            destination = target / path
            if not destination.resolve().is_relative_to(target):
                raise ValueError(f"Checkpoint path escapes the destination: {destination}")
            if destination.exists() and not filecmp.cmp(staging / path, destination, shallow=False):
                raise FileExistsError(f"A different checkpoint already exists: {destination}")
        for path in files.values():
            destination = target / path
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                (staging / path).replace(destination)
    return len(files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", choices=("benchmarks", "subtypes", "malat1"), required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", help="Public Cloudflare URL for the selected bundle.")
    source.add_argument("--archive", type=Path, help="Extract an already downloaded archive.")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints")
    args = parser.parse_args()
    archive = args.archive
    if archive is None:
        archive = ROOT / "artifacts" / f"ReGRA_{args.bundle}.tar.gz"
        download(args.url, archive)
    count = unpack(archive, args.output, args.bundle)
    print(f"Ready: {count} checkpoints under {args.output}")


if __name__ == "__main__":
    main()
