from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path


ANNOTATOR_VERSION = "bpRNA_sorted_components_extended_pages_v1"
_SUBROUTINE_MARKER = "###############\n# SUBROUTINES #\n###############"
_ORDERED_COMPONENTS = """sub ordered_components {
    my ($graph) = @_;
    my @components = $graph->connected_components();
    my @ordered = map { [sort {$a <=> $b} @{$_}] } @components;
    return sort {$a->[0] <=> $b->[0]} @ordered;
}
"""
_ORDER_REPLACEMENTS = (
    ("$mUG->connected_components()", "ordered_components($mUG)"),
    ("$iG->connected_components()", "ordered_components($iG)"),
    ("$G->connected_components()", "ordered_components($G)"),
    ("$g->connected_components()", "ordered_components($g)"),
)
_EXTENDED_PAGE_REPLACEMENTS = (
    (
        'my $knots = "[]{}<>" . join("",("a".."z")) . join("",("A".."Z"));',
        'my $knots = "[]{}<>!?" . join("",("a".."z")) . join("",("A".."Z"));',
    ),
    (
        'die "Fatal error: too many (n>29) PKs to represent in dotbracket! $id\\n" if($n >= 30);',
        'return("!","?") if($n >= 30);',
    ),
)


def patched_source(path: Path, extended_pages: bool = True) -> tuple[str, str]:
    source = path.read_text(encoding="ascii")
    if source.count(_SUBROUTINE_MARKER) != 1:
        raise ValueError("bpRNA subroutine marker changed")
    source = source.replace(_SUBROUTINE_MARKER, _SUBROUTINE_MARKER + "\n" + _ORDERED_COMPONENTS)
    replacements = _ORDER_REPLACEMENTS + (_EXTENDED_PAGE_REPLACEMENTS if extended_pages else ())
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f"bpRNA source patch target changed: {old[:60]}")
        source = source.replace(old, new)
    return source, hashlib.sha256(source.encode("ascii")).hexdigest()


def annotate(bpseq: Path, source: str) -> tuple[str, int]:
    env = os.environ.copy()
    if env.get("PERL5LIB"):
        env["PERL5LIB"] = os.pathsep.join(
            str(Path(part).resolve()) for part in env["PERL5LIB"].split(os.pathsep) if part
        )
    env["PERL_HASH_SEED"] = "0"
    env["PERL_PERTURB_KEYS"] = "0"
    with tempfile.TemporaryDirectory(prefix="rsma-bprna-") as temp_dir:
        result = subprocess.run(
            ["perl", "-e", source, str(bpseq.resolve())],
            cwd=temp_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(f"bpRNA annotation failed for {bpseq.name}: {result.stderr.strip()}")
        output = Path(temp_dir) / f"{bpseq.stem}.st"
        if not output.is_file():
            raise RuntimeError(f"bpRNA did not write an annotation for {bpseq.name}")
        text = output.read_text(encoding="utf-8")
    match = re.search(r"^#PageNumber: (\d+)$", text, re.MULTILINE)
    if not match:
        raise ValueError(f"bpRNA page number is missing for {bpseq.name}")
    # The !/? symbols for pages above 30 are internal placeholders, not a
    # round-trippable dot-bracket format. Callers must not export that line.
    return text, int(match.group(1))
