#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
release_root="$PWD"
tool_dir="$release_root/.tools"
rinalmo_revision=da6572dc22617f95f7c657e79b2ea126dc7cf979
unimol_revision=bf37d253c0f5ac61f468137eb00059978a104ff0

if [[ "$(uname -sm)" != 'Linux x86_64' ]]; then
    echo "The published feature toolchain uses Linux x86-64." >&2
    exit 1
fi
for command in uv curl git tar perl; do
    command -v "$command" >/dev/null || {
        echo "Install $command using the README environment setup." >&2
        exit 1
    }
done
if ! perl -MGraph -MHeap -MSet::Object -e 1; then
    echo "Install Perl Graph, Heap and Set::Object using the README environment setup." >&2
    exit 1
fi

fetch() {
    local url="$1" file="$2"
    if [[ ! -s "$file" ]]; then
        mkdir -p "$(dirname "$file")"
        local resume=(--range 0-)
        if [[ -s "$file.part" ]]; then
            resume=(--continue-at -)
        fi
        curl --fail --location --retry 3 --user-agent 'ReGRA feature setup' \
            "${resume[@]}" --output "$file.part" "$url"
        mv "$file.part" "$file"
    fi
}

mkdir -p "$tool_dir/bin"
contrafold_pkg="$tool_dir/contrafold-2.02-h9948957_4.tar.bz2"
if [[ ! -x "$tool_dir/bin/contrafold" ]]; then
    fetch "https://conda.anaconda.org/bioconda/linux-64/$(basename "$contrafold_pkg")" "$contrafold_pkg"
    tar -xjf "$contrafold_pkg" -C "$tool_dir" bin/contrafold shared/contrafold/contrafold
fi
"$tool_dir/bin/contrafold" predict --version
if [[ ! -s "$tool_dir/bpRNA.pl" ]]; then
    bprna_revision=9b1c19d7d059bc8ca2b153ce4178988498ce164a
    fetch "https://raw.githubusercontent.com/hendrixlab/bpRNA/$bprna_revision/bpRNA.pl" "$tool_dir/bpRNA.upstream.pl"
    perl -pe 's/^use Graph;$/use Graph;\nuse Graph::Undirected;/' \
        "$tool_dir/bpRNA.upstream.pl" > "$tool_dir/bpRNA.pl.tmp"
    mv "$tool_dir/bpRNA.pl.tmp" "$tool_dir/bpRNA.pl"
fi
perl -c "$tool_dir/bpRNA.pl"

if [[ ! -e "$tool_dir/RiNALMo/.git" ]]; then
    git init -q "$tool_dir/RiNALMo"
fi
if ! git -C "$tool_dir/RiNALMo" cat-file -e "$rinalmo_revision^{commit}" 2>/dev/null; then
    git -C "$tool_dir/RiNALMo" fetch --depth 1 https://github.com/lbcb-sci/RiNALMo.git "$rinalmo_revision"
fi
if [[ "$(git -C "$tool_dir/RiNALMo" rev-parse --verify HEAD 2>/dev/null || true)" != "$rinalmo_revision" ]]; then
    git -C "$tool_dir/RiNALMo" checkout --detach "$rinalmo_revision"
fi

rinalmo_python="$tool_dir/rinalmo-env/bin/python"
if [[ ! -x "$rinalmo_python" ]]; then
    uv venv --python 3.11 "$tool_dir/rinalmo-env"
fi
uv pip install --python "$rinalmo_python" -r configs/rinalmo-requirements.txt
PYTHONPATH="$tool_dir/RiNALMo" "$rinalmo_python" -c \
    'import torch; from rinalmo.model.model import RiNALMo; assert torch.cuda.is_available(), "RiNALMo requires CUDA"'

fetch https://zenodo.org/api/records/10725749/files/rinalmo_giga_pretrained.pt/content \
    "$tool_dir/pretrained/rinalmo_giga_pretrained.pt"
fetch "https://huggingface.co/dptech/Uni-Mol2/resolve/$unimol_revision/modelzoo/84M/checkpoint.pt" \
    "$tool_dir/pretrained/unimol2/modelzoo/84M/checkpoint.pt"
echo "Feature tools and model weights are ready under $tool_dir"
