# ReGRA

ReGRA predicts RNA–small-molecule binding affinities from RNA sequences, small-molecule SMILES, and related measurements from the training data. This repository accompanies the study **ReGRA: Retrieval-enhanced Graph Representation for RNA–Small-Molecule Affinity Prediction**. It provides the R-SIM and TAR datasets, the fixed paper splits, and code for feature generation, training, and evaluation.

## Repository structure

```text
ReGRA/
├── regra/                  # model, retrieval, split generation, training, and evaluation
├── configs/                # model settings, training presets, and test rules
├── scripts/                # feature tool setup and checkpoint download
├── data/
│   ├── raw/                # original R-SIM, subtype, and TAR tables
│   ├── splits/             # fixed splits used for evaluation
│   └── features/           # generated feature cache
├── checkpoints/            # extracted ReGRA model weights
├── artifacts/              # downloaded checkpoint archives
├── results/                # published benchmark tables and local evaluation outputs
└── runs/                   # training logs and newly trained weights
```

Run the commands below from the repository root.

The original data are CSV files. The prepared tables use Parquet to preserve numerical types and load through PyArrow, which the `uv` environment installs.

## 1. Set up the environment

The release uses Linux x86-64, Python 3.11, and PyTorch 2.5.1 with CUDA 11.8. Feature generation uses FlashAttention on an NVIDIA Ampere or newer GPU. Install a driver compatible with CUDA 11.8. The PyTorch and FlashAttention wheels supply the CUDA runtime.

On Ubuntu or Debian, use `apt` for the command-line tools and Perl modules that CONTRAfold and bpRNA need.

```bash
sudo apt-get update
sudo apt-get install -y build-essential ca-certificates curl git libstdc++6 perl \
  libgraph-perl libheap-perl libset-object-perl
perl -MGraph -MHeap -MSet::Object -e 'print "Perl modules ready\n"'
```

The commands below install uv, create the Python environment, and print the detected CUDA version.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.11
uv sync --locked --extra features
uv run --locked --extra features python -c \
  "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available())"
```

With a completed feature cache, `uv sync --locked` installs the dependencies for training and evaluation.

## 2. Download the ReGRA checkpoints

The two Cloudflare R2 archives contain 63 checkpoints for the four R-SIM protocols and TAR, and 180 checkpoints for the six RNA subtypes. Set the two variables to the public download URLs for your release.

```bash
BENCHMARKS_URL='<Cloudflare URL for ReGRA_benchmarks.tar.gz>'
SUBTYPES_URL='<Cloudflare URL for ReGRA_subtypes.tar.gz>'

uv run --locked python scripts/download_checkpoints.py --bundle benchmarks --url "$BENCHMARKS_URL"
uv run --locked python scripts/download_checkpoints.py --bundle subtypes --url "$SUBTYPES_URL"
```

The script resumes partial downloads and extracts each checkpoint to a numbered seed directory. For example, BB fold 1, seed 1 is `checkpoints/BB/fold_1/seed_1/BB_fold1_seed1.pt`. Seed numbers 1, 2, and 3 identify the three released weights within each fold and match the `seed` column in the published results. The commands below extract two archives already on disk.

```bash
uv run --locked python scripts/download_checkpoints.py \
  --bundle benchmarks --archive artifacts/ReGRA_benchmarks.tar.gz
uv run --locked python scripts/download_checkpoints.py \
  --bundle subtypes --archive artifacts/ReGRA_subtypes.tar.gz
```

To download and extract the archives manually, use the two URL variables defined above with `curl` and `tar`.

```bash
curl --fail --location --continue-at - --output ReGRA_benchmarks.tar.gz "$BENCHMARKS_URL"
curl --fail --location --continue-at - --output ReGRA_subtypes.tar.gz "$SUBTYPES_URL"
tar -xzf ReGRA_benchmarks.tar.gz
tar -xzf ReGRA_subtypes.tar.gz
```

## 3. Build the feature cache

Start with the installer for external programs and pretrained feature-model weights.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/setup_feature_tools.sh
```

This step prepares CONTRAfold 2.02, the bpRNA annotator, the RiNALMo Giga source and weights, and the Uni-Mol2 84M weights under `.tools/`. It uses an isolated PyTorch 2.1.0/CUDA 11.8 environment with FlashAttention 2.3.2 for RiNALMo. Keep `.tools/` and the resulting feature cache for subsequent runs.

Run the feature builder for all benchmarks.

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked --extra features python -m regra.features
```

The command writes CONTRAfold structures, bpRNA annotations, RNA and small-molecule graphs, RiNALMo and Uni-Mol2 representations, and similarity matrices to `data/features/`. Choose `--dataset rsim_bl` for CV, BR, BL, and the RNA subtypes, `--dataset rsim_bb` for BB, or `--dataset tar_v2` for TAR. Allow time for the first build, especially for the longest R-SIM sequences and 3D conformer generation. Rerun the same command to continue an interrupted build.

To use existing tools or pretrained weights, pass `--contrafold`, `--bprna`, `--rinalmo-source`, `--rinalmo-python`, `--rinalmo-weights`, or `--unimol2-weights-dir`. The Uni-Mol2 weights directory should contain `modelzoo/84M/checkpoint.pt`.

## 4. Reproduce the paper benchmarks

Run the evaluator after building the feature caches and extracting the checkpoints.

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked python -m regra.evaluate --device cuda:0
```

The command evaluates the four R-SIM protocols (CV, BR, BL, BB), six RNA subtypes, and the fixed TAR split using the settings in `configs/test.json`. To run a single benchmark, add `--group CV` or `--group TAR`. For one fold, use `--group CV --fold 1`. Use `--device cpu` to evaluate on a CPU after generating the features.

The default output directory is `results/evaluation/`. Use `--output` to give each run a separate directory. It writes the following files.

- `predictions.csv` with test entry IDs, measured pKd, and predictions for each checkpoint.
- `results_by_fold_seed.csv` with the PCC, SCC, and RMSE for each numbered checkpoint.
- `metrics_by_fold.csv` with the mean across the three seeds for each fold.
- `results_summary.csv` with one row per protocol or RNA subtype.
- `comparison.csv` with full-precision deviations and a match check at the paper's three-decimal precision for each fully evaluated benchmark.

The published tables are `results/results_summary.csv` and `results/results_by_fold_seed.csv`. The summary averages the three seed metrics within each fold and weights the folds equally. TAR averages its three seeds on the fixed 141/48 split. The four R-SIM protocol rows and TAR correspond to Tables 1–3. The per-subtype PCC corresponds to Figure 2.

## 5. Train on a prepared split

`configs/train.json` provides six presets for CV, BR, BL, BB, RNA subtypes, and TAR. Each preset supplies the optimizer, episode sampling, and retrieval settings for its training runs. This command trains on CV fold 1 with random seed 50338.

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked python -m regra.train \
  --group CV --fold 1 --seed 50338 --device cuda:0
```

The default is 500 epochs. A short run uses `--epochs 10`. Each run writes `run_config.json`, `history.csv`, and one `epoch_*.pt` checkpoint per completed epoch under `runs/`. Use `--output` for a separate run directory. Use folds 1–5 for CV, BR, BL, or BB, folds 1–10 for RNA subtypes (for example, `RNA_Aptamers`), and fold 0 for TAR.

Each of the four pair types has its own neighbor rule in the training and test configurations. Set `max_k` to cap the ranked candidate pool at 1–20 neighbors. For a score cutoff, use `min_score` for an absolute score, `relative_threshold` for a fraction of the best score, or `cumulative_score_fraction` for cumulative coverage of the candidate pool's score sum. Set `min_k` to keep at least that many eligible neighbors when available. For example, `{"max_k": 20, "min_k": 5, "relative_threshold": 0.7}` applies the relative cutoff and keeps at least five candidates when available. Set `{"use_base_prior": true}` to use the built-in rule for that pair type. It keeps the top five candidates for single-cold pairs and the top ten for warm and double-cold pairs.

## 6. Generate new splits

This command generates new splits from the original tables with a configurable seed.

```bash
uv run --locked --extra features python -m regra.split \
  --seed 2 --output data/generated_splits
```

CV and subtype folds are stratified by pKd. The cold-start splits use RNA and/or ligand identities to assign folds and can contain multiple pair categories. TAR uses the supplied training and testing source tables. To train on new splits, build features with `--splits data/generated_splits --output data/features/generated`, then pass `--splits data/generated_splits --features data/features/generated` to training. The paper evaluation always reads the supplied fixed splits.
