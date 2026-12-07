# ReGRA

ReGRA predicts RNA–small-molecule binding affinities from RNA sequences, small-molecule SMILES, and related measurements from the training data. This repository accompanies the study **ReGRA: Retrieval-enhanced Graph Representation for RNA–Small-Molecule Affinity Prediction**. It provides the R-SIM, TAR, and MALAT1 case-study datasets, the fixed paper splits, and code for feature generation, training, and evaluation.

## Repository structure

```text
ReGRA/
├── regra/                  # model, retrieval, split generation, training, and evaluation
├── configs/                # model settings, training presets, and test rules
├── scripts/                # feature tool setup and archive downloads
├── data/
│   ├── raw/                # original R-SIM, subtype, TAR, and MALAT1 inputs
│   ├── splits/             # fixed splits used for evaluation
│   └── features/           # downloaded or generated feature caches
├── checkpoints/            # extracted ReGRA model weights
├── artifacts/              # downloaded checkpoint and feature archives
├── results/                # published benchmark and case-study tables, and evaluation outputs
└── runs/                   # training logs and newly trained weights
```

Run the commands below from the repository root.

The original data are CSV and FASTA files. The prepared tables use Parquet to preserve numerical types and load through PyArrow, which the `uv` environment installs.

## 1. Set up the environment

The release uses Linux x86-64, Python 3.11, and PyTorch 2.5.1 with CUDA 11.8. Install a driver compatible with CUDA 11.8; the PyTorch and FlashAttention wheels supply the CUDA runtime. If you use the precomputed feature caches in Section 3, `uv sync --locked` is sufficient for training and evaluation (including CPU inference). The `apt` packages, `--extra features`, and an NVIDIA Ampere or newer GPU (for FlashAttention) are required only when rebuilding features from scratch.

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

## 2. Download the ReGRA checkpoints

The full release is hosted as four Cloudflare R2 archives, with checkpoints and feature caches downloaded separately:

```text
ReGRA_benchmarks.tar.gz     # 63 R-SIM and TAR checkpoints
ReGRA_subtypes.tar.gz       # 180 RNA-subtype checkpoints
ReGRA_malat1.tar.gz         # 3 MALAT1 checkpoints (Section 7)
ReGRA_features.tar.gz       # all four precomputed feature caches (Section 3)
```

Download the benchmark (63 checkpoints) and RNA-subtype (180 checkpoints) archives:

```bash
BENCHMARKS_URL='https://pub-0d8fb81bf00a4e59adf9e707c672e5ef.r2.dev/ReGRA_benchmarks.tar.gz'
SUBTYPES_URL='https://pub-0d8fb81bf00a4e59adf9e707c672e5ef.r2.dev/ReGRA_subtypes.tar.gz'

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

## 3. Download or build the feature cache

### Use the precomputed caches

`ReGRA_features.tar.gz` contains the complete feature caches for the supplied splits and the MALAT1 case study.

```bash
FEATURES_URL='https://pub-0d8fb81bf00a4e59adf9e707c672e5ef.r2.dev/ReGRA_features.tar.gz'

uv run --locked python scripts/download_features.py --url "$FEATURES_URL"
```

Alternatively, extract an archive already on disk:

```bash
uv run --locked python scripts/download_features.py \
  --archive artifacts/ReGRA_features.tar.gz
```

The script supports resumed downloads and extracts the following directories directly into the repository:

```text
data/features/
├── rsim_bl/                # CV, BR, BL, RNA subtypes, and the MALAT1 R-SIM reference library
├── rsim_bb/                # BB
├── tar_v2/                 # TAR
└── malat1/                 # one RNA, three molecules, entity tables, and query similarities
```

After downloading these caches, `uv sync --locked` is sufficient for training and evaluation. Continue with Section 4 or Section 7; external feature tools and pretrained feature-model weights are needed only to generate features again. The archive also supports manual extraction with `tar -xzf ReGRA_features.tar.gz` from the repository root.

### Build benchmark features from the supplied data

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

Run the evaluator after downloading or building the feature caches and extracting the checkpoints.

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

`configs/train.json` provides six presets for CV, BR, BL, BB, RNA subtypes, and TAR. Each preset supplies the optimizer, episode sampling, and retrieval settings for its training runs. This command trains on CV fold 1.

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked python -m regra.train \
  --group CV --fold 1 --device cuda:0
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

## 7. Reproduce the MALAT1 case study

The independent MALAT1 evaluator reproduces Table 5 with three released checkpoints using `configs/test_malat1.json`. Its inputs are `data/raw/MALAT1/compounds.csv`, `rna.fasta`, and `ground_truth.csv`. Experimental affinities are read only after all predictions have been computed.

The MALAT1 weights are provided as a separate archive, `ReGRA_malat1.tar.gz`.

```bash
MALAT1_URL='https://pub-0d8fb81bf00a4e59adf9e707c672e5ef.r2.dev/ReGRA_malat1.tar.gz'

uv run --locked python scripts/download_checkpoints.py --bundle malat1 --url "$MALAT1_URL"
```

For an archive already downloaded to `artifacts/`, use:

```bash
uv run --locked python scripts/download_checkpoints.py \
  --bundle malat1 --archive artifacts/ReGRA_malat1.tar.gz
```

The three weights are extracted to:

```text
checkpoints/MALAT1/
├── seed_1/MALAT1_seed1.pt
├── seed_2/MALAT1_seed2.pt
└── seed_3/MALAT1_seed3.pt
```

Evaluation requires the full R-SIM feature cache at `data/features/rsim_bl/` and a prepared case cache at `data/features/malat1/`. The case cache contains the following files and directories:

```text
data/features/malat1/
├── entities/
│   ├── rna_entities.parquet
│   ├── ligand_entities.parquet
│   └── query_pairs.parquet
├── query_similarity.npz
├── contrafold/
├── rinalmo_giga/
├── rna_graph/
├── unimol2_atoms/
├── unimol2_cls/
└── molecule_graph/
```

`query_similarity.npz` stores `rna` (1 × 341) and `ligand` (3 × 792) arrays, with columns ordered as in the supplied `rsim_bl` entity tables. The three query rows follow PINAD-1, PINAD-2, PINAD-1.2. This complete case cache is included in `ReGRA_features.tar.gz`; no additional feature generation is required. To use caches in other locations, pass `--case-features`, `--case-entities`, and `--case-similarity` to the evaluator.

After extracting the checkpoints and feature caches, run:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked python -m regra.evaluate_malat1 --device cuda:0
```

Use `--device cpu` for CPU inference. The evaluator loads all R-SIM measurements as its reference library and writes predictions for all three seeds, per-seed PCC/SCC/RMSE, compound-wise prediction means and sample SDs (`ddof=1`), and comparison with `results/malat1_summary.csv` to `results/malat1_evaluation/`. Use `--output` to choose a new output directory for another run. The published compound-wise values are checked at Table 5's three-decimal precision.
