from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
FEATURE_DIR = PROJECT_ROOT / "data" / "features"
TOOLS_DIR = PROJECT_ROOT / ".tools"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

# Feature exporters' defaults for the fixed TAR data.
PREPARED_DIR = SPLIT_DIR / "tar"
RSIM_BB_PREPARED_DIR = SPLIT_DIR / "rsim_bb"
RSIM_BB_FEATURE_DIR = FEATURE_DIR / "rsim_bb"
TAR_FEATURE_DIR = FEATURE_DIR / "tar_v2"
SIMILARITY_DIR = TAR_FEATURE_DIR / "similarity"
CONTRAFOLD_DIR = TAR_FEATURE_DIR / "contrafold"
RNA_GRAPH_DIR = TAR_FEATURE_DIR / "rna_graph"
RINALMO_DIR = TAR_FEATURE_DIR / "rinalmo_giga"
ATOMIC_DIR = TAR_FEATURE_DIR / "unimol2_atoms"
UNIMOL_CLS_DIR = TAR_FEATURE_DIR / "unimol2_cls"
MOLECULE_GRAPH_DIR = TAR_FEATURE_DIR / "molecule_graph"
WEIGHT_DIR = TOOLS_DIR / "pretrained" / "unimol2"
TAR_TEST_RNA = "GGCAGAUCUGAGCCUGGGAGCUCUCUGCC"
