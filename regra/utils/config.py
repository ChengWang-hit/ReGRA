from __future__ import annotations

from pathlib import Path

from .io import read_json
from .paths import CONFIG_DIR

SUBTYPES = ("Aptamers", "miRNA", "Repeats", "Ribosomal", "Riboswitch", "Viral_RNA")
GROUPS = ("CV", "BR", "BL", "BB", "TAR", *(f"RNA_{name}" for name in sorted(SUBTYPES)))
FOLDS = {group: range(1, 11) if group.startswith("RNA_") else range(1, 6) for group in GROUPS}
FOLDS["TAR"] = range(1)


def _model_config(group: str, fold: int, config_dir: Path) -> dict:
    if group not in FOLDS or fold not in FOLDS[group]:
        raise ValueError(f"Unknown benchmark fold: {group}/{fold}")
    return {**read_json(config_dir / "model.json"), "group": group, "fold": fold}


def load_test_config(group: str, fold: int, config_dir: Path = CONFIG_DIR) -> dict:
    model = _model_config(group, fold, config_dir)
    test = read_json(config_dir / "test.json")[group]
    if "retrieval_prior" in test:
        model["retrieval_prior"] = test["retrieval_prior"]
    model["selected_retrieval_policies"] = test["folds"][str(fold)]
    return model


def load_training_config(group: str, fold: int, config_dir: Path = CONFIG_DIR) -> dict:
    model = _model_config(group, fold, config_dir)
    train = read_json(config_dir / "train.json")
    preset = "RNA_subtypes" if group.startswith("RNA_") else group
    return {**model, **train["defaults"], **train["presets"][preset]}
