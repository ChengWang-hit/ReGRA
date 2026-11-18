"""Reproduce the paper benchmarks with the fixed data and released checkpoints."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .checkpoints import CheckpointSlot, checkpoint_slots
from .runtime import make_model, predict, prepare_fold, select_device
from .utils.config import FOLDS, GROUPS, load_test_config
from .utils.metrics import regression_metrics
from .utils.paths import CHECKPOINT_DIR, FEATURE_DIR, PROJECT_ROOT, SPLIT_DIR
from .utils.retrieval_policy import parse_retrieval_rules

METRICS = ["pcc", "scc", "rmse"]


def load_weights(path: Path, slot: CheckpointSlot, config: dict):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    saved = checkpoint["config"]
    group = "141_48" if slot.group == "TAR" else slot.group.removeprefix("RNA_")
    if (saved["split"], int(saved["fold"])) != (group, slot.fold):
        raise ValueError(f"Checkpoint metadata differs from its benchmark fold: {path}")
    warm_strategy = config["warm_retrieval_strategy"]
    saved_rules = parse_retrieval_rules(saved["selected_retrieval_policies"], warm_strategy)
    expected_rules = parse_retrieval_rules(config["selected_retrieval_policies"], warm_strategy)
    if saved_rules != expected_rules:
        raise ValueError(f"Checkpoint retrieval rules differ from the fold config: {path}")
    return checkpoint["model_state_dict"], int(saved["seed"])


def evaluate(slots: list[CheckpointSlot], checkpoints: Path, features: Path, output: Path,
             device: torch.device) -> None:
    missing = [slot.path for slot in slots if not (checkpoints / slot.path).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} checkpoints are missing. See the download instructions. First: "
            f"{checkpoints / missing[0]}"
        )
    output.mkdir(parents=True, exist_ok=False)
    seed_rows = []
    predictions = []
    slots_by_fold = defaultdict(list)
    for slot in slots:
        slots_by_fold[slot.group, slot.fold].append(slot)
    for (group, fold_no), fold_slots in slots_by_fold.items():
        config = load_test_config(group, fold_no)
        fold = prepare_fold(config, SPLIT_DIR, features, device)
        model = make_model(fold.data, config, device)
        training_seeds = set()
        for slot in fold_slots:
            state, training_seed = load_weights(checkpoints / slot.path, slot, config)
            if training_seed in training_seeds:
                raise ValueError(f"Duplicate training seed in {group} fold {fold_no}: {slot.path}")
            training_seeds.add(training_seed)
            model.load_state_dict(state)
            prediction = predict(model, fold.test)
            key = {"group": group, "fold": fold_no, "seed": slot.seed}
            metrics = regression_metrics(fold.data.test_targets, prediction)
            if not np.isfinite(list(metrics.values())).all():
                raise ValueError(f"Non-finite result for {slot.path}")
            seed_rows.append({**key, **metrics})
            predictions.append(pd.DataFrame({
                **key, "entry_id": fold.data.test.entry_id,
                "true_pKd": fold.data.test_targets, "predicted_pKd": prediction,
            }))
        print(f"{group} fold {fold_no}: {len(fold_slots)} checkpoints evaluated", flush=True)

    seeds = pd.DataFrame(seed_rows)
    folds = seeds.groupby(["group", "fold"], as_index=False, sort=False)[METRICS].mean()
    groups = folds.groupby("group", as_index=False, sort=False)[METRICS].mean()
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    seeds.to_csv(output / "results_by_fold_seed.csv", index=False)
    folds.to_csv(output / "metrics_by_fold.csv", index=False)
    groups.to_csv(output / "results_summary.csv", index=False)
    print(groups.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    complete = [group for group, rows in folds.groupby("group") if len(rows) == len(FOLDS[group])]
    reference = pd.read_csv(PROJECT_ROOT / "results" / "results_summary.csv")
    if set(reference.group) != set(GROUPS):
        raise ValueError("The published summary must cover all benchmark groups")
    comparison = groups[groups.group.isin(complete)].merge(
        reference, on="group", suffixes=("", "_reference"), validate="one_to_one"
    )
    for name in METRICS:
        comparison[f"{name}_difference"] = comparison[name] - comparison[f"{name}_reference"]
        comparison[f"{name}_matches"] = comparison[name].map("{:.3f}".format).eq(
            comparison[f"{name}_reference"].map("{:.3f}".format)
        )
    comparison.to_csv(output / "comparison.csv", index=False)
    failed = comparison.loc[~comparison[[f"{m}_matches" for m in METRICS]].all(axis=1), "group"]
    if not failed.empty:
        raise ValueError(f"Reference metrics differ for {', '.join(failed)}; see {output / 'comparison.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", choices=GROUPS,
                        help="Evaluate one group. Repeat for multiple groups.")
    parser.add_argument("--fold", type=int, help="Evaluate one fold of a specified group.")
    parser.add_argument("--checkpoints", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--features", type=Path, default=FEATURE_DIR)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "evaluation")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    slots = checkpoint_slots()
    if args.group:
        slots = [slot for slot in slots if slot.group in args.group]
    if args.fold is not None:
        if not args.group or len(args.group) != 1 or args.fold not in FOLDS[args.group[0]]:
            parser.error("--fold requires one --group and a valid fold for that group")
        slots = [slot for slot in slots if slot.fold == args.fold]
    evaluate(slots, args.checkpoints, args.features, args.output, select_device(args.device))


if __name__ == "__main__":
    main()
