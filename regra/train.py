"""Train ReGRA on a prepared fold and save a checkpoint after each epoch."""

from __future__ import annotations

import argparse
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .runtime import make_model, prepare_fold, select_device
from .sampling import EpisodeSampler
from .utils.config import GROUPS, load_training_config
from .utils.io import write_json
from .utils.paths import CONFIG_DIR, FEATURE_DIR, PROJECT_ROOT, SPLIT_DIR
from .utils.retrieval_prior import MODES


def train(config: dict, seed: int, splits: Path, features: Path, output: Path,
          device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    fold = prepare_fold(config, splits, features, device, training=True)
    queries = fold.train
    ratios = {
        mode: config["episode_mode_ratios"][mode] if fold.prior.train_feasible[:, i].any() else 0
        for i, mode in enumerate(MODES)
    }
    sampler = EpisodeSampler(
        fold.prior.train_feasible, ratios, config["episode_batch_size"],
        np.random.default_rng(seed + 113),
        replace_if_insufficient=(
            config["episode_replace_if_insufficient"] or splits.resolve() != SPLIT_DIR
        ),
    )
    model = make_model(fold.data, config, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run_config.json", {**config, "seed": seed})
    history = []
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        losses = []
        for _ in range(config["updates_per_epoch"]):
            selected = torch.as_tensor(sampler.sample(), device=device)
            result = model(
                queries.graphs, queries.indices[0][selected], queries.indices[1][selected],
                queries.topology, queries.plan.select(selected),
            )
            targets = fold.data.targets[fold.episode_pairs[selected]]
            main_loss = torch.nn.functional.mse_loss(result["prediction"], targets)
            aux_loss = torch.nn.functional.mse_loss(result["learned"], targets)
            loss = main_loss + config["learned_aux_weight"] * aux_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"])
            optimizer.step()
            losses.append((float(main_loss.detach()), float(aux_loss.detach())))

        checkpoint = output / f"epoch_{epoch:04d}.pt"
        temporary = checkpoint.with_suffix(".tmp")
        torch.save({
            "epoch": epoch,
            "config": {**config, "seed": seed},
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }, temporary)
        temporary.replace(checkpoint)
        main, aux = np.asarray(losses).mean(axis=0)
        history.append({"epoch": epoch, "train_mse": main, "train_learned_mse": aux})
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        print(f"Epoch {epoch:03d}/{config['epochs']:03d}  loss={main:.5f}  {checkpoint.name}",
              flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, default=50338)
    parser.add_argument("--epochs", type=int, help="Override the default 500 epochs.")
    parser.add_argument("--splits", type=Path, default=SPLIT_DIR)
    parser.add_argument("--features", type=Path, default=FEATURE_DIR)
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    config = load_training_config(args.group, args.fold, args.config_dir)
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        config["epochs"] = args.epochs
    output = args.output or (
        PROJECT_ROOT / "runs" / f"{args.group}_fold{args.fold}_seed{args.seed}_"
        f"{datetime.now():%Y%m%d_%H%M%S_%f}"
    )
    if output.exists():
        parser.error(f"output already exists: {output}")
    train(config, args.seed, args.splits, args.features, output, select_device(args.device))


if __name__ == "__main__":
    main()
