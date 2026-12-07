from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .donors import DonorPlan, audit_label_isolation, build_donor_plan
from .model import ReGRAv2
from .utils.dataset import CachedGraphs, FoldData
from .utils.relation_transfer import PairRelationTopology, build_relation_topology
from .utils.retrieval_policy import override_prior, parse_retrieval_rules
from .utils.retrieval_prior import SINGLE_TOP5_NAME, PriorCache, build_prior_from_data


def select_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu for cached-feature inference.")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    return device


@dataclass
class Queries:
    graphs: CachedGraphs
    topology: PairRelationTopology
    indices: tuple[torch.Tensor, torch.Tensor]
    plan: DonorPlan


@dataclass
class PreparedFold:
    data: FoldData
    prior: PriorCache
    test: Queries
    train: Queries | None = None
    episode_pairs: torch.Tensor | None = None


def prepare_fold(config: dict, splits: Path, features: Path, device: torch.device,
                 *, training: bool = False) -> PreparedFold:
    data = FoldData(config, splits, features, device, training=training)
    prior_name = config.get("retrieval_prior", SINGLE_TOP5_NAME)
    base_prior = build_prior_from_data(data, prior_name)
    warm_strategy = config["warm_retrieval_strategy"]
    policies = parse_retrieval_rules(config["selected_retrieval_policies"], warm_strategy)
    prior = override_prior(
        base_prior, data.train, data.test, data.rna_similarity, data.ligand_similarity,
        policies, warm_strategy=warm_strategy,
    )

    def queries(graphs, rows, modes, base, count):
        topology = build_relation_topology(data, graphs, device)
        plan = build_donor_plan(
            data, topology, rows, modes, base, count, prior_name,
            device, policies, warm_strategy=warm_strategy,
        )
        audit_label_isolation(topology, plan)
        rna_lookup = {uid: i for i, uid in enumerate(graphs.rna_uids)}
        ligand_lookup = {uid: i for i, uid in enumerate(graphs.ligand_uids)}
        indices = (
            torch.as_tensor([rna_lookup[uid] for uid in rows.rna_uid], device=device),
            torch.as_tensor([ligand_lookup[uid] for uid in rows.ligand_uid], device=device),
        )
        return Queries(graphs, topology, indices, plan)

    test = queries(data.eval_graphs, data.test, prior.test_mode, prior.test_base, prior.test_count)
    if not training:
        return PreparedFold(data, prior, test)
    pairs, modes = np.where(prior.train_feasible)
    train = queries(
        data.train_graphs, data.train.iloc[pairs].reset_index(drop=True), modes,
        prior.train_base[pairs, modes], prior.train_count[pairs, modes],
    )
    return PreparedFold(data, prior, test, train, torch.as_tensor(pairs, device=device))


def make_model(data: FoldData, config: dict, device: torch.device) -> ReGRAv2:
    return ReGRAv2(
        data.prior_dim, data.rna_prior_dim, data.rna_cls_dim, data.molecule_cls_dim,
        float(data.targets.mean()), float(data.targets.std(unbiased=False)), config,
    ).to(device)


@torch.inference_mode()
def predict(model: ReGRAv2, queries: Queries) -> np.ndarray:
    model.eval()
    encoded = model.encode(queries.graphs)
    parts = []
    for start in range(0, len(queries.plan.base), 128):
        rows = torch.arange(start, min(start + 128, len(queries.plan.base)),
                            device=queries.plan.base.device)
        result = model.predict(
            encoded, queries.indices[0][rows], queries.indices[1][rows],
            queries.topology, queries.plan.select(rows),
        )
        parts.append(result["prediction"].cpu())
    return torch.cat(parts).numpy()
