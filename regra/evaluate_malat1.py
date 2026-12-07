"""Predict the three MALAT1 pairs with the released weights and reproduce Table 5."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from .donors import audit_label_isolation, build_donor_plan
from .runtime import Queries, make_model, predict, select_device
from .utils.dataset import _batch_graphs
from .utils.graphs import load_graphs
from .utils.io import read_json, sha256_text
from .utils.metrics import regression_metrics
from .utils.paths import CHECKPOINT_DIR, CONFIG_DIR, FEATURE_DIR, PROJECT_ROOT, RAW_DIR, SPLIT_DIR
from .utils.relation_transfer import build_relation_topology
from .utils.retrieval_policy import RetrievalRule, select_policy_donors
from .utils.similarity import SimilarityTable, load_all_similarity

COMPOUNDS = ("PINAD-1", "PINAD-2", "PINAD-1.2")
METRICS = ("pcc", "scc", "rmse")


def case_inputs(directory: Path):
    compounds = pd.read_csv(directory / "compounds.csv")
    if compounds.compound_id.tolist() != list(COMPOUNDS):
        raise ValueError(
            "Expected the three non-FAM compounds in PINAD-1, PINAD-2, PINAD-1.2 order"
        )
    lines = (directory / "rna.fasta").read_text().splitlines()
    if not lines or not lines[0].startswith(">") or any(line.startswith(">") for line in lines[1:]):
        raise ValueError("Expected one MALAT1 FASTA record")
    sequence = "".join(lines[1:]).upper().replace("T", "U")
    if len(sequence) != 59 or set(sequence) - set("ACGU"):
        raise ValueError("Expected the unlabelled 59-nt MALAT1 triplex sequence")
    return compounds, sequence


def cached_graphs(entities: Path, features: Path, config: dict):
    return load_graphs(
        prepared_dir=entities,
        rna_dir=features / "rna_graph",
        molecule_dir=features / "molecule_graph",
        contrafold_dir=features / "contrafold",
        atomic_dir=features / "unimol2_atoms",
        rinalmo_dir=features / "rinalmo_giga",
        unimol_cls_dir=features / "unimol2_cls",
        rna_prior=config["rna_prior"],
        rna_cls=config["rna_cls"],
        molecule_cls=config["molecule_cls"],
    )


def prepare_reference(args, config: dict, device: torch.device):
    """Construct the full R-SIM reference library and unlabelled external queries."""
    compounds, sequence = case_inputs(args.data)
    case_features = args.case_features or args.features / "malat1"
    case_entities = args.case_entities or case_features / "entities"
    similarity = args.case_similarity or case_features / "query_similarity.npz"
    reference_features = args.reference_features or args.features / "rsim_bl"
    required = [
        similarity,
        case_entities / "rna_entities.parquet",
        case_entities / "ligand_entities.parquet",
        case_entities / "query_pairs.parquet",
        case_features / "rna_graph/manifest.json",
        reference_features / "rna_graph/manifest.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "MALAT1 and R-SIM feature caches are required before inference. "
            "Expected data/features/malat1/ and data/features/rsim_bl/. "
            "First missing file: " + missing[0]
        )
    train = pd.read_parquet(args.reference_data / "affinity_records.parquet")
    train_rna = pd.read_parquet(args.reference_entities / "rna_entities.parquet")
    train_ligand = pd.read_parquet(args.reference_entities / "ligand_entities.parquet")
    query_rna = pd.read_parquet(case_entities / "rna_entities.parquet")
    query_ligand = pd.read_parquet(case_entities / "ligand_entities.parquet")
    query = pd.read_parquet(case_entities / "query_pairs.parquet")
    if len(train) != 1439 or not train.entry_id.is_unique or not np.isfinite(train.pKd).all():
        raise ValueError("The reference library must contain all 1,439 R-SIM measurements")
    if (
        len(query_rna) != 1
        or len(query_ligand) != 3
        or len(query) != 3
        or query.compound_id.tolist() != list(COMPOUNDS)
    ):
        raise ValueError("MALAT1 cache must contain one RNA and three molecules/queries")
    if any("pkd" in column.lower() or column.lower().startswith("kd") for column in query):
        raise ValueError("Cached query inputs must not contain affinity labels")
    if query_rna.iloc[0].normalized_sequence != sequence or query_rna.iloc[
        0
    ].rna_uid != sha256_text(sequence):
        raise ValueError("MALAT1 RNA cache differs from data/raw/MALAT1/rna.fasta")
    for row in compounds.itertuples(index=False):
        pair = query.loc[query.compound_id.eq(row.compound_id)].iloc[0]
        ligand = query_ligand.loc[query_ligand.ligand_entity_id.eq(pair.ligand_entity_id)]
        if len(ligand) != 1 or ligand.iloc[0].canonical_smiles != row.canonical_smiles:
            raise ValueError(f"Cached molecular structure differs for {row.compound_id}")
        if pair.ligand_uid != sha256_text(row.canonical_smiles):
            raise ValueError(f"Cached molecule UID differs for {row.compound_id}")
        if (
            pair.rna_uid != sha256_text(sequence)
            or pair.rna_entity_id != query_rna.iloc[0].rna_entity_id
        ):
            raise ValueError(f"Cached RNA UID differs for {row.compound_id}")
    if (
        set(train.rna_uid) & set(query.rna_uid)
        or set(train.ligand_uid) & set(query.ligand_uid)
        or set(train.entry_id) & set(query.entry_id)
    ):
        raise ValueError("The three MALAT1 pairs must be double cold-start queries")
    rna, ligand, prior_dim = cached_graphs(args.reference_entities, reference_features, config)
    external_rna, external_ligand, external_dim = cached_graphs(
        case_entities, case_features, config
    )
    if external_dim != prior_dim:
        raise ValueError("Case and R-SIM feature dimensions differ")
    rna.update(external_rna)
    ligand.update(external_ligand)
    rna_ids, rna_scores = load_all_similarity(
        "rna", reference_features / "similarity", args.reference_entities
    )
    ligand_ids, ligand_scores = load_all_similarity(
        "ligand", reference_features / "similarity", args.reference_entities
    )
    if rna_ids != tuple(train_rna.rna_entity_id) or ligand_ids != tuple(
        train_ligand.ligand_entity_id
    ):
        raise ValueError("Reference similarity columns differ from the reference entity tables")
    with np.load(similarity, allow_pickle=False) as arrays:
        external_rna_scores, external_ligand_scores = arrays["rna"].copy(), arrays["ligand"].copy()
    if external_rna_scores.shape != (1, len(rna_ids)) or external_ligand_scores.shape != (
        3,
        len(ligand_ids),
    ):
        raise ValueError("External similarity matrices must be query-by-reference-entity arrays")
    for scores in (external_rna_scores, external_ligand_scores):
        if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
            raise ValueError("Invalid cached query-to-reference similarities")
    rna_to_uid = dict(
        zip(
            pd.concat([train_rna, query_rna]).rna_entity_id,
            pd.concat([train_rna, query_rna]).rna_uid,
        )
    )
    ligand_to_uid = dict(
        zip(
            pd.concat([train_ligand, query_ligand]).ligand_entity_id,
            pd.concat([train_ligand, query_ligand]).ligand_uid,
        )
    )
    graphs = _batch_graphs(
        rna,
        ligand,
        train.rna_uid.tolist() + query.rna_uid.tolist(),
        train.ligand_uid.tolist() + query.ligand_uid.tolist(),
        device,
    )
    data = SimpleNamespace(
        train=train,
        test=query,
        eval_graphs=graphs,
        rna_to_uid=rna_to_uid,
        ligand_to_uid=ligand_to_uid,
        targets=torch.tensor(train.pKd.to_numpy(dtype=np.float32), device=device),
        prior_dim=prior_dim,
        rna_prior_dim=next(iter(rna.values())).node_embedding.shape[1],
        rna_cls_dim=next(iter(rna.values())).cls_embedding.shape[1],
        molecule_cls_dim=next(iter(ligand.values())).cls_embedding.shape[1],
        rna_similarity=SimilarityTable(
            rna_ids, tuple(query_rna.rna_entity_id), rna_scores, external_rna_scores
        ),
        ligand_similarity=SimilarityTable(
            ligand_ids, tuple(query_ligand.ligand_entity_id), ligand_scores, external_ligand_scores
        ),
    )
    topology = build_relation_topology(data, graphs, device)
    rule = RetrievalRule(**read_json(CONFIG_DIR / "test_malat1.json")["double"])
    policies = (RetrievalRule(max_k=10), RetrievalRule(max_k=5), RetrievalRule(max_k=5), rule)
    rna_columns = [rna_ids.index(key) for key in train.rna_entity_id]
    ligand_columns = [ligand_ids.index(key) for key in train.ligand_entity_id]
    base, count = [], []
    for row in query.itertuples(index=False):
        prior, donors, _ = select_policy_donors(
            row.rna_entity_id,
            row.ligand_entity_id,
            train.rna_entity_id.to_numpy(dtype=str),
            train.ligand_entity_id.to_numpy(dtype=str),
            train.pKd.to_numpy(dtype=float),
            data.rna_similarity.score(row.rna_entity_id)[rna_columns],
            data.ligand_similarity.score(row.ligand_entity_id)[ligand_columns],
            3,
            rule,
            warm_strategy=config["warm_retrieval_strategy"],
        )
        base.append(prior)
        count.append(len(donors))
    plan = build_donor_plan(
        data,
        topology,
        query,
        np.full(3, 3),
        np.asarray(base, dtype=np.float32),
        np.asarray(count),
        config.get("retrieval_prior", "S227"),
        device,
        policies,
        warm_strategy=config["warm_retrieval_strategy"],
    )
    audit_label_isolation(topology, plan)
    rna_lookup = {uid: i for i, uid in enumerate(graphs.rna_uids)}
    ligand_lookup = {uid: i for i, uid in enumerate(graphs.ligand_uids)}
    indices = (
        torch.tensor([rna_lookup[uid] for uid in query.rna_uid], device=device),
        torch.tensor([ligand_lookup[uid] for uid in query.ligand_uid], device=device),
    )
    return data, Queries(graphs, topology, indices, plan)


def evaluate(args):
    device = select_device(args.device)
    paths = [
        args.checkpoints / "MALAT1" / f"seed_{seed}" / f"MALAT1_seed{seed}.pt" for seed in (1, 2, 3)
    ]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing MALAT1 checkpoint: {path}. Use --bundle malat1 to extract the released weights."
            )
    config = read_json(CONFIG_DIR / "model.json")
    data, queries = prepare_reference(args, config, device)
    model = make_model(data, config, device)
    all_predictions = []
    for seed, path in enumerate(paths, 1):
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        prediction = predict(model, queries)
        if prediction.shape != (3,) or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid predictions from MALAT1 seed {seed}")
        all_predictions.append(
            pd.DataFrame(
                {
                    "seed": seed,
                    "entry_id": data.test.entry_id,
                    "compound_id": data.test.compound_id,
                    "predicted_pKd": prediction,
                }
            )
        )
        print(f"MALAT1 seed {seed}: inference complete", flush=True)
    # Experimental labels are loaded only after all three models have predicted.
    truth = (
        pd.read_csv(args.data / "ground_truth.csv")
        .set_index("compound_id")
        .loc[list(COMPOUNDS)]
        .reset_index()
    )
    if not np.isfinite(truth.Kd_uM).all() or (truth.Kd_uM <= 0).any():
        raise ValueError("Experimental Kd values must be positive micromolar values")
    derived = 6 - np.log10(truth.Kd_uM.to_numpy(dtype=float))
    np.testing.assert_allclose(truth.pKd, derived, rtol=0, atol=1e-10)
    predictions = pd.concat(all_predictions, ignore_index=True).merge(
        truth[["compound_id", "pKd"]].rename(columns={"pKd": "true_pKd"}),
        on="compound_id",
        validate="many_to_one",
        sort=False,
    )
    seed_rows = [
        {"seed": seed, **regression_metrics(frame.true_pKd, frame.predicted_pKd)}
        for seed, frame in predictions.groupby("seed", sort=False)
    ]
    metrics = pd.DataFrame(seed_rows)
    summary = (
        predictions.groupby("compound_id", sort=False)
        .agg(
            true_pKd=("true_pKd", "first"),
            mean_pred_pKd=("predicted_pKd", "mean"),
            std_pred_pKd=("predicted_pKd", "std"),
        )
        .reset_index()
    )
    expected = pd.read_csv(args.reference_summary)
    if expected.compound_id.tolist() != list(COMPOUNDS):
        raise ValueError("The published MALAT1 table must contain the three case compounds")
    comparison = summary.merge(
        expected, on="compound_id", suffixes=("", "_reference"), validate="one_to_one"
    )
    for name in ("true_pKd", "mean_pred_pKd", "std_pred_pKd"):
        comparison[name + "_matches"] = (
            comparison[name]
            .map("{:.3f}".format)
            .eq(comparison[name + "_reference"].map("{:.3f}".format))
        )
    args.output.mkdir(parents=True, exist_ok=False)
    predictions.to_csv(args.output / "predictions_by_seed.csv", index=False)
    metrics.to_csv(args.output / "metrics_by_seed.csv", index=False)
    summary.to_csv(args.output / "malat1_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                **{name + "_mean": float(metrics[name].mean()) for name in METRICS},
                **{name + "_sd": float(metrics[name].std(ddof=1)) for name in METRICS},
            }
        ]
    ).to_csv(args.output / "metrics_summary.csv", index=False)
    comparison.to_csv(args.output / "comparison.csv", index=False)
    if (
        not comparison[
            [name + "_matches" for name in ("true_pKd", "mean_pred_pKd", "std_pred_pKd")]
        ]
        .all()
        .all()
    ):
        raise ValueError(
            f"MALAT1 predictions differ from Table 5; see {args.output / 'comparison.csv'}"
        )
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("Table 5: all measured values, prediction means and sample SDs match at three decimals.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=RAW_DIR / "MALAT1")
    parser.add_argument("--checkpoints", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--features", type=Path, default=FEATURE_DIR)
    parser.add_argument("--case-features", type=Path)
    parser.add_argument("--case-entities", type=Path)
    parser.add_argument("--case-similarity", type=Path)
    parser.add_argument("--reference-data", type=Path, default=SPLIT_DIR / "rsim_cv")
    parser.add_argument("--reference-entities", type=Path, default=SPLIT_DIR / "rsim_bl")
    parser.add_argument("--reference-features", type=Path)
    parser.add_argument(
        "--reference-summary", type=Path, default=PROJECT_ROOT / "results/malat1_summary.csv"
    )
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/malat1_evaluation")
    parser.add_argument("--device", default="auto")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
