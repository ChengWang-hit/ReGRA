"""Select training-set neighbors with rules configured for each pair type."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .retrieval_prior import MODES, PriorCache
from .similarity import SimilarityTable

MAX_K = 20
WARM_PRODUCT = "all_pairs_product"
WARM_UNION = "shared_endpoint_union"


@dataclass(frozen=True)
class RetrievalRule:
    max_k: int = MAX_K
    min_k: int = 0
    min_score: float | None = None
    relative_threshold: float | None = None
    cumulative_score_fraction: float | None = None
    use_base_prior: bool = False

    def __post_init__(self) -> None:
        if type(self.max_k) is not int or not 1 <= self.max_k <= MAX_K:
            raise ValueError(f"max_k must be an integer between 1 and {MAX_K}")
        if type(self.min_k) is not int or not 0 <= self.min_k <= self.max_k:
            raise ValueError("min_k must be an integer between 0 and max_k")
        if type(self.use_base_prior) is not bool:
            raise ValueError("use_base_prior must be a boolean")
        cutoffs = {
            "min_score": self.min_score,
            "relative_threshold": self.relative_threshold,
            "cumulative_score_fraction": self.cumulative_score_fraction,
        }
        active = {name: value for name, value in cutoffs.items() if value is not None}
        if len(active) > 1:
            raise ValueError("Specify at most one score cutoff per rule")
        for name, value in active.items():
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.cumulative_score_fraction == 0:
            raise ValueError("cumulative_score_fraction must be positive")
        if self.use_base_prior and (self.max_k != MAX_K or self.min_k or active):
            raise ValueError("The base prior uses its own neighbor settings")


BASE_PRIOR_RULE = RetrievalRule(use_base_prior=True)


def _legacy_rule(policy: str, mode: str) -> RetrievalRule:
    """Read the policy names embedded in released checkpoints."""
    if policy == "existing_prior":
        return BASE_PRIOR_RULE
    if policy == "fixed_current":
        return RetrievalRule(max_k=5 if mode in ("rna_cold", "ligand_cold") else 10)
    family, _, value = policy.partition("_")
    if family == "fixed":
        return RetrievalRule(max_k=int(value))
    cutoff_fields = {
        "absolute": "min_score",
        "relative": "relative_threshold",
        "mass": "cumulative_score_fraction",
    }
    cutoff, _, suffix = value.partition("_")
    if family not in cutoff_fields or suffix not in ("", "min5"):
        raise ValueError(f"Unknown retrieval rule: {policy}")
    return RetrievalRule(min_k=5 if suffix else 0, **{cutoff_fields[family]: float(cutoff)})


def parse_retrieval_rules(
    policies: dict[str, dict | str], warm_strategy: str,
) -> tuple[RetrievalRule, ...]:
    if set(policies) != set(MODES):
        raise ValueError(f"Specify one retrieval rule for each pair type: {', '.join(MODES)}")
    rules = []
    for mode in MODES:
        value = policies[mode]
        if isinstance(value, str):
            rule = _legacy_rule(value, mode)
        else:
            rule = RetrievalRule(**value)
        if mode == "warm" and warm_strategy == WARM_UNION and rule.use_base_prior:
            rule = RetrievalRule(max_k=10)
        rules.append(rule)
    return tuple(rules)


def select_policy_donors(
    query_rna: str,
    query_ligand: str,
    donor_rna: np.ndarray,
    donor_ligand: np.ndarray,
    donor_y: np.ndarray,
    rna_score: np.ndarray,
    ligand_score: np.ndarray,
    mode: int,
    rule: RetrievalRule,
    *,
    diagnostics: dict | None = None,
    warm_strategy: str = WARM_PRODUCT,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Match the policy search, including its valid-donor fallback."""
    if warm_strategy not in (WARM_PRODUCT, WARM_UNION):
        raise ValueError(f"Unknown warm retrieval strategy: {warm_strategy}")
    same_rna = donor_rna == query_rna
    same_ligand = donor_ligand == query_ligand
    if mode == 0:
        eligible = (same_rna ^ same_ligand) if warm_strategy == WARM_UNION else ~(same_rna & same_ligand)
    elif mode == 1:
        eligible = ~same_rna & same_ligand
    elif mode == 2:
        eligible = same_rna & ~same_ligand
    elif mode == 3:
        eligible = ~(same_rna | same_ligand)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if mode == 0 and warm_strategy == WARM_UNION:
        score = np.where(same_rna, ligand_score, rna_score)
        valid = eligible & (score > 0)
    elif mode in (1, 2):
        score = rna_score if mode == 1 else ligand_score
        valid = eligible & (score > 0)
    else:
        score = rna_score * ligand_score
        valid = eligible & (rna_score > 0) & ((ligand_score >= 0.10) if mode != 3 else True)
    order = np.argsort(-score, kind="stable")
    ranked_valid = valid[order]
    rank = np.cumsum(ranked_valid)
    pool = ranked_valid & (rank <= rule.max_k)
    ranked_score = score[order]
    first = ranked_valid & (rank == 1)

    if rule.relative_threshold is not None:
        best = float(np.sum(ranked_score * first))
        selected = pool & (ranked_score >= rule.relative_threshold * best)
    elif rule.cumulative_score_fraction is not None:
        pool_score = pool * ranked_score
        before = np.cumsum(pool_score) - pool_score
        selected = pool & (before < rule.cumulative_score_fraction * pool_score.sum())
    elif rule.min_score is not None:
        selected = pool & (ranked_score >= rule.min_score)
    else:
        selected = pool.copy()
    selected |= pool & (rank <= rule.min_k)

    before_fallback = int(selected.sum())
    if not selected.any():
        selected = first
    indices = order[selected]
    weights = score[indices].astype(np.float64)
    if len(indices) and weights.sum() > 0:
        weights /= weights.sum()
        prediction = float(weights @ donor_y[indices])
    else:
        prediction = float(donor_y[eligible].mean() if eligible.any() else donor_y.mean())
    if diagnostics is not None:
        diagnostics.update(
            valid_candidates=int(valid.sum()), selected_before_fallback=before_fallback,
            selected_count=len(indices), no_valid_candidates=not bool(valid.any()),
            threshold_fallback=bool(valid.any()) and before_fallback == 0,
            scores=score[indices].copy(),
        )
    return prediction, indices, weights


def override_prior(
    base: PriorCache,
    train: pd.DataFrame,
    test: pd.DataFrame,
    rna_table: SimilarityTable,
    ligand_table: SimilarityTable,
    policies: tuple[RetrievalRule, ...],
    selection: str = "fixed_fold_config",
    warm_strategy: str = WARM_PRODUCT,
) -> PriorCache:
    """Replace only chosen modes; preserve train/test rows and feasibility."""
    if len(policies) != len(MODES):
        raise ValueError("A policy is required for each support mode")
    donor_rna = train.rna_entity_id.to_numpy(dtype=str)
    donor_ligand = train.ligand_entity_id.to_numpy(dtype=str)
    donor_y = train.pKd.to_numpy(dtype=np.float64)
    rna_columns = [rna_table.train_ids.index(key) for key in donor_rna]
    ligand_columns = [ligand_table.train_ids.index(key) for key in donor_ligand]
    train_base, train_count = base.train_base.copy(), base.train_count.copy()
    test_base, test_count = base.test_base.copy(), base.test_count.copy()

    def update(records: pd.DataFrame, values: np.ndarray, counts: np.ndarray, modes: np.ndarray):
        for row, (rna_id, ligand_id, mode) in enumerate(
            zip(records.rna_entity_id, records.ligand_entity_id, modes, strict=True)
        ):
            rule = policies[mode]
            if rule.use_base_prior:
                continue
            prediction, indices, _ = select_policy_donors(
                rna_id, ligand_id, donor_rna, donor_ligand, donor_y,
                rna_table.score(rna_id)[rna_columns],
                ligand_table.score(ligand_id)[ligand_columns],
                int(mode), rule, warm_strategy=warm_strategy,
            )
            values[row] = prediction
            counts[row] = len(indices)

    for mode in range(len(MODES)):
        update(
            train,
            train_base[:, mode],
            train_count[:, mode],
            np.full(len(train), mode, dtype=np.int8),
        )
    update(test, test_base, test_count, base.test_mode)
    fingerprint = policy_fingerprint(base, policies, selection, warm_strategy)
    return PriorCache(
        base.train_entry_ids, base.test_entry_ids, train_base, base.train_feasible,
        train_count, test_base, base.test_mode, test_count, fingerprint,
    )


def policy_fingerprint(base: PriorCache, policies: tuple[RetrievalRule, ...], selection: str,
                       warm_strategy: str = WARM_PRODUCT) -> str:
    payload = {
        "retrieval_variant": "double_cold_no_ligand_floor",
        "base": base.fingerprint,
        "policies": {mode: asdict(rule) for mode, rule in zip(MODES, policies, strict=True)},
        "selection": selection,
    }
    if warm_strategy != WARM_PRODUCT:
        payload["warm_strategy"] = warm_strategy
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
