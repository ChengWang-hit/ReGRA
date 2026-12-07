from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if (
        len(truth) != len(pred)
        or len(truth) < 2
        or not np.isfinite(truth).all()
        or not np.isfinite(pred).all()
    ):
        raise ValueError("Metrics require aligned, finite arrays with at least two observations")
    residual = truth - pred
    pcc = float(pearsonr(truth, pred).statistic) if np.std(truth) and np.std(pred) else float("nan")
    scc = (
        float(spearmanr(truth, pred).statistic)
        if len(np.unique(truth)) > 1 and len(np.unique(pred)) > 1
        else float("nan")
    )
    return {"pcc": pcc, "scc": scc, "rmse": float(np.sqrt(np.mean(residual**2)))}
