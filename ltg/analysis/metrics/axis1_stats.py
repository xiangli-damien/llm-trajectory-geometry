import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
from scipy.stats import spearmanr, mannwhitneyu

from ..types import MetricDirection
from .evaluate import evaluate_metric


def auroc_signed_best(
    y: np.ndarray,
    s: np.ndarray,
    direction: MetricDirection,
) -> Tuple[float, float]:
    valid = np.isfinite(s)
    if valid.sum() < 10:
        return 0.5, 0.5

    ev = evaluate_metric(y[valid], s[valid], direction)
    au = float(ev["auroc"])
    best = max(au, 1.0 - au)
    return au, best


def layerwise_auroc_table(
    y: np.ndarray,
    series: np.ndarray,
    layer_idx: np.ndarray,
    direction: MetricDirection,
) -> pd.DataFrame:
    rows = []
    for j in range(series.shape[1]):
        valid = np.isfinite(series[:, j])
        if valid.sum() < 10:
            continue
        au, best = auroc_signed_best(y[valid], series[valid, j], direction)
        rows.append({
            "layer_index": int(layer_idx[j]),
            "auroc_signed": au,
            "auroc_best": best,
        })
    return pd.DataFrame(rows)


def bootstrap_ci(
    y: np.ndarray,
    scores: np.ndarray,
    direction: MetricDirection,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
    stratified: bool = True,
) -> Tuple[float, float]:
    valid = np.isfinite(scores)
    if valid.sum() < 10:
        return 0.5, 0.5

    y_valid = y[valid]
    scores_valid = scores[valid]

    rng = np.random.RandomState(seed)
    y_valid = y_valid.astype(np.int32)
    N = len(y_valid)
    lo_q = (1.0 - ci) / 2.0
    hi_q = 1.0 - lo_q

    idx_all = np.arange(N)
    pos = idx_all[y_valid == 1]
    neg = idx_all[y_valid == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5, 0.5

    aucs = np.zeros(n_boot, dtype=np.float32)
    for b in range(n_boot):
        if stratified:
            sp = rng.choice(pos, size=len(pos), replace=True)
            sn = rng.choice(neg, size=len(neg), replace=True)
            sel = np.concatenate([sp, sn])
        else:
            sel = rng.choice(idx_all, size=N, replace=True)
        ev = evaluate_metric(y_valid[sel], scores_valid[sel], direction)
        aucs[b] = float(ev["auroc"])
    return float(np.quantile(aucs, lo_q)), float(np.quantile(aucs, hi_q))


def bootstrap_group_mean_ci(
    x: np.ndarray,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    if len(x) == 0:
        return 0.0, 0.0, 0.0
    if len(x) == 1:
        v = float(x[0])
        return v, v, v

    rng = np.random.RandomState(seed)
    x = x.astype(np.float32)
    mu = float(np.mean(x))
    lo_q = (1.0 - ci) / 2.0
    hi_q = 1.0 - lo_q
    boots = np.zeros(n_boot, dtype=np.float32)
    for b in range(n_boot):
        sel = rng.choice(np.arange(len(x)), size=len(x), replace=True)
        boots[b] = float(np.mean(x[sel]))
    return mu, float(np.quantile(boots, lo_q)), float(np.quantile(boots, hi_q))


def spearman_table(
    metrics_df: pd.DataFrame,
    metric_cols: List[str],
    proxy_cols: List[str],
) -> pd.DataFrame:
    rows = []
    for m in metric_cols:
        if m not in metrics_df.columns:
            continue
        for p in proxy_cols:
            if p not in metrics_df.columns:
                continue
            x = metrics_df[m].to_numpy()
            z = metrics_df[p].to_numpy()
            mask = np.isfinite(x) & np.isfinite(z)
            if mask.sum() < 10:
                continue
            r, pv = spearmanr(x[mask], z[mask])
            rows.append({
                "metric": m,
                "proxy": p,
                "spearman_r": float(r),
                "spearman_p": float(pv),
            })
    return pd.DataFrame(rows)


def compute_effect_size(
    scores: np.ndarray,
    labels: np.ndarray,
    metric_name: str,
) -> Dict[str, float]:
    valid = np.isfinite(scores)
    if valid.sum() < 10:
        return {
            "cohen_d": 0.0,
            "mann_whitney_u": 0.5,
            "mann_whitney_p": 1.0,
            "cliff_delta": 0.0,
        }

    scores = scores[valid]
    labels = labels[valid]

    mask_c = labels == 1
    mask_i = labels == 0

    if not any(mask_c) or not any(mask_i):
        return {
            "cohen_d": 0.0,
            "mann_whitney_u": 0.5,
            "mann_whitney_p": 1.0,
            "cliff_delta": 0.0,
        }

    scores_c = scores[mask_c]
    scores_i = scores[mask_i]

    mean_c = np.mean(scores_c)
    mean_i = np.mean(scores_i)
    std_c = np.std(scores_c, ddof=1)
    std_i = np.std(scores_i, ddof=1)
    n_c = len(scores_c)
    n_i = len(scores_i)

    pooled_std = np.sqrt(((n_c - 1) * std_c ** 2 + (n_i - 1) * std_i ** 2) / (n_c + n_i - 2))
    cohen_d = (mean_c - mean_i) / (pooled_std + 1e-12)

    try:
        u_stat, p_val = mannwhitneyu(scores_c, scores_i, alternative="two-sided")
        u_normalized = u_stat / (n_c * n_i)
    except Exception:
        u_normalized = 0.5
        p_val = 1.0

    cliff_delta = 2.0 * u_normalized - 1.0

    return {
        "cohen_d": float(cohen_d),
        "mann_whitney_u": float(u_normalized),
        "mann_whitney_p": float(p_val),
        "cliff_delta": float(cliff_delta),
    }


def compute_group_stats(
    scores: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    valid = np.isfinite(scores)
    scores = scores[valid]
    labels = labels[valid]

    mask_c = labels == 1
    mask_i = labels == 0

    result = {}

    if np.any(mask_c):
        scores_c = scores[mask_c]
        result["correct"] = {
            "mean": float(np.mean(scores_c)),
            "std": float(np.std(scores_c)),
            "median": float(np.median(scores_c)),
            "n": int(np.sum(mask_c)),
        }
    else:
        result["correct"] = {"mean": 0.0, "std": 0.0, "median": 0.0, "n": 0}

    if np.any(mask_i):
        scores_i = scores[mask_i]
        result["incorrect"] = {
            "mean": float(np.mean(scores_i)),
            "std": float(np.std(scores_i)),
            "median": float(np.median(scores_i)),
            "n": int(np.sum(mask_i)),
        }
    else:
        result["incorrect"] = {"mean": 0.0, "std": 0.0, "median": 0.0, "n": 0}

    return result