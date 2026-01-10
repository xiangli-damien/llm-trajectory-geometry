import numpy as np
from typing import Dict
from sklearn.metrics import roc_auc_score, auc, precision_recall_curve, roc_curve

from ..types import MetricDirection


def normalize_scores(scores: np.ndarray, direction: MetricDirection) -> np.ndarray:
    if direction == MetricDirection.LOWER_BETTER:
        return -scores
    return scores


def sanitize_scores(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float32)
    mask = np.isfinite(s)
    if not np.all(mask):
        median_val = np.median(s[mask]) if np.any(mask) else 0.0
        s = np.where(mask, s, median_val)
    s = np.clip(s, -1e10, 1e10)
    return s


def evaluate_metric(
    labels: np.ndarray,
    scores: np.ndarray,
    direction: MetricDirection = MetricDirection.HIGHER_BETTER,
) -> Dict[str, float]:
    y = np.asarray(labels, dtype=np.int32)
    s = sanitize_scores(scores)

    if len(np.unique(y)) < 2:
        base_rate = float(np.mean(y))
        return {"auroc": 0.5, "aupr": base_rate, "fpr95": 1.0}

    s = normalize_scores(s, direction)

    try:
        auroc = roc_auc_score(y, s)
    except Exception:
        auroc = 0.5

    try:
        p, r, _ = precision_recall_curve(y, s)
        aupr = auc(r, p)
    except Exception:
        aupr = float(np.mean(y))

    try:
        fpr, tpr, _ = roc_curve(y, s)
        mask = tpr >= 0.95
        fpr95 = float(np.min(fpr[mask])) if np.any(mask) else 1.0
    except Exception:
        fpr95 = 1.0

    return {"auroc": float(auroc), "aupr": float(aupr), "fpr95": float(fpr95)}


def compute_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.int32)
    s = sanitize_scores(scores)

    if len(np.unique(y)) < 2:
        return 0.5

    try:
        return float(roc_auc_score(y, s))
    except Exception:
        return 0.5


def compute_aupr(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels, dtype=np.int32)
    s = sanitize_scores(scores)

    if len(np.unique(y)) < 2:
        return float(np.mean(y))

    try:
        p, r, _ = precision_recall_curve(y, s)
        return float(auc(r, p))
    except Exception:
        return float(np.mean(y))


def compute_fpr_at_tpr(labels: np.ndarray, scores: np.ndarray, target_tpr: float = 0.95) -> float:
    y = np.asarray(labels, dtype=np.int32)
    s = sanitize_scores(scores)

    if len(np.unique(y)) < 2:
        return 1.0

    try:
        fpr, tpr, _ = roc_curve(y, s)
        mask = tpr >= target_tpr
        return float(np.min(fpr[mask])) if np.any(mask) else 1.0
    except Exception:
        return 1.0


def evaluate_binary_classification(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    y = np.asarray(labels, dtype=np.int32)
    s = sanitize_scores(scores)

    preds = (s >= threshold).astype(np.int32)

    tp = np.sum((preds == 1) & (y == 1))
    tn = np.sum((preds == 0) & (y == 0))
    fp = np.sum((preds == 1) & (y == 0))
    fn = np.sum((preds == 0) & (y == 1))

    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-12)
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }