"""Multi-label metrics and validation threshold tuning."""

from __future__ import annotations

import numpy as np

from ..data.common import LABELS


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def compute_metrics(
    targets,
    probabilities,
    *,
    threshold=0.5,
    labels: tuple[str, ...] = LABELS,
) -> dict:
    """Compute per-class and aggregate multi-label metrics."""
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if targets.ndim != 2 or probabilities.ndim != 2:
        raise ValueError("targets and probabilities must be 2D arrays")
    if targets.shape != probabilities.shape:
        raise ValueError("targets and probabilities must have the same shape")
    num_classes = targets.shape[1]
    if len(labels) != num_classes:
        raise ValueError("labels length does not match number of columns")

    if np.ndim(threshold) == 0:
        thresholds = np.full(num_classes, float(threshold), dtype=np.float64)
    else:
        thresholds = np.asarray(threshold, dtype=np.float64)
        if thresholds.shape != (num_classes,):
            raise ValueError("threshold vector length does not match number of classes")

    predictions = (probabilities >= thresholds.reshape(1, -1)).astype(np.int64)

    per_class = {}
    f1_values = []
    precision_values = []
    recall_values = []
    total_tp = total_fp = total_fn = 0
    for index, label in enumerate(labels):
        true_column = targets[:, index]
        pred_column = predictions[:, index]
        tp = int(np.sum((true_column == 1) & (pred_column == 1)))
        fp = int(np.sum((true_column == 0) & (pred_column == 1)))
        fn = int(np.sum((true_column == 1) & (pred_column == 0)))
        tn = int(np.sum((true_column == 0) & (pred_column == 0)))
        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        f1 = _safe_divide(2 * precision * recall, precision + recall)
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": int(tp + fn),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }
        f1_values.append(f1)
        precision_values.append(precision)
        recall_values.append(recall)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    micro_precision = _safe_divide(total_tp, total_tp + total_fp)
    micro_recall = _safe_divide(total_tp, total_tp + total_fn)
    micro_f1 = _safe_divide(2 * micro_precision * micro_recall, micro_precision + micro_recall)

    return {
        "num_samples": int(targets.shape[0]),
        "thresholds": {label: round(float(value), 4) for label, value in zip(labels, thresholds)},
        "per_class": per_class,
        "macro_precision": round(float(np.mean(precision_values)), 4),
        "macro_recall": round(float(np.mean(recall_values)), 4),
        "macro_f1": round(float(np.mean(f1_values)), 4),
        "micro_precision": round(float(micro_precision), 4),
        "micro_recall": round(float(micro_recall), 4),
        "micro_f1": round(float(micro_f1), 4),
        "subset_accuracy": round(float(np.mean(np.all(predictions == targets, axis=1))), 4),
        "hamming_loss": round(float(np.mean(predictions != targets)), 4),
        "mean_true_labels": round(float(np.mean(np.sum(targets, axis=1))), 4),
        "mean_predicted_labels": round(float(np.mean(np.sum(predictions, axis=1))), 4),
    }


def tune_thresholds(
    targets,
    probabilities,
    *,
    grid=None,
) -> list[float]:
    """Pick one F1-maximizing threshold per label on validation probabilities."""
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if grid is None:
        grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    grid = [float(value) for value in grid]
    thresholds = []
    for index in range(targets.shape[1]):
        true_column = targets[:, index]
        prob_column = probabilities[:, index]
        best_threshold = 0.5
        best_score = -1.0
        for threshold in grid:
            pred = (prob_column >= threshold).astype(np.int64)
            tp = int(np.sum((true_column == 1) & (pred == 1)))
            fp = int(np.sum((true_column == 0) & (pred == 1)))
            fn = int(np.sum((true_column == 1) & (pred == 0)))
            precision = _safe_divide(tp, tp + fp)
            recall = _safe_divide(tp, tp + fn)
            f1 = _safe_divide(2 * precision * recall, precision + recall)
            if f1 > best_score + 1e-12 or (
                abs(f1 - best_score) <= 1e-12
                and abs(threshold - 0.5) < abs(best_threshold - 0.5)
            ):
                best_score = f1
                best_threshold = threshold
        thresholds.append(round(best_threshold, 4))
    return thresholds
