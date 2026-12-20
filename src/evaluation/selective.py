"""Selective prediction curves for image-class decisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..data.common import LABELS
from ..training.metrics import tune_thresholds
from .predictions import load_prediction_csv

DEFAULT_CONFIDENCE_THRESHOLDS = tuple(round(float(value), 2) for value in np.arange(0.50, 1.00, 0.05))


def _threshold_vector(thresholds, num_labels: int) -> np.ndarray:
    if np.ndim(thresholds) == 0:
        values = np.full(num_labels, float(thresholds), dtype=np.float64)
    else:
        values = np.asarray(thresholds, dtype=np.float64)
        if values.shape != (num_labels,):
            raise ValueError("threshold vector length does not match number of labels")
    if ((values < 0.0) | (values > 1.0)).any():
        raise ValueError("thresholds must be in [0, 1]")
    return values


def decision_confidence(probabilities, *, thresholds=0.5) -> tuple[np.ndarray, np.ndarray]:
    """Return binary predictions and probability-of-predicted-class confidence."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2:
        raise ValueError("probabilities must be a 2D array")
    if probabilities.size == 0:
        raise ValueError("probabilities must not be empty")
    if (probabilities < 0.0).any() or (probabilities > 1.0).any():
        raise ValueError("probabilities must be in [0, 1]")
    thresholds_array = _threshold_vector(thresholds, probabilities.shape[1])
    predictions = (probabilities >= thresholds_array.reshape(1, -1)).astype(np.int64)
    confidence = np.where(predictions == 1, probabilities, 1.0 - probabilities)
    return predictions, confidence


def selective_prediction_curve(
    targets,
    probabilities,
    *,
    thresholds=0.5,
    confidence_thresholds=None,
) -> list[dict]:
    """Compute coverage and accepted accuracy as the decision-confidence threshold rises."""
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if targets.ndim != 2 or probabilities.shape != targets.shape:
        raise ValueError("targets and probabilities must be same-shaped 2D arrays")
    if targets.size == 0:
        raise ValueError("targets and probabilities must not be empty")
    predictions, confidence = decision_confidence(probabilities, thresholds=thresholds)
    correct = predictions == targets
    total = int(correct.size)
    if confidence_thresholds is None:
        confidence_thresholds = DEFAULT_CONFIDENCE_THRESHOLDS
    rows = []
    for threshold in confidence_thresholds:
        threshold = float(threshold)
        if threshold < 0.0 or threshold > 1.0:
            raise ValueError("confidence thresholds must be in [0, 1]")
        accepted = confidence >= threshold
        accepted_count = int(accepted.sum())
        coverage = accepted_count / total
        if accepted_count:
            accepted_accuracy = float(correct[accepted].mean())
            accepted_errors = int((~correct[accepted]).sum())
        else:
            accepted_accuracy = None
            accepted_errors = 0
        rows.append(
            {
                "confidence_threshold": round(threshold, 4),
                "accepted_decisions": accepted_count,
                "total_decisions": total,
                "coverage": round(coverage, 4),
                "accepted_accuracy": None if accepted_accuracy is None else round(accepted_accuracy, 4),
                "accepted_errors": accepted_errors,
            }
        )
    return rows


def select_confidence_threshold(curve: list[dict], *, min_coverage: float) -> dict:
    """Pick the highest confidence threshold whose validation coverage meets min_coverage."""
    if not (0.0 < float(min_coverage) <= 1.0):
        raise ValueError("min_coverage must be in (0, 1]")
    eligible = [
        row
        for row in curve
        if row["accepted_accuracy"] is not None and row["coverage"] >= float(min_coverage)
    ]
    if not eligible:
        raise ValueError("No confidence threshold meets the requested minimum coverage")
    return max(eligible, key=lambda row: row["confidence_threshold"])


def select_operating_point(result: dict, branch: str, min_coverage: float) -> dict:
    """Map the validation-selected confidence threshold to the matching holdout curve row."""
    validation_curve = result[f"validation_at_{branch}"]
    holdout_curve = result[f"holdout_at_{branch}"]
    try:
        selected = select_confidence_threshold(validation_curve, min_coverage=min_coverage)
    except ValueError as exc:
        return {
            "min_validation_coverage": float(min_coverage),
            "selected_confidence_threshold": None,
            "validation": None,
            "holdout": None,
            "reason": str(exc),
        }
    threshold = float(selected["confidence_threshold"])
    holdout = next(
        (row for row in holdout_curve if abs(float(row["confidence_threshold"]) - threshold) < 1e-9),
        None,
    )
    return {
        "min_validation_coverage": float(min_coverage),
        "selected_confidence_threshold": threshold,
        "validation": selected,
        "holdout": holdout,
        "reason": None,
    }


def evaluate_selective_prediction_csv(
    validation_predictions: Path | str,
    holdout_predictions: Path | str,
    *,
    labels: tuple[str, ...] = LABELS,
    confidence_thresholds=None,
) -> dict:
    """Tune per-class thresholds on validation CSV and compare validation/holdout curves."""
    _, validation_targets, validation_probabilities = load_prediction_csv(validation_predictions, labels=labels)
    _, holdout_targets, holdout_probabilities = load_prediction_csv(holdout_predictions, labels=labels)
    tuned = tune_thresholds(validation_targets, validation_probabilities)
    thresholds = [float(value) for value in confidence_thresholds] if confidence_thresholds is not None else None
    return {
        "confidence_thresholds": list(DEFAULT_CONFIDENCE_THRESHOLDS) if thresholds is None else thresholds,
        "tuned_thresholds": {label: float(value) for label, value in zip(labels, tuned)},
        "validation_at_0.5": selective_prediction_curve(
            validation_targets,
            validation_probabilities,
            thresholds=0.5,
            confidence_thresholds=thresholds,
        ),
        "validation_at_tuned": selective_prediction_curve(
            validation_targets,
            validation_probabilities,
            thresholds=tuned,
            confidence_thresholds=thresholds,
        ),
        "holdout_at_0.5": selective_prediction_curve(
            holdout_targets,
            holdout_probabilities,
            thresholds=0.5,
            confidence_thresholds=thresholds,
        ),
        "holdout_at_tuned": selective_prediction_curve(
            holdout_targets,
            holdout_probabilities,
            thresholds=tuned,
            confidence_thresholds=thresholds,
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate selective prediction from saved prediction CSVs.")
    parser.add_argument("--validation-predictions", type=Path, required=True)
    parser.add_argument("--holdout-predictions", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args(argv)
    result = evaluate_selective_prediction_csv(args.validation_predictions, args.holdout_predictions)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
