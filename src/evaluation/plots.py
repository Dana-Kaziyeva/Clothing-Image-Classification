"""Plot calibration and selective-prediction figures for evaluation reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .calibration import calibration_metrics


def reliability_bins(targets, probabilities, *, n_bins: int = 10) -> list[dict]:
    """Return equal-width reliability bins over all image-label entries."""
    targets = np.asarray(targets, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if targets.ndim != 2 or targets.shape != probabilities.shape:
        raise ValueError("targets and probabilities must be same-shaped 2D arrays")
    if targets.size == 0:
        raise ValueError("targets and probabilities must not be empty")
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    flat_targets = targets.ravel()
    flat_probabilities = np.clip(probabilities.ravel(), 1e-12, 1.0 - 1e-12)
    bin_indices = np.minimum((flat_probabilities * n_bins).astype(np.int64), n_bins - 1)
    rows = []
    for bin_index in range(n_bins):
        mask = bin_indices == bin_index
        count = int(mask.sum())
        if count == 0:
            continue
        rows.append(
            {
                "bin_lower": round(bin_index / n_bins, 4),
                "bin_upper": round((bin_index + 1) / n_bins, 4),
                "count": count,
                "mean_confidence": round(float(flat_probabilities[mask].mean()), 6),
                "mean_accuracy": round(float(flat_targets[mask].mean()), 6),
            }
        )
    return rows


def plot_reliability_diagram(
    targets,
    probabilities_before,
    probabilities_after,
    output_path: Path | str,
    *,
    n_bins: int = 10,
    title: str = "Reliability diagram",
) -> Path:
    """Plot reliability before and after temperature scaling with ECE in legend."""
    before_metrics = calibration_metrics(targets, probabilities_before, n_bins=n_bins)
    after_metrics = calibration_metrics(targets, probabilities_after, n_bins=n_bins)
    before_bins = reliability_bins(targets, probabilities_before, n_bins=n_bins)
    after_bins = reliability_bins(targets, probabilities_after, n_bins=n_bins)
    figure, axis = plt.subplots(figsize=(5.5, 5.0))
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Perfect calibration")
    for bins, metrics, label in (
        (before_bins, before_metrics, "Before temperature scaling"),
        (after_bins, after_metrics, "After temperature scaling"),
    ):
        if bins:
            axis.plot(
                [row["mean_confidence"] for row in bins],
                [row["mean_accuracy"] for row in bins],
                marker="o",
                linewidth=1.5,
                label=f"{label} (ECE={metrics['ece']:.4f})",
            )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("Mean predicted probability")
    axis.set_ylabel("Observed positive frequency")
    axis.set_title(title)
    axis.grid(alpha=0.25)
    axis.legend(loc="best", fontsize=8)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def plot_coverage_accuracy(
    curves: dict[str, list[dict]],
    output_path: Path | str,
    *,
    title: str = "Selective prediction",
    markers: dict[str, tuple[float, float]] | None = None,
) -> Path:
    """Plot accepted accuracy against coverage for one or more selective curves."""
    if not curves:
        raise ValueError("curves must not be empty")
    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    for label, curve in curves.items():
        points = [
            (row["coverage"], row["accepted_accuracy"])
            for row in curve
            if row["accepted_accuracy"] is not None
        ]
        points.sort()
        if points:
            axis.plot(
                [point[0] for point in points],
                [point[1] for point in points],
                marker="o",
                linewidth=1.5,
                label=label,
            )
    for label, point in (markers or {}).items():
        coverage, accuracy = float(point[0]), float(point[1])
        if not (0.0 <= coverage <= 1.0 and 0.0 <= accuracy <= 1.0):
            raise ValueError("marker points must be in [0, 1]")
        axis.scatter(
            [coverage],
            [accuracy],
            marker="*",
            s=160,
            color="black",
            zorder=5,
            label=label,
        )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("Coverage")
    axis.set_ylabel("Accepted accuracy")
    axis.set_title(title)
    axis.grid(alpha=0.25)
    axis.legend(loc="best", fontsize=8)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path
