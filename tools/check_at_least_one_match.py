"""Relaxed image-level check: at least one predicted label matches a true label.

For each image, compare the predicted label set with the true label set at
threshold 0.5. An image counts as matched when the intersection is non-empty
(at least one true positive); extra false-positive labels do not disqualify it.
Strict exact-set matches and images with no predicted labels are also counted.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.common import LABELS, REPO_ROOT

MODELS = ("scratch_cnn", "resnet18")
SEEDS = (42, 123, 2026)


def score_rows(rows: list[dict[str, str]]) -> dict[str, int]:
    strict = 0
    at_least_one = 0
    empty_predictions = 0
    for row in rows:
        true_labels = {label for label in LABELS if int(row[f"true_{label}"]) == 1}
        predicted_labels = {label for label in LABELS if int(row[f"pred_{label}"]) == 1}
        if predicted_labels == true_labels:
            strict += 1
        if predicted_labels & true_labels:
            at_least_one += 1
        if not predicted_labels:
            empty_predictions += 1
    return {
        "images": len(rows),
        "strict_exact_matches": strict,
        "at_least_one_matched": at_least_one,
        "empty_predictions": empty_predictions,
    }


def add_rates(result: dict[str, object]) -> dict[str, object]:
    images = int(result["images"])
    result["strict_exact_rate"] = round(int(result["strict_exact_matches"]) / images, 4)
    result["at_least_one_matched_rate"] = round(int(result["at_least_one_matched"]) / images, 4)
    return result


def summarise(runs: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    result = {}
    for key in ("strict_exact_rate", "at_least_one_matched_rate"):
        values = [float(run[key]) for run in runs]
        result[key] = {
            "mean": round(float(np.mean(values)), 4),
            "std": round(float(np.std(values)), 4),
        }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--own-predictions-dir", type=Path, default=REPO_ROOT / "results/test_evaluation/predictions")
    parser.add_argument(
        "--holdout-outputs-root",
        type=Path,
        default=REPO_ROOT / "phase4_baseline_outputs_v4/outputs/baselines",
    )
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results/evaluation_v4/at_least_one_match_check.json")
    args = parser.parse_args(argv)

    payload: dict[str, object] = {
        "definition": (
            "Image counts as matched when at least one predicted label is in the true label set "
            "(non-empty intersection, i.e. at least one true positive) at threshold 0.5. "
            "Extra false-positive labels do not disqualify an image."
        ),
        "threshold": 0.5,
        "datasets": {},
    }

    own_runs: dict[str, list[dict[str, object]]] = {model: [] for model in MODELS}
    for model in MODELS:
        for seed in SEEDS:
            path = args.own_predictions_dir / f"{model}_seed{seed}_test_predictions.csv"
            rows = list(csv.DictReader(path.open(encoding="utf-8")))
            run = add_rates(score_rows(rows))
            run.update(
                {
                    "model": model,
                    "seed": seed,
                    "predictions_csv": str(path.relative_to(REPO_ROOT)),
                }
            )
            own_runs[model].append(run)

    holdout_runs: dict[str, list[dict[str, object]]] = {model: [] for model in MODELS}
    for model in MODELS:
        for seed in SEEDS:
            path = args.holdout_outputs_root / model / f"seed_{seed}" / "holdout_predictions.csv"
            rows = list(csv.DictReader(path.open(encoding="utf-8")))
            run = add_rates(score_rows(rows))
            try:
                relative_path = str(path.relative_to(REPO_ROOT))
            except ValueError:
                relative_path = str(path)
            run.update({"model": model, "seed": seed, "predictions_csv": relative_path})
            holdout_runs[model].append(run)

    payload["datasets"] = {
        "own_test_229": {
            "runs": [run for model in MODELS for run in own_runs[model]],
            "summary_by_model": {model: summarise(own_runs[model]) for model in MODELS},
        },
        "public_holdout_749": {
            "runs": [run for model in MODELS for run in holdout_runs[model]],
            "summary_by_model": {model: summarise(holdout_runs[model]) for model in MODELS},
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    for dataset_name, dataset in payload["datasets"].items():
        print(f"--- {dataset_name}")
        for run in dataset["runs"]:
            print(
                f"{run['model']:10s} seed {run['seed']:4d}: "
                f"at least one matched {run['at_least_one_matched']:3d}/{run['images']} "
                f"({run['at_least_one_matched_rate'] * 100:.1f}%), "
                f"strict {run['strict_exact_matches']:3d} ({run['strict_exact_rate'] * 100:.1f}%), "
                f"empty predictions {run['empty_predictions']}"
            )
        for model, summary in dataset["summary_by_model"].items():
            at_least_one = summary["at_least_one_matched_rate"]
            strict = summary["strict_exact_rate"]
            print(
                f"{model:10s} mean: at least one {at_least_one['mean'] * 100:.1f}% +/- {at_least_one['std'] * 100:.1f}; "
                f"strict {strict['mean'] * 100:.1f}% +/- {strict['std'] * 100:.1f}"
            )
    print("wrote", args.output.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
