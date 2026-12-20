"""Single frozen-test evaluation suite for V4 checkpoints (both models, three seeds)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from ..data.common import LABELS, REPO_ROOT
from ..training.metrics import compute_metrics
from ..training.train_baseline import load_training_config
from .bootstrap import (
    bootstrap_domain_drop,
    macro_f1_score,
    paired_bootstrap_macro_f1_difference,
    paired_bootstrap_seed_mean_macro_f1_difference,
)
from .calibration import (
    calibration_metrics,
    load_checkpoint_model,
    predict_logits,
    sigmoid,
    temperature_scale_probabilities,
)
from .frozen_test import DEFAULT_TEST_MANIFEST, OwnTestDataset
from .predictions import load_prediction_csv
from .selective import decision_confidence

DEFAULT_MODELS = ("scratch_cnn", "resnet18")
DEFAULT_SEEDS = (42, 123, 2026)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def _write_test_predictions(
    path: Path,
    image_ids: list[str],
    targets: np.ndarray,
    probabilities: np.ndarray,
    calibrated_probabilities: np.ndarray,
    *,
    tuned_thresholds: list[float],
    labels: tuple[str, ...] = LABELS,
) -> None:
    columns = ["image_id", "split"]
    columns += [f"true_{label}" for label in labels]
    columns += [f"prob_{label}" for label in labels]
    columns += [f"cal_prob_{label}" for label in labels]
    columns += [f"pred_{label}" for label in labels]
    columns += [f"pred_tuned_{label}" for label in labels]
    columns += ["true_label_count", "pred_label_count"]
    threshold_tuned = np.asarray(tuned_thresholds, dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for index, image_id in enumerate(image_ids):
            true_bits = targets[index]
            raw_probs = probabilities[index]
            calibrated = calibrated_probabilities[index]
            default_pred = (raw_probs >= 0.5).astype(int)
            tuned_pred = (raw_probs >= threshold_tuned).astype(int)
            row = [image_id, "test"]
            row += [int(value) for value in true_bits]
            row += [f"{float(value):.6f}" for value in raw_probs]
            row += [f"{float(value):.6f}" for value in calibrated]
            row += [int(value) for value in default_pred]
            row += [int(value) for value in tuned_pred]
            row += [int(true_bits.sum()), int(default_pred.sum())]
            writer.writerow(row)


def _selective_operating_point(
    targets: np.ndarray,
    probabilities: np.ndarray,
    confidence_threshold: float,
) -> dict:
    predictions, confidence = decision_confidence(probabilities, thresholds=0.5)
    correct = predictions == targets
    accepted = confidence >= float(confidence_threshold)
    accepted_count = int(accepted.sum())
    total = int(accepted.size)
    return {
        "confidence_threshold": float(confidence_threshold),
        "accepted_decisions": accepted_count,
        "total_decisions": total,
        "coverage": round(accepted_count / total, 4) if total else 0.0,
        "accepted_accuracy": None
        if accepted_count == 0
        else round(float(correct[accepted].mean()), 4),
        "accepted_errors": int((~correct[accepted]).sum()) if accepted_count else 0,
    }


def evaluate_frozen_suite(
    config: dict,
    outputs_root: Path | str,
    calibration_json: Path | str,
    selective_json: Path | str,
    results_dir: Path | str,
    *,
    models: tuple[str, ...] = DEFAULT_MODELS,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    primary_model: str = "resnet18",
    primary_seed: int = 123,
    manifest_path: Path | str | None = None,
    images_root: Path | str | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    device: str | None = None,
    n_resamples: int = 2000,
    bootstrap_seed: int = 42,
    overwrite: bool = False,
) -> dict:
    """Evaluate all checkpoints on the frozen own test set once with fixed validation-fitted settings."""
    if primary_model not in models or int(primary_seed) not in {int(seed) for seed in seeds}:
        raise ValueError("primary model/seed must be in the evaluated models/seeds")
    outputs_root = Path(outputs_root)
    results_dir = Path(results_dir)
    output_json = results_dir / "test_metrics.json"
    if output_json.exists() and not overwrite:
        raise FileExistsError(f"Frozen test metrics already exist: {output_json}")
    calibration_payload = json.loads(Path(calibration_json).read_text(encoding="utf-8"))
    selective_payload = json.loads(Path(selective_json).read_text(encoding="utf-8"))
    calibration_lookup = {
        (entry["model"], int(entry["seed"])): entry for entry in calibration_payload["runs"]
    }
    selective_lookup = {
        (entry["model"], int(entry["seed"])): entry for entry in selective_payload["runs"]
    }
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = config["data"]
    image_size = int(data_cfg["image_size"])
    resize_size = int(data_cfg["resize_size"])
    preprocess = str(data_cfg.get("preprocess", "crop"))
    batch = int(batch_size if batch_size is not None else data_cfg.get("batch_size", 32))
    workers = int(num_workers if num_workers is not None else 0)
    manifest_file = Path(manifest_path) if manifest_path is not None else DEFAULT_TEST_MANIFEST
    if not manifest_file.is_absolute():
        manifest_file = REPO_ROOT / manifest_file

    runs = []
    run_probabilities: dict[tuple[str, int], np.ndarray] = {}
    run_tuned_thresholds: dict[tuple[str, int], list[float]] = {}
    run_validation: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    test_targets = None
    test_image_ids = None
    for model_name in models:
        for seed in seeds:
            seed = int(seed)
            run_dir = outputs_root / model_name / f"seed_{seed}"
            checkpoint_path = run_dir / "best_model.pt"
            metrics_path = run_dir / "metrics.json"
            validation_predictions = run_dir / "validation_predictions.csv"
            for path in (checkpoint_path, metrics_path, validation_predictions):
                if not path.is_file():
                    raise FileNotFoundError(f"Missing V4 artifact: {path}")
            if (model_name, seed) not in calibration_lookup:
                raise ValueError(f"Missing calibration entry for {model_name} seed {seed}")
            if (model_name, seed) not in selective_lookup:
                raise ValueError(f"Missing selective entry for {model_name} seed {seed}")
            model, checkpoint = load_checkpoint_model(checkpoint_path, device=device)
            if checkpoint.get("image_size") is not None and int(checkpoint["image_size"]) != image_size:
                raise ValueError("Checkpoint image_size does not match evaluation config")
            if checkpoint.get("resize_size") is not None and int(checkpoint["resize_size"]) != resize_size:
                raise ValueError("Checkpoint resize_size does not match evaluation config")
            if checkpoint.get("preprocess") is not None and checkpoint["preprocess"] != preprocess:
                raise ValueError("Checkpoint preprocess does not match evaluation config")
            dataset = OwnTestDataset(
                manifest_file,
                images_root=images_root,
                image_size=image_size,
                resize_size=resize_size,
                preprocess=preprocess,
            )
            image_ids, targets, logits = predict_logits(
                model,
                dataset,
                batch_size=batch,
                num_workers=workers,
                device=device,
            )
            if test_targets is None:
                test_targets = targets
                test_image_ids = image_ids
            else:
                if targets.shape != test_targets.shape or not np.array_equal(targets, test_targets):
                    raise ValueError("Frozen test targets or order changed between checkpoints")
                if image_ids != test_image_ids:
                    raise ValueError("Frozen test image order changed between checkpoints")
            probabilities = sigmoid(logits)
            temperature = float(calibration_lookup[(model_name, seed)]["temperature"])
            calibrated_probabilities = temperature_scale_probabilities(logits, temperature)
            training_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            tuned_thresholds = training_metrics["tuned_thresholds"]
            tuned_vector = [float(tuned_thresholds[label]) for label in LABELS]
            run_probabilities[(model_name, seed)] = probabilities
            run_tuned_thresholds[(model_name, seed)] = tuned_vector

            test_metrics_0_5 = compute_metrics(targets, probabilities, threshold=0.5, labels=LABELS)
            test_metrics_tuned = compute_metrics(
                targets, probabilities, threshold=np.asarray(tuned_vector), labels=LABELS
            )
            test_calibration = {
                "temperature": temperature,
                "before": calibration_metrics(targets, probabilities),
                "after": calibration_metrics(targets, calibrated_probabilities),
            }
            selective_entry = selective_lookup[(model_name, seed)]
            default_point = selective_entry["operating_points"]["default_thresholds"]
            if default_point.get("selected_confidence_threshold") is None:
                selective_test = {
                    "confidence_threshold": None,
                    "coverage": None,
                    "accepted_accuracy": None,
                    "reason": default_point.get("reason"),
                }
            else:
                selective_test = _selective_operating_point(
                    targets,
                    probabilities,
                    float(default_point["selected_confidence_threshold"]),
                )

            _, validation_targets, validation_probabilities = load_prediction_csv(
                validation_predictions
            )
            run_validation[(model_name, seed)] = (validation_targets, validation_probabilities)
            validation_macro_0_5 = round(
                macro_f1_score(validation_targets, validation_probabilities, thresholds=0.5),
                6,
            )
            validation_macro_tuned = round(
                macro_f1_score(
                    validation_targets,
                    validation_probabilities,
                    thresholds=np.asarray(tuned_vector),
                ),
                6,
            )
            domain_drop_0_5 = bootstrap_domain_drop(
                validation_targets,
                validation_probabilities,
                targets,
                probabilities,
                validation_thresholds=0.5,
                phone_thresholds=0.5,
                n_resamples=n_resamples,
                seed=bootstrap_seed,
            )
            domain_drop_tuned = bootstrap_domain_drop(
                validation_targets,
                validation_probabilities,
                targets,
                probabilities,
                validation_thresholds=np.asarray(tuned_vector),
                phone_thresholds=np.asarray(tuned_vector),
                n_resamples=n_resamples,
                seed=bootstrap_seed,
            )
            predictions_path = results_dir / "predictions" / f"{model_name}_seed{seed}_test_predictions.csv"
            _write_test_predictions(
                predictions_path,
                image_ids,
                targets,
                probabilities,
                calibrated_probabilities,
                tuned_thresholds=tuned_vector,
            )
            runs.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "tuned_thresholds": {label: float(tuned_thresholds[label]) for label in LABELS},
                    "test_metrics_at_0_5": test_metrics_0_5,
                    "test_metrics_at_tuned": test_metrics_tuned,
                    "test_calibration": test_calibration,
                    "test_selective_validation_rule": selective_test,
                    "validation_macro_f1_at_0_5": validation_macro_0_5,
                    "validation_macro_f1_at_tuned": validation_macro_tuned,
                    "domain_drop": {"at_0_5": domain_drop_0_5, "at_tuned": domain_drop_tuned},
                    "predictions_csv": str(predictions_path.relative_to(results_dir)),
                }
            )

    assert test_targets is not None
    by_model = {}
    for model_name in models:
        entries = [entry for entry in runs if entry["model"] == model_name]
        metric_summary = {}
        for key, source in (
            ("test_macro_f1_at_0_5", "test_metrics_at_0_5"),
            ("test_macro_f1_at_tuned", "test_metrics_at_tuned"),
        ):
            values = [float(entry[source]["macro_f1"]) for entry in entries]
            metric_summary[key] = {
                "mean": round(float(np.mean(values)), 4),
                "std": round(float(np.std(values, ddof=0)), 4),
            }
        for key, field in (
            ("test_micro_f1_at_0_5", "micro_f1"),
            ("test_subset_accuracy_at_0_5", "subset_accuracy"),
            ("test_hamming_loss_at_0_5", "hamming_loss"),
        ):
            values = [float(entry["test_metrics_at_0_5"][field]) for entry in entries]
            metric_summary[key] = {
                "mean": round(float(np.mean(values)), 4),
                "std": round(float(np.std(values, ddof=0)), 4),
            }
        by_model[model_name] = {"runs": len(entries), "metrics": metric_summary}

    paired = {}
    if "resnet18" in models and "scratch_cnn" in models:
        per_seed = {}
        for seed in seeds:
            seed = int(seed)
            resnet_probs = run_probabilities[("resnet18", seed)]
            scratch_probs = run_probabilities[("scratch_cnn", seed)]
            per_seed[str(seed)] = {
                "at_0_5": paired_bootstrap_macro_f1_difference(
                    test_targets,
                    resnet_probs,
                    scratch_probs,
                    thresholds_a=0.5,
                    thresholds_b=0.5,
                    n_resamples=n_resamples,
                    seed=bootstrap_seed,
                ),
                "at_tuned": paired_bootstrap_macro_f1_difference(
                    test_targets,
                    resnet_probs,
                    scratch_probs,
                    thresholds_a=np.asarray(run_tuned_thresholds[("resnet18", seed)]),
                    thresholds_b=np.asarray(run_tuned_thresholds[("scratch_cnn", seed)]),
                    n_resamples=n_resamples,
                    seed=bootstrap_seed,
                ),
            }
        seed_mean = paired_bootstrap_seed_mean_macro_f1_difference(
            test_targets,
            [run_probabilities[("resnet18", int(seed))] for seed in seeds],
            [run_probabilities[("scratch_cnn", int(seed))] for seed in seeds],
            thresholds_a=0.5,
            thresholds_b=0.5,
            n_resamples=n_resamples,
            seed=bootstrap_seed,
        )
        paired = {"per_seed": per_seed, "seed_mean_at_0_5": seed_mean}

    payload = {
        "protocol": {
            "config": "configs/training_v4.yaml",
            "manifest": "data/test/manifests/test_manifest.csv",
            "models": list(models),
            "seeds": [int(seed) for seed in seeds],
            "primary_model": primary_model,
            "primary_seed": int(primary_seed),
            "temperature_source": "results/evaluation_v4/calibration.json (validation-fitted per checkpoint)",
            "threshold_source": "per-class thresholds: 0.5 and validation-tuned from each V4 metrics.json",
            "selective_threshold_source": "results/evaluation_v4/selective_prediction.json (validation rule at default 0.5 thresholds)",
            "n_resamples": int(n_resamples),
            "bootstrap_seed": int(bootstrap_seed),
            "num_test_images": int(test_targets.shape[0]),
        },
        "summary": by_model,
        "paired_bootstrap_resnet18_minus_scratch_cnn": paired,
        "runs": runs,
    }
    write_json(output_json, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate V4 checkpoints once on the frozen own test set.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "training_v4.yaml")
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=Path("phase4_baseline_outputs_v4/outputs/baselines"),
    )
    parser.add_argument(
        "--calibration-json",
        type=Path,
        default=Path("results/evaluation_v4/calibration.json"),
    )
    parser.add_argument(
        "--selective-json",
        type=Path,
        default=Path("results/evaluation_v4/selective_prediction.json"),
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results/test_evaluation"))
    parser.add_argument("--primary-model", default="resnet18")
    parser.add_argument("--primary-seed", type=int, default=123)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--images-root", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device")
    parser.add_argument("--n-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    config = load_training_config(args.config)
    payload = evaluate_frozen_suite(
        config,
        args.outputs_root,
        args.calibration_json,
        args.selective_json,
        args.results_dir,
        primary_model=args.primary_model,
        primary_seed=args.primary_seed,
        manifest_path=args.manifest,
        images_root=args.images_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        n_resamples=args.n_resamples,
        bootstrap_seed=args.bootstrap_seed,
        overwrite=args.overwrite,
    )
    for model_name, values in payload["summary"].items():
        metrics = values["metrics"]
        print(
            f"{model_name}: test macro-F1 @0.5 {metrics['test_macro_f1_at_0_5']['mean']:.4f}"
            f" +/- {metrics['test_macro_f1_at_0_5']['std']:.4f}; tuned "
            f"{metrics['test_macro_f1_at_tuned']['mean']:.4f}"
            f" +/- {metrics['test_macro_f1_at_tuned']['std']:.4f}"
        )
    paired = payload["paired_bootstrap_resnet18_minus_scratch_cnn"]
    if paired:
        diff = paired["seed_mean_at_0_5"]
        print(
            "paired seed-mean resnet18 - scratch_cnn @0.5: "
            f"{diff['observed_difference']:+.4f} [{diff['ci_lower']:.4f}, {diff['ci_upper']:.4f}]"
        )
    primary = next(
        entry
        for entry in payload["runs"]
        if entry["model"] == args.primary_model and entry["seed"] == int(args.primary_seed)
    )
    drop = primary["domain_drop"]["at_0_5"]
    print(
        f"Primary {args.primary_model} seed {args.primary_seed} domain drop @0.5: "
        f"{drop['validation_macro_f1']:.4f} - {drop['phone_macro_f1']:.4f} = "
        f"{drop['observed_drop']:+.4f} [{drop['ci_lower']:.4f}, {drop['ci_upper']:.4f}]"
    )
    print(f"Wrote {args.results_dir / 'test_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
