"""Official V4 evaluation pipeline to run on Kaggle GPU (public images + checkpoints + frozen test)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from ..data.common import LABELS, REPO_ROOT
from ..data.public_dataset import (
    DeepFashion2Dataset,
    load_public_manifest,
    resolve_path,
)
from ..training.train_baseline import load_training_config
from .calibration import (
    evaluate_temperature_scaling,
    load_checkpoint_model,
    predict_logits,
    sigmoid,
    temperature_scale_probabilities,
)
from .error_analysis import error_rows_from_csv, write_error_rows
from .error_gallery import make_error_gallery
from .frozen_suite import DEFAULT_MODELS, DEFAULT_SEEDS, evaluate_frozen_suite, write_json
from .plots import plot_coverage_accuracy, plot_reliability_diagram
from .predictions import load_prediction_csv
from .selective import evaluate_selective_prediction_csv, select_operating_point


def evaluate_official_v4(
    config: dict,
    outputs_root: Path | str,
    images_root: Path | str,
    results_dir: Path | str,
    test_results_dir: Path | str,
    *,
    models: tuple[str, ...] = DEFAULT_MODELS,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    primary_model: str = "resnet18",
    primary_seed: int = 123,
    min_coverage: float = 0.80,
    n_bins: int = 10,
    manifest_path: Path | str | None = None,
    device: str | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    n_resamples: int = 2000,
    bootstrap_seed: int = 42,
    overwrite: bool = False,
    test_manifest_path: Path | str | None = None,
    test_images_root: Path | str | None = None,
) -> dict:
    """Run exact checkpoint calibration, selective prediction, error gallery candidates and frozen test evaluation."""
    if primary_model not in models or int(primary_seed) not in {int(seed) for seed in seeds}:
        raise ValueError("primary model/seed must be in the evaluated models/seeds")
    outputs_root = Path(outputs_root)
    images_dir = Path(images_root)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"DeepFashion2 images root not found: {images_dir}")
    results_dir = Path(results_dir)
    test_results_dir = Path(test_results_dir)
    if (results_dir / "calibration.json").exists() and not overwrite:
        raise FileExistsError(f"Evaluation results already exist: {results_dir / 'calibration.json'}")
    if (test_results_dir / "test_metrics.json").exists() and not overwrite:
        raise FileExistsError(f"Frozen test metrics already exist: {test_results_dir / 'test_metrics.json'}")

    manifest_file = resolve_path(manifest_path if manifest_path is not None else config["manifest"])
    manifest = load_public_manifest(manifest_file)
    data_cfg = config["data"]
    image_size = int(data_cfg["image_size"])
    resize_size = int(data_cfg["resize_size"])
    preprocess = str(data_cfg.get("preprocess", "crop"))
    batch = int(batch_size if batch_size is not None else data_cfg.get("batch_size", 32))
    workers = int(num_workers if num_workers is not None else data_cfg.get("num_workers", 0))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    common = {
        "image_size": image_size,
        "resize_size": resize_size,
        "augment": False,
        "preprocess": preprocess,
    }
    validation_dataset = DeepFashion2Dataset(manifest, images_dir, split="validation", **common)
    holdout_dataset = DeepFashion2Dataset(manifest, images_dir, split="holdout", **common)

    figures_dir = results_dir / "figures"
    errors_dir = results_dir / "errors"
    figures_dir.mkdir(parents=True, exist_ok=True)
    errors_dir.mkdir(parents=True, exist_ok=True)

    calibration_runs = []
    selective_runs = []
    primary_arrays: dict[str, dict] = {}
    primary_selective = None
    primary_operating_points = None

    for model_name in models:
        for seed in seeds:
            seed = int(seed)
            run_dir = outputs_root / model_name / f"seed_{seed}"
            checkpoint_path = run_dir / "best_model.pt"
            validation_predictions = run_dir / "validation_predictions.csv"
            holdout_predictions = run_dir / "holdout_predictions.csv"
            for path in (checkpoint_path, validation_predictions, holdout_predictions):
                if not path.is_file():
                    raise FileNotFoundError(f"Missing V4 artifact: {path}")
            model, checkpoint = load_checkpoint_model(checkpoint_path, device=device)
            if checkpoint.get("image_size") is not None and int(checkpoint["image_size"]) != image_size:
                raise ValueError("Checkpoint image_size does not match evaluation config")
            if checkpoint.get("resize_size") is not None and int(checkpoint["resize_size"]) != resize_size:
                raise ValueError("Checkpoint resize_size does not match evaluation config")
            if checkpoint.get("preprocess") is not None and checkpoint["preprocess"] != preprocess:
                raise ValueError("Checkpoint preprocess does not match evaluation config")
            _, validation_targets, validation_logits = predict_logits(
                model,
                validation_dataset,
                batch_size=batch,
                num_workers=workers,
                device=device,
            )
            _, holdout_targets, holdout_logits = predict_logits(
                model,
                holdout_dataset,
                batch_size=batch,
                num_workers=workers,
                device=device,
            )
            calibration = evaluate_temperature_scaling(
                validation_logits,
                validation_targets,
                holdout_logits,
                holdout_targets,
                n_bins=n_bins,
            )
            calibration_runs.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "logit_source": {
                        "method": "checkpoint_images",
                        "preprocess": preprocess,
                        "image_size": image_size,
                        "resize_size": resize_size,
                    },
                    **calibration,
                }
            )
            selective = evaluate_selective_prediction_csv(
                validation_predictions,
                holdout_predictions,
            )
            operating_points = {
                "default_thresholds": select_operating_point(selective, "0.5", min_coverage),
                "tuned_thresholds": select_operating_point(selective, "tuned", min_coverage),
            }
            selective_runs.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "confidence_thresholds": selective["confidence_thresholds"],
                    "tuned_thresholds": selective["tuned_thresholds"],
                    "curves": {
                        "validation_at_0.5": selective["validation_at_0.5"],
                        "validation_at_tuned": selective["validation_at_tuned"],
                        "holdout_at_0.5": selective["holdout_at_0.5"],
                        "holdout_at_tuned": selective["holdout_at_tuned"],
                    },
                    "operating_points": operating_points,
                }
            )
            if model_name == primary_model and seed == int(primary_seed):
                temperature = float(calibration["temperature"])
                primary_arrays = {
                    "validation": {
                        "targets": validation_targets,
                        "before": sigmoid(validation_logits),
                        "after": temperature_scale_probabilities(validation_logits, temperature),
                    },
                    "holdout": {
                        "targets": holdout_targets,
                        "before": sigmoid(holdout_logits),
                        "after": temperature_scale_probabilities(holdout_logits, temperature),
                    },
                }
                primary_selective = selective
                primary_operating_points = operating_points

    calibration_payload = {
        "primary_model": primary_model,
        "primary_seed": int(primary_seed),
        "n_bins": int(n_bins),
        "runs": calibration_runs,
    }
    selective_payload = {
        "primary_model": primary_model,
        "primary_seed": int(primary_seed),
        "min_validation_coverage": float(min_coverage),
        "min_coverage_rule": "highest validation confidence threshold with validation coverage >= min_validation_coverage",
        "confidence_thresholds": selective_runs[0]["confidence_thresholds"] if selective_runs else [],
        "runs": selective_runs,
    }
    write_json(results_dir / "calibration.json", calibration_payload)
    write_json(results_dir / "selective_prediction.json", selective_payload)

    primary_calibration = next(
        run
        for run in calibration_runs
        if run["model"] == primary_model and run["seed"] == int(primary_seed)
    )
    reliability_paths = {}
    for split in ("validation", "holdout"):
        path = figures_dir / f"reliability_{primary_model}_seed{primary_seed}_{split}.png"
        plot_reliability_diagram(
            primary_arrays[split]["targets"],
            primary_arrays[split]["before"],
            primary_arrays[split]["after"],
            path,
            n_bins=n_bins,
            title=f"{split.capitalize()} reliability - {primary_model} seed {primary_seed} (V4)",
        )
        reliability_paths[split] = str(path.relative_to(results_dir))

    coverage_paths = {}
    assert primary_selective is not None and primary_operating_points is not None
    for split in ("validation", "holdout"):
        curves = {
            f"{split} @0.5": primary_selective[f"{split}_at_0.5"],
            f"{split} tuned": primary_selective[f"{split}_at_tuned"],
        }
        markers = {}
        for branch_name in ("default_thresholds", "tuned_thresholds"):
            point = primary_operating_points[branch_name]
            row = point["validation"] if split == "validation" else point["holdout"]
            if row is not None and row.get("accepted_accuracy") is not None:
                markers[
                    f"validation rule ({branch_name}, conf>={point['selected_confidence_threshold']})"
                ] = (row["coverage"], row["accepted_accuracy"])
        path = figures_dir / f"coverage_accuracy_{primary_model}_seed{primary_seed}_{split}.png"
        plot_coverage_accuracy(
            curves,
            path,
            title=f"{split.capitalize()} selective prediction - {primary_model} seed {primary_seed} (V4)",
            markers=markers or None,
        )
        coverage_paths[split] = str(path.relative_to(results_dir))

    primary_holdout_predictions = (
        outputs_root / primary_model / f"seed_{primary_seed}" / "holdout_predictions.csv"
    )
    error_rows = error_rows_from_csv(primary_holdout_predictions)
    all_errors_path = errors_dir / f"{primary_model}_seed{primary_seed}_holdout_errors.csv"
    write_error_rows(error_rows, all_errors_path)
    top_errors_path = errors_dir / f"{primary_model}_seed{primary_seed}_holdout_top24.csv"
    write_error_rows(error_rows[:24], top_errors_path)
    frame, targets, _ = load_prediction_csv(primary_holdout_predictions)
    pred_columns = [f"pred_{label}" for label in LABELS]
    predictions = frame[pred_columns].to_numpy(dtype=np.int64)
    per_label = {}
    for index, label in enumerate(LABELS):
        true_bits = targets[:, index]
        pred_bits = predictions[:, index]
        per_label[label] = {
            "tp": int(((true_bits == 1) & (pred_bits == 1)).sum()),
            "fp": int(((true_bits == 0) & (pred_bits == 1)).sum()),
            "fn": int(((true_bits == 1) & (pred_bits == 0)).sum()),
        }
    gallery_dir = results_dir / "gallery" / "candidates"
    gallery_result = make_error_gallery(
        top_errors_path,
        manifest_file,
        images_dir,
        gallery_dir,
        columns=4,
        thumb_size=220,
    )
    gallery_sheets = [
        {
            "path": str(Path(sheet["path"]).resolve().relative_to(results_dir.resolve())),
            "rows": int(sheet["rows"]),
            "missing": list(sheet["missing"]),
        }
        for sheet in gallery_result["sheets"]
    ]
    error_summary = {
        "primary_model": primary_model,
        "primary_seed": int(primary_seed),
        "split": "holdout",
        "thresholds": {label: 0.5 for label in LABELS},
        "num_images": int(len(frame)),
        "num_images_with_errors": int(len(error_rows)),
        "num_images_without_errors": int(len(frame) - len(error_rows)),
        "per_label_counts": per_label,
        "all_errors_csv": str(all_errors_path.relative_to(results_dir)),
        "top24_errors_csv": str(top_errors_path.relative_to(results_dir)),
        "candidate_gallery_sheets": gallery_sheets,
    }
    write_json(results_dir / "error_summary.json", error_summary)

    summary = {
        "primary_model": primary_model,
        "primary_seed": int(primary_seed),
        "primary_selection_rule": "highest validation macro-F1 @0.5 among V4 models and seeds",
        "models": list(models),
        "seeds": [int(seed) for seed in seeds],
        "min_validation_coverage": float(min_coverage),
        "calibration_json": "calibration.json",
        "selective_prediction_json": "selective_prediction.json",
        "error_summary_json": "error_summary.json",
        "reliability_figures": reliability_paths,
        "coverage_accuracy_figures": coverage_paths,
    }
    write_json(results_dir / "evaluation_summary.json", summary)

    frozen_test = evaluate_frozen_suite(
        config,
        outputs_root,
        results_dir / "calibration.json",
        results_dir / "selective_prediction.json",
        test_results_dir,
        models=models,
        seeds=seeds,
        primary_model=primary_model,
        primary_seed=int(primary_seed),
        manifest_path=test_manifest_path,
        images_root=test_images_root,
        batch_size=batch_size,
        num_workers=0,
        device=device,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
        overwrite=overwrite,
    )
    return {
        "summary": summary,
        "calibration": calibration_payload,
        "selective": selective_payload,
        "errors": error_summary,
        "primary_calibration": primary_calibration,
        "frozen_test": frozen_test,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run official V4 evaluation on Kaggle GPU (calibration, selective, error gallery candidates, frozen test)."
    )
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "training_v4.yaml")
    parser.add_argument("--outputs-root", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results/evaluation_v4"))
    parser.add_argument("--test-results-dir", type=Path, default=Path("results/test_evaluation"))
    parser.add_argument("--primary-model", default="resnet18")
    parser.add_argument("--primary-seed", type=int, default=123)
    parser.add_argument("--min-coverage", type=float, default=0.80)
    parser.add_argument("--n-bins", type=int, default=10)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--n-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    config = load_training_config(args.config)
    payload = evaluate_official_v4(
        config,
        args.outputs_root,
        args.images_root,
        args.results_dir,
        args.test_results_dir,
        primary_model=args.primary_model,
        primary_seed=args.primary_seed,
        min_coverage=args.min_coverage,
        n_bins=args.n_bins,
        manifest_path=args.manifest,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        n_resamples=args.n_resamples,
        bootstrap_seed=args.bootstrap_seed,
        overwrite=args.overwrite,
    )
    primary_calibration = payload["primary_calibration"]
    print(
        f"Primary calibration: {payload['summary']['primary_model']} seed {payload['summary']['primary_seed']} "
        f"T={primary_calibration['temperature']} holdout ECE "
        f"{primary_calibration['holdout_before']['ece']} -> {primary_calibration['holdout_after']['ece']}"
    )
    sheets = payload["errors"]["candidate_gallery_sheets"]
    if sheets:
        print(f"Candidate error gallery: {args.results_dir / sheets[0]['path']}")
    for model_name, values in payload["frozen_test"]["summary"].items():
        metrics = values["metrics"]
        print(
            f"{model_name}: test macro-F1 @0.5 {metrics['test_macro_f1_at_0_5']['mean']:.4f}"
            f" +/- {metrics['test_macro_f1_at_0_5']['std']:.4f}; tuned "
            f"{metrics['test_macro_f1_at_tuned']['mean']:.4f}"
            f" +/- {metrics['test_macro_f1_at_tuned']['std']:.4f}"
        )
    paired = payload["frozen_test"]["paired_bootstrap_resnet18_minus_scratch_cnn"]
    if paired:
        diff = paired["seed_mean_at_0_5"]
        print(
            "paired seed-mean resnet18 - scratch_cnn @0.5: "
            f"{diff['observed_difference']:+.4f} [{diff['ci_lower']:.4f}, {diff['ci_upper']:.4f}]"
        )
    primary_test = next(
        entry
        for entry in payload["frozen_test"]["runs"]
        if entry["model"] == args.primary_model and entry["seed"] == int(args.primary_seed)
    )
    drop = primary_test["domain_drop"]["at_0_5"]
    print(
        f"Primary {args.primary_model} seed {args.primary_seed} domain drop @0.5: "
        f"{drop['validation_macro_f1']:.4f} - {drop['phone_macro_f1']:.4f} = "
        f"{drop['observed_drop']:+.4f} [{drop['ci_lower']:.4f}, {drop['ci_upper']:.4f}]"
    )
    print(f"Wrote {args.results_dir} and {args.test_results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
