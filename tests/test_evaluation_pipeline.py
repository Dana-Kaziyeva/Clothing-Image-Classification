from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.data.common import LABELS
from src.evaluation.bootstrap import (
    bootstrap_domain_drop,
    macro_f1_score,
    paired_bootstrap_macro_f1_difference,
    paired_bootstrap_seed_mean_macro_f1_difference,
)
from src.evaluation.calibration import (
    binary_cross_entropy_with_logits,
    calibration_metrics,
    calibrate_checkpoint,
    evaluate_temperature_scaling,
    fit_temperature,
    load_checkpoint_model,
    temperature_scale_probabilities,
)
from src.evaluation.error_analysis import error_rows_from_csv, write_error_rows
from src.evaluation.error_gallery import make_error_gallery
from src.evaluation.frozen_suite import evaluate_frozen_suite
from src.evaluation.frozen_test import evaluate_frozen_test
from src.evaluation.inference import predict_image
from src.evaluation.kaggle_evaluation import evaluate_official_v4
from src.evaluation.plots import plot_coverage_accuracy, plot_reliability_diagram, reliability_bins
from src.evaluation.predictions import load_prediction_csv
from src.evaluation.selective import (
    decision_confidence,
    evaluate_selective_prediction_csv,
    select_confidence_threshold,
    selective_prediction_curve,
)
from src.models.cnn import build_model
from src.training.train_baseline import load_training_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_predictions_csv(path: Path, rows: list[dict]) -> None:
    columns = ["deepfashion2_image_id", "split"]
    columns += [f"true_{label}" for label in LABELS]
    columns += [f"prob_{label}" for label in LABELS]
    columns += [f"pred_{label}" for label in LABELS]
    columns += ["true_label_count", "pred_label_count"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _prediction_row(image_id: str, split: str, targets, probabilities) -> dict:
    row = {"deepfashion2_image_id": image_id, "split": split}
    for label, target, probability in zip(LABELS, targets, probabilities):
        row[f"true_{label}"] = int(target)
        row[f"prob_{label}"] = float(probability)
        row[f"pred_{label}"] = int(probability >= 0.5)
    row["true_label_count"] = int(sum(targets))
    row["pred_label_count"] = int(sum(probability >= 0.5 for probability in probabilities))
    return row


def test_calibration_metrics_perfect_and_miscalibrated_arrays():
    targets = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    perfect = targets.astype(float)
    perfect_metrics = calibration_metrics(targets, perfect)
    assert perfect_metrics["ece"] == 0.0
    assert perfect_metrics["brier"] < 1e-8
    assert perfect_metrics["nll"] < 1e-4

    overconfident = np.full_like(perfect, 0.9)
    metrics = calibration_metrics(targets, overconfident)
    assert metrics["ece"] == pytest.approx(0.4, abs=0.02)
    assert metrics["brier"] == pytest.approx(0.41, abs=0.01)


def test_fit_temperature_reduces_validation_nll_and_scales_probabilities():
    logits = np.array([[2.0, -2.0], [2.0, -2.0], [-2.0, 2.0], [-2.0, 2.0]])
    targets = np.array([[1, 0], [1, 0], [1, 0], [0, 1]])
    before = binary_cross_entropy_with_logits(logits, targets)
    temperature = fit_temperature(logits, targets)
    after = binary_cross_entropy_with_logits(logits / temperature, targets)
    assert temperature > 1.0
    assert after < before
    scaled = temperature_scale_probabilities(logits, temperature)
    assert scaled.shape == logits.shape
    assert np.all((scaled >= 0.0) & (scaled <= 1.0))
    with pytest.raises(ValueError):
        temperature_scale_probabilities(logits, 0.0)


def test_evaluate_temperature_scaling_reports_before_after_blocks():
    validation_logits = np.array([[2.0, -2.0], [1.0, -1.0], [-1.0, 1.0]])
    validation_targets = np.array([[1, 0], [0, 0], [0, 1]])
    holdout_logits = np.array([[1.5, -1.5], [-1.5, 1.5]])
    holdout_targets = np.array([[1, 0], [0, 1]])
    result = evaluate_temperature_scaling(
        validation_logits,
        validation_targets,
        holdout_logits,
        holdout_targets,
    )
    assert result["temperature"] > 0
    assert set(result) == {
        "temperature",
        "validation_before",
        "validation_after",
        "holdout_before",
        "holdout_after",
    }
    assert result["validation_after"]["nll"] <= result["validation_before"]["nll"] + 1e-9
    assert result["holdout_after"]["num_values"] == holdout_targets.size


def _write_tiny_checkpoint(path: Path, model_name: str = "scratch_cnn"):
    model = build_model(model_name, num_labels=len(LABELS), dropout=0.1, pretrained=False)
    checkpoint = {
        "model_name": model_name,
        "state_dict": model.state_dict(),
        "seed": 42,
        "epoch": 1,
        "image_size": 16,
        "resize_size": 16,
        "preprocess": "letterbox",
        "labels": list(LABELS),
    }
    torch.save(checkpoint, path)
    return model


def _make_tiny_image(path: Path, size=(32, 24), color=(200, 30, 30)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="JPEG")


def test_load_checkpoint_model_and_calibrate_checkpoint(tmp_path):
    checkpoint_path = tmp_path / "best_model.pt"
    _write_tiny_checkpoint(checkpoint_path)
    model, checkpoint = load_checkpoint_model(checkpoint_path)
    assert checkpoint["preprocess"] == "letterbox"
    assert model.training is False
    with pytest.raises(ValueError):
        build_model("unknown_model")

    images_root = tmp_path / "images"
    rows = []
    for index, split in enumerate(["train", "validation", "validation", "holdout", "holdout"]):
        filename = f"{index:06d}.jpg"
        relative = f"deepfashion2_original_images/{split}/image/{filename}"
        _make_tiny_image(images_root / relative)
        vector = [0] * len(LABELS)
        vector[index % len(LABELS)] = 1
        row = {
            "deepfashion2_image_id": f"{split}/{filename}",
            "source_frame": split,
            "source_image_name": filename,
            "image_rel_path": relative,
            "group_id": f"group_{index}",
            "pair_id": str(index),
            "source_id": "shop",
            "split": split,
        }
        row.update({label: bit for label, bit in zip(LABELS, vector)})
        row.update(
            {
                "label_count": sum(vector),
                "mapped_categories": "",
                "other_present": 0,
                "other_categories": "",
                "instance_count": 1,
                "img_width": 32,
                "img_height": 24,
            }
        )
        rows.append(row)
    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    config = load_training_config(REPO_ROOT / "configs" / "training_v4.yaml")
    config["data"].update(
        {
            "image_size": 16,
            "resize_size": 16,
            "preprocess": "letterbox",
            "batch_size": 2,
            "num_workers": 0,
        }
    )
    result = calibrate_checkpoint(
        config,
        checkpoint_path,
        manifest_path=manifest_path,
        images_root=images_root,
        output_dir=tmp_path / "calibration",
        device="cpu",
    )
    assert result["preprocess"] == "letterbox"
    assert result["image_size"] == 16
    assert result["temperature"] > 0
    assert result["validation_before"]["num_values"] == 2 * len(LABELS)
    assert (tmp_path / "calibration" / "calibration.json").is_file()


def test_selective_prediction_curve_and_csv_evaluation(tmp_path):
    targets = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    probabilities = np.array([[0.99, 0.51], [0.60, 0.90], [0.55, 0.45], [0.20, 0.10]])
    predictions, confidence = decision_confidence(probabilities, thresholds=0.5)
    assert predictions.shape == targets.shape
    assert confidence.shape == targets.shape
    curve = selective_prediction_curve(
        targets,
        probabilities,
        confidence_thresholds=[0.5, 0.8, 0.99],
    )
    assert len(curve) == 3
    assert curve[0]["coverage"] == 1.0
    assert curve[0]["accepted_accuracy"] == 0.625
    assert curve[1]["coverage"] < 1.0
    assert curve[2]["coverage"] <= curve[1]["coverage"]
    assert curve[2]["accepted_accuracy"] == 1.0

    rows = [
        _prediction_row("v1", "validation", [1, 0, 0, 0, 0], [0.9, 0.1, 0.2, 0.1, 0.1]),
        _prediction_row("v2", "validation", [0, 1, 0, 0, 0], [0.2, 0.8, 0.1, 0.1, 0.1]),
        _prediction_row("h1", "holdout", [1, 0, 0, 0, 0], [0.95, 0.05, 0.05, 0.05, 0.05]),
        _prediction_row("h2", "holdout", [0, 1, 0, 0, 0], [0.55, 0.45, 0.1, 0.1, 0.1]),
    ]
    validation_path = tmp_path / "validation_predictions.csv"
    holdout_path = tmp_path / "holdout_predictions.csv"
    _write_predictions_csv(validation_path, rows[:2])
    _write_predictions_csv(holdout_path, rows[2:])
    frame, loaded_targets, loaded_probabilities = load_prediction_csv(holdout_path)
    assert len(frame) == 2
    assert loaded_targets.shape == (2, len(LABELS))
    assert loaded_probabilities.shape == (2, len(LABELS))
    result = evaluate_selective_prediction_csv(
        validation_path,
        holdout_path,
        confidence_thresholds=[0.5, 0.9],
    )
    assert set(result["tuned_thresholds"]) == set(LABELS)
    assert len(result["holdout_at_0.5"]) == 2
    assert len(result["holdout_at_tuned"]) == 2
    assert result["holdout_at_0.5"][0]["coverage"] == 1.0
    with pytest.raises(ValueError):
        decision_confidence(probabilities, thresholds=[0.5])


def test_error_analysis_rows_and_csv(tmp_path):
    rows = [
        _prediction_row("x1", "holdout", [1, 0, 0, 0, 0], [0.95, 0.05, 0.05, 0.05, 0.05]),
        _prediction_row("x2", "holdout", [0, 1, 1, 0, 0], [0.80, 0.40, 0.20, 0.10, 0.10]),
        _prediction_row("x3", "holdout", [1, 0, 1, 1, 0], [0.90, 0.20, 0.60, 0.30, 0.10]),
    ]
    path = tmp_path / "holdout_predictions.csv"
    _write_predictions_csv(path, rows)
    all_rows = error_rows_from_csv(path)
    assert [row["image_id"] for row in all_rows] == ["x2", "x3"]
    assert all_rows[0]["false_positives"] == "dress"
    assert all_rows[0]["false_negatives"] == "trousers;skirt"
    assert all_rows[0]["error_count"] == 3
    assert 0.0 <= all_rows[0]["max_error_confidence"] <= 1.0
    assert all_rows[1]["false_negatives"] == "outerwear"
    limited = error_rows_from_csv(path, limit=1)
    assert len(limited) == 1
    output = tmp_path / "errors.csv"
    write_error_rows(limited, output)
    with output.open(encoding="utf-8", newline="") as handle:
        saved = list(csv.DictReader(handle))
    assert len(saved) == 1
    assert saved[0]["image_id"] == "x2"


def test_frozen_test_evaluation_reuses_preprocess_and_does_not_tune_thresholds(tmp_path):
    checkpoint_path = tmp_path / "best_model.pt"
    _write_tiny_checkpoint(checkpoint_path)
    images_root = tmp_path / "test_images"
    rows = []
    for index in range(3):
        relative = f"original_test_data/dress/{index:03d}.jpg"
        _make_tiny_image(images_root / relative)
        vector = [0] * len(LABELS)
        vector[index % len(LABELS)] = 1
        row = {"image_id": f"mall_{index:03d}", "relative_path": relative}
        row.update({label: bit for label, bit in zip(LABELS, vector)})
        rows.append(row)
    manifest_path = tmp_path / "test_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    config = load_training_config(REPO_ROOT / "configs" / "training_v4.yaml")
    config["data"].update(
        {
            "image_size": 16,
            "resize_size": 16,
            "preprocess": "letterbox",
            "batch_size": 2,
            "num_workers": 0,
        }
    )
    result = evaluate_frozen_test(
        config,
        checkpoint_path,
        manifest_path=manifest_path,
        images_root=images_root,
        output_dir=tmp_path / "test_out",
        device="cpu",
    )
    assert result["preprocess"] == "letterbox"
    assert result["metrics"]["num_samples"] == 3
    assert result["metrics"]["thresholds"] == {label: 0.5 for label in LABELS}
    assert (tmp_path / "test_out" / "test_metrics.json").is_file()
    with (tmp_path / "test_out" / "test_predictions.csv").open(encoding="utf-8") as handle:
        predictions = list(csv.DictReader(handle))
    assert len(predictions) == 3
    assert predictions[0]["split"] == "test"

    bad_config = json.loads(json.dumps(config))
    bad_config["data"]["preprocess"] = "crop"
    bad_config["data"]["resize_size"] = 16
    with pytest.raises(ValueError, match="preprocess"):
        evaluate_frozen_test(
            bad_config,
            checkpoint_path,
            manifest_path=manifest_path,
            images_root=images_root,
            device="cpu",
        )


def test_bootstrap_paired_and_domain_drop_intervals():
    labels = ("a", "b")
    targets = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    good = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.8], [0.1, 0.1]])
    bad = np.array([[0.4, 0.6], [0.4, 0.6], [0.4, 0.6], [0.4, 0.6]])
    assert macro_f1_score(targets, good, labels=labels) == pytest.approx(1.0)
    same = paired_bootstrap_macro_f1_difference(
        targets,
        good,
        good,
        n_resamples=50,
        seed=7,
        labels=labels,
    )
    assert same["observed_difference"] == 0.0
    assert same["ci_lower"] == 0.0
    assert same["ci_upper"] == 0.0
    result = paired_bootstrap_macro_f1_difference(
        targets,
        good,
        bad,
        n_resamples=100,
        seed=7,
        labels=labels,
    )
    assert result["macro_f1_a"] > result["macro_f1_b"]
    assert result["observed_difference"] > 0.0
    assert result["ci_lower"] <= result["ci_upper"]
    repeat = paired_bootstrap_macro_f1_difference(
        targets,
        good,
        bad,
        n_resamples=100,
        seed=7,
        labels=labels,
    )
    assert result == repeat
    validation = np.array([[1, 0], [1, 0], [0, 1]])
    phone = np.array([[1, 0], [0, 1], [1, 0]])
    drop = bootstrap_domain_drop(
        validation,
        validation.astype(float),
        phone,
        np.array([[0.1, 0.9], [0.9, 0.1], [0.1, 0.9]]),
        n_resamples=100,
        seed=7,
        labels=labels,
    )
    assert drop["observed_drop"] > 0.0
    assert drop["ci_lower"] <= drop["ci_upper"]
    perfect_phone = bootstrap_domain_drop(
        validation,
        validation.astype(float),
        validation,
        validation.astype(float),
        n_resamples=50,
        seed=7,
        labels=labels,
    )
    assert perfect_phone["observed_drop"] == 0.0
    assert perfect_phone["ci_lower"] <= perfect_phone["ci_upper"]
    assert perfect_phone["ci_lower"] <= 0.0 <= perfect_phone["ci_upper"]
    averaged = paired_bootstrap_seed_mean_macro_f1_difference(
        targets,
        [good, good],
        [good, good],
        n_resamples=50,
        labels=labels,
    )
    assert averaged["num_seeds"] == 2
    assert averaged["observed_difference"] == 0.0
    assert averaged["ci_lower"] == 0.0 and averaged["ci_upper"] == 0.0
    averaged_bad = paired_bootstrap_seed_mean_macro_f1_difference(
        targets,
        [good, good],
        [bad, bad],
        n_resamples=100,
        labels=labels,
    )
    assert averaged_bad["observed_difference"] > 0.0
    assert averaged_bad["ci_lower"] <= averaged_bad["ci_upper"]
    with pytest.raises(ValueError):
        paired_bootstrap_seed_mean_macro_f1_difference(targets, [good], [bad, bad], labels=labels)


def test_plots_and_selective_threshold_rule(tmp_path):
    targets = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    before = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.8], [0.1, 0.1]])
    after = np.array([[0.7, 0.2], [0.2, 0.7], [0.65, 0.65], [0.2, 0.2]])
    bins = reliability_bins(targets, before, n_bins=5)
    assert sum(row["count"] for row in bins) == targets.size
    reliability_path = plot_reliability_diagram(targets, before, after, tmp_path / "reliability.png")
    assert reliability_path.is_file() and reliability_path.stat().st_size > 0
    curve = [
        {"confidence_threshold": 0.5, "coverage": 1.0, "accepted_accuracy": 0.8},
        {"confidence_threshold": 0.8, "coverage": 0.6, "accepted_accuracy": 0.9},
        {"confidence_threshold": 0.95, "coverage": 0.3, "accepted_accuracy": 0.95},
    ]
    assert select_confidence_threshold(curve, min_coverage=0.5)["confidence_threshold"] == 0.8
    with pytest.raises(ValueError):
        select_confidence_threshold(curve, min_coverage=0.0)
    with pytest.raises(ValueError):
        select_confidence_threshold(curve[1:], min_coverage=0.9)
    coverage_path = plot_coverage_accuracy(
        {"holdout @0.5": curve, "holdout tuned": curve[:2]},
        tmp_path / "coverage_accuracy.png",
        markers={"validation rule": (0.6, 0.9)},
    )
    assert coverage_path.is_file() and coverage_path.stat().st_size > 0
    with pytest.raises(ValueError):
        plot_coverage_accuracy({"holdout": curve}, tmp_path / "bad.png", markers={"bad": (1.5, 0.5)})


def test_error_gallery_groups_by_cause(tmp_path):
    rows = [
        _prediction_row("x1", "holdout", [1, 0, 0, 0, 0], [0.95, 0.05, 0.05, 0.05, 0.05]),
        _prediction_row("x2", "holdout", [0, 1, 1, 0, 0], [0.80, 0.40, 0.20, 0.10, 0.10]),
        _prediction_row("x3", "holdout", [1, 0, 1, 1, 0], [0.90, 0.20, 0.60, 0.30, 0.10]),
    ]
    predictions_path = tmp_path / "holdout_predictions.csv"
    _write_predictions_csv(predictions_path, rows)
    error_rows = error_rows_from_csv(predictions_path)
    error_rows[0]["cause"] = "look-alike class"
    error_rows[1]["cause"] = "background"
    errors_csv = tmp_path / "errors.csv"
    write_error_rows(error_rows, errors_csv)
    images_root = tmp_path / "images"
    manifest_rows = []
    for image_id in ("x2", "x3"):
        relative = f"deepfashion2_original_images/holdout/image/{image_id}.jpg"
        _make_tiny_image(images_root / relative)
        manifest_rows.append({"deepfashion2_image_id": image_id, "image_rel_path": relative})
    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["deepfashion2_image_id", "image_rel_path"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest_rows)
    result = make_error_gallery(
        errors_csv,
        manifest_path,
        images_root,
        tmp_path / "gallery",
        columns=2,
        thumb_size=64,
    )
    assert result["total_rows"] == 2
    assert len(result["sheets"]) == 2
    assert {sheet["cause"] for sheet in result["sheets"]} == {"look-alike class", "background"}
    for sheet in result["sheets"]:
        assert Path(sheet["path"]).is_file()
        assert sheet["missing"] == []


def test_predict_image_one_image_inference(tmp_path):
    checkpoint_path = tmp_path / "best_model.pt"
    _write_tiny_checkpoint(checkpoint_path)
    image_path = tmp_path / "new_image.jpg"
    _make_tiny_image(image_path)
    config = load_training_config(REPO_ROOT / "configs" / "training_v4.yaml")
    config["data"].update(
        {
            "image_size": 16,
            "resize_size": 16,
            "preprocess": "letterbox",
            "batch_size": 2,
            "num_workers": 0,
        }
    )
    result = predict_image(config, checkpoint_path, image_path, thresholds=[0.5] * len(LABELS), device="cpu")
    assert set(result["probabilities"]) == set(LABELS)
    assert set(result["predicted"]) == set(LABELS)
    assert all(0.0 <= value <= 1.0 for value in result["probabilities"].values())
    assert result["image"] == "new_image.jpg"
    assert result["preprocess"] == "letterbox"
    scaled = predict_image(
        config,
        checkpoint_path,
        image_path,
        temperature=2.0,
        device="cpu",
    )
    assert scaled["temperature"] == 2.0

    bad_config = json.loads(json.dumps(config))
    bad_config["data"]["preprocess"] = "crop"
    bad_config["data"]["resize_size"] = 16
    with pytest.raises(ValueError, match="preprocess"):
        predict_image(bad_config, checkpoint_path, image_path, device="cpu")


def test_frozen_evaluation_suite_with_synthetic_checkpoints(tmp_path):
    outputs_root = tmp_path / "outputs"
    config = load_training_config(REPO_ROOT / "configs" / "training_v4.yaml")
    config["data"].update(
        {
            "image_size": 16,
            "resize_size": 16,
            "preprocess": "letterbox",
            "batch_size": 2,
            "num_workers": 0,
        }
    )
    images_root = tmp_path / "test_images"
    manifest_rows = []
    for index in range(4):
        relative = f"original_test_data/dress/{index:03d}.jpg"
        _make_tiny_image(images_root / relative)
        vector = [0] * len(LABELS)
        vector[index % len(LABELS)] = 1
        row = {"image_id": f"mall_{index:03d}", "relative_path": relative}
        row.update({label: bit for label, bit in zip(LABELS, vector)})
        manifest_rows.append(row)
    manifest_path = tmp_path / "test_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest_rows)
    validation_rows = [
        _prediction_row("v1", "validation", [1, 0, 0, 0, 0], [0.9, 0.1, 0.1, 0.1, 0.1]),
        _prediction_row("v2", "validation", [0, 1, 0, 0, 0], [0.1, 0.8, 0.1, 0.1, 0.1]),
        _prediction_row("v3", "validation", [0, 0, 1, 0, 0], [0.1, 0.1, 0.7, 0.1, 0.1]),
        _prediction_row("v4", "validation", [0, 0, 0, 1, 0], [0.1, 0.1, 0.1, 0.8, 0.1]),
    ]
    calibration_runs = []
    selective_runs = []
    for model_name in ("scratch_cnn", "resnet18"):
        run_dir = outputs_root / model_name / "seed_42"
        run_dir.mkdir(parents=True)
        _write_tiny_checkpoint(run_dir / "best_model.pt", model_name=model_name)
        tuned = {label: (0.4 if label == "dress" else 0.5) for label in LABELS}
        (run_dir / "metrics.json").write_text(json.dumps({"tuned_thresholds": tuned}), encoding="utf-8")
        _write_predictions_csv(run_dir / "validation_predictions.csv", validation_rows)
        calibration_runs.append({"model": model_name, "seed": 42, "temperature": 1.5})
        selective_runs.append(
            {
                "model": model_name,
                "seed": 42,
                "operating_points": {
                    "default_thresholds": {"selected_confidence_threshold": 0.5}
                },
            }
        )
    calibration_path = tmp_path / "calibration.json"
    selective_path = tmp_path / "selective.json"
    calibration_path.write_text(json.dumps({"runs": calibration_runs}), encoding="utf-8")
    selective_path.write_text(json.dumps({"runs": selective_runs}), encoding="utf-8")
    results_dir = tmp_path / "test_results"
    kwargs = {
        "models": ("scratch_cnn", "resnet18"),
        "seeds": (42,),
        "primary_model": "resnet18",
        "primary_seed": 42,
        "manifest_path": manifest_path,
        "images_root": images_root,
        "batch_size": 2,
        "num_workers": 0,
        "device": "cpu",
        "n_resamples": 20,
        "bootstrap_seed": 7,
    }
    payload = evaluate_frozen_suite(
        config,
        outputs_root,
        calibration_path,
        selective_path,
        results_dir,
        **kwargs,
    )
    assert len(payload["runs"]) == 2
    assert payload["protocol"]["num_test_images"] == 4
    assert "seed_mean_at_0_5" in payload["paired_bootstrap_resnet18_minus_scratch_cnn"]
    for entry in payload["runs"]:
        assert (results_dir / entry["predictions_csv"]).is_file()
        assert entry["test_metrics_at_0_5"]["num_samples"] == 4
        assert entry["test_calibration"]["temperature"] == 1.5
        assert entry["test_calibration"]["before"]["num_values"] == 4 * len(LABELS)
        assert entry["domain_drop"]["at_0_5"]["phone_samples"] == 4
    assert (results_dir / "test_metrics.json").is_file()
    with pytest.raises(FileExistsError):
        evaluate_frozen_suite(
            config,
            outputs_root,
            calibration_path,
            selective_path,
            results_dir,
            **kwargs,
        )


def test_official_kaggle_evaluation_pipeline_with_synthetic_data(tmp_path):
    config = load_training_config(REPO_ROOT / "configs" / "training_v4.yaml")
    config["data"].update(
        {
            "image_size": 16,
            "resize_size": 16,
            "preprocess": "letterbox",
            "batch_size": 2,
            "num_workers": 0,
        }
    )
    public_images = tmp_path / "public_images"
    manifest_rows = []
    for split in ("validation", "holdout"):
        for index in range(2):
            image_id = f"{split}/00010{index}.jpg"
            relative = f"deepfashion2_original_images/{split}/image/00010{index}.jpg"
            _make_tiny_image(public_images / relative)
            vector = [0] * len(LABELS)
            vector[index % len(LABELS)] = 1
            row = {
                "deepfashion2_image_id": image_id,
                "image_rel_path": relative,
                "split": split,
            }
            row.update({label: bit for label, bit in zip(LABELS, vector)})
            manifest_rows.append(row)
    public_manifest = tmp_path / "public_manifest.csv"
    with public_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest_rows)

    validation_rows = [
        _prediction_row("validation/000100.jpg", "validation", [1, 0, 0, 0, 0], [0.9, 0.1, 0.1, 0.1, 0.1]),
        _prediction_row("validation/000101.jpg", "validation", [0, 1, 0, 0, 0], [0.1, 0.8, 0.1, 0.1, 0.1]),
    ]
    holdout_rows = [
        _prediction_row("holdout/000100.jpg", "holdout", [1, 0, 0, 0, 0], [0.9, 0.1, 0.1, 0.1, 0.1]),
        _prediction_row("holdout/000101.jpg", "holdout", [0, 1, 0, 0, 0], [0.8, 0.2, 0.1, 0.1, 0.1]),
    ]
    outputs_root = tmp_path / "outputs"
    for model_name in ("scratch_cnn", "resnet18"):
        run_dir = outputs_root / model_name / "seed_42"
        run_dir.mkdir(parents=True)
        _write_tiny_checkpoint(run_dir / "best_model.pt", model_name=model_name)
        tuned = {label: 0.5 for label in LABELS}
        (run_dir / "metrics.json").write_text(json.dumps({"tuned_thresholds": tuned}), encoding="utf-8")
        _write_predictions_csv(run_dir / "validation_predictions.csv", validation_rows)
        _write_predictions_csv(run_dir / "holdout_predictions.csv", holdout_rows)

    test_images = tmp_path / "test_images"
    test_manifest_rows = []
    for index in range(2):
        relative = f"original_test_data/dress/00010{index}.jpg"
        _make_tiny_image(test_images / relative)
        vector = [0] * len(LABELS)
        vector[index % len(LABELS)] = 1
        row = {"image_id": f"mall_10{index}", "relative_path": relative}
        row.update({label: bit for label, bit in zip(LABELS, vector)})
        test_manifest_rows.append(row)
    test_manifest = tmp_path / "test_manifest.csv"
    with test_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(test_manifest_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(test_manifest_rows)

    results_dir = tmp_path / "results"
    test_results_dir = tmp_path / "test_results"
    payload = evaluate_official_v4(
        config,
        outputs_root,
        public_images,
        results_dir,
        test_results_dir,
        models=("scratch_cnn", "resnet18"),
        seeds=(42,),
        primary_model="resnet18",
        primary_seed=42,
        manifest_path=public_manifest,
        batch_size=2,
        num_workers=0,
        device="cpu",
        n_resamples=10,
        bootstrap_seed=7,
        test_manifest_path=test_manifest,
        test_images_root=test_images,
    )
    for name in (
        "calibration.json",
        "selective_prediction.json",
        "error_summary.json",
        "evaluation_summary.json",
    ):
        assert (results_dir / name).is_file()
    calibration_payload = payload["calibration"]
    assert len(calibration_payload["runs"]) == 2
    assert {run["logit_source"]["method"] for run in calibration_payload["runs"]} == {"checkpoint_images"}
    sheets = payload["errors"]["candidate_gallery_sheets"]
    assert len(sheets) == 1
    assert (results_dir / sheets[0]["path"]).is_file()
    assert (test_results_dir / "test_metrics.json").is_file()
    assert len(payload["frozen_test"]["runs"]) == 2
    for figure in [
        *payload["summary"]["reliability_figures"].values(),
        *payload["summary"]["coverage_accuracy_figures"].values(),
    ]:
        assert (results_dir / figure).is_file()
