"""Validation-fitted temperature scaling and calibration metrics for multi-label probabilities."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.common import LABELS
from ..data.public_dataset import (
    DeepFashion2Dataset,
    collate_batch,
    load_public_manifest,
    resolve_path,
)
from ..models.cnn import build_model
from ..training.train_baseline import load_training_config


def sigmoid(values) -> np.ndarray:
    """Numerically stable sigmoid for a numpy array."""
    array = np.asarray(values, dtype=np.float64)
    output = np.empty_like(array)
    positive = array >= 0
    output[positive] = 1.0 / (1.0 + np.exp(-array[positive]))
    exp_values = np.exp(array[~positive])
    output[~positive] = exp_values / (1.0 + exp_values)
    return output


def _validate_logits_targets(logits, targets) -> tuple[np.ndarray, np.ndarray]:
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if logits.ndim != 2 or targets.ndim != 2:
        raise ValueError("logits and targets must be 2D arrays")
    if logits.shape != targets.shape:
        raise ValueError("logits and targets must have the same shape")
    if logits.size == 0:
        raise ValueError("logits and targets must not be empty")
    if not np.isfinite(logits).all():
        raise ValueError("logits must be finite")
    return logits, targets


def binary_cross_entropy_with_logits(logits, targets) -> float:
    logits, targets = _validate_logits_targets(logits, targets)
    losses = np.logaddexp(0.0, logits) - targets * logits
    return float(np.mean(losses))


def temperature_scale_probabilities(logits, temperature: float) -> np.ndarray:
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a positive finite value")
    logits = np.asarray(logits, dtype=np.float64)
    return sigmoid(logits / temperature)


def calibration_metrics(targets, probabilities, *, n_bins: int = 10) -> dict:
    """Compute NLL, Brier score and equal-width ECE over all image-label entries."""
    targets = np.asarray(targets, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if targets.ndim != 2 or probabilities.ndim != 2 or targets.shape != probabilities.shape:
        raise ValueError("targets and probabilities must be same-shaped 2D arrays")
    if targets.size == 0:
        raise ValueError("targets and probabilities must not be empty")
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    clipped = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    nll = -np.mean(targets * np.log(clipped) + (1.0 - targets) * np.log(1.0 - clipped))
    brier = np.mean((probabilities - targets) ** 2)
    flat_targets = targets.ravel()
    flat_probabilities = clipped.ravel()
    bin_indices = np.minimum((flat_probabilities * n_bins).astype(np.int64), n_bins - 1)
    total = flat_probabilities.size
    ece = 0.0
    for bin_index in range(n_bins):
        mask = bin_indices == bin_index
        if not mask.any():
            continue
        count = int(mask.sum())
        confidence = float(flat_probabilities[mask].mean())
        accuracy = float(flat_targets[mask].mean())
        ece += (count / total) * abs(accuracy - confidence)
    return {
        "nll": round(float(nll), 6),
        "brier": round(float(brier), 6),
        "ece": round(float(ece), 6),
        "n_bins": int(n_bins),
        "num_values": int(total),
    }


def fit_temperature(
    logits,
    targets,
    *,
    bounds: tuple[float, float] = (0.05, 20.0),
    iterations: int = 100,
) -> float:
    """Fit one scalar temperature > 0 by minimizing validation BCE on logits / T."""
    logits, targets = _validate_logits_targets(logits, targets)
    lower, upper = float(bounds[0]), float(bounds[1])
    if lower <= 0 or upper <= lower:
        raise ValueError("temperature bounds must satisfy 0 < lower < upper")

    def objective(log_temperature: float) -> float:
        temperature = math.exp(log_temperature)
        return binary_cross_entropy_with_logits(logits / temperature, targets)

    low = math.log(lower)
    high = math.log(upper)
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    point_c = high - ratio * (high - low)
    point_d = low + ratio * (high - low)
    value_c = objective(point_c)
    value_d = objective(point_d)
    for _ in range(int(iterations)):
        if value_c < value_d:
            high = point_d
            point_d = point_c
            value_d = value_c
            point_c = high - ratio * (high - low)
            value_c = objective(point_c)
        else:
            low = point_c
            point_c = point_d
            value_c = value_d
            point_d = low + ratio * (high - low)
            value_d = objective(point_d)
    best_log_temperature = (low + high) / 2.0
    return round(math.exp(best_log_temperature), 6)


def evaluate_temperature_scaling(
    validation_logits,
    validation_targets,
    holdout_logits,
    holdout_targets,
    *,
    n_bins: int = 10,
) -> dict:
    """Fit temperature on validation logits and report metrics before/after on validation/holdout."""
    validation_logits, validation_targets = _validate_logits_targets(validation_logits, validation_targets)
    holdout_logits, holdout_targets = _validate_logits_targets(holdout_logits, holdout_targets)
    temperature = fit_temperature(validation_logits, validation_targets)
    validation_before = sigmoid(validation_logits)
    validation_after = temperature_scale_probabilities(validation_logits, temperature)
    holdout_before = sigmoid(holdout_logits)
    holdout_after = temperature_scale_probabilities(holdout_logits, temperature)
    return {
        "temperature": temperature,
        "validation_before": calibration_metrics(validation_targets, validation_before, n_bins=n_bins),
        "validation_after": calibration_metrics(validation_targets, validation_after, n_bins=n_bins),
        "holdout_before": calibration_metrics(holdout_targets, holdout_before, n_bins=n_bins),
        "holdout_after": calibration_metrics(holdout_targets, holdout_after, n_bins=n_bins),
    }


def load_checkpoint_model(checkpoint_path: Path | str, *, device: str = "cpu"):
    """Build a model from a saved training checkpoint and load its weights."""
    checkpoint = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    model_name = str(checkpoint["model_name"])
    labels = tuple(checkpoint.get("labels", LABELS))
    state_dict = checkpoint["state_dict"]
    if model_name == "resnet18":
        dropout = 0.1 if any(key.startswith("fc.1.") for key in state_dict) else 0.0
    elif model_name == "scratch_cnn":
        dropout = 0.0
    else:
        raise ValueError(f"Unsupported checkpoint model: {model_name}")
    model = build_model(model_name, num_labels=len(labels), dropout=dropout, pretrained=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, checkpoint


@torch.no_grad()
def predict_logits(model, dataset, *, batch_size: int = 32, num_workers: int = 0, device: str = "cpu"):
    """Return image ids, targets and raw logits for a dataset."""
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        collate_fn=collate_batch,
    )
    model.eval()
    image_ids: list[str] = []
    targets_list = []
    logits_list = []
    for images, labels, batch_ids in loader:
        batch_logits = model(images.to(device)).cpu().numpy()
        image_ids.extend(batch_ids)
        targets_list.append(labels.numpy())
        logits_list.append(batch_logits)
    targets = np.concatenate(targets_list, axis=0).astype(np.int64)
    logits = np.concatenate(logits_list, axis=0).astype(np.float64)
    return image_ids, targets, logits


def calibrate_checkpoint(
    config: dict,
    checkpoint_path: Path | str,
    *,
    manifest_path: Path | str | None = None,
    images_root: Path | str | None = None,
    output_dir: Path | str | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    device: str | None = None,
) -> dict:
    """Fit validation temperature for one checkpoint and optionally save calibration.json."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint_model(checkpoint_path, device=device)
    manifest_file = resolve_path(manifest_path or config["manifest"])
    images_dir = Path(images_root if images_root is not None else config["images_root"])
    if not images_dir.is_absolute():
        images_dir = resolve_path(images_dir)
    data_cfg = config["data"]
    preprocess = str(data_cfg.get("preprocess", "crop"))
    if checkpoint.get("preprocess") is not None and checkpoint["preprocess"] != preprocess:
        raise ValueError("Checkpoint preprocess does not match training config")
    if checkpoint.get("image_size") is not None and int(checkpoint["image_size"]) != int(data_cfg["image_size"]):
        raise ValueError("Checkpoint image_size does not match training config")

    manifest = load_public_manifest(manifest_file)
    common = {
        "image_size": int(data_cfg["image_size"]),
        "resize_size": int(data_cfg["resize_size"]),
        "augment": False,
        "preprocess": preprocess,
    }
    validation_dataset = DeepFashion2Dataset(manifest, images_dir, split="validation", **common)
    holdout_dataset = DeepFashion2Dataset(manifest, images_dir, split="holdout", **common)
    batch = int(batch_size if batch_size is not None else data_cfg.get("batch_size", 32))
    workers = int(num_workers if num_workers is not None else data_cfg.get("num_workers", 0))
    _, validation_targets, validation_logits = predict_logits(
        model, validation_dataset, batch_size=batch, num_workers=workers, device=device
    )
    _, holdout_targets, holdout_logits = predict_logits(
        model, holdout_dataset, batch_size=batch, num_workers=workers, device=device
    )
    result = {
        "model": str(checkpoint.get("model_name", "")),
        "seed": int(checkpoint.get("seed", 0)),
        "image_size": int(data_cfg["image_size"]),
        "resize_size": int(data_cfg["resize_size"]),
        "preprocess": preprocess,
        **evaluate_temperature_scaling(
            validation_logits,
            validation_targets,
            holdout_logits,
            holdout_targets,
        ),
    }
    if output_dir is not None:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        with (output_path / "calibration.json").open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit validation temperature scaling for one checkpoint.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--images-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device")
    args = parser.parse_args(argv)
    config = load_training_config(args.config)
    result = calibrate_checkpoint(
        config,
        args.checkpoint,
        manifest_path=args.manifest,
        images_root=args.images_root,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
