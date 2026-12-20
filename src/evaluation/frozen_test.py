"""Single-evaluation utilities for the frozen own test set."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from ..data.common import LABELS, REPO_ROOT
from ..data.public_dataset import prepare_image, resolve_path
from ..training.metrics import compute_metrics
from ..training.train_baseline import load_training_config
from .calibration import load_checkpoint_model, predict_logits, sigmoid, temperature_scale_probabilities

DEFAULT_TEST_MANIFEST = REPO_ROOT / "data" / "test" / "manifests" / "test_manifest.csv"


class OwnTestDataset(Dataset):
    """Dataset backed by the frozen own test manifest."""

    def __init__(
        self,
        manifest_path: Path | str,
        *,
        images_root: Path | str | None = None,
        image_size: int = 224,
        resize_size: int = 256,
        preprocess: str = "crop",
    ) -> None:
        frame = pd.read_csv(manifest_path)
        required = ["image_id", "relative_path", *LABELS]
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"Test manifest is missing columns: {missing}")
        if frame["image_id"].duplicated().any():
            raise ValueError("Test manifest contains duplicate image ids")
        for label in LABELS:
            if not frame[label].isin([0, 1]).all():
                raise ValueError(f"Test manifest label column {label} must contain only 0/1 values")
        root = Path(images_root) if images_root is not None else REPO_ROOT
        if not root.is_absolute():
            root = resolve_path(root)
        self.frame = frame.reset_index(drop=True)
        self.images_root = root
        self.image_size = int(image_size)
        self.resize_size = int(resize_size)
        self.preprocess = str(preprocess)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image_path = self.images_root / str(row["relative_path"]).replace("\\", "/")
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing test image: {image_path}")
        with Image.open(image_path) as handle:
            image = handle.convert("RGB")
        tensor = prepare_image(
            image,
            image_size=self.image_size,
            resize_size=self.resize_size,
            augment=False,
            preprocess=self.preprocess,
        )
        labels = torch.tensor([float(row[label]) for label in LABELS], dtype=torch.float32)
        return tensor, labels, str(row["image_id"])


def _write_test_predictions_csv(
    image_ids: list[str],
    targets: np.ndarray,
    probabilities: np.ndarray,
    *,
    thresholds,
    path: Path,
) -> None:
    columns = ["image_id", "split"]
    columns += [f"true_{label}" for label in LABELS]
    columns += [f"prob_{label}" for label in LABELS]
    columns += [f"pred_{label}" for label in LABELS]
    columns += ["true_label_count", "pred_label_count"]
    threshold_array = np.full(len(LABELS), float(thresholds)) if np.ndim(thresholds) == 0 else np.asarray(thresholds, dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row_index, image_id in enumerate(image_ids):
            true_bits = targets[row_index]
            probabilities_row = probabilities[row_index]
            pred_bits = (probabilities_row >= threshold_array).astype(int)
            row = [image_id, "test"]
            row += [int(value) for value in true_bits]
            row += [f"{float(value):.6f}" for value in probabilities_row]
            row += [int(value) for value in pred_bits]
            row += [int(true_bits.sum()), int(pred_bits.sum())]
            writer.writerow(row)


def evaluate_frozen_test(
    config: dict,
    checkpoint_path: Path | str,
    *,
    manifest_path: Path | str | None = None,
    images_root: Path | str | None = None,
    thresholds=0.5,
    temperature: float | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    device: str | None = None,
    output_dir: Path | str | None = None,
) -> dict:
    """Evaluate one checkpoint on the frozen own test set once with fixed thresholds."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint_model(checkpoint_path, device=device)
    data_cfg = config["data"]
    image_size = int(data_cfg["image_size"])
    resize_size = int(data_cfg["resize_size"])
    preprocess = str(data_cfg.get("preprocess", "crop"))
    if checkpoint.get("image_size") is not None and int(checkpoint["image_size"]) != image_size:
        raise ValueError("Checkpoint image_size does not match evaluation config")
    if checkpoint.get("resize_size") is not None and int(checkpoint["resize_size"]) != resize_size:
        raise ValueError("Checkpoint resize_size does not match evaluation config")
    if checkpoint.get("preprocess") is not None and checkpoint["preprocess"] != preprocess:
        raise ValueError("Checkpoint preprocess does not match evaluation config")

    manifest_file = Path(manifest_path) if manifest_path is not None else DEFAULT_TEST_MANIFEST
    if not manifest_file.is_absolute():
        manifest_file = resolve_path(manifest_file)
    dataset = OwnTestDataset(
        manifest_file,
        images_root=images_root,
        image_size=image_size,
        resize_size=resize_size,
        preprocess=preprocess,
    )
    batch = int(batch_size if batch_size is not None else data_cfg.get("batch_size", 32))
    workers = int(num_workers if num_workers is not None else data_cfg.get("num_workers", 0))
    image_ids, targets, logits = predict_logits(
        model, dataset, batch_size=batch, num_workers=workers, device=device
    )
    if temperature is None:
        probabilities = sigmoid(logits)
        applied_temperature = None
    else:
        applied_temperature = float(temperature)
        probabilities = temperature_scale_probabilities(logits, applied_temperature)
    metrics = compute_metrics(targets, probabilities, threshold=thresholds, labels=LABELS)
    result = {
        "model": str(checkpoint.get("model_name", "")),
        "seed": int(checkpoint.get("seed", 0)),
        "image_size": image_size,
        "resize_size": resize_size,
        "preprocess": preprocess,
        "temperature": applied_temperature,
        "metrics": metrics,
    }
    if output_dir is not None:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        with (output_path / "test_metrics.json").open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        _write_test_predictions_csv(
            image_ids,
            targets,
            probabilities,
            thresholds=thresholds,
            path=output_path / "test_predictions.csv",
        )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate one checkpoint on the frozen own test set.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_TEST_MANIFEST)
    parser.add_argument("--images-root", type=Path)
    parser.add_argument("--metrics-json", type=Path)
    parser.add_argument("--calibration-json", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device")
    args = parser.parse_args(argv)
    config = load_training_config(args.config)
    thresholds = 0.5
    if args.metrics_json is not None:
        metrics = json.loads(args.metrics_json.read_text(encoding="utf-8"))
        if "tuned_thresholds" not in metrics:
            raise ValueError("metrics JSON does not contain tuned_thresholds")
        thresholds = [float(metrics["tuned_thresholds"][label]) for label in LABELS]
    temperature = None
    if args.calibration_json is not None:
        calibration = json.loads(args.calibration_json.read_text(encoding="utf-8"))
        temperature = float(calibration["temperature"])
    result = evaluate_frozen_test(
        config,
        args.checkpoint,
        manifest_path=args.manifest,
        images_root=args.images_root,
        thresholds=thresholds,
        temperature=temperature,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
