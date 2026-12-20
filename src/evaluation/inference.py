"""One-command inference demo for a saved checkpoint on a new image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from ..data.common import LABELS
from ..data.public_dataset import prepare_image
from ..training.train_baseline import load_training_config
from .calibration import load_checkpoint_model, sigmoid, temperature_scale_probabilities


def predict_image(
    config: dict,
    checkpoint_path: Path | str,
    image_path: Path | str,
    *,
    thresholds=0.5,
    temperature: float | None = None,
    device: str | None = None,
) -> dict:
    """Preprocess one image with the checkpoint config and return per-label probabilities/predictions."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint_model(checkpoint_path, device=device)
    data_cfg = config["data"]
    image_size = int(data_cfg["image_size"])
    resize_size = int(data_cfg["resize_size"])
    preprocess = str(data_cfg.get("preprocess", "crop"))
    if checkpoint.get("image_size") is not None and int(checkpoint["image_size"]) != image_size:
        raise ValueError("Checkpoint image_size does not match config")
    if checkpoint.get("resize_size") is not None and int(checkpoint["resize_size"]) != resize_size:
        raise ValueError("Checkpoint resize_size does not match config")
    if checkpoint.get("preprocess") is not None and checkpoint["preprocess"] != preprocess:
        raise ValueError("Checkpoint preprocess does not match config")
    labels = tuple(checkpoint.get("labels", LABELS))
    with Image.open(image_path) as handle:
        image = handle.convert("RGB")
    tensor = prepare_image(
        image,
        image_size=image_size,
        resize_size=resize_size,
        augment=False,
        preprocess=preprocess,
    )
    with torch.no_grad():
        logits = model(tensor.unsqueeze(0).to(device)).cpu().numpy()[0].astype("float64")
    probabilities = (
        sigmoid(logits)
        if temperature is None
        else temperature_scale_probabilities(logits, float(temperature))
    )
    if isinstance(thresholds, (list, tuple)) or hasattr(thresholds, "__len__"):
        threshold_values = [float(value) for value in thresholds]
    else:
        threshold_values = [float(thresholds)] * len(labels)
    if len(threshold_values) != len(labels):
        raise ValueError("Threshold count does not match labels")
    return {
        "image": Path(image_path).name,
        "model": str(checkpoint.get("model_name", "")),
        "seed": int(checkpoint.get("seed", 0)),
        "preprocess": preprocess,
        "image_size": image_size,
        "temperature": None if temperature is None else float(temperature),
        "probabilities": {label: round(float(value), 6) for label, value in zip(labels, probabilities)},
        "predicted": {
            label: int(value >= threshold)
            for label, value, threshold in zip(labels, probabilities, threshold_values)
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one-image inference with a saved checkpoint.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--thresholds-json", type=Path)
    parser.add_argument("--calibration-json", type=Path)
    parser.add_argument("--device")
    args = parser.parse_args(argv)
    config = load_training_config(args.config)
    thresholds = 0.5
    if args.thresholds_json is not None:
        metrics = json.loads(args.thresholds_json.read_text(encoding="utf-8"))
        thresholds = metrics.get("tuned_thresholds", metrics)
        thresholds = [float(thresholds[label]) for label in LABELS]
    temperature = None
    if args.calibration_json is not None:
        temperature = float(json.loads(args.calibration_json.read_text(encoding="utf-8"))["temperature"])
    result = predict_image(
        config,
        args.checkpoint,
        args.image,
        thresholds=thresholds,
        temperature=temperature,
        device=args.device,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
