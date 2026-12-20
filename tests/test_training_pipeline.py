from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.data.common import LABELS
from src.data.public_dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    LETTERBOX_FILL,
    DeepFashion2Dataset,
    load_public_manifest,
    prepare_image,
)
from src.models.cnn import ScratchCNN, build_model, count_parameters
from src.training.metrics import compute_metrics, tune_thresholds
from src.training.run_baselines import aggregate_summary, run_baselines
from src.training.train_baseline import load_training_config, run_training

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_public_fixture(tmp_path: Path):
    images_root = tmp_path / "DeepFashion2"
    manifest_rows = []
    split_sizes = {"train": 8, "validation": 4, "holdout": 4}
    index = 0
    for split, count in split_sizes.items():
        for offset in range(count):
            index += 1
            filename = f"{index:06d}.jpg"
            relative = f"deepfashion2_original_images/{split}/image/{filename}"
            image_path = images_root / relative
            image_path.parent.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(index)
            pixels = rng.integers(0, 256, size=(60, 48, 3), dtype=np.uint8)
            Image.fromarray(pixels, mode="RGB").save(image_path, format="JPEG", quality=90)
            vector = [0] * len(LABELS)
            vector[index % len(LABELS)] = 1
            if index % 2 == 0:
                vector[(index + 1) % len(LABELS)] = 1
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
                    "img_width": 48,
                    "img_height": 60,
                }
            )
            manifest_rows.append(row)
    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest_rows)
    return manifest_path, images_root


def test_prepare_image_and_dataset_outputs_expected_shapes(tmp_path):
    manifest_path, images_root = _make_public_fixture(tmp_path)
    manifest = load_public_manifest(manifest_path)
    dataset = DeepFashion2Dataset(
        manifest,
        images_root,
        split="train",
        image_size=32,
        resize_size=36,
        augment=True,
        seed=42,
    )
    assert len(dataset) == 8
    image, labels, image_id = dataset[0]
    assert tuple(image.shape) == (3, 32, 32)
    assert labels.shape == (5,)
    assert labels.dtype == torch.float32
    assert image_id.startswith("train/")
    assert image.dtype == torch.float32

    pil_image = Image.fromarray(np.full((40, 30, 3), 128, dtype=np.uint8), mode="RGB")
    eval_tensor = prepare_image(pil_image, image_size=32, resize_size=36, augment=False)
    assert tuple(eval_tensor.shape) == (3, 32, 32)
    with pytest.raises(ValueError):
        prepare_image(pil_image, image_size=36, resize_size=32, augment=False)
    with pytest.raises(ValueError):
        prepare_image(pil_image, image_size=32, resize_size=36, augment=False, preprocess="unknown")

    letterbox_dataset = DeepFashion2Dataset(
        manifest,
        images_root,
        split="validation",
        image_size=32,
        resize_size=32,
        augment=False,
        preprocess="letterbox",
    )
    letterbox_image, _, _ = letterbox_dataset[0]
    assert tuple(letterbox_image.shape) == (3, 32, 32)


def test_letterbox_keeps_full_image_and_pads_with_imagenet_mean():
    image = Image.new("RGB", (800, 600), (0, 0, 255))
    image.paste((255, 0, 0), (0, 0, 400, 600))
    tensor = prepare_image(
        image,
        image_size=32,
        resize_size=32,
        augment=False,
        preprocess="letterbox",
    )
    assert tuple(tensor.shape) == (3, 32, 32)
    expected_fill = (
        torch.tensor(LETTERBOX_FILL, dtype=torch.float32) / 255.0
        - torch.tensor(IMAGENET_MEAN, dtype=torch.float32)
    ) / torch.tensor(IMAGENET_STD, dtype=torch.float32)
    assert torch.allclose(tensor[:, 0, :], expected_fill[:, None].expand(3, 32), atol=1e-4)
    inner = tensor[:, 4:28, :]
    red_pixels = inner[0] > inner[2]
    blue_pixels = inner[2] > inner[0]
    assert float(red_pixels.float().mean()) > 0.3
    assert float(blue_pixels.float().mean()) > 0.3


def test_letterbox_training_augmentation_keeps_context_and_shape():
    image = Image.new("RGB", (800, 600), (0, 0, 255))
    image.paste((255, 0, 0), (0, 0, 400, 600))
    for seed in (9, 10):
        tensor = prepare_image(
            image,
            image_size=32,
            resize_size=32,
            augment=True,
            rng=random.Random(seed),
            preprocess="letterbox",
        )
        assert tuple(tensor.shape) == (3, 32, 32)
        inner = tensor[:, 4:28, :]
        assert float((inner[0] > inner[2]).float().mean()) > 0.3
        assert float((inner[2] > inner[0]).float().mean()) > 0.3


def test_training_crop_resizes_large_image_before_cropping():
    # Left half red, right half blue. A direct 224px crop from the raw 800px
    # image can miss one half entirely; resizing first keeps both halves visible.
    image = Image.new("RGB", (800, 600), (0, 0, 255))
    image.paste((255, 0, 0), (0, 0, 400, 600))
    for seed in (9, 10):
        tensor = prepare_image(
            image,
            image_size=224,
            resize_size=256,
            augment=True,
            rng=random.Random(seed),
        )
        red_pixels = tensor[0] > tensor[2]
        red_fraction = float(red_pixels.float().mean())
        assert 0.1 < red_fraction < 0.9


def test_load_manifest_rejects_bad_labels_and_duplicates(tmp_path):
    manifest_path, _ = _make_public_fixture(tmp_path)
    frame = load_public_manifest(manifest_path)
    bad = frame.copy()
    bad.loc[0, "dress"] = 2
    bad_path = tmp_path / "bad.csv"
    bad.to_csv(bad_path, index=False)
    with pytest.raises(ValueError, match="0/1"):
        load_public_manifest(bad_path)

    duplicated = frame.copy()
    duplicated.loc[1, "deepfashion2_image_id"] = duplicated.loc[0, "deepfashion2_image_id"]
    dup_path = tmp_path / "dup.csv"
    duplicated.to_csv(dup_path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_public_manifest(dup_path)


def test_compute_metrics_matches_hand_calculation():
    targets = [[1, 0], [0, 1], [1, 1]]
    probabilities = [[0.9, 0.2], [0.1, 0.8], [0.8, 0.3]]
    metrics = compute_metrics(targets, probabilities, labels=("a", "b"), threshold=0.5)
    assert metrics["per_class"]["a"]["f1"] == 1.0
    assert metrics["per_class"]["b"]["f1"] == 0.6667
    assert metrics["macro_f1"] == 0.8333
    assert metrics["micro_f1"] == 0.8571
    assert metrics["subset_accuracy"] == 0.6667
    assert metrics["hamming_loss"] == 0.1667
    assert metrics["per_class"]["b"]["support"] == 2
    assert compute_metrics([[0, 0]], [[0.1, 0.2]], labels=("a", "b"))["macro_f1"] == 0.0


def test_tune_thresholds_finds_f1_optimum_closest_to_half():
    targets = [[1, 0], [0, 1], [1, 1]]
    probabilities = [[0.9, 0.2], [0.1, 0.8], [0.8, 0.3]]
    thresholds = tune_thresholds(targets, probabilities)
    assert thresholds == [0.5, 0.3]
    tuned = compute_metrics(targets, probabilities, labels=("a", "b"), threshold=thresholds)
    assert tuned["macro_f1"] == 1.0


def test_scratch_cnn_outputs_five_logits():
    model = ScratchCNN(num_labels=5, dropout=0.1)
    output = model(torch.zeros(2, 3, 32, 32))
    assert tuple(output.shape) == (2, 5)
    assert count_parameters(model) > 0


def test_resnet18_builder_has_five_logit_head():
    pytest.importorskip("torchvision")
    model = build_model("resnet18", num_labels=5, dropout=0.1, pretrained=False)
    output = model(torch.zeros(2, 3, 64, 64))
    assert tuple(output.shape) == (2, 5)
    with pytest.raises(ValueError):
        build_model("unknown_model")


def _tiny_training_config():
    config = load_training_config(REPO_ROOT / "configs" / "training.yaml")
    config["data"].update({"image_size": 32, "resize_size": 36, "batch_size": 4, "num_workers": 0})
    config["model"].update({"num_labels": 5, "dropout": 0.0, "resnet18_pretrained": False})
    config["training"].update(
        {
            "epochs": 2,
            "lr": 0.001,
            "weight_decay": 0.0,
            "scheduler": "cosine",
            "pos_weight": True,
            "max_pos_weight": 5.0,
            "grad_clip": 1.0,
            "early_stopping_patience": 5,
        }
    )
    return config


def test_run_training_scratch_cnn_creates_reproducible_artifacts(tmp_path):
    manifest_path, images_root = _make_public_fixture(tmp_path)
    config = _tiny_training_config()

    first_dir = tmp_path / "run_a"
    first = run_training(
        config,
        model_name="scratch_cnn",
        seed=42,
        output_dir=first_dir,
        manifest_path=manifest_path,
        images_root=images_root,
        pretrained=False,
        device="cpu",
        verbose=False,
    )
    second_dir = tmp_path / "run_b"
    second = run_training(
        config,
        model_name="scratch_cnn",
        seed=42,
        output_dir=second_dir,
        manifest_path=manifest_path,
        images_root=images_root,
        pretrained=False,
        device="cpu",
        verbose=False,
    )
    assert first == second

    metrics_text = (first_dir / "metrics.json").read_text(encoding="utf-8")
    assert "generated" not in metrics_text.lower()
    assert str(tmp_path) not in metrics_text
    metrics = json.loads(metrics_text)
    assert metrics["preprocess"] == "crop"
    assert metrics["validation"]["at_0_5"]["num_samples"] == 4
    assert metrics["holdout"]["at_0_5"]["num_samples"] == 4
    assert set(metrics["tuned_thresholds"]) == set(LABELS)
    assert metrics["loss"]["pos_weight"] is not None
    assert len(metrics["loss"]["pos_weight"]) == 5
    assert metrics["epochs_run"] == 2
    assert 1 <= metrics["best_epoch"] <= 2

    for filename in (
        "best_model.pt",
        "history.csv",
        "validation_predictions.csv",
        "holdout_predictions.csv",
        "metrics.json",
    ):
        assert (first_dir / filename).is_file()

    with (first_dir / "history.csv").open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    assert len(history) == 2
    assert set(history[0]) == {
        "epoch",
        "train_loss",
        "val_loss",
        "val_macro_f1",
        "val_micro_f1",
        "val_subset_accuracy",
        "val_hamming_loss",
        "lr",
    }

    with (first_dir / "holdout_predictions.csv").open(encoding="utf-8", newline="") as handle:
        predictions = list(csv.DictReader(handle))
    assert len(predictions) == 4
    for label in LABELS:
        assert 0.0 <= float(predictions[0][f"prob_{label}"]) <= 1.0
        assert predictions[0][f"pred_{label}"] in ("0", "1")
        assert predictions[0][f"true_{label}"] in ("0", "1")


def test_run_training_letterbox_records_preprocess(tmp_path):
    manifest_path, images_root = _make_public_fixture(tmp_path)
    config = _tiny_training_config()
    config["data"].update({"image_size": 32, "resize_size": 32, "preprocess": "letterbox"})
    config["training"]["epochs"] = 1
    output_dir = tmp_path / "run_letterbox"
    metrics = run_training(
        config,
        model_name="scratch_cnn",
        seed=42,
        output_dir=output_dir,
        manifest_path=manifest_path,
        images_root=images_root,
        pretrained=False,
        device="cpu",
        verbose=False,
    )
    assert metrics["preprocess"] == "letterbox"
    checkpoint = torch.load(output_dir / "best_model.pt", map_location="cpu", weights_only=False)
    assert checkpoint["preprocess"] == "letterbox"
    assert checkpoint["image_size"] == 32


def test_training_v4_config_uses_letterbox_320():
    config = load_training_config(REPO_ROOT / "configs" / "training_v4.yaml")
    assert config["manifest"] == "data/public/manifests/deepfashion2_pilot_manifest_v2.csv"
    assert config["data"]["image_size"] == 320
    assert config["data"]["preprocess"] == "letterbox"
    assert config["models"] == ["scratch_cnn", "resnet18"]
    assert config["seeds"] == [42, 123, 2026]


def test_run_baselines_writes_summary_for_multiple_seeds(tmp_path):
    manifest_path, images_root = _make_public_fixture(tmp_path)
    config = _tiny_training_config()
    output_root = tmp_path / "baselines"
    result = run_baselines(
        config,
        models=["scratch_cnn"],
        seeds=[42, 123],
        output_root=output_root,
        manifest_path=manifest_path,
        images_root=images_root,
        epochs=1,
        pretrained=False,
        device="cpu",
        verbose=False,
    )
    assert len(result["rows"]) == 2
    assert result["by_model"]["scratch_cnn"]["runs"] == 2
    assert result["summary_csv"].is_file()
    assert result["summary_json"].is_file()
    summary = json.loads(result["summary_json"].read_text(encoding="utf-8"))
    assert len(summary["runs"]) == 2
    assert summary["by_model"]["scratch_cnn"]["runs"] == 2
    assert (output_root / "scratch_cnn" / "seed_42" / "metrics.json").is_file()
    assert (output_root / "scratch_cnn" / "seed_123" / "metrics.json").is_file()


def test_aggregate_summary_groups_runs_by_model():
    rows = [
        {"model": "scratch_cnn", "seed": 42, "holdout_macro_f1": 0.4},
        {"model": "scratch_cnn", "seed": 123, "holdout_macro_f1": 0.6},
        {"model": "resnet18", "seed": 42, "holdout_macro_f1": 0.5},
    ]
    summary_rows, aggregate = aggregate_summary(rows)
    assert len(summary_rows) == 3
    assert aggregate["scratch_cnn"]["runs"] == 2
    assert aggregate["scratch_cnn"]["metrics"]["holdout_macro_f1"] == {"mean": 0.5, "std": 0.1}
    assert aggregate["resnet18"]["metrics"]["holdout_macro_f1"] == {"mean": 0.5, "std": 0.0}
