"""Train and evaluate one public-data baseline model for one seed."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from ..data.common import LABELS, REPO_ROOT
from ..data.public_dataset import (
    DeepFashion2Dataset,
    collate_batch,
    load_public_manifest,
    resolve_path,
)
from ..models.cnn import build_model, count_parameters
from .metrics import compute_metrics, tune_thresholds

DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "training.yaml"
DEFAULT_THRESHOLD = 0.5


def load_training_config(path: Path | str) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_loader(dataset, *, batch_size: int, shuffle: bool, num_workers: int, seed: int):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_batch,
        generator=generator,
    )


def _train_one_epoch(model, loader, optimizer, criterion, device, grad_clip: float) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    for images, labels, _ in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        if grad_clip and grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        batch_size = images.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
    return total_loss / max(total_samples, 1)


@torch.no_grad()
def predict(model, loader, device) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return image ids, targets and sigmoid probabilities for a data loader."""
    model.eval()
    image_ids: list[str] = []
    targets_list = []
    probabilities_list = []
    for images, labels, batch_ids in loader:
        images = images.to(device)
        logits = model(images)
        probabilities = torch.sigmoid(logits).cpu().numpy()
        image_ids.extend(batch_ids)
        targets_list.append(labels.numpy())
        probabilities_list.append(probabilities)
    targets = np.concatenate(targets_list, axis=0).astype(np.int64)
    probabilities = np.concatenate(probabilities_list, axis=0).astype(np.float64)
    return image_ids, targets, probabilities


@torch.no_grad()
def _evaluation_loss(model, loader, criterion_plain, device) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    for images, labels, _ in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion_plain(logits, labels)
        batch_size = images.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
    return total_loss / max(total_samples, 1)


def _write_history_csv(history: list[dict], path: Path) -> None:
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)


def _write_predictions_csv(
    image_ids: list[str],
    targets: np.ndarray,
    probabilities: np.ndarray,
    *,
    split: str,
    path: Path,
    threshold: float = DEFAULT_THRESHOLD,
) -> None:
    columns = ["deepfashion2_image_id", "split"]
    columns += [f"true_{label}" for label in LABELS]
    columns += [f"prob_{label}" for label in LABELS]
    columns += [f"pred_{label}" for label in LABELS]
    columns += ["true_label_count", "pred_label_count"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row_index, image_id in enumerate(image_ids):
            true_bits = targets[row_index]
            probabilities_row = probabilities[row_index]
            pred_bits = (probabilities_row >= threshold).astype(int)
            row = [image_id, split]
            row += [int(value) for value in true_bits]
            row += [f"{float(value):.6f}" for value in probabilities_row]
            row += [int(value) for value in pred_bits]
            row += [int(true_bits.sum()), int(pred_bits.sum())]
            writer.writerow(row)


def run_training(
    config: dict,
    *,
    model_name: str,
    seed: int,
    output_dir: Path | str,
    manifest_path: Path | str | None = None,
    images_root: Path | str | None = None,
    epochs: int | None = None,
    pretrained: bool | None = None,
    device: str | None = None,
    verbose: bool = True,
) -> dict:
    """Train one model/seed pair, evaluate validation and holdout, write artifacts."""
    config = copy.deepcopy(config)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_file = resolve_path(manifest_path or config["manifest"])
    images_dir = Path(images_root if images_root is not None else config["images_root"])
    if not images_dir.is_absolute():
        images_dir = resolve_path(images_dir)
    manifest = load_public_manifest(manifest_file)

    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    preprocess = str(data_cfg.get("preprocess", "crop"))
    num_epochs = int(epochs if epochs is not None else train_cfg["epochs"])
    if num_epochs <= 0:
        raise ValueError("Number of epochs must be positive")
    if pretrained is None:
        pretrained = bool(model_cfg.get("resnet18_pretrained", True)) if model_name == "resnet18" else False

    set_seed(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    train_dataset = DeepFashion2Dataset(
        manifest,
        images_dir,
        split="train",
        image_size=data_cfg["image_size"],
        resize_size=data_cfg["resize_size"],
        augment=True,
        seed=seed,
        preprocess=preprocess,
    )
    validation_dataset = DeepFashion2Dataset(
        manifest,
        images_dir,
        split="validation",
        image_size=data_cfg["image_size"],
        resize_size=data_cfg["resize_size"],
        augment=False,
        seed=seed,
        preprocess=preprocess,
    )
    holdout_dataset = DeepFashion2Dataset(
        manifest,
        images_dir,
        split="holdout",
        image_size=data_cfg["image_size"],
        resize_size=data_cfg["resize_size"],
        augment=False,
        seed=seed,
        preprocess=preprocess,
    )

    batch_size = int(data_cfg["batch_size"])
    num_workers = int(data_cfg.get("num_workers", 0))
    train_loader = _make_loader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, seed=seed
    )
    validation_loader = _make_loader(
        validation_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, seed=seed
    )
    holdout_loader = _make_loader(
        holdout_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, seed=seed
    )

    model = build_model(
        model_name,
        num_labels=int(model_cfg.get("num_labels", len(LABELS))),
        dropout=float(model_cfg.get("dropout", 0.0)),
        pretrained=bool(pretrained),
    ).to(device)

    pos_weight = None
    if bool(train_cfg.get("pos_weight", False)):
        train_targets = train_dataset.frame[list(LABELS)].to_numpy(dtype=np.float64)
        positives = train_targets.sum(axis=0)
        negatives = len(train_targets) - positives
        raw_weight = np.divide(
            negatives,
            np.maximum(positives, 1.0),
            out=np.ones_like(positives),
            where=positives > 0,
        )
        max_weight = float(train_cfg.get("max_pos_weight", 10.0))
        clipped = np.clip(raw_weight, 1.0 / max_weight, max_weight)
        pos_weight = torch.tensor(clipped, dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    criterion_plain = nn.BCEWithLogitsLoss()
    optimizer_name = str(train_cfg.get("optimizer", "adamw")).lower()
    if optimizer_name != "adamw":
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    learning_rate = float(train_cfg.get(f"{model_name}_lr", train_cfg["lr"]))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    scheduler = None
    if str(train_cfg.get("scheduler", "none")).lower() == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    patience = train_cfg.get("early_stopping_patience")
    patience = int(patience) if patience is not None else None
    grad_clip = float(train_cfg.get("grad_clip", 0.0))
    checkpoint_path = output_dir / "best_model.pt"

    history: list[dict] = []
    best_macro_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, num_epochs + 1):
        train_dataset.set_epoch(epoch)
        train_loss = _train_one_epoch(model, train_loader, optimizer, criterion, device, grad_clip)
        val_loss = _evaluation_loss(model, validation_loader, criterion_plain, device)
        _, val_targets, val_probabilities = predict(model, validation_loader, device)
        val_metrics = compute_metrics(val_targets, val_probabilities, threshold=DEFAULT_THRESHOLD)
        current_lr = float(optimizer.param_groups[0]["lr"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_macro_f1": val_metrics["macro_f1"],
                "val_micro_f1": val_metrics["micro_f1"],
                "val_subset_accuracy": val_metrics["subset_accuracy"],
                "val_hamming_loss": val_metrics["hamming_loss"],
                "lr": current_lr,
            }
        )
        if verbose:
            print(
                f"[{model_name} seed={seed}] epoch {epoch}/{num_epochs} "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"val_macro_f1={val_metrics['macro_f1']:.4f}"
            )

        improved = val_metrics["macro_f1"] > best_macro_f1 + 1e-9 or (
            abs(val_metrics["macro_f1"] - best_macro_f1) <= 1e-9
            and val_loss < best_val_loss - 1e-9
        )
        if improved:
            best_macro_f1 = val_metrics["macro_f1"]
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_name": model_name,
                    "state_dict": model.state_dict(),
                    "seed": seed,
                    "epoch": epoch,
                    "image_size": int(data_cfg["image_size"]),
                    "resize_size": int(data_cfg["resize_size"]),
                    "preprocess": preprocess,
                    "labels": list(LABELS),
                    "val_macro_f1": val_metrics["macro_f1"],
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
        if scheduler is not None:
            scheduler.step()
        if patience is not None and epochs_without_improvement >= patience:
            if verbose:
                print(f"[{model_name} seed={seed}] early stopping at epoch {epoch}")
            break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    val_ids, val_targets, val_probabilities = predict(model, validation_loader, device)
    holdout_ids, holdout_targets, holdout_probabilities = predict(model, holdout_loader, device)

    val_default = compute_metrics(val_targets, val_probabilities, threshold=DEFAULT_THRESHOLD)
    holdout_default = compute_metrics(holdout_targets, holdout_probabilities, threshold=DEFAULT_THRESHOLD)
    tuned = tune_thresholds(val_targets, val_probabilities)
    val_tuned = compute_metrics(val_targets, val_probabilities, threshold=tuned)
    holdout_tuned = compute_metrics(holdout_targets, holdout_probabilities, threshold=tuned)

    _write_history_csv(history, output_dir / "history.csv")
    _write_predictions_csv(
        val_ids,
        val_targets,
        val_probabilities,
        split="validation",
        path=output_dir / "validation_predictions.csv",
    )
    _write_predictions_csv(
        holdout_ids,
        holdout_targets,
        holdout_probabilities,
        split="holdout",
        path=output_dir / "holdout_predictions.csv",
    )

    metrics = {
        "model": model_name,
        "seed": int(seed),
        "class_names": list(LABELS),
        "preprocess": preprocess,
        "parameter_count": count_parameters(model),
        "epochs_configured": num_epochs,
        "epochs_run": len(history),
        "best_epoch": int(best_epoch),
        "selection_metric": "validation_macro_f1_at_0.5",
        "default_threshold": DEFAULT_THRESHOLD,
        "tuned_thresholds": {label: float(value) for label, value in zip(LABELS, tuned)},
        "loss": {
            "name": "BCEWithLogitsLoss",
            "pos_weight": None if pos_weight is None else [round(float(v), 4) for v in pos_weight.cpu().tolist()],
        },
        "validation": {"at_0_5": val_default, "at_tuned": val_tuned},
        "holdout": {"at_0_5": holdout_default, "at_tuned": holdout_tuned},
        "artifacts": {
            "checkpoint": "best_model.pt",
            "history": "history.csv",
            "validation_predictions": "validation_predictions.csv",
            "holdout_predictions": "holdout_predictions.csv",
        },
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train one DeepFashion2 baseline model and seed.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--model", choices=("scratch_cnn", "resnet18"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--images-root", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    config = load_training_config(args.config)
    output_dir = args.output_dir or (
        Path(config.get("output_root", "outputs/baselines")) / args.model / f"seed_{args.seed}"
    )
    metrics = run_training(
        config,
        model_name=args.model,
        seed=args.seed,
        output_dir=output_dir,
        manifest_path=args.manifest,
        images_root=args.images_root,
        epochs=args.epochs,
        pretrained=False if args.no_pretrained else None,
        device=args.device,
    )
    print(
        f"Done: {args.model} seed={args.seed} "
        f"val_macro_f1={metrics['validation']['at_0_5']['macro_f1']:.4f} "
        f"holdout_macro_f1={metrics['holdout']['at_0_5']['macro_f1']:.4f} "
        f"holdout_macro_f1_tuned={metrics['holdout']['at_tuned']['macro_f1']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
