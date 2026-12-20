"""Run all configured baseline models and seeds, then aggregate the results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..data.common import LABELS
from .train_baseline import DEFAULT_CONFIG_PATH, load_training_config, run_training


def _summary_row(metrics: dict) -> dict:
    row = {
        "model": metrics["model"],
        "seed": metrics["seed"],
        "best_epoch": metrics["best_epoch"],
        "epochs_run": metrics["epochs_run"],
        "parameter_count": metrics["parameter_count"],
    }
    for split in ("validation", "holdout"):
        for suffix, key in (("0_5", "at_0_5"), ("tuned", "at_tuned")):
            block = metrics[split][key]
            prefix = f"{split}_{suffix}"
            row[f"{prefix}_macro_f1"] = block["macro_f1"]
            row[f"{prefix}_micro_f1"] = block["micro_f1"]
            row[f"{prefix}_subset_accuracy"] = block["subset_accuracy"]
            row[f"{prefix}_hamming_loss"] = block["hamming_loss"]
            if split == "holdout":
                for label in LABELS:
                    row[f"{prefix}_f1_{label}"] = block["per_class"][label]["f1"]
    return row


def aggregate_summary(rows: list[dict]) -> tuple[list[dict], dict]:
    """Write per-run rows and per-model mean/std aggregation."""
    numeric_keys = [key for key in rows[0] if key not in ("model", "seed")] if rows else []
    models = []
    for row in rows:
        if row["model"] not in models:
            models.append(row["model"])
    aggregate = {}
    for model_name in models:
        model_rows = [row for row in rows if row["model"] == model_name]
        stats = {"runs": len(model_rows), "metrics": {}}
        for key in numeric_keys:
            values = np.asarray([float(row[key]) for row in model_rows], dtype=np.float64)
            stats["metrics"][key] = {
                "mean": round(float(values.mean()), 4),
                "std": round(float(values.std(ddof=0)), 4),
            }
        aggregate[model_name] = stats
    return rows, aggregate


def run_baselines(
    config: dict,
    *,
    models: list[str] | None = None,
    seeds: list[int] | None = None,
    output_root: Path | str | None = None,
    manifest_path: Path | str | None = None,
    images_root: Path | str | None = None,
    epochs: int | None = None,
    pretrained: bool | None = None,
    device: str | None = None,
    verbose: bool = True,
) -> dict:
    models = list(models or config.get("models", ["scratch_cnn", "resnet18"]))
    seeds = [int(seed) for seed in (seeds or config.get("seeds", [42, 123, 2026]))]
    root = Path(output_root if output_root is not None else config.get("output_root", "outputs/baselines"))
    root.mkdir(parents=True, exist_ok=True)

    rows = []
    for model_name in models:
        for seed in seeds:
            run_dir = root / model_name / f"seed_{seed}"
            metrics = run_training(
                config,
                model_name=model_name,
                seed=seed,
                output_dir=run_dir,
                manifest_path=manifest_path,
                images_root=images_root,
                epochs=epochs,
                pretrained=pretrained,
                device=device,
                verbose=verbose,
            )
            rows.append(_summary_row(metrics))

    rows, aggregate = aggregate_summary(rows)
    summary_csv = root / "summary.csv"
    if rows:
        with summary_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    summary_json = root / "summary.json"
    with summary_json.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump({"runs": rows, "by_model": aggregate}, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return {"rows": rows, "by_model": aggregate, "summary_csv": summary_csv, "summary_json": summary_json}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run all baseline models and seeds.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--models", nargs="+", choices=("scratch_cnn", "resnet18"))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--images-root", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    config = load_training_config(args.config)
    result = run_baselines(
        config,
        models=args.models,
        seeds=args.seeds,
        output_root=args.output_root,
        manifest_path=args.manifest,
        images_root=args.images_root,
        epochs=args.epochs,
        pretrained=False if args.no_pretrained else None,
        device=args.device,
    )
    print("Summary by model (holdout):")
    for model_name, stats in result["by_model"].items():
        macro = stats["metrics"]["holdout_0_5_macro_f1"]
        tuned = stats["metrics"]["holdout_tuned_macro_f1"]
        print(
            f"  {model_name}: runs={stats['runs']} "
            f"macro_f1_0.5={macro['mean']:.4f}±{macro['std']:.4f} "
            f"macro_f1_tuned={tuned['mean']:.4f}±{tuned['std']:.4f}"
        )
    print(f"  summary: {result['summary_csv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
