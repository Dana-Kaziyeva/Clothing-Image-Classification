# Baseline training V2 report (augmentation fix)

This report records the V2 baseline run after the V1 training-crop fix.

## Run setup

| Item | Value |
|---|---|
| Code commit | `af582a8` |
| Notebook | `notebooks/03_baseline_training_v2.ipynb` |
| Models | `scratch_cnn`, `resnet18` (ImageNet pretrained, 5-logit head) |
| Seeds | 42, 123, 2026 |
| Max epochs | 20 per run |
| Early stopping | patience 8 on validation macro-F1 @0.5 |
| Optimizer / learning rate | AdamW; scratch CNN `0.001`, ResNet-18 `0.0003` |
| Training crop | Resize shorter side to 256, then random crop 224 + horizontal flip |
| Evaluation crop | Resize shorter side to 256, center crop 224 |
| Loss | `BCEWithLogitsLoss`, `pos_weight` off |
| Frozen own test set | Not used |

## Results (mean ± std over 3 seeds)

| Model | Validation macro-F1 @0.5 | Holdout macro-F1 @0.5 | Holdout macro-F1 tuned | Holdout micro-F1 @0.5 | Holdout subset accuracy @0.5 | Holdout hamming loss @0.5 |
|---|---:|---:|---:|---:|---:|---:|
| `scratch_cnn` | 0.2590 ± 0.0105 | 0.2541 ± 0.0066 | 0.4461 ± 0.0208 | 0.5165 ± 0.0126 | 0.2427 ± 0.0057 | 0.2595 ± 0.0284 |
| `resnet18` | 0.6451 ± 0.0113 | 0.6326 ± 0.0063 | 0.6381 ± 0.0094 | 0.7117 ± 0.0041 | 0.4951 ± 0.0113 | 0.1620 ± 0.0012 |

### Per-run results

| Model | Seed | Best epoch | Epochs run | Validation macro-F1 @0.5 | Holdout macro-F1 @0.5 | Holdout macro-F1 tuned |
|---|---:|---:|---:|---:|---:|---:|
| `scratch_cnn` | 42 | 11 | 19 | 0.2659 | 0.2543 | 0.4503 |
| `scratch_cnn` | 123 | 20 | 20 | 0.2669 | 0.2621 | 0.4692 |
| `scratch_cnn` | 2026 | 1 | 9 | 0.2441 | 0.2459 | 0.4187 |
| `resnet18` | 42 | 19 | 20 | 0.6531 | 0.6256 | 0.6363 |
| `resnet18` | 123 | 18 | 20 | 0.6530 | 0.6312 | 0.6277 |
| `resnet18` | 2026 | 18 | 20 | 0.6291 | 0.6409 | 0.6504 |

### Holdout per-class F1 (mean over 3 seeds)

| Label | `scratch_cnn` @0.5 | `resnet18` @0.5 | `scratch_cnn` tuned | `resnet18` tuned |
|---|---:|---:|---:|---:|
| `dress` | 0.0932 | 0.6278 | 0.4370 | 0.6287 |
| `trousers` | 0.4448 | 0.7696 | 0.5162 | 0.7639 |
| `skirt` | 0.0000 | 0.5451 | 0.3748 | 0.5746 |
| `outerwear` | 0.0000 | 0.4270 | 0.1483 | 0.4169 |
| `upper_clothing` | 0.7326 | 0.7934 | 0.7539 | 0.8066 |

## Observations

- ResNet-18 improved strongly over V1 (holdout macro-F1 @0.5 `0.2216 → 0.6326`) and trained all 20 epochs for all seeds, with best epochs 18–19.
- Scratch CNN improved over V1 (`0.1639 → 0.2541`) but remained much weaker than ResNet-18. At threshold 0.5 it still missed `skirt` and `outerwear` (F1 `0.0`). Threshold tuning raised its macro-F1 to about `0.446`, but hamming loss worsened to `0.483` and subset accuracy was `0.243`, so this is mainly threshold adjustment on a weak ranking. Seed 2026 selected epoch 1 and stopped after 9 epochs.
- ResNet-18 tuned thresholds gave only a small macro-F1 change (`0.6326 → 0.6381`) while hamming loss worsened slightly (`0.1620 → 0.1742`) and subset accuracy dropped (`0.4951 → 0.4640`); threshold `0.5` is already reasonable for ResNet-18 on this holdout.
- `outerwear` remains the weakest ResNet-18 class (F1 `0.4270`, 48 holdout positives); threshold tuning did not improve it (`0.4169`).
- V2 changed the training crop and the early-stopping/learning-rate settings together, so this run does not isolate the crop fix alone.
