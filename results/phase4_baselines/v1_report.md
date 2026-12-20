# Baseline training V1 report (initial run)

This report records the first Phase 4 baseline run, why its results were not acceptable, and what was changed before the V2 rerun.

## Run setup

| Item | Value |
|---|---|
| Code commit | `063cc15` |
| Notebook | `notebooks/03_baseline_training_v1.ipynb` |
| Models | `scratch_cnn`, `resnet18` (ImageNet pretrained, 5-logit head) |
| Seeds | 42, 123, 2026 |
| Max epochs | 20 per run |
| Early stopping | patience 5 on validation macro-F1 @0.5 |
| Optimizer / learning rate | AdamW, `0.001` for both models |
| Loss | `BCEWithLogitsLoss`, `pos_weight` off |
| Input | 224 × 224 ImageNet-normalized RGB |
| Evaluation | threshold 0.5; per-class thresholds tuned on validation only |
| Frozen own test set | Not used |

## Results (mean ± std over 3 seeds)

| Model | Validation macro-F1 @0.5 | Holdout macro-F1 @0.5 | Holdout macro-F1 tuned | Holdout micro-F1 @0.5 | Holdout subset accuracy @0.5 | Holdout hamming loss @0.5 |
|---|---:|---:|---:|---:|---:|---:|
| `scratch_cnn` | 0.1619 ± 0.0086 | 0.1639 ± 0.0112 | 0.4233 ± 0.0013 | 0.4946 ± 0.0020 | 0.2000 ± 0.0055 | 0.2505 ± 0.0010 |
| `resnet18` | 0.2247 ± 0.0146 | 0.2216 ± 0.0164 | 0.4168 ± 0.0076 | 0.5058 ± 0.0214 | 0.2031 ± 0.0196 | 0.2870 ± 0.0195 |

### Per-run results

| Model | Seed | Best epoch | Epochs run | Validation macro-F1 @0.5 | Holdout macro-F1 @0.5 | Holdout macro-F1 tuned |
|---|---:|---:|---:|---:|---:|---:|
| `scratch_cnn` | 42 | 2 | 7 | 0.1510 | 0.1506 | 0.4215 |
| `scratch_cnn` | 123 | 6 | 11 | 0.1628 | 0.1633 | 0.4246 |
| `scratch_cnn` | 2026 | 7 | 12 | 0.1720 | 0.1779 | 0.4238 |
| `resnet18` | 42 | 4 | 9 | 0.2198 | 0.2138 | 0.4263 |
| `resnet18` | 123 | 1 | 6 | 0.2098 | 0.2066 | 0.4077 |
| `resnet18` | 2026 | 3 | 8 | 0.2446 | 0.2445 | 0.4165 |

### Holdout per-class F1 (mean over 3 seeds)

| Label | `scratch_cnn` @0.5 | `resnet18` @0.5 | `scratch_cnn` tuned | `resnet18` tuned |
|---|---:|---:|---:|---:|
| `dress` | 0.0000 | 0.0000 | 0.4074 | 0.3948 |
| `trousers` | 0.0672 | 0.2532 | 0.4721 | 0.4629 |
| `skirt` | 0.0000 | 0.0929 | 0.3660 | 0.3623 |
| `outerwear` | 0.0000 | 0.0095 | 0.1172 | 0.1096 |
| `upper_clothing` | 0.7526 | 0.7526 | 0.7538 | 0.7545 |

## What went wrong

- Validation loss stayed almost flat around `0.52`; early stopping triggered between epochs 6 and 12.
- At threshold 0.5 both models predicted almost only the majority label `upper_clothing`; `dress`, `skirt` and `outerwear` had F1 near 0.
- ResNet-18 validation loss spiked during training several times.
- Tuned-threshold macro-F1 looked higher (`~0.42`) only because thresholds dropped to mostly `0.05–0.20`, predicting many extra labels: hamming loss worsened to `0.55–0.67` and subset accuracy fell near `0`. This is a symptom of weak ranking, not a successful fix.

### Diagnosis

Verified from code and manifest: for 4,985 of 5,000 pilot images (both sides ≥ 224 px), `src/data/public_dataset.py` cropped `224 × 224` directly from the raw image before resizing. With median image size 640 × 702 px, the median training crop covered about 12% of the image area (as low as 4% for large images). Evaluation resized the shorter side to 256 first and center-cropped 224 (median about 57% of resized area). This train/evaluation mismatch is confirmed.

The next step is inference, not a directly measured fact: we did not compare crops against DeepFashion2 garment boxes or segmentations, so how often a crop missed the labelled garment and how much label noise this produced is unknown. We consider the crop mismatch the most likely explanation for the flat loss and majority-class predictions. ResNet-18 using the scratch CNN learning rate `0.001` and short early-stopping patience `5` are secondary concerns based on the observed loss spikes and early stops. Because V2 also changes patience and ResNet-18 learning rate, V2 alone will not isolate the effect of the crop fix.

## Changes made after V1

| Change | Detail |
|---|---|
| Fix training crop | Resize shorter side to 256, then random crop 224 and horizontal flip |
| Regression test | Large split-colour image must keep both halves after augmentation |
| Early stopping | Patience increased from 5 to 8 |
| ResNet-18 learning rate | Separate `resnet18_lr: 0.0003`; scratch CNN keeps `0.001` |
| Comparison setup | Same manifest, splits, seeds, models and metrics for the next run |

V1 is kept for transparency and debugging evidence; its scores are not treated as a valid model comparison or reported as final baseline performance.
