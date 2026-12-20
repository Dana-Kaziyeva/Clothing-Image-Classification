# Baseline training V3 report (cleaned manifest v2)

This report records the V3 baseline run on the cleaned DeepFashion2 pilot manifest v2. V3 keeps the V2 models, seeds, 224/256 input pipeline, optimizer, loss, early stopping and threshold-tuning rule, so V2 → V3 isolates the manifest cleanup.

## Run setup

| Item | Value |
|---|---|
| Code commit | `9d936a4` |
| Notebook | `notebooks/03_baseline_training_v3.ipynb` |
| Manifest | `data/public/manifests/deepfashion2_pilot_manifest_v2.csv` |
| Manifest rows / splits | 4,985 (3,488 train / 748 validation / 749 holdout) |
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
| `scratch_cnn` | 0.2541 ± 0.0097 | 0.2497 ± 0.0044 | 0.4614 ± 0.0097 | 0.5143 ± 0.0109 | 0.2297 ± 0.0038 | 0.2415 ± 0.0080 |
| `resnet18` | 0.6256 ± 0.0124 | 0.6168 ± 0.0101 | 0.6315 ± 0.0098 | 0.6922 ± 0.0067 | 0.4700 ± 0.0029 | 0.1714 ± 0.0027 |

ResNet-18 remains clearly stronger than the scratch CNN. At threshold 0.5 the holdout macro-F1 gap is `0.3671` (`0.6168` vs `0.2497`); with tuned thresholds the gap is `0.1701` (`0.6315` vs `0.4614`).

### Per-run results

| Model | Seed | Best epoch | Epochs run | Validation macro-F1 @0.5 | Holdout macro-F1 @0.5 | Holdout macro-F1 tuned |
|---|---:|---:|---:|---:|---:|---:|
| `scratch_cnn` | 42 | 12 | 20 | 0.2412 | 0.2507 | 0.4480 |
| `scratch_cnn` | 123 | 19 | 20 | 0.2566 | 0.2439 | 0.4652 |
| `scratch_cnn` | 2026 | 18 | 20 | 0.2645 | 0.2545 | 0.4709 |
| `resnet18` | 42 | 19 | 20 | 0.6431 | 0.6302 | 0.6436 |
| `resnet18` | 123 | 8 | 16 | 0.6182 | 0.6059 | 0.6314 |
| `resnet18` | 2026 | 8 | 16 | 0.6155 | 0.6142 | 0.6196 |

### Holdout per-class F1 (mean over 3 seeds)

| Label | `scratch_cnn` @0.5 | `resnet18` @0.5 | `scratch_cnn` tuned | `resnet18` tuned |
|---|---:|---:|---:|---:|
| `dress` | 0.0833 | 0.6226 | 0.4529 | 0.6176 |
| `trousers` | 0.4331 | 0.7401 | 0.5233 | 0.7482 |
| `skirt` | 0.0000 | 0.5315 | 0.3762 | 0.5705 |
| `outerwear` | 0.0000 | 0.4168 | 0.1955 | 0.4202 |
| `upper_clothing` | 0.7322 | 0.7727 | 0.7588 | 0.8014 |

## V2 → V3 comparison (holdout, mean over 3 seeds)

V2 trained on the original 5,000-row manifest; V3 trained on cleaned manifest v2 (4,985 rows). Cleanup removed 15 rows (train -12, validation -2, holdout -1) and corrected 73 labels (train 58, validation 8, holdout 7). Holdout positives changed from `dress` 192→191, `trousers` 230→230, `skirt` 168→168, `outerwear` 48→49, `upper_clothing` 454→457. Because the holdout and validation sets differ slightly and labels were corrected, V2 and V3 are not evaluated on identical targets.

| Metric | `scratch_cnn` V2 | `scratch_cnn` V3 | Δ V3−V2 | `resnet18` V2 | `resnet18` V3 | Δ V3−V2 |
|---|---:|---:|---:|---:|---:|---:|
| Macro-F1 @0.5 | 0.2541 | 0.2497 | -0.0044 | 0.6326 | 0.6168 | -0.0158 |
| Micro-F1 @0.5 | 0.5165 | 0.5143 | -0.0022 | 0.7117 | 0.6922 | -0.0195 |
| Subset accuracy @0.5 | 0.2427 | 0.2297 | -0.0130 | 0.4951 | 0.4700 | -0.0251 |
| Hamming loss @0.5 (lower better) | 0.2595 | 0.2415 | -0.0180 | 0.1620 | 0.1714 | +0.0094 |
| Macro-F1 tuned | 0.4461 | 0.4614 | +0.0153 | 0.6381 | 0.6315 | -0.0066 |
| Micro-F1 tuned | 0.5130 | 0.5388 | +0.0258 | 0.7143 | 0.7096 | -0.0047 |
| Subset accuracy tuned | 0.0476 | 0.0432 | -0.0044 | 0.4640 | 0.4651 | +0.0011 |
| Hamming loss tuned (lower better) | 0.4829 | 0.4288 | -0.0541 | 0.1742 | 0.1726 | -0.0016 |

Per-seed holdout macro-F1 @0.5 changes:

| Model | Seed | V2 | V3 | Δ |
|---|---:|---:|---:|---:|
| `scratch_cnn` | 42 | 0.2543 | 0.2507 | -0.0036 |
| `scratch_cnn` | 123 | 0.2621 | 0.2439 | -0.0182 |
| `scratch_cnn` | 2026 | 0.2459 | 0.2545 | +0.0086 |
| `resnet18` | 42 | 0.6256 | 0.6302 | +0.0046 |
| `resnet18` | 123 | 0.6312 | 0.6059 | -0.0253 |
| `resnet18` | 2026 | 0.6409 | 0.6142 | -0.0267 |

## Observations

- **Ranking is unchanged.** ResNet-18 is far above the scratch CNN on every holdout metric; the cleanup did not change the model comparison.
- **ResNet-18 is lower at threshold 0.5.** Macro-F1 is `-0.0158`, micro-F1 `-0.0195`, subset accuracy `-0.0251`, and hamming loss `+0.0094`. All per-class F1 values are lower or flat; the largest drops are `trousers` (`-0.0295`) and `upper_clothing` (`-0.0207`). With tuned thresholds the change is smaller (`macro-F1 -0.0066`, hamming loss `-0.0016`). `outerwear` has the lowest class F1: `0.4168` @0.5 and `0.4202` tuned on 49 holdout positives.
- **ResNet-18 selected different epochs in V3.** In V2 all seeds selected epochs 18–19 and ran 20 epochs. In V3 seed 42 selected epoch 19 and ran 20 epochs (holdout `0.6302` vs V2 `0.6256`). Seeds 123 and 2026 selected epoch 8 and stopped at epoch 16 (holdout `0.6059` and `0.6142`, changes `-0.0253` and `-0.0267`). Cleanup changed 8 validation labels and removed 2 validation rows, so V2 and V3 used different validation targets for early stopping.
- **Scratch CNN is flat at threshold 0.5.** Macro-F1 changed `-0.0044`, subset accuracy fell `-0.0130` and hamming loss improved `-0.0180`. It trained all 20 epochs for every seed in V3; V2 seed 2026 selected epoch 1 and stopped after 9 epochs. Tuned-threshold macro-F1 rose `+0.0153` and tuned hamming loss improved `-0.0541`; the mean increase came from seed 2026 (`0.4187` V2 → `0.4709` V3), while seeds 42 and 123 changed by `-0.0023` and `-0.0040`. At threshold 0.5 F1 is `0.0` for `skirt` and `outerwear`; tuned thresholds gave subset accuracy `0.0432` and hamming loss `0.4288`.
- **Cleanup changed the label distribution.** Cleaning corrected 73 labels relative to the original manifest, adding 19 train positives for `upper_clothing` and 6 for `outerwear`, and removing 4 `dress` positives. On holdout it added 3 `upper_clothing` positives and 1 `outerwear` positive. V2 and V3 therefore use different labels and splits; V3 metrics are reported on cleaned manifest v2.
- **V3 run scope.** V3 is the baseline run on cleaned manifest v2. V1 and V2 are documented as runs on the original manifest. The frozen own test set was not used.

## Changes planned after V3

| Planned change | Why it was decided |
|---|---|
| Input-context preprocessing experiment (V4): full-image letterbox at 320×320 (`configs/training_v4.yaml`, `data.preprocess: letterbox`) | V3 isolated the manifest cleanup at 224/256; the 224/256 center crop keeps about 70% of the median image area, and `outerwear` and `skirt` are the lowest ResNet-18 class F1 scores. Full-image letterbox keeps 100% of each image with aspect-ratio padding and raises input resolution to 320×320; training uses horizontal flip only. |
| Calibration: validation-fitted temperature scaling | Project hypothesis H3 tests whether validation-fitted temperature scaling improves calibration; V3 validation and holdout probabilities are saved for this step. |
| Threshold selection and selective prediction | Project hypothesis H4 tests accepted-decision accuracy versus coverage; V3 threshold tuning showed over-prediction for the scratch CNN and low `outerwear` recall for ResNet-18. |
| Error analysis on V3 holdout predictions | Project objective 6 requires analysis of at least 12 errors; V3 holdout predictions are saved for failure-cause analysis. |
| Single evaluation on frozen `test-set-v1.0` | Project hypotheses H1 and H2 measure domain drop to mall photos; the test set is frozen and evaluated once at the end. |

The V4 letterbox mode is implemented in `src/data/public_dataset.py` and configured in `configs/training_v4.yaml`; the V4 Kaggle run is pending.
