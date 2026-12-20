# Baseline training V4 report (full-image letterbox 320x320)

This report records the V4 baseline run on the cleaned DeepFashion2 pilot manifest v2. V4 keeps the V3 models, seeds, optimizer, loss, early stopping and threshold-tuning rule, and changes only the input-context preprocessing: full-image letterbox at 320x320 with aspect-ratio preservation and ImageNet-mean padding. Training adds horizontal flip only; validation and holdout use no crop or flip. V3 -> V4 therefore isolates this preprocessing change.

## Run setup

| Item | Value |
|---|---|
| Code commit | `731d780` |
| Notebook | `notebooks/03_baseline_training_v4.ipynb` |
| Manifest | `data/public/manifests/deepfashion2_pilot_manifest_v2.csv` |
| Manifest rows / splits | 4,985 (3,488 train / 748 validation / 749 holdout) |
| Models | `scratch_cnn`, `resnet18` (ImageNet pretrained, 5-logit head) |
| Seeds | 42, 123, 2026 |
| Max epochs | 20 per run |
| Early stopping | patience 8 on validation macro-F1 @0.5 |
| Optimizer / learning rate | AdamW; scratch CNN `0.001`, ResNet-18 `0.0003` |
| Training input | Full-image letterbox 320x320 (aspect ratio preserved, ImageNet-mean fill); horizontal flip only |
| Evaluation input | Full-image letterbox 320x320; no crop or flip |
| Loss | `BCEWithLogitsLoss`, `pos_weight` off |
| Tests run before training | 30 passed |
| Frozen own test set | Not used |

## Results (mean +/- std over 3 seeds)

| Model | Validation macro-F1 @0.5 | Holdout macro-F1 @0.5 | Holdout macro-F1 tuned | Holdout micro-F1 @0.5 | Holdout subset accuracy @0.5 | Holdout hamming loss @0.5 |
|---|---:|---:|---:|---:|---:|---:|
| `scratch_cnn` | 0.2368 ± 0.0226 | 0.2336 ± 0.0331 | 0.4283 ± 0.0224 | 0.5002 ± 0.0370 | 0.2203 ± 0.0189 | 0.2676 ± 0.0168 |
| `resnet18` | 0.6677 ± 0.0094 | 0.6732 ± 0.0042 | 0.6905 ± 0.0029 | 0.7523 ± 0.0012 | 0.5585 ± 0.0082 | 0.1399 ± 0.0008 |

ResNet-18 remains clearly stronger than the scratch CNN. At threshold 0.5 the holdout macro-F1 gap is `0.4396` (`0.6732` vs `0.2336`); with tuned thresholds the gap is `0.2622` (`0.6905` vs `0.4283`).

### Per-run results

| Model | Seed | Best epoch | Epochs run | Validation macro-F1 @0.5 | Holdout macro-F1 @0.5 | Holdout macro-F1 tuned |
|---|---:|---:|---:|---:|---:|---:|
| `scratch_cnn` | 42 | 3 | 11 | 0.2061 | 0.1868 | 0.3985 |
| `scratch_cnn` | 123 | 16 | 20 | 0.2601 | 0.2591 | 0.4523 |
| `scratch_cnn` | 2026 | 10 | 18 | 0.2441 | 0.2548 | 0.4342 |
| `resnet18` | 42 | 10 | 18 | 0.6609 | 0.6720 | 0.6891 |
| `resnet18` | 123 | 15 | 20 | 0.6809 | 0.6788 | 0.6945 |
| `resnet18` | 2026 | 11 | 19 | 0.6612 | 0.6688 | 0.6878 |

### Holdout per-class F1 (mean over 3 seeds)

| Label | `scratch_cnn` @0.5 | `resnet18` @0.5 | `scratch_cnn` tuned | `resnet18` tuned |
|---|---:|---:|---:|---:|
| `dress` | 0.1103 | 0.6720 | 0.4237 | 0.6791 |
| `trousers` | 0.3369 | 0.8610 | 0.5013 | 0.8617 |
| `skirt` | 0.0000 | 0.5872 | 0.3669 | 0.6470 |
| `outerwear` | 0.0000 | 0.4362 | 0.0910 | 0.4476 |
| `upper_clothing` | 0.7208 | 0.8096 | 0.7587 | 0.8168 |

## V3 -> V4 comparison (mean over 3 seeds)

V3 trained with 224/256 resize and center crop; V4 trained with full-image letterbox 320x320. Both runs use manifest v2, the same models, seeds, optimizer, loss, early stopping and threshold-tuning rule, and are evaluated on identical validation and holdout targets.

| Metric | `scratch_cnn` V3 | `scratch_cnn` V4 | Δ V4-V3 | `resnet18` V3 | `resnet18` V4 | Δ V4-V3 |
|---|---:|---:|---:|---:|---:|---:|
| Validation macro-F1 @0.5 | 0.2541 | 0.2368 | -0.0173 | 0.6256 | 0.6677 | +0.0421 |
| Validation macro-F1 tuned | 0.4531 | 0.4245 | -0.0286 | 0.6475 | 0.6876 | +0.0401 |
| Holdout macro-F1 @0.5 | 0.2497 | 0.2336 | -0.0161 | 0.6168 | 0.6732 | +0.0564 |
| Holdout macro-F1 tuned | 0.4614 | 0.4283 | -0.0330 | 0.6315 | 0.6905 | +0.0589 |
| Holdout micro-F1 @0.5 | 0.5143 | 0.5002 | -0.0141 | 0.6922 | 0.7523 | +0.0601 |
| Holdout subset accuracy @0.5 | 0.2297 | 0.2203 | -0.0094 | 0.4700 | 0.5585 | +0.0886 |
| Holdout hamming loss @0.5 (lower better) | 0.2415 | 0.2676 | +0.0261 | 0.1714 | 0.1399 | -0.0315 |
| Holdout tuned micro-F1 | 0.5388 | 0.5102 | -0.0286 | 0.7096 | 0.7613 | +0.0517 |
| Holdout tuned subset accuracy | 0.0432 | 0.0169 | -0.0263 | 0.4651 | 0.5474 | +0.0823 |
| Holdout tuned hamming loss (lower better) | 0.4288 | 0.4913 | +0.0625 | 0.1726 | 0.1434 | -0.0292 |

Per-seed holdout macro-F1 @0.5 changes:

| Model | Seed | V3 | V4 | Δ |
|---|---:|---:|---:|---:|
| `scratch_cnn` | 42 | 0.2507 | 0.1868 | -0.0639 |
| `scratch_cnn` | 123 | 0.2439 | 0.2591 | +0.0152 |
| `scratch_cnn` | 2026 | 0.2545 | 0.2548 | +0.0003 |
| `resnet18` | 42 | 0.6302 | 0.6720 | +0.0418 |
| `resnet18` | 123 | 0.6059 | 0.6788 | +0.0728 |
| `resnet18` | 2026 | 0.6142 | 0.6688 | +0.0547 |

### Paired bootstrap of the holdout macro-F1 difference

Same 749 holdout rows for V3 and V4; 1,000 paired row resamples, bootstrap seed 42.

| Model | Seed | V3 | V4 | Difference (V4-V3) | 95 % CI |
|---|---:|---:|---:|---:|---|
| `scratch_cnn` | 42 | 0.2507 | 0.1868 | -0.0639 | [-0.0822, -0.0446] |
| `scratch_cnn` | 123 | 0.2439 | 0.2591 | +0.0152 | [-0.0041, 0.0333] |
| `scratch_cnn` | 2026 | 0.2545 | 0.2548 | +0.0003 | [-0.0194, 0.0205] |
| `resnet18` | 42 | 0.6302 | 0.6720 | +0.0418 | [0.0087, 0.0743] |
| `resnet18` | 123 | 0.6059 | 0.6788 | +0.0728 | [0.0400, 0.1061] |
| `resnet18` | 2026 | 0.6142 | 0.6688 | +0.0547 | [0.0192, 0.0911] |

All three ResNet-18 paired intervals exclude zero. Scratch CNN seed 42 is lower with an interval excluding zero; scratch seeds 123 and 2026 have intervals that include zero.

## Observations

- **Ranking is unchanged.** ResNet-18 is far above the scratch CNN on every validation and holdout metric; the V4 preprocessing change did not change the model comparison.
- **ResNet-18 improved with full-image letterbox.** Every seed is higher on validation and holdout, and the three paired holdout intervals exclude zero. Every holdout class F1 at threshold 0.5 is higher: largest `trousers` (`+0.1208`, `0.7401 -> 0.8610`), then `skirt` (`+0.0557`), `dress` (`+0.0495`), `upper_clothing` (`+0.0368`) and smallest `outerwear` (`+0.0194`). `outerwear` remains the lowest class F1 (`0.4362` @0.5, `0.4476` tuned on 49 holdout positives). Micro-F1 rose `+0.0601`, subset accuracy `+0.0886` and hamming loss improved `-0.0315`. Seed spread of holdout macro-F1 was smaller than V3 (std `±0.0042` vs `±0.0101`).
- **Tuned thresholds behave as in V2 and V3.** For ResNet-18, tuned thresholds add `+0.0173` holdout macro-F1 (`0.6732 -> 0.6905`), but tuned subset accuracy is slightly lower than at 0.5 (`0.5474` vs `0.5585`) and tuned hamming loss is slightly worse than at 0.5 (`0.1434` vs `0.1399`). Per-seed validation-fitted thresholds differ; seed 42 used `dress` 0.30, `trousers` 0.50, `skirt` 0.25, `outerwear` 0.55, `upper_clothing` 0.20.
- **Scratch CNN did not benefit from letterbox.** Means are lower on validation (`-0.0173`), holdout at 0.5 (`-0.0161`) and holdout tuned (`-0.0330`); seed spread is larger (holdout std `±0.0331` vs `±0.0044` in V3). Seed 42 selected epoch 3 and stopped at epoch 11; seed 2026 selected epoch 10 and stopped at epoch 18; only seed 123 trained all 20 epochs. F1 remains `0.0` at 0.5 for `skirt` and `outerwear`; tuned `outerwear` F1 fell `0.1955 -> 0.0910`. Scratch CNN validation mean predicted probabilities remain close to the train class priors (`0.293` dress, `0.402` trousers, `0.144` skirt, `0.082` outerwear, `0.582` upper_clothing vs priors `0.288 / 0.297 / 0.174 / 0.070 / 0.590`).
- **ResNet-18 still overfits after V4.** At the final epoch of each seed, train loss is `0.003` vs validation loss `0.475–0.503`. At the selected best-F1 epochs (10, 15, 11), train loss is `0.005–0.027` vs validation loss `0.472–0.493`. The minimum validation loss occurs at epoch 1–2 (`0.379–0.389`) where validation macro-F1 is `0.5174–0.5996`; the selected epochs raise validation macro-F1 to `0.6609–0.6809` while validation loss stays near `0.47–0.49`. Selection by validation macro-F1 therefore keeps checkpoints that are not the best by validation NLL, which matters for the planned temperature-scaling step.
- **Training length.** ResNet-18 validation macro-F1 reaches `0.6019–0.6278` by epoch 5; early stopping ended seeds 42 and 2026 at epochs 18 and 19 (best epochs 10 and 11), and seed 123 reached epoch 20 (best epoch 15).
- **V4 run scope.** The frozen own test set was not used. V4 outputs are the basis for final model selection and the downstream evaluation steps.

## Decision after V4

V4 (full-image letterbox at 320x320) is selected as the final preprocessing configuration; ResNet-18 trained with it is the primary model. Reasons: ResNet-18 improved on validation (`+0.0421` macro-F1 @0.5) and holdout (`+0.0564`) with every seed higher and every class F1 higher; the paired bootstrap 95 % CIs for the holdout macro-F1 improvement exclude zero on all three seeds; the seed spread is smaller than V3. Scratch CNN is lower on the mean and remains far below ResNet-18, so the model ranking is unchanged; it is kept as the second model in the comparison. No further training version is planned; the remaining required work uses V4 checkpoints and validation-only thresholds and temperature.

## Planned next steps (V4 outputs; tuning on validation only)

| Step | What will be used and why |
|---|---|
| Calibration: validation-fitted temperature scaling (H3) | V4 checkpoints and config to recompute validation/holdout logits with letterbox 320x320; reliability diagram and ECE before/after temperature scaling. |
| Threshold selection and selective prediction (H4) | Validation-fitted per-class thresholds and confidence-threshold rule; coverage-accuracy curves on holdout. |
| Error analysis on V4 holdout predictions (objective 6) | At least 12 errors grouped by cause from the saved V4 holdout predictions. |
| Single evaluation on frozen `test-set-v1.0` (H1, H2) | Both V4 models x 3 seeds evaluated once with fixed validation-fitted thresholds and calibration; paired bootstrap CI and validation-minus-phone domain-drop CI. |

`results/experiment_log.csv` now contains V4 rows (24 rows total). The updated diagnosis and remaining levers are in `results/analysis/optimization_review.md`.
