# Optimization review: what V1–V4 show and which levers remain

Scope: diagnosis based on the cleaned pilot manifest v2 and the completed V3 and V4 baseline outputs (`results/phase4_baselines/v3_report.md`, `results/phase4_baselines/v4_report.md`, `results/experiment_log.csv`, per-run `history.csv` and prediction files). No new experiments were run for this review. V4 measured the input-context preprocessing lever; all other lever effects below are estimates and none of them was tested.

## 1. What the results show

### V4 outcome (complete: both models x 3 seeds)

| Model | Validation macro-F1 @0.5, V3 -> V4 | Holdout macro-F1 @0.5, V3 -> V4 | Holdout macro-F1 tuned, V3 -> V4 |
|---|---|---|---|
| `scratch_cnn` | 0.2541 -> 0.2368 (-0.0173) | 0.2497 -> 0.2336 (-0.0161) | 0.4614 -> 0.4283 (-0.0330) |
| `resnet18` | 0.6256 -> 0.6677 (+0.0421) | 0.6168 -> 0.6732 (+0.0564) | 0.6315 -> 0.6905 (+0.0589) |

Paired bootstrap of the V4-V3 holdout macro-F1 @0.5 difference (same 749 rows, 1,000 paired resamples, bootstrap seed 42):

| Model | Seed | Difference V4-V3 | 95 % CI |
|---|---:|---:|---|
| `resnet18` | 42 | +0.0418 | [0.0087, 0.0743] |
| `resnet18` | 123 | +0.0728 | [0.0400, 0.1061] |
| `resnet18` | 2026 | +0.0547 | [0.0192, 0.0911] |
| `scratch_cnn` | 42 | -0.0639 | [-0.0822, -0.0446] |
| `scratch_cnn` | 123 | +0.0152 | [-0.0041, 0.0333] |
| `scratch_cnn` | 2026 | +0.0003 | [-0.0194, 0.0205] |

ResNet-18 improved on every seed and the three paired intervals exclude zero. Every ResNet-18 holdout class F1 @0.5 increased: `trousers` +0.1208 (0.7401 -> 0.8610), `skirt` +0.0557, `dress` +0.0495, `upper_clothing` +0.0368 and `outerwear` +0.0194 (0.4168 -> 0.4362). `outerwear` remains the lowest class (0.4362 @0.5, 0.4476 tuned). ResNet-18 holdout micro-F1 rose +0.0601, subset accuracy +0.0886 and hamming loss improved -0.0315. Scratch CNN lowered on the mean; seed 42 fell with an interval excluding zero, seeds 123 and 2026 had intervals including zero.

Decision from V4: full-image letterbox at 320x320 is selected as the final preprocessing configuration, with ResNet-18 as the primary model; the scratch CNN stays as the second model in the comparison. No further training version (V5) is planned.

### Model fit after V4

| Model | Selected epochs | Train loss at selected epoch | Validation loss at selected epoch | Final train loss | Final validation loss | Minimum validation loss | Diagnosis |
|---|---|---|---|---|---|---|---|
| `resnet18` | 10 / 15 / 11 | 0.005–0.027 | 0.472–0.493 | 0.003 | 0.475–0.503 | 0.379–0.389 at epoch 1–2 (validation macro-F1 0.5174–0.5996 there) | Overfitting remains: train loss is far below validation loss at every selected epoch. Selected epochs are past the validation-loss minimum. |
| `scratch_cnn` | 3 / 16 / 10 | 0.486–0.521 | 0.502–0.614 | 0.476–0.514 | 0.496–0.514 | - | Underfitting remains: train and validation loss stay near the prior-only baseline (mean binary entropy of train priors = 0.520; individual prior entropies 0.601 `dress`, 0.608 `trousers`, 0.462 `skirt`, 0.254 `outerwear`, 0.677 `upper_clothing`). |

Scratch CNN validation mean predicted probabilities (mean over 3 V4 seeds) remain close to the train class priors, i.e. the model still mostly outputs class frequencies rather than image-specific evidence:

| Label | Train prior | `scratch_cnn` V4 mean predicted probability (validation) | `resnet18` holdout F1 @0.5 (V4 mean) |
|---|---:|---:|---:|
| `dress` | 0.288 | 0.293 | 0.6720 |
| `trousers` | 0.297 | 0.402 | 0.8610 |
| `skirt` | 0.174 | 0.144 | 0.5872 |
| `outerwear` | 0.070 | 0.082 | 0.4362 |
| `upper_clothing` | 0.590 | 0.582 | 0.8096 |

V4 confirmed the diagnosis and added one measured result:

- **Input context helps ResNet-18.** Full-image letterbox 320x320 (vs 224/256 crop) raised ResNet-18 validation macro-F1 @0.5 by +0.0421 and holdout macro-F1 @0.5 by +0.0564, with lower seed spread (holdout std ±0.0042 vs ±0.0101 in V3). This is the only lever measured after V3.
- **Input context does not fix the scratch CNN.** V4 scratch CNN is lower and more variable (holdout std ±0.0331 vs ±0.0044 in V3), still has F1 0.0 at 0.5 for `skirt` and `outerwear`, and early stopping ended seeds 42 and 2026 at epochs 11 and 18 after selecting epochs 3 and 10.
- **V4 did not remove overfitting in ResNet-18.** At the selected epochs, train loss is 0.005–0.027 vs validation loss 0.472–0.493; at final epochs train loss is 0.003 vs validation loss 0.475–0.503. Model selection by validation macro-F1 keeps checkpoints well past the validation-loss minimum, so the saved checkpoints are not optimal for validation NLL; this matters for the planned temperature-scaling step.
- **Tuned thresholds behave as in V2/V3.** For V4 ResNet-18, tuned thresholds add +0.0173 holdout macro-F1 (0.6732 -> 0.6905) but lower subset accuracy (0.5474 vs 0.5585) and slightly worsen hamming loss (0.1434 vs 0.1399).

### Measurement noise

Bootstrap 95 % CI for V4 holdout macro-F1 @0.5 (single seed, 500 row resamples of the 749 holdout rows):

| Model | Seed | Holdout macro-F1 @0.5 | 95 % CI | CI half-width |
|---|---:|---:|---|---:|
| `resnet18` | 42 | 0.6720 | [0.6386, 0.7043] | 0.0329 |
| `resnet18` | 123 | 0.6788 | [0.6368, 0.7190] | 0.0411 |
| `resnet18` | 2026 | 0.6688 | [0.6299, 0.7018] | 0.0360 |
| `scratch_cnn` | 42 | 0.1868 | [0.1714, 0.2008] | 0.0147 |
| `scratch_cnn` | 123 | 0.2591 | [0.2427, 0.2746] | 0.0159 |
| `scratch_cnn` | 2026 | 0.2548 | [0.2401, 0.2685] | 0.0142 |

A single-seed ResNet-18 holdout CI half-width is about 0.033–0.041; V4 seed spread is ±0.0042 at the mean level. The paired V4-V3 intervals above are narrower because they use the same rows. The holdout split has been reused for reporting across V2, V3 and V4, so small differences should not be over-interpreted even when they fall inside or near the CI.

### Dataset facts

| Fact | Value | Relevance |
|---|---|---|
| Train / validation / holdout rows | 3,488 / 748 / 749 | At batch size 32 an epoch is ~109 steps; 20 epochs is ~2,180 optimizer updates |
| Positive label cells (train) | 4,949 of 17,440 (28.4 %) | Unweighted BCE is dominated by negatives; `pos_weight` is off in V2–V4 |
| Images with 2 or 3 labels (train) | 40.8 % | Strong co-occurrence: `trousers` + `upper_clothing` 717, `skirt` + `upper_clothing` 446 |
| Rare classes (train) | `outerwear` 245 (7.0 %), `skirt` 606 (17.4 %) | First classes to collapse at threshold 0.5; macro-F1 is sensitive to them |
| Image aspect ratio w/h | 5 / 25 / 50 / 75 / 95 %: 0.56 / 0.67 / 0.75 / 0.96 / 1.44 | Supports V4 letterbox preprocessing |
| Pretrained vs scratch parameters | 11.18 M vs 1.17 M | ResNet-18 has ~3,200 training images per 10 M parameters, consistent with its overfit |

## 2. Candidate levers after V4

Only the first lever was measured (in V4). All other effects are estimates from the diagnosis and were not measured; none was adopted.

| Lever | Mechanism | Measured / estimated effect | Cost / risk | Status |
|---|---|---|---|---|
| Input-context preprocessing: full-image letterbox 320x320 | Keeps 100 % of the image with aspect-ratio padding and raises input resolution | Measured in V4: ResNet-18 holdout macro-F1 @0.5 +0.0564, all seeds higher, paired 95 % CIs exclude zero, all class F1 higher; scratch CNN -0.0161 | Already run (6 runs) | Adopted as final configuration |
| More training data (expand pilot, keep validation/holdout fixed, group-disjoint from the same DeepFashion2 source) | Attacks ResNet overfit and weak supervision for the scratch CNN; evaluation sets stay identical | Estimated +0.02–0.05 holdout macro-F1 for ResNet-18; unclear for scratch | New manifest version, duplicate/group audit, label checks, 3–5x training time | Not adopted; no V5 planned. Highest-upside untested lever if a later iteration is allowed |
| `pos_weight` in BCE (config flag exists, currently false) | Compensates `outerwear` 7 % / `skirt` 17 %; raises rare-class recall | Estimated macro-F1 @0.5 up; tuned-threshold gain smaller; raw probabilities shift and can be rescaled by temperature scaling | One config flag, cheap rerun | Not adopted; `outerwear` remains the lowest ResNet-18 class (0.4362 @0.5, 0.4476 tuned) |
| Train scratch CNN to convergence (more epochs, `pos_weight`, larger head) | Train loss was still near the prior-only baseline at epoch 20; model is underfit | Estimated scratch 0.25 -> 0.35–0.45 @0.5; model ranking unchanged | Cheap; needs a stated V5 hypothesis | Not adopted; scratch CNN documented at the same training budget as ResNet-18 |
| Training augmentation (color jitter, small rotation, random erasing; V3 has crop+flip, V4 has flip only) | Photometric/geometric robustness; closer to phone photo conditions | Estimated holdout +0.00–0.02; domain drop may narrow | One code change, one rerun | Not adopted; no V5 planned |
| ResNet regularization (higher weight decay, dropout 0.2–0.3, frozen backbone) | Cuts the remaining overfit gap (train 0.003 vs validation 0.475–0.503 at final epochs) | Estimated +0.00–0.01; risk of underfitting | Cheap | Not adopted; early stopping already selects the best macro-F1 epoch; temperature scaling is planned for probability calibration |
| Higher resolution (384/448) | Small garments in full-body images | Estimated marginal on 3.5 k images; 1.5–2x compute | Medium | Not planned; V4 tested the context/resolution step from 224 crop to 320 letterbox |
| Lower resolution or smaller dataset | No mechanism; V4 shows extra context helped ResNet-18 and did not help scratch | None expected | - | Rejected |
| Flip TTA / seed ensemble at inference | Variance reduction | Estimated +0.01–0.02 typical | Changes the reported "one model" definition and test protocol | Not required; keep single models as specified |
| Tuning thresholds or temperature on holdout or frozen test | Leakage | Illegal under project rules | Forbidden | Never; validation only |

## 3. Decision and constraints for the remaining work

- V4 (letterbox 320x320) is the final configuration: ResNet-18 is the primary model, the scratch CNN is the second model in the comparison; V1–V3 remain documented history. No further training run is planned.
- The remaining required steps use V4 checkpoints and validation-only thresholds and temperature: calibration with temperature scaling and reliability diagram/ECE (H3), selective prediction and coverage-accuracy analysis (H4), error analysis with at least 12 errors grouped by cause from V4 holdout predictions (objective 6), and a single evaluation on frozen `test-set-v1.0` for both V4 models x 3 seeds with paired bootstrap CI and validation-minus-phone domain-drop CI (H1, H2).
- `test-set-v1.0` remains unevaluated; no candidate lever may be checked against it.
- Single-seed ResNet-18 holdout differences below about 0.03–0.04 fall inside the sample CI; only changes larger than that (or supported by paired CIs over the same rows, as in V4) are treated as real.
