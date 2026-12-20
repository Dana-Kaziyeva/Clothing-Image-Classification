# Evaluation on V4 outputs: calibration, selective prediction, failure gallery

Scope: official post-training evaluation on Kaggle GPU for the selected V4 configuration (`configs/training_v4.yaml`, full-image letterbox 320x320), compiled from code commit `ccc3af5` and executed in `notebooks/05_evaluation_v4.ipynb` (torch 2.11.0+cu130, torchvision 0.26.0+cu130, NVIDIA Tesla T4, 43 tests passed before the run). It covers:

1. calibration with validation-fitted temperature scaling from exact checkpoint logits on public validation/holdout images;
2. selective prediction with a validation-only confidence threshold rule;
3. error analysis and failure gallery for the primary model on holdout.

The frozen own test set results are recorded separately in `results/test_evaluation/report.md`. All files referenced here are under `results/evaluation_v4/`.

Primary model: **ResNet-18, seed 123**, selected because it has the highest validation macro-F1 @0.5 among the six V4 runs (`0.6809`; seeds 42 and 2026: `0.6609`, `0.6612`).

## 1. Calibration: validation-fitted temperature scaling (H3)

Method: one scalar temperature `T > 0` per checkpoint is fitted by minimizing validation BCE on exact checkpoint logits (`src/evaluation/calibration.py`); the same `T` is applied to holdout probabilities (`sigmoid(logit / T)`). Metrics are NLL, Brier score and 10-bin ECE over all 748 x 5 = 3,740 validation and 749 x 5 = 3,745 holdout image-label entries.

| Model | Seed | T | Validation ECE before -> after | Holdout ECE before -> after | Holdout NLL before -> after | Holdout Brier before -> after |
|---|---:|---:|---:|---:|---:|---:|
| `resnet18` | 42 | 2.263298 | 0.0947 -> 0.0359 | 0.0759 -> 0.0342 | 0.4268 -> 0.3392 | 0.1093 -> 0.1028 |
| `resnet18` | 123 | 2.372255 | 0.0831 -> 0.0220 | 0.0886 -> 0.0196 | 0.4725 -> 0.3307 | 0.1128 -> 0.1008 |
| `resnet18` | 2026 | 2.268839 | 0.0893 -> 0.0364 | 0.0798 -> 0.0285 | 0.4508 -> 0.3407 | 0.1119 -> 0.1031 |
| `scratch_cnn` | 42 | 1.253364 | 0.0514 -> 0.0339 | 0.0561 -> 0.0290 | 0.5552 -> 0.5454 | 0.1863 -> 0.1842 |
| `scratch_cnn` | 123 | 1.046108 | 0.0218 -> 0.0193 | 0.0180 -> 0.0221 | 0.5082 -> 0.5079 | 0.1680 -> 0.1679 |
| `scratch_cnn` | 2026 | 1.638760 | 0.0864 -> 0.0978 | 0.0908 -> 0.0899 | 0.6244 -> 0.5886 | 0.2030 -> 0.1981 |

**What we saw.**

- **H3 is supported for ResNet-18.** All three seeds reduce validation ECE to `0.022–0.036`, holdout ECE from `0.076–0.089` to `0.020–0.034`, and holdout NLL by `0.08–0.14`. Fitted temperatures are all near `2.3`: V4 ResNet-18 probabilities are overconfident, and one scalar rescaling corrects most of the calibration error.
- **Scratch CNN is already near the class priors and not consistently improved.** Holdout ECE drops for seeds 42 and 2026, worsens slightly for seed 123, and validation ECE worsens for seed 2026. Holdout NLL improves slightly for all three seeds.
- **Primary model (ResNet-18 seed 123):** `T = 2.372255`, validation ECE `0.0831 -> 0.0220`, holdout ECE `0.0886 -> 0.0196`, holdout NLL `0.4725 -> 0.3307`, holdout Brier `0.1128 -> 0.1008`.

Figures: `figures/reliability_resnet18_seed123_validation.png`, `figures/reliability_resnet18_seed123_holdout.png`. Full data: `calibration.json`.

## 2. Selective prediction (H4)

Method: confidence is the probability of the predicted class for each image-label decision (`src/evaluation/selective.py`). Per-class thresholds are the default `0.5` or validation-tuned thresholds (`tune_thresholds`, recomputed on validation only). The confidence-threshold rule was fixed before final evaluation: keep at least **80 % validation coverage** and choose the highest confidence threshold meeting it (`select_confidence_threshold(curve, min_coverage=0.80)`); the same threshold is then evaluated on holdout.

Operating point on default per-class thresholds (`0.5`):

| Model | Seed | Validation-selected confidence threshold | Validation coverage | Validation accepted accuracy | Holdout coverage | Holdout accepted accuracy | Holdout accuracy at full coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| `resnet18` | 42 | 0.85 | 0.8361 | 0.8925 | 0.8411 | 0.9089 | 0.8590 |
| `resnet18` | 123 | 0.90 | 0.8310 | 0.9115 | 0.8390 | 0.9102 | 0.8609 |
| `resnet18` | 2026 | 0.90 | 0.8128 | 0.9095 | 0.8085 | 0.9135 | 0.8603 |
| `scratch_cnn` | 42 | 0.55 | 0.8963 | 0.7673 | 0.9044 | 0.7411 | 0.7263 |
| `scratch_cnn` | 123 | 0.60 | 0.8701 | 0.7950 | 0.8593 | 0.7927 | 0.7554 |
| `scratch_cnn` | 2026 | 0.60 | 0.8329 | 0.7429 | 0.8427 | 0.7443 | 0.7156 |

**What we saw.**

- **H4 is supported on holdout.** Primary ResNet-18 seed 123: confidence threshold `0.90` keeps validation coverage `0.8310` with accepted accuracy `0.9115`; holdout coverage `0.8390` with accepted accuracy `0.9102` vs `0.8609` at full coverage (`+0.0493`). Every ResNet-18 seed improves accepted accuracy while coverage drops to about 81–84 %; scratch CNN also improves accepted accuracy but stays far below ResNet-18.
- On the validation-tuned per-class threshold branch, ResNet-18 selects the same confidence thresholds (`0.85 / 0.90 / 0.90`) and the same operating points. Scratch CNN has no confidence threshold meeting 80 % validation coverage on that branch.

Figures: `figures/coverage_accuracy_resnet18_seed123_validation.png`, `figures/coverage_accuracy_resnet18_seed123_holdout.png`. Full curves: `selective_prediction.json`.

## 3. Error analysis and failure gallery (holdout, primary model, threshold 0.5)

Holdout counts for `resnet18` seed 123 (749 images, 3,745 image-label cells; `error_summary.json`):

| Label | TP | FP | FN |
|---|---:|---:|---:|
| `dress` | 127 | 56 | 64 |
| `trousers` | 190 | 19 | 40 |
| `skirt` | 84 | 27 | 84 |
| `outerwear` | 16 | 6 | 33 |
| `upper_clothing` | 375 | 110 | 82 |

- 331 of 749 holdout images (44.2 %) have at least one wrong label at threshold 0.5; 418 are fully correct. `skirt` and `outerwear` have the most false negatives (`84/168` and `33/49` positives missed).
- All 331 error images are in `errors/resnet18_seed123_holdout_errors.csv`. The 24 candidates with the most wrong labels and highest error confidence form the failure gallery; causes were assigned manually from visual review of the Kaggle contact sheet (`gallery/candidates/errors_gallery.jpg`, 24 thumbnails, 0 missing images), and recorded in `errors/resnet18_seed123_holdout_top24_causes.csv`.
- Grouped failure gallery sheets (`gallery/grouped/*.jpg`, 24 errors in five causes; summary in `gallery/causes_summary.json`):

| Cause | Errors | Examples (`image_id`: true -> predicted) | What we saw |
|---|---:|---|---|
| Separates read as dress | 12 | `train/098108.jpg`: `skirt;upper_clothing -> dress`; `train/127555.jpg`: `skirt;upper_clothing -> dress`; `train/101596.jpg`: `trousers;upper_clothing -> dress` | Top+skirt or top+trousers outfits whose silhouette or matching colour reads as a one-piece dress; the model predicts `dress` at high confidence (0.98–1.00). |
| Dress read as separates | 5 | `train/132307.jpg`: `dress -> skirt;upper_clothing`; `train/050686.jpg`: `dress -> trousers;upper_clothing`; `train/045437.jpg`: `dress;upper_clothing -> skirt` | Dress images that look like two-piece outfits (visible waist/skirt or top+trousers structure), so the model outputs two labels instead of `dress`. |
| Skirt vs trousers silhouette | 2 | `train/147841.jpg`: `skirt;upper_clothing -> trousers`; `train/163024.jpg`: `skirt -> trousers;upper_clothing` | Long, dark or slit lower garments read as trousers; upper clothing is missed or added. |
| Garment out of frame or close crop | 3 | `train/035033.jpg`: `trousers;outerwear -> upper_clothing`; `train/096913.jpg`: `skirt;upper_clothing -> outerwear`; `train/088669.jpg`: `skirt;upper_clothing -> trousers;outerwear;upper_clothing` | Close-up portraits/crops show only part of the outfit, so labelled garments are outside the visible frame or only a shoulder/upper garment is visible. |
| Low-contrast white layers | 2 | `train/019213.jpg`: `skirt;outerwear -> upper_clothing`; `train/058464.jpg`: `trousers;outerwear -> upper_clothing` | White cardigans/outerwear over white tops blend into one light region; the outer layer and the skirt/trousers are missed. |

The dominant failure family is the **dress vs separates boundary** (17 of 24 top candidates: 12 separates predicted as dress, 5 dress predicted as separates). This is consistent with the model's high error confidence (most top candidates have `max_error_confidence >= 0.98`) and with the holdout `dress`/`skirt`/`upper_clothing` confusions. Coarse visual ambiguity rather than low resolution dominates these top errors; several cases may also reflect annotation conventions in DeepFashion2 (dress label on an outfit that visually looks two-piece, or top+skirt labelled separately).

## 4. At-least-one-label match check (public holdout, threshold 0.5)

Definition: an image counts as matched when at least one predicted label is in the true label set (non-empty intersection, i.e. at least one true positive); extra false-positive labels do not disqualify it. Strict exact match means the whole predicted set equals the true set. The same check on the frozen own test is in `results/test_evaluation/report.md`; saved counts are in `results/evaluation_v4/at_least_one_match_check.json` (reproduce with `python -m tools.check_at_least_one_match`).

| Model | Seed | At least one matched | Strict exact match | Empty predictions |
|---|---:|---:|---:|---:|
| `scratch_cnn` | 42 | 416/749 (55.5 %) | 146 (19.5 %) | 3 |
| `scratch_cnn` | 123 | 429/749 (57.3 %) | 180 (24.0 %) | 96 |
| `scratch_cnn` | 2026 | 465/749 (62.1 %) | 169 (22.6 %) | 72 |
| `scratch_cnn` | mean ± std | 58.3 ± 2.8 % | 22.0 ± 1.9 % | — |
| `resnet18` | 42 | 602/749 (80.4 %) | 411 (54.9 %) | 43 |
| `resnet18` | 123 | 606/749 (80.9 %) | 418 (55.8 %) | 32 |
| `resnet18` | 2026 | 601/749 (80.2 %) | 426 (56.9 %) | 35 |
| `resnet18` | mean ± std | 80.5 ± 0.3 % | 55.9 ± 0.8 % | — |

## 5. Files produced

| File | Contents |
|---|---|
| `calibration.json` | Per-run temperature, before/after validation and holdout metrics, exact checkpoint logit source |
| `selective_prediction.json` | Per-run curves at 0.5 and tuned thresholds and validation-selected operating points |
| `error_summary.json`, `errors/*.csv` | Per-label TP/FP/FN, all error rows, top-24 candidates, top-24 with causes |
| `gallery/candidates/errors_gallery.jpg`, `gallery/grouped/*.jpg`, `gallery/causes_summary.json` | Candidate contact sheet, five cause-grouped failure gallery sheets, cause summary |
| `figures/*.png` | Reliability diagrams and coverage-accuracy plots for the primary model |
| `evaluation_summary.json` | Primary model/seed, rule and artifact index |
| `at_least_one_match_check.json` | At-least-one-label match check, strict exact matches and empty predictions for own test and public holdout |

Reproduce on Kaggle GPU with `notebooks/05_evaluation_v4.ipynb` (or `python -m src.evaluation.kaggle_evaluation`); the frozen test part of the same run is documented in `results/test_evaluation/report.md`.
