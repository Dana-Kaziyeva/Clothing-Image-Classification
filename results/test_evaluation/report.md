# Single evaluation on the frozen own test set (`test-set-v1.0`, V4 models)

This is the single final evaluation on the frozen own test set: 229 smartphone photos in 22 folders, tagged `test-set-v1.0`. The test set was not used for training, model selection, threshold tuning, temperature fitting or preprocessing choices.

## Protocol (fixed before the run)

| Item | Value |
|---|---|
| Config | `configs/training_v4.yaml` (full-image letterbox 320x320) |
| Code commit / notebook | `ccc3af5` / `notebooks/05_evaluation_v4.ipynb` |
| Environment | Kaggle GPU: torch 2.11.0+cu130, torchvision 0.26.0+cu130, NVIDIA Tesla T4; 43 tests passed before the run |
| Models / seeds | `scratch_cnn` and `resnet18`, seeds 42, 123 and 2026 |
| Primary model | `resnet18` seed 123 (highest validation macro-F1 @0.5 among the six V4 runs: 0.6809) |
| Thresholds | default `0.5` for all labels; validation-tuned per-class thresholds from each run's V4 `metrics.json` applied unchanged |
| Temperature | validation-fitted scalar temperature per checkpoint from `results/evaluation_v4/calibration.json`, applied unchanged |
| Selective prediction | validation-selected confidence threshold rule at default 0.5 thresholds from `results/evaluation_v4/selective_prediction.json`, applied unchanged |
| Bootstrap | 2,000 resamples, bootstrap seed 42; paired row resampling over the same 229 photos; domain drop resamples validation (748) and phone (229) independently |
| Saved predictions | `results/test_evaluation/predictions/{model}_seed{seed}_test_predictions.csv` (raw probabilities, temperature-scaled probabilities, targets and predictions) |

The test run was executed once on Kaggle GPU; no setting was changed after seeing the test results.

## Main comparison (mean +/- std over 3 seeds)

| Model | Test macro-F1 @0.5 | Test macro-F1 tuned | Test micro-F1 @0.5 | Test subset accuracy @0.5 | Test hamming loss @0.5 |
|---|---:|---:|---:|---:|---:|
| `scratch_cnn` | 0.1852 ± 0.0338 | 0.3742 ± 0.0157 | 0.4210 ± 0.0433 | 0.1761 ± 0.0307 | 0.3144 ± 0.0063 |
| `resnet18` | 0.2690 ± 0.0058 | 0.3157 ± 0.0160 | 0.4018 ± 0.0233 | 0.1718 ± 0.0090 | 0.3106 ± 0.0090 |

Per-class F1 at threshold 0.5 (mean over 3 seeds):

| Label | `scratch_cnn` | `resnet18` |
|---|---:|---:|
| `dress` | 0.0313 | 0.0927 |
| `trousers` | 0.2381 | 0.4963 |
| `skirt` | 0.0000 | 0.0944 |
| `outerwear` | 0.0000 | 0.1262 |
| `upper_clothing` | 0.6564 | 0.5353 |

### Per-run results

| Model | Seed | Validation macro-F1 @0.5 | Test macro-F1 @0.5 | Validation macro-F1 tuned | Test macro-F1 tuned | Test ECE before -> after | Test selective coverage / accepted accuracy | Validation minus phone macro-F1 @0.5 [95 % CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `scratch_cnn` | 42 | 0.2061 | 0.1492 | 0.3895 | 0.3596 | 0.1490 -> 0.1373 | 0.8515 / 0.7046 | 0.0569 [0.0289, 0.0836] |
| `scratch_cnn` | 123 | 0.2601 | 0.1758 | 0.4497 | 0.3960 | 0.0712 -> 0.0739 | 0.8655 / 0.7245 | 0.0843 [0.0546, 0.1121] |
| `scratch_cnn` | 2026 | 0.2441 | 0.2305 | 0.4343 | 0.3669 | 0.0993 -> 0.0906 | 0.7886 / 0.7309 | 0.0136 [-0.0099, 0.0374] |
| `resnet18` | 42 | 0.6609 | 0.2720 | 0.6786 | 0.2944 | 0.2093 -> 0.0952 | 0.7188 / 0.7363 | 0.3888 [0.3330, 0.4461] |
| `resnet18` | 123 | 0.6809 | 0.2740 | 0.6994 | 0.3330 | 0.2231 -> 0.1103 | 0.6507 / 0.7315 | 0.4069 [0.3443, 0.4626] |
| `resnet18` | 2026 | 0.6612 | 0.2609 | 0.6849 | 0.3196 | 0.2029 -> 0.1017 | 0.6550 / 0.7533 | 0.4003 [0.3496, 0.4470] |

## Paired bootstrap: ResNet-18 minus scratch CNN on the same 229 photos

| Comparison | Difference | 95 % CI |
|---|---:|---|
| Seed-mean difference @0.5 (ResNet-18 mean 0.2690 minus scratch CNN mean 0.1852) | **+0.0838** | **[0.0479, 0.1179]** |
| Seed 42 @0.5 | +0.1228 | [0.0661, 0.1763] |
| Seed 123 @0.5 | +0.0982 | [0.0480, 0.1485] |
| Seed 2026 @0.5 | +0.0305 | [-0.0065, 0.0690] |
| Seed 42 tuned thresholds | -0.0652 | [-0.1103, -0.0163] |
| Seed 123 tuned thresholds | -0.0629 | [-0.1151, -0.0085] |
| Seed 2026 tuned thresholds | -0.0473 | [-0.1021, 0.0081] |

## Hypotheses: what the test results show

- **H1 (domain drop) — supported for ResNet-18; mixed for scratch CNN.** The primary model's validation macro-F1 @0.5 minus phone macro-F1 @0.5 is `0.6809 - 0.2740 = +0.4069` with 95 % CI `[0.3443, 0.4626]`, which excludes zero. All three ResNet-18 seeds drop by `0.389–0.407` with CIs above zero. Scratch CNN, already near the prior, drops by `0.0569` (seed 42) and `0.0843` (seed 123), and `0.0136` with CI including zero (seed 2026). At validation-tuned thresholds, the primary model's drop is `+0.3664 [0.3062, 0.4288]`.
- **H2 (fine-tuned ResNet-18 beats scratch CNN) — supported at threshold 0.5, reversed with validation-tuned thresholds.** At 0.5, ResNet-18 mean macro-F1 is `0.2690` vs `0.1852` for scratch CNN, and the paired seed-mean difference is `+0.0838 [0.0479, 0.1179]` (seeds 42 and 123 CIs exclude zero; seed 2026 CI includes zero). However, validation-tuned thresholds raise scratch CNN more than ResNet-18 on phone photos (`0.3742` vs `0.3157` macro-F1), and the tuned per-seed paired differences are negative (two of three CIs exclude zero in scratch CNN's favour). Tuned thresholds cause severe over-prediction for scratch CNN: subset accuracy is `0.0000` and hamming loss `~0.57` on test, versus `~0.147` and `~0.33` for ResNet-18. ResNet-18 is clearly better on rare classes (`trousers`, `skirt`, `outerwear`, and `dress` at 0.5), while scratch CNN has higher `upper_clothing` F1 at 0.5 (`0.6564` vs `0.5353`).
- **H3 (validation-fitted temperature scaling improves calibration) — partially supported on phone photos for ResNet-18.** Test ECE falls for ResNet-18 from `0.203–0.223` to `0.095–0.110`, and test NLL from `0.963–1.005` to `0.637–0.644`, using validation-fitted temperatures `2.26–2.37`. Calibration on phone photos remains worse than on public holdout (`ECE 0.020–0.034`), so temperature scaling helps but does not remove domain miscalibration. Scratch CNN test ECE changes are small and mixed (`0.1490 -> 0.1373`, `0.0712 -> 0.0739`, `0.0993 -> 0.0906`).
- **H4 (selective prediction improves accepted accuracy) — directionally supported, with a domain-shift coverage cost.** Using the validation-selected confidence thresholds (`0.85` or `0.90` for ResNet-18; `0.55` or `0.60` for scratch CNN), accepted accuracy on test rises for every run compared with full-coverage test accuracy, but coverage shrinks more than on public holdout. Primary ResNet-18 seed 123: coverage `0.6507` (holdout: `0.8390`), accepted accuracy `0.7315` vs `0.6769` at full coverage (`+0.0546`). ResNet-18 seeds 42/2026: `0.7188 / 0.7363` and `0.6550 / 0.7533` coverage/accuracy vs full-coverage `0.6934 / 0.6978`. Scratch CNN: coverage `0.8515 / 0.8655 / 0.7886` with accepted accuracy `0.7046 / 0.7245 / 0.7309` vs full-coverage `0.6795 / 0.6943 / 0.6830`.

## Own test error analysis (primary model, threshold 0.5)

This is a descriptive analysis of the saved `resnet18` seed 123 test predictions at default threshold `0.5` (`predictions/resnet18_seed123_test_predictions.csv`); the test set was not re-run and nothing was tuned. At this operating point **190 of 229 own test photos (83.0 %) have at least one wrong label**; 39 photos are fully correct.

Per-label counts on the 229 test photos:

| Label | TP | FP | FN | True positives (TP + FN) |
|---|---:|---:|---:|---:|
| `dress` | 6 | 25 | 29 | 35 |
| `trousers` | 44 | 39 | 57 | 101 |
| `skirt` | 3 | 13 | 26 | 29 |
| `outerwear` | 2 | 8 | 64 | 66 |
| `upper_clothing` | 60 | 47 | 62 | 122 |

All 190 error rows are in `errors/resnet18_seed123_test_errors.csv`. Twelve errors were selected across the visible failure modes, reviewed against the own test photos and labelled with a cause in `errors/resnet18_seed123_test_top12_causes.csv`; the gallery with photos, true labels and predicted labels is `errors/own_test_error_gallery_12.jpg`.

| # | Image id | True labels | Predicted labels | Cause |
|---:|---|---|---|---|
| 1 | `mall_013` | `dress;trousers;upper_clothing` | `trousers;upper_clothing` | Hanging rack hides garment shape |
| 2 | `mall_196` | `upper_clothing` | `trousers` | Hanging rack hides garment shape |
| 3 | `mall_163` | `trousers` | `dress;outerwear` | Crowded rack or distant view |
| 4 | `mall_004` | `dress;trousers;skirt;outerwear;upper_clothing` | `trousers;upper_clothing` | Crowded rack or distant view |
| 5 | `mall_073` | `outerwear` | `upper_clothing` | Outerwear missed or confused |
| 6 | `mall_041` | `trousers;outerwear;upper_clothing` | `trousers;upper_clothing` | Outerwear missed or confused |
| 7 | `mall_061` | `outerwear` | `trousers;upper_clothing` | Outerwear missed or confused |
| 8 | `mall_121` | `trousers;upper_clothing` | `dress` | Dress vs separates or skirt |
| 9 | `mall_033` | `dress` | `skirt` | Dress vs separates or skirt |
| 10 | `mall_002` | `dress;skirt;upper_clothing` | `trousers;upper_clothing` | Dress vs separates or skirt |
| 11 | `mall_165` | `trousers` | `upper_clothing` | Close crop or blurred view |
| 12 | `mall_050` | `trousers;outerwear;upper_clothing` | `none` | Close crop or blurred view |

Cause counts among the 12 reviewed errors: hanging rack hides garment shape 2, crowded rack or distant view 2, outerwear missed or confused 3, dress vs separates or skirt 3, close crop or blurred view 2. The per-label counts show the largest miss on this test set is `outerwear` (64 of 66 true positives missed) and `skirt` (26 of 29 missed). Reproduce the summary and gallery with `python -m tools.build_own_test_error_analysis`.

## At-least-one-label match check (threshold 0.5)

Definition: an image counts as matched when at least one predicted label is in the true label set (non-empty intersection, i.e. at least one true positive). Extra false-positive labels do not disqualify it. Strict exact match means the whole predicted set equals the true set. The check uses saved predictions at threshold 0.5; nothing was tuned.

### Own test (229 photos)

| Model | Seed | At least one matched | Strict exact match | Empty predictions |
|---|---:|---:|---:|---:|
| `scratch_cnn` | 42 | 109/229 (47.6 %) | 42 (18.3 %) | 1 |
| `scratch_cnn` | 123 | 115/229 (50.2 %) | 48 (21.0 %) | 19 |
| `scratch_cnn` | 2026 | 138/229 (60.3 %) | 31 (13.5 %) | 13 |
| `scratch_cnn` | mean ± std | 52.7 ± 5.5 % | 17.6 ± 3.1 % | — |
| `resnet18` | 42 | 100/229 (43.7 %) | 42 (18.3 %) | 60 |
| `resnet18` | 123 | 97/229 (42.4 %) | 39 (17.0 %) | 52 |
| `resnet18` | 2026 | 114/229 (49.8 %) | 37 (16.2 %) | 47 |
| `resnet18` | mean ± std | 45.3 ± 3.2 % | 17.2 ± 0.9 % | — |

### Public holdout test split (749 photos)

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

Primary ResNet-18 seed 123: at least one label is matched on 97/229 own-test photos (42.4 %) vs 606/749 public holdout photos (80.9 %); strict exact matches are 39/229 (17.0 %) vs 418/749 (55.8 %). On the own test, ResNet-18 predicts no labels for 52/229 photos, while on public holdout it does so for 32/749 photos. Saved counts: `results/evaluation_v4/at_least_one_match_check.json`; reproduce with `python -m tools.check_at_least_one_match`.

## Files

| File | Contents |
|---|---|
| `test_metrics.json` | Protocol, per-run test metrics at 0.5 and tuned thresholds, test calibration before/after, validation-fitted temperature, selective test operating point, per-seed and seed-mean paired bootstrap CIs, domain-drop CIs |
| `predictions/{model}_seed{seed}_test_predictions.csv` | 229 test rows per run with targets, raw probabilities, temperature-scaled probabilities, predictions at 0.5 and at validation-tuned thresholds |
| `errors/resnet18_seed123_test_errors.csv` | All 190 test error rows for the primary model at threshold 0.5 |
| `errors/resnet18_seed123_test_top12_causes.csv` | 12 reviewed test errors with true labels, predicted labels and manual causes |
| `errors/own_test_error_summary.json`, `errors/own_test_error_gallery_12.jpg` | Per-label error counts, cause counts, and 12-photo gallery with true and predicted labels |
| `../evaluation_v4/at_least_one_match_check.json` | At-least-one-label match check, strict exact matches and empty predictions for both own test and public holdout |
| `../evaluation_v4/report.md` | Holdout calibration, selective prediction and failure gallery from the same Kaggle evaluation run |
