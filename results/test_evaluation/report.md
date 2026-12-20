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

## Files

| File | Contents |
|---|---|
| `test_metrics.json` | Protocol, per-run test metrics at 0.5 and tuned thresholds, test calibration before/after, validation-fitted temperature, selective test operating point, per-seed and seed-mean paired bootstrap CIs, domain-drop CIs |
| `predictions/{model}_seed{seed}_test_predictions.csv` | 229 test rows per run with targets, raw probabilities, temperature-scaled probabilities, predictions at 0.5 and at validation-tuned thresholds |
| `../evaluation_v4/report.md` | Holdout calibration, selective prediction and failure gallery from the same Kaggle evaluation run |
