# Clothing-Image-Classification

We built this project to classify clothing in real-world shopping mall photos. We use five clothing categories and compare a CNN trained from scratch with a fine-tuned ResNet-18 to study how well models perform on images taken in different conditions.

## 1. Goal, objectives and research question

**Our goal.** Recognize which of five clothing categories are present in real shopping-mall photographs, including images with several garments in the foreground and background.

**Our research question.** How much does a clothing image classifier's performance decrease when moving from publicly sourced fashion images to real smartphone photographs taken in shopping malls, and can calibration and selective prediction make its outputs more reliable?

**Our objectives.**

1. Collect and label our own test data.
2. Build a public-source train/validation dataset.
3. Compare scratch and pretrained models.
4. Measure domain drop.
5. Evaluate calibration and abstention.
6. Analyze at least 12 errors and explain their failure causes.

**Our task formulation.** We treat this as multi-label image classification: each photograph may contain several clothing categories. Every image gets a five-element binary target. `1` means the category is visible somewhere in the image; `0` means it is absent. Several labels can be `1` for the same image.

| Index | Label | Definition / examples |
|---|---|---|
| 0 | `dress` | Dresses of different lengths and styles. |
| 1 | `trousers` | Jeans, pants and similar trousers. |
| 2 | `skirt` | Mini, midi and maxi skirts. |
| 3 | `outerwear` | Coats, jackets, blazers and outer layers. |
| 4 | `upper_clothing` | T-shirts, shirts, jumpers/sweaters, hoodies and similar tops. |

We apply these edge-case rules consistently: blazer = `outerwear`; sweatshirt = `upper_clothing`.

**Our hypotheses**

- **H1:** Our mall-photo macro-F1 will be lower than our public validation macro-F1 because of domain shift.
- **H2:** Fine-tuned ResNet-18 will outperform our scratch CNN on our own test set.
- **H3:** Validation-fitted temperature scaling will improve calibration.
- **H4:** Selective prediction will improve accuracy on accepted image–class decisions while reducing coverage.

We selected the multi-label formulation and its evaluation interpretation.

## 2. Our test dataset: collection and annotation

We took all photos ourselves in shopping malls. They show clothing for men, women and children, and they vary in camera angle, background, brightness and blur/sharpness. Many photos contain several garments, including foreground/background clothing, mannequins and displays.

**Privacy — done.** We manually blurred faces and checked every photo for privacy. Personal or identifying information is blurred or cropped out. We keep private originals securely for the defence if required.

**Where the photos live.** We store our prepared original photos in `original_test_data/`. Model training has not started yet.

### Our folder naming

We organized folders into single-label groups and combined groups joined with underscores. We used both full names and short forms:

- `dre` / `dress` → `dress`
- `trou` / `tro` / `trousers` → `trousers`
- `ski` / `skir` / `skirt` → `skirt`
- `out` / `outwear` → `outerwear` (we normalize `outwear` to canonical `outerwear`)
- `upp` / `upper_clothing` → `upper_clothing`

Combined folder names mean multiple labels. We mixed shorthand and full names across folders (for example, `dre_out_trou` and `skirt_dress`), so the mapping below is our single source of truth for converting folder names to label vectors.

Vector order: `[dress, trousers, skirt, outerwear, upper_clothing]`. Examples: `trousers_upper_clothing` → `[0,1,0,0,1]`; `dre_out_trou` → `[1,1,0,1,0]`.

**Our folder inventory (`original_test_data/`, 22 folders, 229 `.jpg` images):**

| Folder | Images | Labels | Vector |
|---|---:|---|---|
| `dress` | 15 | dress | `[1,0,0,0,0]` |
| `dre_out_trou` | 1 | dress, trousers, outerwear | `[1,1,0,1,0]` |
| `dre_ski_upp` | 1 | dress, skirt, upper_clothing | `[1,0,1,0,1]` |
| `dre_skir_trou` | 1 | dress, trousers, skirt | `[1,1,1,0,0]` |
| `dre_tro_out_ski_upp` | 1 | dress, trousers, skirt, outerwear, upper_clothing | `[1,1,1,1,1]` |
| `dre_tro_out_upp` | 4 | dress, trousers, outerwear, upper_clothing | `[1,1,0,1,1]` |
| `dre_trou` | 3 | dress, trousers | `[1,1,0,0,0]` |
| `dre_trou_upp` | 5 | dress, trousers, upper_clothing | `[1,1,0,0,1]` |
| `dre_upp` | 2 | dress, upper_clothing | `[1,0,0,0,1]` |
| `outwear` | 26 | outerwear | `[0,0,0,1,0]` |
| `out_skir_upp` | 5 | outerwear, skirt, upper_clothing | `[0,0,1,1,1]` |
| `out_trou_upp` | 12 | outerwear, trousers, upper_clothing | `[0,1,0,1,1]` |
| `out_upp` | 9 | outerwear, upper_clothing | `[0,0,0,1,1]` |
| `skirt` | 14 | skirt | `[0,0,1,0,0]` |
| `skirt_dress` | 2 | dress, skirt | `[1,0,1,0,0]` |
| `skirt_trousers` | 2 | trousers, skirt | `[0,1,1,0,0]` |
| `ski_out_tro_upp` | 1 | trousers, skirt, outerwear, upper_clothing | `[0,1,1,1,1]` |
| `ski_upp` | 2 | skirt, upper_clothing | `[0,0,1,0,1]` |
| `trousers` | 36 | trousers | `[0,1,0,0,0]` |
| `trou_out` | 7 | trousers, outerwear | `[0,1,0,1,0]` |
| `trou_upp` | 28 | trousers, upper_clothing | `[0,1,0,0,1]` |
| `upper_clothing` | 52 | upper_clothing | `[0,0,0,0,1]` |
| **Total** | **229** | | |

**Our class positives:**

| Label | Positive images |
|---|---:|
| `dress` | 35 |
| `trousers` | 101 |
| `skirt` | 29 |
| `outerwear` | 66 |
| `upper_clothing` | 122 |

We carefully grouped every photo into these folders by its clothing categories, so the folder labels are our manually assigned ground truth. We have 229 photos.

### Test processing plan and sequence

- [x] **1. Folder inventory — done.** We inventoried all 22 folders and counted 229 `.jpg` images.
- [x] **2. Label mapping — done.** We defined and tested the explicit mapping from every folder name to canonical labels above. All tokens are decoded; no unknown tokens remain.
- [x] **3. Manual labeling — done.** We carefully grouped all photos by category into the folders above. The folder label is our ground truth for each photo.
- [x] **4. Privacy review — done.** We manually blurred faces and checked the photos for private or identifying information.
- [x] **5. Minimum count — done.** We have 229 own phone photos (minimum is 200) and recorded positive counts and imbalance for each label above.
- [x] **6. File validation — done.** All 229 photos are readable RGB JPEG images, 1425–4000 × 2252–4000 px, 1.37–9.60 MB each (1.40 GB total); no validation issues. We preserve originals and resize only in the model input pipeline.
- [x] **7. Duplicate check — done.** 0 exact duplicates (SHA-256) and 0 near-duplicate candidates (aHash/dHash/pHash; 26,106 pairs compared, closest pHash distance 16 vs threshold 8).
- [x] **8. Manifest and statistics — done.** `data/test/manifests/test_manifest.csv` (229 rows) and `test_statistics.json` saved; checks notebook `notebooks/01_test_data_checks.ipynb` and report `results/test_data_checks/report.md`.
- [x] **9. Publish and freeze - done.** We committed the test images, manifest and statistics to public GitHub, tagged the frozen test set `test-set-v1.0` (commit `2c85596f2e93605b0a134152630b837912f8cae4`), and froze it. We do not tune models, thresholds, preprocessing or hyperparameters on it; we evaluate it once at the end.

**Our data decision.** We explicitly decided not to collect optional lighting, angle, background, occlusion and garment-count fields. We collect no per-image environment metadata; we classify failure causes manually during review.

## 3. Public training dataset: DeepFashion2 pilot

We use a deterministic 5,000-image pilot from DeepFashion2 for training and validation. The public images stay in Kaggle storage and are not committed to GitHub; only our code, manifests, category/split statistics and the executed preparation notebook are stored in the repository.

**Source.** Kaggle mirror `thusharanair/deepfashion2-original-with-dataframes` version 2 (`DeepFashion2 Original (with Dataframes)`), original source `https://github.com/switchablenorms/DeepFashion2`. License/terms are recorded in `data/sources.csv`. We use the labelled `train.csv` and `validation.csv` DataFrames and the raw JSON annotations for grouping. The unlabelled DeepFashion2 test set is not used.

**Category mapping.** We map the 13 DeepFashion2 garment categories to our five labels and three excluded out-of-taxonomy categories:

| DeepFashion2 category | Mapped label | Status |
|---|---|---|
| short sleeve top, long sleeve top | `upper_clothing` | mapped |
| short sleeve outwear, long sleeve outwear | `outerwear` | mapped |
| trousers | `trousers` | mapped |
| skirt | `skirt` | mapped |
| short sleeve dress, long sleeve dress, vest dress, sling dress | `dress` | mapped |
| shorts, vest, sling | `others` | excluded as other |

**Exclusion rules.** Images that contain only excluded categories (`shorts`, `vest`, `sling`) are dropped. Images that contain at least one mapped category and also an excluded category are kept and marked `other_present=1` with the excluded names in `other_categories`. We do not add a sixth training label; uncertainty from these other garments is handled later through validation-tuned thresholds and selective prediction.

### Pilot selection and grouped split

- **Pilot:** 5,000 images sampled deterministically with seed `42` from the 211,495 images that have at least one mapped label (from 224,114 images and 364,676 instance rows). The sample must contain at least 50 positives per label.
- **Grouping:** each image gets a `group_id` from `pair_id` and `source` in the raw DeepFashion2 JSON annotations; when missing, the image id is the group. This keeps photos of the same item or photo shoot in one split.
- **Split:** group-aware 70% train / 15% validation / 15% holdout with seed `42`.
- **Leakage checks:** 0 groups appear in more than one split, 0 duplicate image ids, all three splits are non-empty.

| Split | Images | Groups | Other-category images | Labels per image (1 / 2 / 3) |
|---|---:|---:|---:|---|
| train | 3,500 | 3,015 | 684 | 2,093 / 1,386 / 21 |
| validation | 750 | 647 | 163 | 449 / 293 / 8 |
| holdout | 750 | 647 | 151 | 416 / 326 / 8 |

**Class positives and prevalence by split:**

| Label | Pilot positives | Train | Validation | Holdout |
|---|---:|---:|---:|---:|
| `dress` | 1,405 | 1,010 (28.9%) | 203 (27.1%) | 192 (25.6%) |
| `trousers` | 1,478 | 1,037 (29.6%) | 211 (28.1%) | 230 (30.7%) |
| `skirt` | 914 | 604 (17.3%) | 142 (18.9%) | 168 (22.4%) |
| `outerwear` | 336 | 239 (6.8%) | 49 (6.5%) | 48 (6.4%) |
| `upper_clothing` | 2,946 | 2,038 (58.2%) | 454 (60.5%) | 454 (60.5%) |

**Pilot properties we carry into modelling.** 998 pilot images include excluded categories; all 5,000 images have a `pair_id` and form 4,309 groups; 4,265 images come from the DeepFashion2 train frame and 735 from the validation frame; sources are `shop` (3,431) and `user` (1,569). `outerwear` is the rarest label (~8.8:1 imbalance vs `upper_clothing`), so per-class F1 and validation-tuned thresholds matter more than accuracy alone. Our mall test photos differ in label cardinality (up to 5 labels, mean 1.54) and environment, which is the domain shift we evaluate.

### Public data processing plan and sequence

- [x] **10. Source and terms — done.** We selected the Kaggle DeepFashion2 mirror, recorded version/terms in `data/sources.csv`, and confirmed that public images stay outside GitHub.
- [x] **11. Category mapping and exclusions — done.** We defined and tested the mapping from 13 DeepFashion2 categories to our five labels; `shorts`, `vest` and `sling` are tracked as `others`.
- [x] **12. Pilot selection — done.** We sampled 5,000 images with seed `42` and minimum 50 positives per label; `outerwear` has 336 positives, so imbalance is reported per class.
- [x] **13. Grouped split and leakage checks — done.** We grouped by raw JSON `pair_id`/`source` and split 70/15/15 with 0 group overlap and 0 duplicate ids.
- [x] **14. Manifest and statistics — done.** `data/public/manifests/deepfashion2_pilot_manifest.csv` (5,000 rows, 20 columns), `deepfashion2_split_stats.json` and `deepfashion2_category_stats.csv`.
- [x] **15. Documentation and reproduction — done.** Pipeline in `src/data/deepfashion2_prepare.py` with tests in `tests/test_deepfashion2_pipeline.py`; Kaggle command `python -m src.data.deepfashion2_prepare`. Report in `results/public_data_checks/report.md`. Executed notebook with saved outputs: `notebooks/02_deepfashion2_prepare.ipynb`.

## 4. Baseline models, training pipeline and iteration log

We compare two backbones on the same pilot manifest, with seeds `42`, `123` and `2026`:

| Model | Key | What it is |
|---|---|---|
| Scratch CNN | `scratch_cnn` | Four-block convolutional network trained from random initialization; 5 sigmoid logits. |
| Fine-tuned ResNet-18 | `resnet18` | torchvision ResNet-18 initialized with ImageNet weights; final layer replaced by a 5-logit head. |

### Initial Setup (V1)

Multi-label targets use `BCEWithLogitsLoss` and sigmoid probabilities. Inputs are RGB images with ImageNet normalization. Training uses random crop and horizontal flip; validation and holdout resize the shorter side to 256 and center-crop 224. Both models use AdamW with learning rate `0.001`; maximum epochs is 20 and early stopping patience is 5. Model selection picks the best epoch by validation macro-F1 at threshold 0.5. Per-class thresholds are tuned on validation only and applied unchanged to holdout. Class weighting via `pos_weight` is off.

**Training iteration log.** Every experiment version is kept as an executed notebook and summarized here, including failed runs and what we changed:

| Version | Notebook | Code | Changes | Holdout macro-F1 @0.5 | Status |
|---|---|---|---|---|---|
| **V1** | `notebooks/03_baseline_training_v1.ipynb` | `063cc15` | Initial baseline pipeline | `scratch_cnn` 0.1639 ± 0.0112; `resnet18` 0.2216 ± 0.0164 | Failed sanity check: models predicted almost only `upper_clothing`. Training crop bug found and fixed. |
| **V2** | `notebooks/03_baseline_training_v2.ipynb` | `af582a8` | Resize before random crop; patience 8; ResNet-18 lr 0.0003 | `scratch_cnn` 0.2541 ± 0.0066; `resnet18` 0.6326 ± 0.0063 | Completed. ResNet-18 much stronger; scratch CNN still weak. |
| **V3** | `notebooks/03_baseline_training_v3.ipynb` | `9d936a4` | Cleaned manifest v2; same 224/256 input and settings as V2 | `scratch_cnn` 0.2497 ± 0.0044; `resnet18` 0.6168 ± 0.0101 | Completed. Ranking unchanged; cleanup isolates manifest effect. |
| **V4** | `notebooks/03_baseline_training_v4.ipynb` | `731d780` | Full-image letterbox 320×320 (aspect-ratio preserving, ImageNet-mean padding; horizontal flip only for training); same manifest v2, models, seeds, optimizer and early-stopping settings as V3 | `scratch_cnn` 0.2336 ± 0.0331; `resnet18` 0.6732 ± 0.0042 | Completed. ResNet-18 improved (+0.0564 holdout macro-F1) on every seed; scratch CNN lower (-0.0161) and more variable; V4 selected as final configuration. |

### V1 — initial results and diagnosis

The V1 run is kept in `results/phase4_baselines/v1_report.md` and `notebooks/03_baseline_training_v1.ipynb`. Aggregate results over 3 seeds:

| Model | Validation macro-F1 @0.5 | Holdout macro-F1 @0.5 | Holdout macro-F1 tuned | Holdout micro-F1 @0.5 | Holdout subset accuracy @0.5 | Holdout hamming loss @0.5 |
|---|---:|---:|---:|---:|---:|---:|
| `scratch_cnn` | 0.1619 ± 0.0086 | 0.1639 ± 0.0112 | 0.4233 ± 0.0013 | 0.4946 ± 0.0020 | 0.2000 ± 0.0055 | 0.2505 ± 0.0010 |
| `resnet18` | 0.2247 ± 0.0146 | 0.2216 ± 0.0164 | 0.4168 ± 0.0076 | 0.5058 ± 0.0214 | 0.2031 ± 0.0196 | 0.2870 ± 0.0195 |

Holdout per-class F1 at threshold 0.5 (mean over 3 seeds):

| Label | `scratch_cnn` | `resnet18` |
|---|---:|---:|
| `dress` | 0.0000 | 0.0000 |
| `trousers` | 0.0672 | 0.2532 |
| `skirt` | 0.0000 | 0.0929 |
| `outerwear` | 0.0000 | 0.0095 |
| `upper_clothing` | 0.7526 | 0.7526 |

**What we saw.** Validation loss stayed near `0.52` and early stopping triggered between epochs 6 and 12. At threshold 0.5 both models mostly predicted the majority label `upper_clothing`, giving zero or near-zero F1 for the other classes. ResNet-18 validation loss spiked several times.

**Why the tuned score was not a success.** Tuned-threshold macro-F1 rose to about `0.42`, but thresholds dropped mostly to `0.05–0.20`; hamming loss worsened to `0.55–0.67` and subset accuracy fell near `0`. Threshold tuning was exposing weak class ranking, not fixing learning.

**Diagnosis.** Verified from code and manifest: for 4,985 of 5,000 pilot images (both sides ≥ 224 px), V1 training cropped `224 × 224` directly from the raw image before resizing. With median image size 640 × 702 px, the median training crop covered about 12% of the image area (as low as 4% for large images), while validation resized the shorter side to 256 first and center-cropped (median about 57% of resized area). This train/evaluation mismatch is confirmed. We did not compare crops against DeepFashion2 garment boxes or segmentations, so the number of crops that missed a labelled garment and the resulting label noise were not measured. V1 showed flat loss and majority-class predictions. ResNet-18 used the scratch CNN learning rate `0.001` and early stopping patience `5`; its validation loss spiked during training. V2 changed the crop fix, patience and ResNet-18 learning rate together, so V2 does not isolate the augmentation change alone.

**Changes made after V1.** We kept the same manifest, splits, models, seeds, metrics and threshold-tuning rule, so the next run isolates the effect of these changes:

1. **Training augmentation fixed.** Resize the shorter side to 256 first, then random-crop `224 × 224` and flip, matching evaluation scale.
2. **Regression test added.** A split-colour large image must keep both halves visible after augmentation.
3. **Training settings adjusted.** Early stopping patience `5 → 8`; ResNet-18 gets its own learning rate `0.0003`; scratch CNN keeps `0.001`.
4. **V1 preserved as evidence.** V1 scores and notebook are kept as debugging evidence, not as final baseline results.

### Setup after V1 fix (V2)

Multi-label targets use `BCEWithLogitsLoss` and sigmoid probabilities. Inputs are RGB images with ImageNet normalization; both training and evaluation resize the shorter side to 256 and produce 224 × 224 crops. Training uses a random crop and horizontal flip; validation and holdout use center crop. Scratch CNN uses AdamW with learning rate `0.001`; ResNet-18 fine-tunes at `0.0003`. Maximum epochs is 20 and early stopping patience is 8. Model selection picks the best epoch by validation macro-F1 at threshold 0.5. Per-class thresholds are tuned on validation only and applied unchanged to holdout. Class weighting via `pos_weight` is off. The frozen own test set is not loaded by this pipeline.

### V2 — results and comparison

The V2 run is kept in `results/phase4_baselines/v2_report.md` and `notebooks/03_baseline_training_v2.ipynb` (code commit `af582a8`). Aggregate results over 3 seeds:

| Model | Validation macro-F1 @0.5 | Holdout macro-F1 @0.5 | Holdout macro-F1 tuned | Holdout micro-F1 @0.5 | Holdout subset accuracy @0.5 | Holdout hamming loss @0.5 |
|---|---:|---:|---:|---:|---:|---:|
| `scratch_cnn` | 0.2590 ± 0.0105 | 0.2541 ± 0.0066 | 0.4461 ± 0.0208 | 0.5165 ± 0.0126 | 0.2427 ± 0.0057 | 0.2595 ± 0.0284 |
| `resnet18` | 0.6451 ± 0.0113 | 0.6326 ± 0.0063 | 0.6381 ± 0.0094 | 0.7117 ± 0.0041 | 0.4951 ± 0.0113 | 0.1620 ± 0.0012 |

Holdout per-class F1 at threshold 0.5 (mean over 3 seeds):

| Label | `scratch_cnn` | `resnet18` |
|---|---:|---:|
| `dress` | 0.0932 | 0.6278 |
| `trousers` | 0.4448 | 0.7696 |
| `skirt` | 0.0000 | 0.5451 |
| `outerwear` | 0.0000 | 0.4270 |
| `upper_clothing` | 0.7326 | 0.7934 |

**What we saw.** ResNet-18 improved strongly over V1 (holdout macro-F1 @0.5 `0.2216 → 0.6326`) and trained all 20 epochs for every seed, with best epochs 18–19. Scratch CNN also improved over V1 (`0.1639 → 0.2541`) but remained much weaker; at threshold 0.5 it still missed `skirt` and `outerwear` (F1 `0.0`). Scratch CNN tuned thresholds reached macro-F1 `0.4461`, but hamming loss worsened to `0.4829` and subset accuracy was `0.2427`; seed 2026 selected epoch 1 and stopped after 9 epochs. For ResNet-18, tuned thresholds changed macro-F1 only slightly (`0.6326 → 0.6381`) while hamming loss worsened (`0.1620 → 0.1742`) and subset accuracy dropped (`0.4951 → 0.4640`). `outerwear` remained the weakest ResNet-18 class (F1 `0.4270`, 48 holdout positives). Because V2 changed the crop and the patience/learning-rate settings together, it does not isolate the crop fix alone. V2 trained on the original pilot manifest.

### Public pilot audit (during V2)

We audited the pilot manifest and all 5,000 images directly from Kaggle storage. The executed notebook is `notebooks/04_public_pilot_audit.ipynb`; reports, CSVs and contact sheets are in `results/public_data_audit/`.

| Check | Result |
|---|---:|
| Manifest rows | 5,000 |
| Manifest consistency issues / duplicate ids / cross-split groups | 0 / 0 / 0 |
| Images readable RGB JPEG | 5,000 / 5,000 (0 errors, 0 warnings) |
| Exact SHA-256 duplicates | 0 groups |
| Near-duplicate candidates (pHash ≤ 8, or aHash ≤ 6 and dHash ≤ 6) | 17 pairs |
| Cross-split near-duplicate candidates | 7 pairs |
| Cross-split pairs with pHash distance 0 | 3 pairs |

The three pHash-0 cross-split pairs contain the same or almost the same photo:

| Pair | Splits | Labels | Finding |
|---|---|---|---|
| `train/101104.jpg` ↔ `train/103833.jpg` | train ↔ validation | both `upper_clothing` | same photo across train/validation |
| `validation/016122.jpg` ↔ `train/047603.jpg` | train ↔ validation | `skirt;upper_clothing` ↔ `skirt;outerwear` | same photo across train/validation with **different labels** |
| `train/013530.jpg` ↔ `train/013534.jpg` | train ↔ holdout | both `trousers;upper_clothing` | same photo/outfit across train/holdout |

The remaining four cross-split candidates (three at pHash 8 and one flagged by aHash/dHash at pHash 28) were visually different garments (false candidates). The contact sheets also show the label examples used for visual checking; the pair sheet is `results/public_data_audit/contact_sheets/near_duplicate_pairs.jpg`.

**Decision.** The current pilot manifest (V1/V2) contains three cross-split near-duplicate pairs and one label inconsistency between duplicate copies. We decided to clean the pilot manifest before the final model comparison: remove or regroup duplicate copies and correct labels using manual visual review, record a new manifest version, and rerun the baseline models on it. V1 and V2 remain recorded as runs on the uncleaned manifest and are interpreted with this caveat.

**Manual cleanup (done).** We manually reviewed the pilot images and created `data/public/manifests/deepfashion2_pilot_manifest_v2.csv`; every change is recorded in `data/public/manifests/deepfashion2_pilot_cleanup_log.csv`. Cleaning removed 15 duplicate rows (including the three cross-split pairs) and corrected 73 labels relative to the original manifest. The cleaned pilot has 4,985 images: 3,488 train, 748 validation and 749 holdout, with 0 manifest consistency issues, 0 duplicate ids and 0 groups across splits. Label positives after cleaning: `dress` 1,399, `trousers` 1,474, `skirt` 917, `outerwear` 346 and `upper_clothing` 2,968. The cleaned manifest was then re-audited before V3 (see below).

The review folders were built on Kaggle with `python -m src.data.organize_review_images`; the executed notebook is `notebooks/04_image_review_organizer.ipynb`. It organized the 5,000 original pilot images into split folders with label-based filenames, wrote `review_index.csv` and `review_summary.json`, and produced `pilot_review.zip` (263 MB) for local manual review. Executed outputs are saved; the notebook is sanitized and execution timestamps are not committed.

During manual review, local helper `tools/make_near_duplicate_sheet.py` built a plain two-column image table for the audit near-duplicate candidates (`duplicate_pairs_table.jpg`) from `results/public_data_audit/near_duplicate_candidates.csv`, the extracted review folders and `review_index_v2.csv`. This was a local review helper only, not part of the Kaggle training pipeline.

### Public pilot re-audit (cleaned manifest v2)

We re-ran the same audit on `data/public/manifests/deepfashion2_pilot_manifest_v2.csv` directly from Kaggle storage before V3. The executed notebook is `notebooks/04_public_pilot_audit_v2.ipynb`; reports, CSVs and contact sheets are in `results/public_data_audit_v2/`.

| Check | Result |
|---|---:|
| Manifest rows | 4,985 |
| Split counts (train / validation / holdout) | 3,488 / 748 / 749 |
| Manifest consistency issues / duplicate ids / cross-split groups | 0 / 0 / 0 |
| Images without labels | 0 |
| Images readable RGB JPEG | 4,985 / 4,985 (0 errors, 0 warnings) |
| Exact SHA-256 duplicates | 0 groups |
| Near-duplicate candidates (pHash ≤ 8, or aHash ≤ 6 and dHash ≤ 6) | 7 pairs |
| Cross-split near-duplicate candidates | 4 pairs |
| Cross-split pairs with pHash distance 0 | 0 pairs |

All 7 candidate pairs flagged by the v2 audit (4 cross-split and 3 same-split) are the same false-positive pairs from the original audit. We manually reviewed them and confirmed they are different photos, not duplicates, so no further rows were removed from manifest v2. The pair sheet is `results/public_data_audit_v2/contact_sheets/near_duplicate_pairs.jpg`.

`results/public_data_audit_v2/closest_cross_split_pairs.csv` lists the 20 cross-split pairs with the smallest pHash distances (3 at pHash 8 and 17 at pHash 10); all 20 are non-exact pairs, and their splits, labels and distances match manifest v2 and the uploaded images. The fourth cross-split near-duplicate candidate, `validation/015702.jpg` ↔ `validation/025640.jpg`, was flagged by the aHash/dHash rule (pHash 28, aHash 3, dHash 6) and is listed in `near_duplicate_candidates.csv`, not in the pHash-closest table.

### V3 — cleaned manifest results and V2 comparison

The V3 run is kept in `results/phase4_baselines/v3_report.md` and `notebooks/03_baseline_training_v3.ipynb` (code commit `9d936a4`). V3 used the same models, seeds, 224/256 crop, optimizer and early-stopping settings as V2, trained on cleaned manifest v2 (4,985 images: 3,488 train / 748 validation / 749 holdout). Aggregate results over 3 seeds:

| Model | Validation macro-F1 @0.5 | Holdout macro-F1 @0.5 | Holdout macro-F1 tuned | Holdout micro-F1 @0.5 | Holdout subset accuracy @0.5 | Holdout hamming loss @0.5 |
|---|---:|---:|---:|---:|---:|---:|
| `scratch_cnn` | 0.2541 ± 0.0097 | 0.2497 ± 0.0044 | 0.4614 ± 0.0097 | 0.5143 ± 0.0109 | 0.2297 ± 0.0038 | 0.2415 ± 0.0080 |
| `resnet18` | 0.6256 ± 0.0124 | 0.6168 ± 0.0101 | 0.6315 ± 0.0098 | 0.6922 ± 0.0067 | 0.4700 ± 0.0029 | 0.1714 ± 0.0027 |

Holdout per-class F1 at threshold 0.5 (mean over 3 seeds):

| Label | `scratch_cnn` | `resnet18` |
|---|---:|---:|
| `dress` | 0.0833 | 0.6226 |
| `trousers` | 0.4331 | 0.7401 |
| `skirt` | 0.0000 | 0.5315 |
| `outerwear` | 0.0000 | 0.4168 |
| `upper_clothing` | 0.7322 | 0.7727 |

**What we saw.** The model ranking is unchanged: ResNet-18 is stronger than the scratch CNN. Relative to V2, ResNet-18 is lower at threshold 0.5 (holdout macro-F1 `0.6326 → 0.6168`, `-0.0158`; micro-F1 `-0.0195`; subset accuracy `-0.0251`; hamming loss `+0.0094`) and lower with tuned thresholds (`0.6381 → 0.6315`, `-0.0066`). Seed 42 matched V2 (`0.6302` vs `0.6256`), while seeds 123 and 2026 selected epoch 8 and stopped at 16 (`-0.0253` and `-0.0267`). Cleanup changed 8 validation labels and removed 2 validation rows, so V2 and V3 used different validation targets for early stopping. Scratch CNN was flat at threshold 0.5 (`-0.0044` macro-F1), improved with tuned thresholds (`0.4461 → 0.4614`) and trained all 20 epochs for every seed (V2 seed 2026 selected epoch 1 and stopped after 9); seed 2026 tuned macro-F1 rose from `0.4187` to `0.4709`. Scratch CNN has zero F1 for `skirt` and `outerwear` at 0.5. `outerwear` has the lowest ResNet-18 class F1 (`0.4168` @0.5, `0.4202` tuned). Cleanup changed the evaluation targets: holdout positives moved `dress` 192→191, `outerwear` 48→49 and `upper_clothing` 454→457. Full comparison tables and per-run results are in `results/phase4_baselines/v3_report.md`.

**Changes planned after V3.** The next experiment (V4) changes input-context preprocessing to full-image letterbox at 320×320 (`configs/training_v4.yaml`, `data.preprocess: letterbox`). Each image is resized to fit inside 320×320 with aspect ratio preserved and padded to 320×320 with the ImageNet mean fill; training adds horizontal flip only, while validation and holdout use no crop or flip. This was decided because V3 isolated the manifest cleanup, the 224/256 center crop keeps about 70% of the median image area, and `outerwear` and `skirt` have the lowest ResNet-18 class F1 scores. Full-image letterbox keeps 100% of each image with aspect-ratio padding and raises input resolution to 320×320. The letterbox mode is implemented in `src/data/public_dataset.py`; the V4 Kaggle run is pending. After V4, the planned steps are validation-fitted temperature scaling (H3), threshold selection and selective prediction (H4), error analysis on V3 holdout predictions (objective 6), and one evaluation on frozen `test-set-v1.0` (H1/H2). Full details are in `results/phase4_baselines/v3_report.md`.

### V4 — full-image letterbox results and V3 comparison

The V4 run is kept in `results/phase4_baselines/v4_report.md` and `notebooks/03_baseline_training_v4.ipynb` (code commit `731d780`). V4 kept the V3 models, seeds, optimizer, loss, early stopping and threshold-tuning rule, and changed only input-context preprocessing to full-image letterbox at 320×320 (`configs/training_v4.yaml`, `data.preprocess: letterbox`): each image is resized inside 320×320 with aspect ratio preserved and padded with ImageNet mean fill; training adds horizontal flip only, while validation and holdout use no crop or flip. V4 used manifest v2 (4,985 images: 3,488 train / 748 validation / 749 holdout). Aggregate results over 3 seeds:

| Model | Validation macro-F1 @0.5 | Holdout macro-F1 @0.5 | Holdout macro-F1 tuned | Holdout micro-F1 @0.5 | Holdout subset accuracy @0.5 | Holdout hamming loss @0.5 |
|---|---:|---:|---:|---:|---:|---:|
| `scratch_cnn` | 0.2368 ± 0.0226 | 0.2336 ± 0.0331 | 0.4283 ± 0.0224 | 0.5002 ± 0.0370 | 0.2203 ± 0.0189 | 0.2676 ± 0.0168 |
| `resnet18` | 0.6677 ± 0.0094 | 0.6732 ± 0.0042 | 0.6905 ± 0.0029 | 0.7523 ± 0.0012 | 0.5585 ± 0.0082 | 0.1399 ± 0.0008 |

Holdout per-class F1 at threshold 0.5 (mean over 3 seeds):

| Label | `scratch_cnn` | `resnet18` |
|---|---:|---:|
| `dress` | 0.1103 | 0.6720 |
| `trousers` | 0.3369 | 0.8610 |
| `skirt` | 0.0000 | 0.5872 |
| `outerwear` | 0.0000 | 0.4362 |
| `upper_clothing` | 0.7208 | 0.8096 |

**What we saw.** The model ranking is unchanged: ResNet-18 is far stronger than the scratch CNN. ResNet-18 improved over V3 on every seed on validation (`0.6256 → 0.6677`, `+0.0421`) and holdout (`0.6168 → 0.6732`, `+0.0564` at 0.5; `0.6315 → 0.6905`, `+0.0589` tuned); all five class F1 at 0.5 are higher, with the largest gain for `trousers` (`+0.1208`) and the smallest for `outerwear` (`+0.0194`, still the lowest ResNet-18 class at `0.4362` @0.5 and `0.4476` tuned). Holdout micro-F1 rose `+0.0601`, subset accuracy `+0.0886` and hamming loss improved `-0.0315`; seed spread of ResNet-18 holdout macro-F1 fell from `±0.0101` to `±0.0042`. Paired bootstrap 95 % CIs for the V4-V3 holdout macro-F1 improvement exclude zero on all three seeds (`+0.0418 [0.0087, 0.0743]`, `+0.0728 [0.0400, 0.1061]`, `+0.0547 [0.0192, 0.0911]`). Scratch CNN was lower on validation (`-0.0173`), holdout at 0.5 (`-0.0161`) and holdout tuned (`-0.0330`), with larger seed spread (`±0.0331` holdout std); seed 42 selected epoch 3 and stopped at epoch 11, seed 2026 selected epoch 10 and stopped at epoch 18, and only seed 123 ran all 20 epochs. Scratch CNN still has F1 `0.0` at 0.5 for `skirt` and `outerwear`, and its validation mean predicted probabilities stay close to the train priors. ResNet-18 still overfits: at the selected epochs train loss is `0.005–0.027` vs validation loss `0.472–0.493`, and at final epochs train loss is `0.003` vs validation loss `0.475–0.503`; the minimum validation loss occurs at epoch 1–2 (`0.379–0.389`), while macro-F1 peaks at epochs 10–15 (`0.6609–0.6809`). Full comparison tables, per-run results, per-class F1 and paired bootstrap intervals are in `results/phase4_baselines/v4_report.md`.

**Decision after V4.** V4 (full-image letterbox at 320×320) is the final preprocessing configuration, with ResNet-18 as the primary model; the scratch CNN remains the second model in the comparison. No further training version is planned. The remaining required work uses V4 checkpoints and validation-only thresholds and temperature: validation-fitted temperature scaling (H3), threshold selection and selective prediction (H4), error analysis on V4 holdout predictions (objective 6), and one evaluation on frozen `test-set-v1.0` for both V4 models × 3 seeds with paired bootstrap and domain-drop CIs (H1, H2). The updated diagnosis and remaining candidate levers are in `results/analysis/optimization_review.md`.

### Evaluation on V4 outputs and frozen test results

The official evaluation ran on Kaggle GPU in `notebooks/05_evaluation_v4.ipynb` (code commit `ccc3af5`, torch 2.11.0+cu130, torchvision 0.26.0+cu130, NVIDIA Tesla T4, 43 tests passed). Holdout calibration, selective prediction and the failure gallery are in `results/evaluation_v4/report.md`; the single frozen test evaluation is in `results/test_evaluation/report.md`. The frozen test set was evaluated once with validation-fitted temperature and validation-only thresholds; nothing was tuned on it.

**Holdout evaluation (primary model ResNet-18 seed 123, selected by validation macro-F1 @0.5 `0.6809`).** Validation-fitted temperature scaling gives `T = 2.372255` and reduces holdout ECE `0.0886 → 0.0196` (NLL `0.4725 → 0.3307`; all ResNet-18 seeds reduce holdout ECE from `0.076–0.089` to `0.020–0.034`; scratch CNN changes are mixed). The validation-only confidence rule (keep at least 80 % validation coverage, highest confidence threshold meeting it) selects threshold `0.90`: holdout coverage `0.8390` with accepted accuracy `0.9102` vs `0.8609` at full coverage (`+0.0493`). At threshold 0.5, 331 of 749 holdout images (44.2 %) have at least one wrong label; the top 24 candidates are grouped into five causes in `results/evaluation_v4/gallery/grouped/` (12 separates read as dress, 5 dress read as separates, 3 garment out of frame/close crop, 2 skirt vs trousers silhouette, 2 low-contrast white layers). Plots and curves are in `results/evaluation_v4/figures/`.

**Frozen test `test-set-v1.0` (229 own phone photos, single evaluation).**

| Model | Test macro-F1 @0.5 | Test macro-F1 tuned | Test micro-F1 @0.5 | Test subset accuracy @0.5 | Test hamming loss @0.5 |
|---|---:|---:|---:|---:|---:|
| `scratch_cnn` | 0.1852 ± 0.0338 | 0.3742 ± 0.0157 | 0.4210 ± 0.0433 | 0.1761 ± 0.0307 | 0.3144 ± 0.0063 |
| `resnet18` | 0.2690 ± 0.0058 | 0.3157 ± 0.0160 | 0.4018 ± 0.0233 | 0.1718 ± 0.0090 | 0.3106 ± 0.0090 |

**What the test showed.** *H1 (domain drop):* primary ResNet-18 seed 123 validation minus phone macro-F1 @0.5 is `0.6809 - 0.2740 = +0.4069`, 95 % CI `[0.3443, 0.4626]` (independent validation/phone bootstrap resamples); all ResNet-18 seeds drop `0.389–0.407` with CIs excluding zero; scratch CNN drops `0.0569`, `0.0843` and `0.0136` (seed 2026 CI includes zero). *H2 (fine-tuned beats scratch):* at 0.5, ResNet-18 mean macro-F1 `0.2690` vs scratch `0.1852`; paired seed-mean difference over the same 229 photos `+0.0838 [0.0479, 0.1179]` (seeds 42/123 CIs exclude zero, seed 2026 includes zero). With validation-tuned thresholds, scratch CNN has higher mean macro-F1 (`0.3742` vs `0.3157`) but severe over-prediction (subset accuracy `0.0000`, hamming loss `~0.57`). *H3 (calibration):* ResNet-18 test ECE improves from `0.203–0.223` to `0.095–0.110` (NLL `0.963–1.005` to `0.637–0.644`) but stays worse than holdout; scratch changes are small/mixed. *H4 (selective prediction):* accepted accuracy improves on test for every run while coverage drops more than on holdout; primary ResNet-18 coverage `0.6507` with accepted accuracy `0.7315` vs full-coverage `0.6769`. Predicted probabilities, targets and predictions for all six runs are saved in `results/test_evaluation/predictions/`.

**At-least-one-label match check (threshold 0.5).** Counting an image as matched when at least one predicted label is in the true label set: primary ResNet-18 seed 123 matches 97/229 own-test photos (42.4 %) vs 606/749 public holdout photos (80.9 %); strict all-label matches are 39/229 (17.0 %) vs 418/749 (55.8 %). For all seeds, ResNet-18 means are 45.3 ± 3.2 % own test vs 80.5 ± 0.3 % holdout; scratch CNN means are 52.7 ± 5.5 % own test vs 58.3 ± 2.8 % holdout. Full tables are in `results/test_evaluation/report.md`; saved counts in `results/evaluation_v4/at_least_one_match_check.json`.

**Experiment records.** Each training run is kept as a numbered executed notebook. V1 is saved as `notebooks/03_baseline_training_v1.ipynb`, V2 as `notebooks/03_baseline_training_v2.ipynb`, V3 as `notebooks/03_baseline_training_v3.ipynb` and V4 as `notebooks/03_baseline_training_v4.ipynb`; old versions are not overwritten. Executed notebooks carry a top markdown cell describing version and status, and execution timestamps are not committed. Downloaded training archives (`phase4_baseline_outputs*/`) stay outside GitHub; checkpoints are not committed. Only code, configs, manifests, notebooks and reports are committed. `results/experiment_log.csv` contains one row per model and seed for V1–V4 (24 rows) and is rebuilt from the downloaded summaries by `tools/build_experiment_log.py`. The executed evaluation notebook is `notebooks/05_evaluation_v4.ipynb`; evaluation outputs are committed under `results/evaluation_v4/` and `results/test_evaluation/`.

**Environment and reproducibility.** Kaggle training runs V1–V3 ran with Python 3.13.18, torch 2.11.0+cu130, torchvision 0.26.0+cu130 and NVIDIA Tesla T4; V4 ran on Kaggle with torch 2.11.0+cu130, torchvision 0.26.0+cu130 and a Tesla T4. Versions and commit hashes are printed in the executed notebooks. The evaluation notebook (`notebooks/05_evaluation_v4.ipynb`) also ran on Kaggle with torch 2.11.0+cu130, torchvision 0.26.0+cu130 and NVIDIA Tesla T4 (code commit `ccc3af5`; 43 tests passed). The local test environment uses Python 3.13.1, torch 2.6.0+cpu, torchvision 0.21.0+cpu, numpy 2.2.4, pandas 2.2.3, Pillow 12.0.0, PyYAML 6.0.2, matplotlib 3.10.7 and pytest 9.2.0. `requirements.txt` pins dependencies.

**Code.**

```text
requirements.txt
configs/training.yaml
configs/training_v4.yaml
src/data/public_dataset.py
src/data/audit_public_pilot.py
src/data/organize_review_images.py
src/models/cnn.py
src/evaluation/calibration.py
src/evaluation/predictions.py
src/evaluation/selective.py
src/evaluation/error_analysis.py
src/evaluation/error_gallery.py
src/evaluation/frozen_test.py
src/evaluation/bootstrap.py
src/evaluation/plots.py
src/evaluation/inference.py
src/evaluation/frozen_suite.py
src/evaluation/kaggle_evaluation.py
src/training/metrics.py
src/training/train_baseline.py
src/training/run_baselines.py
tests/test_training_pipeline.py
tests/test_organize_review_images.py
tests/test_evaluation_pipeline.py
results/experiment_log.csv
results/analysis/optimization_review.md
results/phase4_baselines/v1_report.md
results/phase4_baselines/v2_report.md
results/phase4_baselines/v3_report.md
results/phase4_baselines/v4_report.md
results/evaluation_v4/report.md
results/test_evaluation/report.md
results/public_data_audit_v2/
notebooks/04_image_review_organizer.ipynb
notebooks/04_public_pilot_audit_v2.ipynb
notebooks/03_baseline_training_v3.ipynb
notebooks/03_baseline_training_v4.ipynb
notebooks/05_evaluation_v4.ipynb
notebooks/06_inference_demo.ipynb
tools/make_near_duplicate_sheet.py
tools/build_experiment_log.py
tools/build_own_test_error_analysis.py
tools/check_at_least_one_match.py
tools/build_final_report.py
tools/build_final_slides.py
deliverables/report.pdf
deliverables/slides.pdf
deliverables/AI_USE_STATEMENT.md
```

**Outputs (not committed; under `outputs/baselines/`).** Each run writes `metrics.json`, `history.csv`, `best_model.pt`, `validation_predictions.csv` and `holdout_predictions.csv`. The aggregate run writes `summary.csv` and `summary.json` with mean/std across seeds per model. No timestamps or private paths are written.

### Final deliverables

| Deliverable | Location |
|---|---|
| Trained V4 weights and baseline outputs | Kaggle dataset: https://www.kaggle.com/datasets/danakaziyeva25md0204/phase4-baseline-outputs-v4 (not committed; checkpoints are excluded from Git) |
| Short visual report (2 pages, PDF, ends with AI-use statement) | `deliverables/report.pdf` |
| Presentation (5 slides, 16:9 PDF) | `deliverables/slides.pdf` |
| AI-use statement | `deliverables/AI_USE_STATEMENT.md` (also at the end of `README.md` and `deliverables/report.pdf`) |
| Own-test error analysis (12 reviewed errors with photos, true labels, predicted labels and causes) | `results/test_evaluation/errors/own_test_error_gallery_12.jpg`, `results/test_evaluation/errors/resnet18_seed123_test_top12_causes.csv`, `results/test_evaluation/report.md` |

**One-command inference demo.** Download the weights archive from the Kaggle link above and unpack it so the primary checkpoint is at `phase4_baseline_outputs_v4/outputs/baselines/resnet18/seed_123/best_model.pt`, then run from the repository root:

```bash
python -m src.evaluation.inference \
  --config configs/training_v4.yaml \
  --checkpoint phase4_baseline_outputs_v4/outputs/baselines/resnet18/seed_123/best_model.pt \
  --image original_test_data/upper_clothing/20261216_214015.jpg \
  --device cpu
```

Verified output for that image (threshold 0.5, letterbox 320×320):

```json
{
  "image": "20261216_214015.jpg",
  "model": "resnet18",
  "seed": 123,
  "preprocess": "letterbox",
  "image_size": 320,
  "temperature": null,
  "probabilities": {
    "dress": 0.10367,
    "trousers": 0.295456,
    "skirt": 0.000358,
    "outerwear": 0.000689,
    "upper_clothing": 0.999564
  },
  "predicted": {
    "dress": 0,
    "trousers": 0,
    "skirt": 0,
    "outerwear": 0,
    "upper_clothing": 1
  }
}
```

The command uses threshold `0.5` by default. Pass `--thresholds-json` with a `metrics.json` file to use its `tuned_thresholds`, or `--calibration-json` with a JSON file containing `{"temperature": 2.372255}` to apply validation-fitted temperature scaling. For a defence-ready one-cell version, run `notebooks/06_inference_demo.ipynb` from the repository root; it runs the same checkpoint and preprocessing and prints the same probabilities and predictions.

**Reproduce generated outputs locally.** From the repository root, with no GPU needed for the analysis scripts:

```bash
python -m tools.build_own_test_error_analysis
python -m tools.check_at_least_one_match
python -m tools.build_final_report
python -m tools.build_final_slides
```

- `build_own_test_error_analysis` reads the committed `data/test/manifests/test_manifest.csv`, `results/test_evaluation/predictions/resnet18_seed123_test_predictions.csv` and `original_test_data/` photos; it writes `results/test_evaluation/errors/` (190 error rows, top-12 causes CSV, summary JSON and 12-photo gallery).
- `check_at_least_one_match` reads the committed own-test predictions and the public holdout prediction CSVs unpacked from the weights/baseline outputs archive at `phase4_baseline_outputs_v4/outputs/baselines/{model}/seed_{seed}/holdout_predictions.csv`; it writes `results/evaluation_v4/at_least_one_match_check.json`. Pass `--holdout-outputs-root` if you unpacked the archive elsewhere.
- `build_final_report` and `build_final_slides` read the committed figures, reports and own-test photos, and write `deliverables/report.pdf` and `deliverables/slides.pdf`.
- Re-running these commands locally gave byte-identical PDFs, JSON, CSV and gallery files.

**AI-use statement.** Claude (Anthropic) and ChatGPT (OpenAI) were used as AI assistant tools for text generation and spelling correction, documentation preparation, code generation, output analysis, debugging and planning. All suggested code and text were reviewed by us, and all pipeline runs were done by us.

### Phase 4 sequence

- [x] **16. Public manifest loader and image transforms — done.** `DeepFashion2Dataset` splits only into train/validation/holdout, resolves `image_rel_path` under the configured DeepFashion2 root, and returns image tensors, five-label targets and ids.
- [x] **17. Baseline models — done.** Scratch CNN and ResNet-18 with a five-logit multi-label head; parameter counts are stored in each `metrics.json`.
- [x] **18. Training and evaluation pipeline — done.** Deterministic seeds, checkpointing, early stopping, validation-only threshold tuning, validation/holdout metrics and per-run/aggregate summaries.
- [x] **19. V1 Kaggle baseline run — done.** Both models × 3 seeds completed; results in `results/phase4_baselines/v1_report.md` and `notebooks/03_baseline_training_v1.ipynb`; failed sanity check due to augmentation bug.
- [x] **20. V1 diagnosis and fixes — done.** Resize-before-crop augmentation fix, regression test, patience 8 and ResNet-18 lr `0.0003`; tests 20 passed.
- [x] **21. V2 Kaggle baseline run — done.** Both models × 3 seeds completed on the original manifest; results in `results/phase4_baselines/v2_report.md` and `notebooks/03_baseline_training_v2.ipynb`.
- [x] **22. V2 results review — done.** ResNet-18 holdout macro-F1 @0.5 `0.6326 ± 0.0063`; scratch CNN `0.2541 ± 0.0066`.
- [x] **23. Audit public train dataset: file validation and duplicate check — done.** Audit found 3 cross-split near-duplicate pairs and one label inconsistency in the manifest used for V2. Results are in `results/public_data_audit/audit_report.md`.
- [x] **24. Manual pilot manifest cleanup — done.** Removed 15 duplicate/manual-review rows and corrected 73 labels; outputs are `data/public/manifests/deepfashion2_pilot_manifest_v2.csv` and `data/public/manifests/deepfashion2_pilot_cleanup_log.csv`.
- [x] **25. Re-audit cleaned manifest — done.** Re-audit of manifest v2 found 4,985 readable RGB JPEG images, 0 exact duplicates, 0 pHash-0 cross-split pairs and 7 near-duplicate candidate pairs (4 cross-split); manual review confirmed all 7 are false positives and no further rows were removed. Results are in `results/public_data_audit_v2/audit_report.md` and `notebooks/04_public_pilot_audit_v2.ipynb`.
- [x] **26. V3 baseline run on cleaned manifest — done.** Both models × 3 seeds completed on manifest v2; results in `results/phase4_baselines/v3_report.md` and `notebooks/03_baseline_training_v3.ipynb`. Holdout macro-F1 @0.5: `scratch_cnn` `0.2497 ± 0.0044`; `resnet18` `0.6168 ± 0.0101`; ranking unchanged from V2.
- [x] **27. V4 input-context preprocessing — done.** Added `preprocess: letterbox` mode in `src/data/public_dataset.py` and `configs/training_v4.yaml` (full-image letterbox at 320×320, aspect-ratio padding with ImageNet mean fill, horizontal flip for training only); checkpoint and metrics record the preprocess mode; tests 30 passed.
- [x] **28. V4 Kaggle baseline run — done.** Both models × 3 seeds completed with full-image letterbox 320×320 on manifest v2; results in `results/phase4_baselines/v4_report.md` and `notebooks/03_baseline_training_v4.ipynb`. Holdout macro-F1 @0.5: `scratch_cnn` `0.2336 ± 0.0331`; `resnet18` `0.6732 ± 0.0042`; V4 selected as final preprocessing configuration.
- [x] **29. Evaluation utilities — done.** Added validation-fitted temperature scaling and calibration metrics (`src/evaluation/calibration.py`), selective prediction curves (`src/evaluation/selective.py`), error-candidate export (`src/evaluation/error_analysis.py`) and frozen-test evaluation (`src/evaluation/frozen_test.py`), with tests in `tests/test_evaluation_pipeline.py`; tests 37 passed.
- [x] **30. Calibration, selective prediction and error-analysis runs — done.** Ran on Kaggle GPU in `notebooks/05_evaluation_v4.ipynb` (commit `ccc3af5`); results in `results/evaluation_v4/report.md`: primary ResNet-18 seed 123 holdout ECE `0.0886 → 0.0196` (`T = 2.372255`), selective threshold `0.90` gives coverage `0.8390` / accepted accuracy `0.9102`, 331 of 749 holdout images have at least one error at 0.5.
- [x] **31. Bootstrap CI, plotting, error gallery and inference utilities — done (code only).** Added paired and domain-drop bootstrap intervals (`src/evaluation/bootstrap.py`), reliability and coverage–accuracy plots (`src/evaluation/plots.py`), grouped error contact sheets (`src/evaluation/error_gallery.py`), one-image inference (`src/evaluation/inference.py`), validation-based confidence threshold selection, pinned `requirements.txt` and 24-row `results/experiment_log.csv`; tests 41 passed. V4 baseline and post-training evaluation results are now available; see `results/evaluation_v4/report.md` and `results/test_evaluation/report.md`.
- [x] **32. V4 results review and final configuration decision — done.** V4 improves ResNet-18 holdout macro-F1 @0.5 by +0.0564 over V3 on every seed (paired bootstrap 95 % CIs exclude zero); scratch CNN is lower (-0.0161). V4 letterbox 320×320 selected as final configuration; analysis updated in `results/analysis/optimization_review.md` and experiment log extended to 24 rows.
- [x] **33. Failure gallery and cause grouping — done.** 331 holdout error images extracted for primary ResNet-18 seed 123; top 24 candidates grouped into five causes (12 separates read as dress, 5 dress read as separates, 3 garment out of frame/close crop, 2 skirt vs trousers silhouette, 2 low-contrast white layers) in `results/evaluation_v4/gallery/grouped/`.
- [x] **34. Single frozen test evaluation and hypothesis checks — done.** Both V4 models × 3 seeds evaluated once on `test-set-v1.0` on Kaggle GPU (commit `ccc3af5`); results, paired bootstrap CIs, domain-drop CIs and saved test predictions in `results/test_evaluation/`; see `results/test_evaluation/report.md`.
- [x] **35. Final deliverables - done.** Trained weights are shared through the Kaggle dataset `phase4-baseline-outputs-v4`; the one-command inference demo and `notebooks/06_inference_demo.ipynb` were verified with the final ResNet-18 seed 123 checkpoint; short report in `deliverables/report.pdf` (ends with the AI-use statement), 5-slide deck in `deliverables/slides.pdf` and AI-use statement in `deliverables/AI_USE_STATEMENT.md`. The report and slides include own-test photos and 12 reviewed own-test errors with true and predicted labels; artifacts are in `results/test_evaluation/errors/`.
- [x] **36. Own-test error analysis - done.** Primary ResNet-18 seed 123 at threshold 0.5 has at least one wrong label on 190 of 229 own-test photos (83.0%); 12 errors were reviewed, grouped into five causes and saved with photos and true/predicted labels in `results/test_evaluation/errors/`; full description in `results/test_evaluation/report.md`.
