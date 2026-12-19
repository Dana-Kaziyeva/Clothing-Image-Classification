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
