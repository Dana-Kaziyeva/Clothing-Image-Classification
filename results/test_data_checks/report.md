# Test data checks report (steps 6-8)

- Images inspected: 229

## Step 6 - File validation

| Metric | Value |
|---|---|
| Total files | 229 |
| Readable | 229 |
| Unreadable | 0 |
| Status ok / warning / error | 229 / 0 / 0 |
| Formats | JPEG: 229 |
| Modes | RGB: 229 |
| Width min / median / max | 1425 / 4000 / 4000 |
| Height min / median / max | 2252 / 2252 / 4000 |
| File size bytes min / median / max | 1366582 / 6428337 / 9596026 |
| Total file size (bytes) | 1398826620 |

Issue counts: none

Per-file issues CSV: `results/test_data_checks/validation_issues.csv`

## Step 7 - Duplicate check

- Exact duplicate groups: **0** (files in groups: 0)
- Near-duplicate candidate pairs: **0**
- Thresholds: {'phash_max': 8, 'ahash_max': 6, 'dhash_max': 6}
- Pairs compared: 26106
- Method: Exact duplicates: equal SHA-256 file digests. Near-duplicate candidates: 64-bit perceptual hashes (aHash, dHash, pHash); pair is flagged if exact duplicate, or pHash hamming distance <= phash_max, or (aHash <= ahash_max and dHash <= dhash_max).

Exact duplicate groups CSV: `results/test_data_checks/duplicate_groups.csv`

Near-duplicate candidates CSV: `results/test_data_checks/near_duplicate_candidates.csv`

### Closest pairs (top 10, evidence for near-duplicate check)

| Image A | Image B | Same folder | pHash | dHash | aHash | Exact |
|---|---|---|---|---|---|---|
| original_test_data/out_trou_upp/20261216_210306.jpg | original_test_data/skirt/20261216_205028.jpg | False | 16 | 22 | 23 | False |
| original_test_data/out_trou_upp/20261216_205801.jpg | original_test_data/trousers/20261216_213726.jpg | False | 16 | 28 | 19 | False |
| original_test_data/trou_upp/20261216_204729.jpg | original_test_data/upper_clothing/20261216_213201.jpg | False | 16 | 29 | 19 | False |
| original_test_data/out_skir_upp/20261216_213537.jpg | original_test_data/trou_out/20261216_203934.jpg | False | 16 | 30 | 28 | False |
| original_test_data/dress/20261216_211351.jpg | original_test_data/upper_clothing/20261216_214050.jpg | False | 16 | 31 | 24 | False |
| original_test_data/trou_out/20261216_213549.jpg | original_test_data/upper_clothing/20261216_213731.jpg | False | 18 | 17 | 33 | False |
| original_test_data/dre_trou_upp/20261216_213625.jpg | original_test_data/trousers/20261216_212206.jpg | False | 18 | 19 | 19 | False |
| original_test_data/trousers/20261216_205521.jpg | original_test_data/upper_clothing/20261216_212254.jpg | False | 18 | 20 | 23 | False |
| original_test_data/dress/20261216_210435.jpg | original_test_data/trousers/20261216_213855.jpg | False | 18 | 24 | 15 | False |
| original_test_data/upper_clothing/20261216_203816.jpg | original_test_data/upper_clothing/20261216_214429.jpg | True | 18 | 25 | 15 | False |

## Step 8 - Manifest and statistics

- Manifest: `data/test/manifests/test_manifest.csv` (229 rows)
- Statistics: `data/test/manifests/test_statistics.json`

### Class positives

| Label | Positive images | Negative images | Prevalence |
|---|---|---|---|
| dress | 35 | 194 | 0.1528 |
| trousers | 101 | 128 | 0.4410 |
| skirt | 29 | 200 | 0.1266 |
| outerwear | 66 | 163 | 0.2882 |
| upper_clothing | 122 | 107 | 0.5328 |

### Label cardinality (number of labels per image)

| Labels per image | Images |
|---|---|
| 1 | 143 |
| 2 | 55 |
| 3 | 25 |
| 4 | 5 |
| 5 | 1 |

- Positive label assignments total: 353
- Imbalance ratio (max/min positives): 4.207
- Mean labels per image: 1.5415
