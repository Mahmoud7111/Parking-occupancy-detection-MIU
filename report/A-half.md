# Parking Occupancy Detection from PKLot Crops

**Report draft — Dev A sections**

**Authors:** Omar Abass, Mahmoud Sayed  
**Draft date:** 15 December 2026

**Scope:** sections 1–4, 8, 11 and 12. Sections 5–7 (segmentation, features, classification), 9 (results discussion), 10 (error analysis) and 13 (limitations and conclusion) belong to Dev B or to both devs and are merged separately.

Every measured number below traces to `results/tables/`, a figure in `results/figures/`, or the dataset notes in `docs/`; the traceability table at the end lists the exact sources.

---

## 1. Problem and dataset

### 1.1 Problem

Each PKLot image comes with an annotated quadrilateral for every parking space. The task is to classify each annotated space as **occupied** or **empty**, then aggregate the per-space decisions into a free-space count for the image. This is a classification problem on already-localised spaces, not an object-detection problem: no code in this project finds parking spaces from pixels.

The project compares hand-crafted image features with classical classifiers under **cross-lot** evaluation: train on one parking lot and test on another. That protocol is the honest one, because a random row-level split would put near-duplicate crops from the same photo on both sides and inflate the scores.

### 1.2 Dataset

PKLot is a public parking-occupancy dataset: 12,416 labelled images at 1280×720 from three camera views of two Brazilian parking lots, captured in sunny, cloudy and rainy weather across many days; this mirror exposes those views as the `source` values `pucpr`, `ufpr04` and `ufpr05`. The annotations contain 719,528 parking-space labels, each with a quadrilateral and one of `occupied`, `not occupied` or `unknown`. The dataset is distributed under CC BY 4.0 and is cited as Almeida et al. (2015).

This project uses the `Voxel51/PKLot` mirror on Hugging Face, imported through FiftyOne. The mirror has two traps that matter for reproducibility:

- The `data_0` … `data_12` folders are **storage chunks of 1,000 images**, not lots and not days. The lot is the `source` field, the day is `date`, and the weather is `weather.label`. Grouping by folder path would silently mix lots.
- The mirror on disk holds more than the selected subset, because an earlier full-fetch attempt had already downloaded some shards. The extraction code therefore treats `samples.json` and `source`, not the folder names, as the source of truth.

### 1.3 The subset actually used

The full mirror is about 4.1 GB, and Hugging Face throttled anonymous downloads to roughly 0.24–0.8 MB/s regardless of the client. The course plan only needs 400–500 images per lot and the instructor approved a sample, so the default fetch takes a balanced subset instead of the full mirror. Nothing is synthesised: the labels and polygons are the original ones for the images actually held.

The FiftyOne dataset contains **4,197 images** (the 1,500 selected images plus shards left by the earlier fetch), **322,080 spot labels**, and **320,960 usable polygons**. Of the labels, 167,686 are empty, 129,193 occupied and 25,201 `unknown`; the `unknown` labels are dropped before training, never mapped to empty. The 1,120 `ufpr04` spaces that are labelled but carry an empty polygon cannot be cropped and are dropped as well.

The crop table used for every experiment is smaller than the dataset, because frames with too few trainable spots were skipped during sampling. Table 1 summarises it.

| Lot | Images in dataset | Frames used | Dates | Crops | Empty share |
|---|---:|---:|---:|---:|---:|
| `pucpr` | 2,670 | 450 | 34 | 44,979 | 76.3% |
| `ufpr04` | 500 | 450 | 28 | 12,583 | 53.1% |
| `ufpr05` | 1,027 | 450 | 33 | 17,972 | 66.9% |
| **Total** | **4,197** | **1,350** | **95** | **75,534** | **70.2%** |

*Sources: images per lot in `docs/03-dataset.md`; frames, dates, crops and empty share in `results/tables/split_summary.csv`; frames per lot in `results/tables/crops_full_frames.csv`.*

The class mix is the real one per lot, not artificially balanced. This matters when reading the results: an always-empty predictor would already score 76.3% accuracy on `pucpr`, 53.1% on `ufpr04` and 66.9% on `ufpr05`. Accuracy is therefore always compared with that majority-class baseline, and F1 on the occupied class is the headline metric.

---

## 2. Image acquisition and sampling

### 2.1 Source and selection

The data is fetched once with `scripts/fetch_pklot.py` into `data/huggingface/`, then imported into a local FiftyOne dataset named `PKLot`. `data.load()` reads only what is on disk and never triggers a download, so a notebook can never turn into a multi-hour fetch by accident.

`data.select_subset()` selects the balanced sample:

1. **500 images per lot**, for `pucpr`, `ufpr04` and `ufpr05`.
2. **45% sunny / 35% cloudy / 20% rainy**, capped by availability. `ufpr04` has only 285 rainy images in total, so rainy receives a floor rather than a proportional share.
3. **Round-robin over dates** inside each lot and weather: one image from the first day, one from the second, and so on before a second pass. This is deliberate. Taking the first 500 rows would return one lot on a few days and produce a model that only works on those days.
4. **`ufpr04` first**, because at that point it was the lot with no media at all.

The selected set is 1,500 images, balanced by construction at 225 sunny, 175 cloudy and 100 rainy per lot. The larger 4,197-image dataset on disk is a side effect of the interrupted full fetch, not a second selection.

### 2.2 Frame sampling for the crop table

The crop table does not use every image in the dataset. `data.select_frames()` takes **450 frames per lot**, applies the same 45/35/20 weather quota and date round-robin, and skips frames with fewer than 25 trainable spots. The minimum matters: some `pucpr` frames are almost entirely `unknown` (one sunny frame has 99 of 100 spaces unlabelled), so sampling by weather alone can return far fewer crops than expected.

The result is **1,350 frames** over 34 `pucpr` dates, 28 `ufpr04` dates and 33 `ufpr05` dates:

| Lot | Sunny | Cloudy | Rainy | Frames |
|---|---:|---:|---:|---:|
| `pucpr` | 202 | 158 | 90 | 450 |
| `ufpr04` | 215 | 151 | 84 | 450 |
| `ufpr05` | 202 | 158 | 90 | 450 |
| **Total** | **619** | **467** | **264** | **1,350** |

*Source: `results/tables/crops_full_frames.csv`.*

The selected media and `samples.json` are **not committed** (about 1.6 GB on disk), and the two 75,534-crop sets add roughly another 1.1 GB. Both are regenerable from the fetch script plus the notebooks. The selection manifest, `data/pklot_subset.json`, records which images were taken and why; it is regenerated deterministically.

### 2.3 Hand-off to the model half

The crop table is the contract between the two halves of the project. It has seven columns and one row per space:

`crop_path | lot | date | weather | label | image_id | spot_id`

`label` is `1` for occupied and `0` for not occupied; `image_id` is the source photo and is what makes a leak-free split possible. The full build is recorded in `docs/HANDOFF.md`: 75,534 rows, 450 frames per lot, with SHA-256 fingerprints so a different build can be detected.

---

## 3. Enhancement: CLAHE

Each crop is enhanced with **contrast-limited adaptive histogram equalisation (CLAHE)** before it is saved. The implementation works in the LAB colour space, applies CLAHE only to the **L (lightness) channel**, and converts back to BGR:

```python
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
lightness, a, b = cv2.split(lab)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
lightness = clahe.apply(lightness)
return cv2.cvtColor(cv2.merge([lightness, a, b]), cv2.COLOR_LAB2BGR)
```

The parameters are `clipLimit=2.0` and an `8×8` tile grid. CLAHE was chosen over global histogram equalisation because parking crops are dominated by a large uniform region (asphalt or a car roof). Global equalisation would stretch the whole crop from that one region and wash out local edges, while CLAHE works tile by tile and keeps the painted lines, wheel edges and shadows visible. Applying it to L only avoids shifting the colour balance, which matters for the HSV features.

Three details keep the ablation honest:

- CLAHE is applied **after** the perspective crop, not to the whole frame. Enhancing first would let light from neighbouring spaces leak into a crop.
- The enhancement lives in `src/preprocess.py`, not inside `crop_spot()`. That separation is what lets `build_crops(..., apply_enhance=False)` rebuild the *same* frame list as the unenhanced E5 copy.
- The enhanced and unenhanced tables have identical rows and order; only `crop_path` differs. Building them independently would confound the ablation with a different sample.

The enhancement is deterministic: the same crop always produces the same output, so no seed is involved.

E5 tests this choice directly. With the classifier configuration held fixed, the no-CLAHE crops scored a higher mean occupied-class F1 across R1–R4 (**+0.0400**), winning on R1–R3 and losing slightly on R4 (section 8.3). CLAHE remains a reasonable normalisation step, but it does not improve cross-lot SVM performance on this subset, and the report does not claim that it does.

---

## 4. Region of interest: spot extraction

### 4.1 From annotations to quadrilaterals

PKLot stores each space as four points in **normalised coordinates** (0–1). They are projected to pixels with the actual image width and height, not with an assumed 1280×720, so a differently sized image cannot shift the polygons.

The corner order in the source is not reliable: about **12% of the 320,960 usable quadrilaterals are clockwise** in image coordinates (39,026 of them), and warping a mirrored order produces a flipped crop. `order_points()` therefore normalises the winding:

1. Sort the four corners by their angle around the centroid. This gives a consistent ring even for strongly tilted spaces, where sorting by `x + y` crosses over.
2. Start at the corner closest to the top-left of the image (ties broken on `x`, so the choice is deterministic).
3. Enforce the order **top-left → top-right → bottom-right → bottom-left** with a cross-product check, reversing the ring when needed.

### 4.2 From quadrilaterals to 64×64 crops

`crop_spot()` computes a perspective transform from the annotated quad to a 64×64 destination and warps the image with `INTER_LINEAR`. Two choices are intentional:

- **No margin.** The quad is warped exactly as annotated, so painted lines and neighbouring cars are not mixed into the crop.
- **Stretch, not letterbox.** A parking bay is not square. The warp stretches it to 64×64, which keeps the whole bay in the crop and gives every feature extractor the same input size.

Crops are named `lot_image_s<spot_id>.png`, e.g. `pucpr_2012-10-29_16_03_23_s82.png`, and saved as 64×64 BGR PNGs. The filename encodes enough information to trace a crop back to its source frame and space without reading the CSV.

### 4.3 What is dropped

`build_crops()` drops two kinds of unusable data and counts them rather than guessing:

- **`unknown` labels** (25,201 in the dataset). They are not trainable and are not relabelled as empty.
- **Empty polygons** (1,120 `ufpr04` spaces labelled not-occupied but with `points: [[]]`). They cannot be cropped and are not treated as empty crops.

The resulting crop table has **75,534 rows: 53,030 empty and 22,504 occupied** (70.2% empty), plus a no-CLAHE twin with the same rows for E5. Per lot:

| Lot | Empty | Occupied | Occupied share |
|---|---:|---:|---:|
| `pucpr` | 34,331 | 10,648 | 23.7% |
| `ufpr04` | 6,683 | 5,900 | 46.9% |
| `ufpr05` | 12,016 | 5,956 | 33.1% |
| **Total** | **53,030** | **22,504** | **29.8%** |

*Source: `results/tables/crops_full_class_balance.csv`.*

By weather the table contains 34,281 sunny, 26,344 cloudy and 14,909 rainy crops (`results/tables/crops_full_weather_balance.csv`). This is a skewed but realistic mix, and it is one reason the per-weather breakdown in section 9 is worth reading.

---

## 8. Evaluation protocol

### 8.1 Splits

All splits group by **lot** or by **whole day**, never by row, and the split function raises if a source image would appear on both sides. Table 2 lists the five presets.

| Run | Train | Test | Train rows (images) | Test rows (images) | Test empty share |
|---|---|---|---:|---:|---:|
| R1 | `pucpr` | `ufpr04` | 44,979 (450) | 12,583 (450) | 53.1% |
| R2 | `pucpr` | `ufpr05` | 44,979 (450) | 17,972 (450) | 66.9% |
| R3 | `ufpr04` | `pucpr` | 12,583 (450) | 44,979 (450) | 76.3% |
| R4 | `ufpr05` | `pucpr` | 17,972 (450) | 44,979 (450) | 76.3% |
| R5 | `pucpr`, first 70% of days | `pucpr`, last 30% of days | 31,385 (314) | 13,594 (136) | 84.6% |

*Source: `results/tables/split_summary.csv`; presets in `src/data.py` (`RUNS`).*

R1–R4 are the **cross-lot** tests and carry the main claim: the model is trained on one lot and scored on a different one. R5 is the easier in-lot test, where the first 70% of `pucpr` dates train and the remaining 30% test. Whole days stay together in R5, and no image is split across the boundary. Its test days are also emptier than its training days (84.6% vs 72.8% empty), so R5 accuracy must be read against its own majority-class baseline rather than on its own.

### 8.2 Metrics

Each run reports two levels:

- **Per spot:** accuracy, precision, recall and F1 for the occupied class, plus the full confusion matrix. `report()` also writes the same metrics broken down per lot and per weather.
- **Per image:** the predicted free-space count is compared with the true count, and the mean absolute error (MAE) is reported. This is the metric that matches the intended use of the system: a wrong spot is a small error, but an off-by-30 count is not.

The evaluation code is `src/evaluate.py`. `report(y_true, y_pred, name, df=test_frame)` returns the metric dictionary, saves `results/figures/confusion_<name>.png`, and writes `results/tables/metrics_<name>.csv` plus `count_error_<name>.csv`. Passing the aligned test frame is what enables the per-lot, per-weather and count-error sections. Every evaluation number in the report is taken from these files, not retyped from a notebook output.

The occupied class is the positive class throughout. This is a deliberate choice: F1 on the occupied class punishes the failure that matters (calling an occupied spot free), and the majority-class baselines in section 1.3 show why plain accuracy would be misleading.

### 8.3 Scope of the measured results

The measured experiments are **E1–E6** on R1–R4, with E2 (LBP) and E3 (HOG) run on R1 only. R5 was measured for **E1, E4 and E6**; E2/E3 stay R1-only probes and E5's ablation stays on R1–R4. The remaining R5 cells are empty because those experiments were not run there, not because they were skipped silently.

- **R5 (in-lot):** E4 reaches **0.9983** F1, E6 **0.9962** and E1 **0.5316**, against R1–R4 means of 0.7832, 0.7814 and 0.5590. The feature-based models gain about **+0.215** F1 simply by testing on the same lot and camera they trained on, which is the clearest evidence that the cross-lot spread is a transfer problem rather than a fitting problem. E1's R5 accuracy (0.7350) is **below** the 84.6% always-empty baseline for its test days, while its occupied F1 stays at 0.5316.
- **E5 (CLAHE ablation):** with E4's `C`/`gamma` fixed per run, the no-CLAHE condition scored R1 **0.8671**, R2 **0.8507**, R3 **0.6395**, R4 **0.9356** against the paired CLAHE reference R1 **0.8529**, R2 **0.7568**, R3 **0.5832**, R4 **0.9398**. The CLAHE reference reproduces E4 exactly. Mean F1 change is **+0.0400**, and free-count MAE also improves on R1–R3, so CLAHE does not help here.
- **E6 (Random Forest):** R1 **0.7855**, R2 **0.9201**, R3 **0.6090**, R4 **0.8112** versus E4's 0.8529/0.7568/0.5832/0.9398; mean F1 change **−0.0017**. Random Forest wins R2 and R3 and loses R1 and R4. Its top mean importances are `hsv_value_std` (0.1012) and `gray_std` (0.0743).

Every cell traces to a saved table: R5 to `results/tables/r5_in_lot.csv`, E5 to `results/tables/e5_clahe_ablation.csv` and E6 to `results/tables/e6_random_forest_cross_lot.csv`. The full protocol and limitations are in [`docs/07-model-experiments.md`](../docs/07-model-experiments.md), and section 9 discusses the numbers.

---

## 11. Demo

### 11.1 What the demo does

Notebook 06 runs the full inference path on a complete frame:

1. Load a PKLot image and its parking-space polygons.
2. Project each polygon with the actual image size.
3. Perspective-warp the annotated quad to 64×64 and apply CLAHE.
4. Compute the 341-value feature vector (Dev B's `features()`).
5. Predict with the saved RBF-SVM artifact, `results/models/svm.joblib` (not committed; loaded, never retrained).
6. Draw **green** outlines for empty and **red** outlines for occupied, then write `Free: X / Total` in the top-left corner.

The demo is **not** a parking-space detector. The polygons come from the PKLot annotations, and the notebook states this on its first slide. The purpose is to show the classifier's decisions on a full frame, not to claim detection.

### 11.2 Examples

Three frames were processed, one per lot. The counts below are read from the rendered overlays:

| Lot | Frame | Free / Total | Figure |
|---|---|---|---|
| `pucpr` | `2012-09-21_14_45_32` | 32 / 100 | [`demo_pucpr_2012-09-21_14_45_32.png`](../results/figures/demo_pucpr_2012-09-21_14_45_32.png) |
| `ufpr04` | `2013-01-22_08_10_03` | 19 / 28 | [`demo_ufpr04_2013-01-22_08_10_03.png`](../results/figures/demo_ufpr04_2013-01-22_08_10_03.png) |
| `ufpr05` | `2013-03-11_06_40_00` | 27 / 40 | [`demo_ufpr05_2013-03-11_06_40_00.png`](../results/figures/demo_ufpr05_2013-03-11_06_40_00.png) |

The `ufpr04` frame is the cleanest of the three: the green outlines follow empty bays and the red ones follow parked cars in the left-hand row and the right-hand cluster. The `ufpr05` frame is a harder rainy scene, and several spots around the trees are visibly ambiguous.

### 11.3 What the demo does and does not show

The three overlays are qualitative. The saved model is the R1 artifact, trained on `pucpr`, so the `pucpr` example (Free: 32 / Total: 100) is **in-lot**: it shows the model on a lot it has already seen. The `ufpr04` and `ufpr05` examples are cross-lot, but each is a single demo frame, not a sample.

One pattern is worth reading in the `pucpr` frame. The model marks 68 of 100 spaces occupied, while only 23.7% of `pucpr` crops are occupied. A shaded, tree-lined frame can legitimately be busier than the lot average, so this is not proof of an error on this frame. It is, however, the direction the balanced class weights encourage: on an imbalanced lot the model leans towards "occupied", and shadow, wet asphalt and partial cars are exactly the patterns that make edge, LBP and HOG features ambiguous. The systematic measurement of that bias belongs to the cross-lot results in section 9, not to a single overlay.

---

## 12. Extension: deep-learning comparison (future work)

A deep-learning comparison — a small CNN on the same 64×64 crops, or a YOLO detector on the full frames using the annotated polygons as boxes — was considered but is **not part of this submission**. It has no code in `src/`, no notebook and no results table, so this report makes no claim about its accuracy.

The reasons are scope and fairness. The submission is deliberately a classical pipeline: hand-made features compute a 341-value vector and an RBF SVM classifies it, which is explainable and runs on CPU without a deep-learning stack. A CNN would need PyTorch, a separate training budget and a different tuning procedure, and comparing one untuned CNN with a tuned SVM would not be a fair test. A future version should train both under the same protocol and score the CNN with the existing `report()`, so its F1 and free-space MAE sit next to E1–E6 in the same table.

Until then, the honest statement is: **the classical pipeline is the result, and deep learning is future work.**

---

## Traceability

| Claim | Source |
|---|---|
| 12,416 labelled images, 719,528 space labels, lot sizes | [`docs/03-dataset.md`](../docs/03-dataset.md) |
| 4,197 images, 322,080 labels, 320,960 usable polygons, 25,201 `unknown` | [`docs/03-dataset.md`](../docs/03-dataset.md) |
| 75,534 rows, 450 frames per lot, per-lot empty share, R5 sizes | [`results/tables/split_summary.csv`](../results/tables/split_summary.csv) |
| Frames per lot and weather | [`results/tables/crops_full_frames.csv`](../results/tables/crops_full_frames.csv) |
| Class balance per lot | [`results/tables/crops_full_class_balance.csv`](../results/tables/crops_full_class_balance.csv) |
| Weather totals | [`results/tables/crops_full_weather_balance.csv`](../results/tables/crops_full_weather_balance.csv) |
| 1,120 dropped empty polygons, crop contract, hashes | [`docs/HANDOFF.md`](../docs/HANDOFF.md) |
| Split definitions, leak checks, R5 rule | [`src/data.py`](../src/data.py), [`docs/FLOW.md`](../docs/FLOW.md) |
| Measured experiments and deliberately empty cells | README results table, [`results/tables/error_analysis_metrics.csv`](../results/tables/error_analysis_metrics.csv) |
| E5 paired CLAHE / no-CLAHE results | [`results/tables/e5_clahe_ablation.csv`](../results/tables/e5_clahe_ablation.csv), [`results/figures/e5_clahe_ablation.png`](../results/figures/e5_clahe_ablation.png) |
| E6 Random Forest results and feature importance | [`results/tables/e6_random_forest_cross_lot.csv`](../results/tables/e6_random_forest_cross_lot.csv), [`results/tables/e6_feature_importance.csv`](../results/tables/e6_feature_importance.csv) |
| R5 in-lot results for E1/E4/E6 | [`results/tables/r5_in_lot.csv`](../results/tables/r5_in_lot.csv), `metrics_*R5*.csv` and `confusion_*R5*.png` |
| R1 model used by the demo | [`notebooks/04_svm_and_cross_lot.ipynb`](../notebooks/04_svm_and_cross_lot.ipynb) (`save_model`, R1 `pucpr` split) |
| Demo free/total counts | figure text in [`results/figures/`](../results/figures/) |

## Review checklist for Dev B

- [x] Section 1–4 numbers match `docs/` and `results/tables/`
- [x] Section 3's CLAHE statement matches the E5 table
- [x] Section 8 wording matches notebooks 04 and 05
- [x] Section 8.3 matches `e5_clahe_ablation.csv`, `e6_random_forest_cross_lot.csv` and `r5_in_lot.csv`
- [x] Demo section matches the three saved overlays
- [ ] Merge into the main report and renumber sections
