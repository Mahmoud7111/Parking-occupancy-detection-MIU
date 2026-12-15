# Parking Occupancy Detection from PKLot Crops

**Course project report**

**Authors:** Omar Abass, Mahmoud Sayed  
**Date:** 15 December 2026

## Summary

Each annotated PKLot parking space is cropped from its quadrilateral to 64×64, enhanced with CLAHE, described by a 341-value feature vector, and classified by a tuned RBF SVM. The pipeline is evaluated cross-lot (R1–R4) and in-lot (R5), against a threshold baseline (E1), feature-set probes (E2/E3), a CLAHE ablation (E5) and a Random Forest alternative (E6). The main model scores 0.8529 / 0.7568 / 0.5832 / 0.9398 occupied-class F1 on R1–R4 and 0.9983 on R5; the gap between those regimes is the central result. Every measured number below traces to a CSV or figure in `results/` or to the dataset notes in `docs/`.

Sections 1–4 cover the data and crop pipeline, 5–7 the segmentation, features and classifiers, 8 the evaluation protocol, 9–10 the results and error analysis, and 11–13 the demo, future work and limitations.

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

## 5. Segmentation and morphology

### 5.1 What the stage is for

Segmentation operates **inside an already-cropped 64×64 spot**. It does not find parking spaces; the polygon comes from the PKLot annotation (section 4). Its only job is to turn the crop into a compact description of "is there one object sitting on the asphalt?" That description is the **blob area ratio** feature.

### 5.2 The pipeline

```python
gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (5, 5), 0)

edges = cv2.Canny(gray, 50, 150)
edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

count, _, stats, _ = cv2.connectedComponentsWithStats(edges)
largest = stats[1:, cv2.CC_STAT_AREA].max() if count > 1 else 0
blob_ratio = largest / edges.size
```

| Step | Choice | Reason |
|---|---|---|
| Gray conversion | BGR → gray | Edges are intensity changes; colour is handled separately by the HSV features |
| Blur | Gaussian 5×5 | Sensor noise and asphalt grain create spurious edges |
| Edges | Canny (50, 150) | Fixed thresholds for every lot, so no test-set tuning |
| Closing | 3×3 kernel | Joins short gaps in a car outline so one car becomes one region |
| Components | Largest connected region | A car is usually one compact region; asphalt is fragments or nothing |
| Summary | Largest area / 4,096 | Scale-free, one value per crop |

Closing is preferred over dilation: closing fills small holes without growing the outer boundary as much, so an empty spot does not inflate into a car-sized blob. The largest component is used rather than the total edge area because total edge area is already covered by edge density; the ratio adds "are those edges organised into one object?"

### 5.3 What it does and does not capture

The ratio is high for a car whose outline closes into one region, and low for flat asphalt. It is unreliable when something other than a car creates a large connected edge region inside the spot: painted lines meeting a kerb, a barrier rail, a tree, or a strong shadow boundary. Section 10 shows exactly those failures. The feature is therefore one input among 341, not a standalone detector.

---

## 6. Features

### 6.1 The vector

`features(crop_bgr)` returns a fixed-length **341-value float32** vector, one row per crop. `feature_matrix()` builds the whole matrix in crop-table order and enforces finite values and the expected shape; no row is silently dropped.

| Group | Count | What it measures | Why it is included |
|---|---:|---|---|
| Edge density | 1 | Fraction of Canny edge pixels, ignoring a 6 px border | Structure: a car has more internal edges than flat asphalt |
| Gray mean, gray std | 2 | Brightness and contrast | Uniformity: asphalt has low standard deviation |
| LBP histogram | 10 | Uniform LBP, `P=8`, `R=1`, 10 normalised bins | Local texture: car surfaces vs asphalt grain |
| HSV saturation mean/std, value std | 3 | Colour variation | Asphalt is low-saturation; car paint and glass vary |
| HOG | 324 | 9 orientations, 16×16 cells, 2×2 blocks | Shape and edge orientation: body lines, windows, wheels |
| Blob area ratio | 1 | Largest connected edge region / crop area | Compact-object cue from section 5 |
| **Total** | **341** | | |

Design choices that keep the comparison fair:

- Every feature is computed from the same 64×64 crop, in the same order, for every experiment. E5 is the only exception: it deliberately swaps the CLAHE crop for its raw twin.
- No feature uses the label, lot, weather or date, so the classifier cannot leak the answer through a feature.
- HOG is computed on the blurred gray crop; HSV on the BGR crop; LBP on the blurred gray. This is fixed in `src/features.py` and tested for length and finiteness.
- Features are **not** normalised per lot. Scaling is learned by the classifier pipeline on training rows only, so a held-out lot cannot influence the scaler.

### 6.2 Which feature family carries the signal

The R1 feature-set ablation holds the tuned RBF configuration fixed and changes only the columns passed to the classifier:

| Experiment | Features | Count | F1 (R1) |
|---|---|---:|---:|
| E2 | LBP only | 10 | 0.7210 |
| E3 | HOG only | 324 | 0.7881 |
| E4 | All features | 341 | 0.8529 |

*Source: `results/tables/r1_feature_sets.csv`.*

LBP alone is above the E1 baseline (0.6633) and shows that texture carries real signal. HOG alone is stronger, which fits the visual task: a car changes the gradient geometry of the crop more than it changes the local texture. Combining the families adds **+0.0648** F1 over HOG alone on R1. This is an R1-only probe, so it supports "the families are complementary on R1", not a cross-lot claim about each family.

### 6.3 What the Random Forest relies on

E6 exposes impurity-based importance for all 341 features. Averaged over the four run models, the highest mean importances are:

| Feature | Mean importance | Std across runs |
|---|---:|---:|
| `hsv_value_std` | 0.1012 | 0.0153 |
| `gray_std` | 0.0743 | 0.0051 |
| `hog_139` | 0.0308 | 0.0209 |
| `hog_229` | 0.0291 | 0.0191 |
| `blob_area_ratio` | 0.0270 | 0.0272 |

*Source: `results/tables/e6_feature_importance.csv`; figure `results/figures/e6_feature_importance.png`.*

The forest leans most on **contrast/variation** measures (`hsv_value_std`, `gray_std`), then on a few HOG bins and the blob ratio. No single HOG bin dominates; HOG's contribution is spread across many correlated columns. Impurity importance describes how the fitted trees use splits, not causation: a feature can rank high because it is a convenient proxy for lighting or lot, not because it causes occupancy.

---

## 7. Classification

### 7.1 E1: threshold baseline

E1 picks one edge-density threshold that maximises occupied-class F1 on the **training rows**, then applies it unchanged to the test lot. It is the floor for the whole project and a check that the evaluation pipeline works.

| Metric (R1) | E1 | Tuned RBF SVM (E4) |
|---|---:|---:|
| Accuracy | 0.5400 | 0.8433 |
| Precision (occupied) | 0.5050 | 0.7616 |
| Recall (occupied) | 0.9661 | 0.9692 |
| F1 (occupied) | 0.6633 | 0.8529 |

*Source: `results/tables/r1_model_comparison.csv`.*

E1 has high recall and low precision: it labels far too many empty spots as occupied. Its behaviour is not stable across lots, because the training lot's edge-density distribution sets the threshold. On R3 and R4 it produces a **lower error rate** than the SVM (24.9% and 22.9% vs 33.2% and 3.0%) yet a much lower F1 (0.4516 and 0.5335). That is not a contradiction: its errors there are mostly false positives, so accuracy looks tolerable while the occupied class is badly served. It is exactly why F1 is the headline and accuracy is always read against the majority-class baseline.

### 7.2 E4: the main model

The main classifier is a `StandardScaler` + RBF SVM pipeline with `class_weight="balanced"`. Hyperparameters are tuned with `GridSearchCV`, five-fold `GroupKFold` grouped by **date**, scoring occupied-class F1:

- `C ∈ {0.1, 1, 10, 100}`
- `gamma ∈ {"scale", 0.01, 0.001}`

Each run uses a deterministic, class-balanced sample of at most **15,000 training rows** (7,500 per class) from the training lot(s). The test lot keeps its natural class distribution. The scaler lives inside the pipeline, so it is fit inside each CV fold and never sees validation rows; the test lot is never passed to fitting or tuning.

R1 model comparison:

| Model | F1 (R1) |
|---|---:|
| E1 edge threshold | 0.6633 |
| RBF SVC (default) | 0.8170 |
| Linear SVC | 0.8481 |
| RBF SVC (tuned) | 0.8529 |

*Source: `results/tables/r1_model_comparison.csv`.*

The tuned RBF SVM beats the default by **+0.0359** and the linear SVM by **+0.0048** on R1. The small margin over the linear model is itself a result: most of the gain comes from the feature representation and scaling, not from a complex kernel.

Cross-lot results:

| Run | Train → Test | Accuracy | Precision | Recall | F1 |
|---|---|---|---:|---:|---:|---:|
| R1 | pucpr → ufpr04 | 0.8433 | 0.7616 | 0.9692 | 0.8529 |
| R2 | pucpr → ufpr05 | 0.7888 | 0.6120 | 0.9914 | 0.7568 |
| R3 | ufpr04 → pucpr | 0.6682 | 0.4150 | 0.9807 | 0.5832 |
| R4 | ufpr05 → pucpr | 0.9701 | 0.8972 | 0.9866 | 0.9398 |

*Source: `results/tables/svm_cross_lot.csv`.*

The spread is large (0.5832–0.9398), and it is the honest headline of the project. Direction matters: both UFPR lots transfer to PUCPR very differently (R4 near-perfect, R3 the weakest run), and PUCPR transfers to the two UFPR lots at 0.85 and 0.76. On R3 the accuracy (0.6682) is **below** the always-empty baseline for `pucpr` (0.763), even though F1 is 0.5832 because the model still finds occupied spots. That trade-off is visible in the confusion matrix: R3 makes 14,718 false positives but only 206 false negatives.

### 7.3 E5: does CLAHE help?

E5 pairs the CLAHE crops with their raw twins. For each run it reuses the `C` and `gamma` that E4 selected on the same training lot, refits both conditions on the same balanced sample, and asserts that the CLAHE reference reproduces E4's F1 exactly. Only the crop enhancement changes.

| Run | CLAHE F1 | No-CLAHE F1 | Δ F1 | CLAHE count MAE | No-CLAHE count MAE |
|---|---:|---:|---:|---:|---:|
| R1 | 0.8529 | 0.8671 | +0.0142 | 4.12 | 3.76 |
| R2 | 0.7568 | 0.8507 | +0.0939 | 8.38 | 4.60 |
| R3 | 0.5832 | 0.6395 | +0.0563 | 32.28 | 24.71 |
| R4 | 0.9398 | 0.9356 | −0.0042 | 2.74 | 2.85 |

*Source: `results/tables/e5_clahe_ablation.csv`.*

No-CLAHE is better on R1–R3 and marginally worse on R4; the mean change is **+0.0400** F1, and the free-space count error also improves on R1–R3. The honest conclusion is that **CLAHE does not help the cross-lot SVM on this subset**. It is a documented preprocessing option, not a demonstrated improvement.

### 7.4 E6: does a Random Forest beat the SVM?

E6 uses the same features and splits, `class_weight="balanced"`, `random_state=42`, and five-fold `GroupKFold` by date. The grid was reduced to four configurations to fit the project's CPU and memory budget: `n_estimators=100`, `max_depth ∈ {None, 20}`, `min_samples_split=2`, `min_samples_leaf ∈ {1, 2}`.

| Run | RF F1 | E4 SVM F1 | Δ F1 | RF grouped-CV F1 | RF count MAE | Best depth / leaf |
|---|---:|---:|---:|---:|---:|---|
| R1 | 0.7855 | 0.8529 | −0.0674 | 0.9958 | 6.94 | `None` / 1 |
| R2 | 0.9201 | 0.7568 | +0.1632 | 0.9958 | 2.18 | `None` / 1 |
| R3 | 0.6090 | 0.5832 | +0.0258 | 0.9906 | 27.34 | `None` / 1 |
| R4 | 0.8112 | 0.9398 | −0.1286 | 0.9905 | 10.42 | 20 / 2 |

*Source: `results/tables/e6_random_forest_cross_lot.csv`.*

The result is **mixed**, with a mean change of **−0.0017** F1: the forest wins R2 and R3, loses R1 and R4. Two details matter:

1. **Grouped-CV is near-perfect (≈0.99) while cross-lot F1 ranges from 0.61 to 0.92.** In-lot validation cannot tell you which model will transfer; selecting on grouped-CV alone would be misleading.
2. **Neither model family dominates.** The SVM is more stable on the two strongest runs; the forest is better where the boundary is more local (R2, R3). Model choice should depend on the target lot and on whether interpretability via importance is needed.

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

## 9. Results discussion

### 9.1 The table

Cells are occupied-class F1. Empty cells were not measured. E2/E3 were run on R1 only; E5's row is the no-CLAHE condition; the CLAHE reference reproduces E4 exactly. R5 is the in-lot check (later days of `pucpr`), measured for E1, E4 and E6 only; E2/E3 stay R1-only probes and E5's ablation stays on R1–R4.

| ID | R1 | R2 | R3 | R4 | R5 |
|---|---|---:|---:|---:|---:|
| E1 edge threshold | 0.6633 | 0.5878 | 0.4516 | 0.5335 | 0.5316 |
| E2 LBP SVM | 0.7210 | | | | |
| E3 HOG SVM | 0.7881 | | | | |
| E4 all-feature SVM | 0.8529 | 0.7568 | 0.5832 | 0.9398 | 0.9983 |
| E5 no-CLAHE SVM | 0.8671 | 0.8507 | 0.6395 | 0.9356 | |
| E6 Random Forest | 0.7855 | 0.9201 | 0.6090 | 0.8112 | 0.9962 |

*Sources: E1–E4 `svm_cross_lot.csv` and `r1_feature_sets.csv`; E5 `e5_clahe_ablation.csv`; E6 `e6_random_forest_cross_lot.csv`; R5 `r5_in_lot.csv`.*

Across R1–R4, the mean F1 is **0.5590** for E1, **0.7832** for E4, **0.8232** for E5 no-CLAHE and **0.7814** for E6. The feature-based models are clearly better than the one-threshold baseline, and the E4/E5/E6 family is within 0.04 mean F1 of each other even though their per-run winners differ.

The R5 column is the read that makes the cross-lot spread interpretable. On later days of the same lot E4 reaches **0.9983** and E6 **0.9962**, roughly **+0.215** above their R1–R4 means, so the models are not underfitting the representation; they lose accuracy when the camera, markings and lighting change. E1 does not benefit in the same way (0.5316 against a 0.5590 mean), which fits a single threshold that is set by edge-density distributions and does not learn lot-specific structure.

### 9.2 What the numbers say

1. **Features beat a hand-made threshold on every run.** E4 vs E1 is +0.1897 on R1, +0.1690 on R2, +0.1316 on R3 and +0.4062 on R4. The gap is smallest where the scene shift is smallest. E4's R3 score (0.5832) is below E1's R1 score (0.6633), which is exactly why the comparison has to be per run and not across runs.
2. **Cross-lot transfer is the real difficulty, not in-lot fitting.** E6's grouped-CV F1 is 0.990–0.996 on all four runs, while its cross-lot F1 ranges from 0.6090 to 0.9201 (table above). E4 shows the same pattern: its training-only grouped CV is near-perfect on R1 while the held-out F1 is 0.8529. R5 confirms it from the other side: same lot, later days, and E4 jumps to 0.9983. High validation scores are not evidence of transfer, and a near-ceiling in-lot score is not evidence of one either.
3. **Accuracy is a trap under class imbalance.** E4's R3 accuracy (0.6682) is below the always-empty baseline (0.763), while its occupied F1 is 0.5832; conversely E1 has lower error on R3/R4 but much lower F1. The report therefore ranks models by occupied F1 and reports count error, not by accuracy.
4. **CLAHE is not the win it looks like.** The paired ablation puts no-CLAHE ahead by 0.0400 mean F1. The preprocessing stays in the pipeline as a documented choice, but the report does not credit it with the model's performance.
5. **Random Forest is a credible alternative, not a replacement.** Its mean F1 is within 0.002 of E4, but the per-run pattern is opposite on two of four runs, and its feature importance is descriptive rather than causal.

### 9.3 Free-space count error

The product metric is the mean absolute error of the per-image free-space count. For E4 the count-error table is the E5 CLAHE reference, which uses the same training rows and E4's selected parameters and reproduces E4's F1 exactly:

| Run | E4 / CLAHE reference MAE | E5 no-CLAHE MAE | E6 RF MAE |
|---|---:|---:|---:|
| R1 | 4.12 | 3.76 | 6.94 |
| R2 | 8.38 | 4.60 | 2.18 |
| R3 | 32.28 | 24.71 | 27.34 |
| R4 | 2.74 | 2.85 | 10.42 |
| R5 (in-lot) | 0.04 | — | 0.10 |

*Sources: `e5_clahe_ablation.csv`, `e6_random_forest_cross_lot.csv`, `r5_in_lot.csv`. E5 was not run on R5, hence the dash.*

R4 is nearly solved (2.7 spots wrong per image), while R3 is the hard case (24–32 spots wrong). The rank order of the models on count error does **not** match their F1 rank order — E6 has the best R2 count error with a much higher F1 there, but the worst R4 count error despite a respectable F1. A single aggregate number would hide that. The R5 row makes the contrast sharper: on a same-lot test the count error drops to **0.04** spots for E4 and **0.10** for E6, against 2.7–32.3 in the cross-lot runs.

### 9.4 Per-lot and per-weather behaviour

Aggregated over the runs in which each lot is the test lot (`error_by_lot.csv`), E4's error rate is 18.1% on `pucpr`, 15.7% on `ufpr04` and 21.1% on `ufpr05`; E1's is 23.9%, 46.0% and 43.8%. The weather breakdown (`error_by_weather.csv`) shows E4's worst conditions are cloudy in R2 (24.2%) and R3 (39.1%), and its best are cloudy in R4 (2.2%) and rainy in R4 (3.7%). Weather alone does not explain the spread: the same condition can be easy in one lot and hard in another, which points to lot-specific geometry, camera angle and marking style rather than weather as the dominant factor. Rain is the smallest group in the crop table (14,909 crops), so its percentages are also the noisiest.

---

## 10. Error analysis

### 10.1 Protocol

Notebook 05 replays the E1 and E4 predictions, collects the wrong crops, samples a readable set, and a human reviews each one against its image and label. The reviewed set is **24 unique crops** (32 model/run error rows, because a crop can fail in more than one run or model), grouped into the four causes named in the plan:

| Cause | Unique crops | Error rows | FN | FP |
|---|---:|---:|---:|---:|
| Objects or vegetation covering the spot | 9 | 13 | 1 | 8 |
| Car partly inside the spot | 7 | 9 | 7 | 0 |
| Shadows or strong sunlight | 7 | 9 | 5 | 2 |
| Rain or wet asphalt reflection | 1 | 1 | 0 | 1 |
| **Total** | **24** | **32** | **13** | **11** |

*Source: `results/tables/error_review_summary.csv`; per-crop detail in `error_review.csv` and `error_examples.csv`. The FN/FP columns count crops, so a crop that fails in several runs still counts once; the error-row column counts every model/run failure.*

### 10.2 What the failures look like

- **Occlusion (9 crops).** Rails, kerbs, painted lines and vegetation cut across an empty spot and create organised edges. The SVM reads them as a car body; 8 of the 13 error rows here are false positives. Examples: a grass strip and kerb crossing a `pucpr` spot, a metal rail over a `ufpr04` spot, a bright barrier rail over a `ufpr05` spot.
- **Partial or neighbouring car (7 crops).** A car clipped by the crop boundary, or a neighbour's bonnet entering the bay, produces fewer edges than a full car. All 7 reviewed cases are false negatives. This is the failure mode that matters most for a guidance system: the spot is occupied but reported free.
- **Shadows and sunlight (7 crops).** Hard shadow boundaries and strong highlights add edges and change the value channel. The review is mixed (5 FN, 2 FP): a shadowed car can lose its outline, while a shadowed empty bay can gain one.
- **Rain and wet reflections (1 crop).** Wet asphalt reflects the sky and nearby cars, producing bright, high-contrast patches. The reviewed case is a false positive. The group is small because the crop table has fewer rainy frames, not because rain is easy.

### 10.3 Baseline vs SVM

The two models fail differently. E1 is a single threshold on edge density, so it has no way to distinguish an organised car outline from a rail or a painted line; its error rate is 46.0% on `ufpr04` (R1) and 43.8% on `ufpr05` (R2), driven mostly by false positives. E4 cuts those to 15.7% and 21.1%. On the reverse direction (R3/R4) E4 trades precision for recall: it makes many false positives on the empty-heavy `pucpr` test lot but almost no false negatives (206 FN on R3 against 14,718 FP). For a free-space product that ordering is defensible — a false "occupied" annoys a driver, a false "free" sends them to a taken spot — but it also explains the lower accuracy on R3.

### 10.4 Limits of this analysis

The review is a **small, purposive sample**, not a random sample of all errors, so the category shares are indicative. Labels themselves are occasionally debatable at 64×64, and a crop can show two causes at once. The analysis is strongest as a qualitative map of failure modes, not as a precise error budget.

---

## 11. Demo

### 11.1 What the demo does

Notebook 06 runs the full inference path on a complete frame:

1. Load a PKLot image and its parking-space polygons.
2. Project each polygon with the actual image size.
3. Perspective-warp the annotated quad to 64×64 and apply CLAHE.
4. Compute the 341-value feature vector (`features()`).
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

## 13. Limitations and conclusion

### 13.1 Limitations

- **Classical pipeline only.** Hand-made features plus SVM/Random Forest; the CNN/YOLO comparison is future work and makes no accuracy claim here.
- **Annotated polygons required.** The system classifies already-localised spots; it does not detect parking spaces from pixels.
- **Fixed scope.** Three camera views, daytime images, 450 frames per lot (75,534 crops). A different camera height, marking style or night scene is untested.
- **Cross-lot spread.** E4 ranges from 0.5832 to 0.9398 F1. R3 is below the always-empty accuracy baseline, so deployment on a new lot needs a labelled sample from that lot.
- **The in-lot result is not a deployment result.** R5's 0.9983 is measured on later days of a lot the model trained on, and its test days are 84.6% empty against 72.8% in training. It bounds what the representation can do, not what a new camera would score.
- **CLAHE is not a demonstrated improvement.** E5 puts no-CLAHE ahead by 0.0400 mean F1.
- **Random Forest is mixed.** Mean F1 is essentially tied with the SVM (−0.0017), but no family wins every run.
- **Incomplete matrix by design.** E2/E3 were probed on R1 only; E5 is reported on R1–R4; R5 covers E1, E4 and E6 and is the in-lot check, not a fifth cross-lot run.
- **Small error review.** 24 manually reviewed crops describe failure modes, not population error rates.

### 13.2 Conclusion

The project delivers a complete classical pipeline: PKLot acquisition and balanced sampling, CLAHE enhancement, perspective crop extraction, edge/morphology segmentation, a 341-value feature vector, a train-only threshold baseline, a tuned RBF SVM, a Random Forest alternative, cross-lot evaluation, a full-frame demo and a structured error analysis.

The main model is the tuned RBF SVM on all features. It beats the one-threshold baseline on every run (by +0.13 to +0.41 F1) and reaches 0.9398 F1 on R4, but transfers unevenly: 0.5832 on R3 is the honest worst case. The same model scores 0.9983 on later days of its own training lot, which separates representation quality from transfer loss: the features and classifier are strong, and the drop is caused by changing lot, camera and markings. The paired CLAHE ablation does not justify the enhancement on this subset, and the Random Forest is a comparable but not superior alternative. The free-space count error (2.7–32.3 spots per image cross-lot, 0.04 in-lot) shows the same pattern as F1 and is the number a deployment would have to improve first.

The next steps that would move the result most are: more lots and days, explicit shadow/wet-asphalt handling, a per-lot calibration sample before deployment, and a deep-learning comparison trained and scored under the same protocol so its F1 and count error sit next to E1–E6 in the same table.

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
| Segmentation steps and blob ratio definition | [`src/features.py`](../src/features.py), section 5 |
| 341-value vector, group counts, no NaNs | [`src/features.py`](../src/features.py), [`tests/test_features.py`](../tests/test_features.py) |
| Measured experiments and deliberately empty cells | README results table, [`results/tables/error_analysis_metrics.csv`](../results/tables/error_analysis_metrics.csv) |
| E1 vs SVM R1 comparison | [`results/tables/r1_model_comparison.csv`](../results/tables/r1_model_comparison.csv) |
| E2/E3/E4 R1 feature-set F1 | [`results/tables/r1_feature_sets.csv`](../results/tables/r1_feature_sets.csv) |
| E4 cross-lot F1, accuracy, precision, recall | [`results/tables/svm_cross_lot.csv`](../results/tables/svm_cross_lot.csv) |
| E5 paired CLAHE results and count MAE | [`results/tables/e5_clahe_ablation.csv`](../results/tables/e5_clahe_ablation.csv), [`results/figures/e5_clahe_ablation.png`](../results/figures/e5_clahe_ablation.png) |
| E6 Random Forest results, parameters and feature importance | [`results/tables/e6_random_forest_cross_lot.csv`](../results/tables/e6_random_forest_cross_lot.csv), [`results/tables/e6_feature_importance.csv`](../results/tables/e6_feature_importance.csv), [`results/figures/e6_feature_importance.png`](../results/figures/e6_feature_importance.png) |
| R5 in-lot results and count MAE | [`results/tables/r5_in_lot.csv`](../results/tables/r5_in_lot.csv), `metrics_*R5*.csv` and `confusion_*R5*.png` |
| Error rates by run, lot and weather | [`results/tables/error_analysis_metrics.csv`](../results/tables/error_analysis_metrics.csv), [`error_by_lot.csv`](../results/tables/error_by_lot.csv), [`error_by_weather.csv`](../results/tables/error_by_weather.csv) |
| Reviewed failure causes | [`results/tables/error_review.csv`](../results/tables/error_review.csv), [`error_review_summary.csv`](../results/tables/error_review_summary.csv) |
| R1 model used by the demo | [`notebooks/04_svm_and_cross_lot.ipynb`](../notebooks/04_svm_and_cross_lot.ipynb) (`save_model`, R1 `pucpr` split) |
| Demo free/total counts | figure text in [`results/figures/`](../results/figures/) |
