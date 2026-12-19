# Parking Occupancy Detection from PKLot Crops

**Course:** Image Processing  
**University:** Misr International University  
**Term:** Fall 2026  
**Authors:** Omar Abass – [student ID], Mahmoud Sayed – [student ID]  
**Date:** 15 December 2026

---

## 1. Introduction

Parking Guidance and Information (PGI) systems help drivers find free spaces, but sensor-based solutions require hardware and maintenance for every single spot. Computer vision is cheaper: one camera can monitor an entire lot. This project implements a complete classical image-processing pipeline that decides, from a still image of a parking lot, which annotated parking spaces are **empty** and which are **occupied**, and then counts the free spaces.

The task is classification on already-localised spaces, not object detection: each parking space is given as an annotated quadrilateral by the PKLot dataset, and the system classifies that quadrilateral. No code in this project finds parking spaces from pixels.

The project takes the classical route from first principles:

- An **empty spot** is mostly flat asphalt: few edges, uniform texture, low colour variation.
- A **car** adds many edges (body lines, windows, wheels), repeating texture, and colour.

The pipeline turns those differences into numbers (features), and a simple classifier draws the line between the two classes.

**Objectives:**

1. Acquire and sample the PKLot dataset in a balanced, reproducible way.
2. Preprocess each spot: enhancement, perspective crop, segmentation.
3. Extract meaningful hand-made features.
4. Train and compare classical classifiers under an honest evaluation protocol.
5. Evaluate per spot and per image, including the free-space count error.
6. Analyse failures and deploy the pipeline in a user-friendly application.

---

## 2. Technical Methodology

### 2.1 Dataset

The project uses **PKLot** (Almeida, Oliveira, Britto Jr., Silva Jr., Koerich, 2015), a public parking-occupancy dataset distributed under **CC BY 4.0**. It is imported from the `Voxel51/PKLot` mirror on Hugging Face through FiftyOne:

- https://huggingface.co/datasets/Voxel51/PKLot

### 2.2 Dataset Overview

PKLot contains **12,416 labelled images** at 1280×720 from three camera views of two Brazilian parking lots, captured in sunny, cloudy and rainy weather across many days. The mirror exposes the views as the `source` values `pucpr`, `ufpr04` and `ufpr05`. The annotations contain **719,528 parking-space labels**, each with a quadrilateral in normalised coordinates (0–1) and one of `occupied`, `not occupied` or `unknown`.

The full mirror is about 4.1 GB and Hugging Face throttles anonymous downloads, so the project uses a balanced subset instead of the full mirror. Nothing is synthesised: the labels and polygons are the original ones for the images actually held.

The imported FiftyOne dataset holds **4,197 images**, **322,080 spot labels** and **320,960 usable polygons**. Two kinds of unusable data are dropped and counted rather than guessed:

- **`unknown` labels** (25,201) — not trainable, never mapped to empty.
- **Empty polygons** (1,120 `ufpr04` spots labelled not-occupied with no geometry) — cannot be cropped.

The crop table used for every experiment is built from **450 frames per lot**, with frames that have fewer than 25 trainable spots skipped:

| Lot | Images in dataset | Frames used | Dates | Crops | Empty share |
|---|---:|---:|---:|---:|---:|
| `pucpr` | 2,670 | 450 | 34 | 44,979 | 76.3% |
| `ufpr04` | 500 | 450 | 28 | 12,583 | 53.1% |
| `ufpr05` | 1,027 | 450 | 33 | 17,972 | 66.9% |
| **Total** | **4,197** | **1,350** | **95** | **75,534** | **70.2%** |

The class mix is the real one per lot, not artificially balanced: **53,030 empty** and **22,504 occupied** crops. This matters when reading results — an always-empty predictor already scores 76.3% accuracy on `pucpr`, 53.1% on `ufpr04` and 66.9% on `ufpr05`. Accuracy is therefore always compared with that majority-class baseline, and **F1 on the occupied class is the headline metric**.

### 2.3 Pipeline Diagram

```
Full image + spot polygons
  -> enhance (CLAHE)
  -> crop each spot (perspective warp, 64x64)
  -> segmentation inside the crop (Canny + morphology + connected components)
  -> features (edge density, intensity stats, LBP, HSV, HOG, blob ratio)
  -> classifier (threshold baseline, then SVM / Random Forest)
  -> label per spot -> coloured overlay + free-spot count
```

The implementation follows this order because each stage depends on the previous one: a feature cannot be computed before the crop exists, and a crop cannot be built before the image and its polygons are loaded.

### 2.4 Implementation Details

#### 2.4.1 Image Acquisition & Loading

The data is fetched once with `scripts/fetch_pklot.py` into `data/huggingface/`, then imported into a local FiftyOne dataset named `PKLot`. `data.load()` reads only what is on disk and never triggers a download, so a notebook cannot accidentally become a multi-hour fetch.

The balanced sample is selected by `data.select_subset()`:

1. **500 images per lot** for `pucpr`, `ufpr04` and `ufpr05`.
2. **45% sunny / 35% cloudy / 20% rainy**, capped by availability (`ufpr04` has only 285 rainy images in total).
3. **Round-robin over dates** inside each lot and weather, so no lot is represented by a few days only.
4. **`ufpr04` first**, because it was the lot with no media at that point.

The selected set is **1,500 images**, balanced by construction at 225 sunny, 175 cloudy and 100 rainy per lot. The larger 4,197-image dataset on disk is a side effect of an interrupted full fetch, not a second selection.

For the crop table, `data.select_frames()` takes **450 frames per lot**, applies the same weather quota and date round-robin, and skips frames with fewer than 25 trainable spots.

#### 2.4.2 Colour Space Conversion (LAB and HSV)

Two colour spaces are used for two different purposes:

- **LAB** for enhancement. The image is converted from BGR to LAB, and CLAHE is applied only to the **L (lightness)** channel, then converted back. This improves lighting contrast without shifting colour.
- **HSV** for description. Hue, saturation and value separate colour information from intensity, which is exactly what the colour features need.

HSV components:

1. **Hue** — dominant colour (0–360° circular scale).
2. **Saturation** — colour purity / intensity.
3. **Value** — brightness.

#### 2.4.3 Image Enhancement (CLAHE)

Each crop is enhanced with **Contrast-Limited Adaptive Histogram Equalization (CLAHE)** before it is saved:

```python
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
lightness, a, b = cv2.split(lab)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
lightness = clahe.apply(lightness)
return cv2.cvtColor(cv2.merge([lightness, a, b]), cv2.COLOR_LAB2BGR)
```

CLAHE was chosen over global histogram equalisation because parking crops are dominated by a large uniform region (asphalt or a car roof). Global equalisation would stretch the whole crop from that one region and wash out local edges, while CLAHE works tile by tile and keeps painted lines, wheel edges and shadows visible. Applying it to L only avoids shifting the colour balance, which matters for the HSV features.

Three details keep the ablation honest:

- CLAHE is applied **after** the perspective crop, not to the whole frame, so light from neighbouring spaces cannot leak into a crop.
- The enhancement lives in `src/preprocess.py`, not inside `crop_spot()`, so the unenhanced E5 copy can be rebuilt from the same frame list.
- The enhanced and unenhanced tables have identical rows and order; only `crop_path` differs.

The enhancement is deterministic: the same crop always produces the same output.

#### 2.4.4 Region of Interest Extraction (Perspective Crop)

PKLot stores each space as four points in normalised coordinates. They are projected to pixels with the actual image width and height, not with an assumed 1280×720.

The corner order in the source is not reliable: about **12% of the 320,960 usable quadrilaterals are clockwise** in image coordinates, and warping a mirrored order produces a flipped crop. `order_points()` normalises the winding by sorting the corners by angle around the centroid, starting at the top-left-most corner, and enforcing **top-left → top-right → bottom-right → bottom-left** with a cross-product check.

`crop_spot()` then computes a perspective transform from the annotated quad to a **64×64** destination and warps the image with `INTER_LINEAR`:

```python
src = np.array(order_points(pts), dtype="float32")
dst = np.array([[0, 0], [size-1, 0], [size-1, size-1], [0, size-1]], dtype="float32")
M = cv2.getPerspectiveTransform(src, dst)
return cv2.warpPerspective(img, M, (size, size), flags=cv2.INTER_LINEAR)
```

Two choices are intentional: **no margin** (the quad is warped exactly as annotated, so neighbouring cars are not mixed in) and **stretch, not letterbox** (a parking bay is not square; the warp stretches it to 64×64 and gives every feature extractor the same input size).

#### 2.4.5 Image Segmentation (Canny + Morphology + Connected Components)

Segmentation operates **inside an already-cropped 64×64 spot**. It does not find parking spaces; its only job is to turn the crop into a compact description of "is there one object sitting on the asphalt?"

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
| Gray conversion | BGR → gray | Edges are intensity changes; colour is handled separately by HSV |
| Blur | Gaussian 5×5 | Sensor noise and asphalt grain create spurious edges |
| Edges | Canny (50, 150) | Fixed thresholds for every lot, so no test-set tuning |
| Closing | 3×3 kernel | Joins short gaps in a car outline so one car becomes one region |
| Components | Largest connected region | A car is usually one compact region; asphalt is fragments or nothing |
| Summary | Largest area / 4,096 | Scale-free, one value per crop |

Closing is preferred over dilation because it fills small holes without growing the outer boundary as much. The largest component is used rather than the total edge area because total edge area is already covered by edge density; the ratio adds "are those edges organised into one object?"

The ratio is high for a car whose outline closes into one region, and low for flat asphalt. It is unreliable when something other than a car creates a large connected edge region (painted lines, kerbs, rails, trees, strong shadows), so it is one input among 341, not a standalone detector.

#### 2.4.6 Image Description & Feature Extraction

`features(crop_bgr)` returns a fixed-length **341-value float32** vector, one row per crop. `feature_matrix()` builds the whole matrix in crop-table order and enforces finite values and the expected shape.

| Group | Count | What it measures | Why it is included |
|---|---:|---|---|
| Edge density | 1 | Fraction of Canny edge pixels, ignoring a 6 px border | Structure: a car has more internal edges than flat asphalt |
| Gray mean, gray std | 2 | Brightness and contrast | Uniformity: asphalt has low standard deviation |
| LBP histogram | 10 | Uniform LBP, `P=8`, `R=1`, 10 normalised bins | Local texture: car surfaces vs asphalt grain |
| HSV saturation mean/std, value std | 3 | Colour variation | Asphalt is low-saturation; car paint and glass vary |
| HOG | 324 | 9 orientations, 16×16 cells, 2×2 blocks | Shape and edge orientation: body lines, windows, wheels |
| Blob area ratio | 1 | Largest connected edge region / crop area | Compact-object cue from segmentation |
| **Total** | **341** | | |

Design choices that keep the comparison fair:

- Every feature is computed from the same 64×64 crop, in the same order, for every experiment. E5 is the only exception: it deliberately swaps the CLAHE crop for its raw twin.
- No feature uses the label, lot, weather or date, so the classifier cannot leak the answer through a feature.
- Features are not normalised per lot. Scaling is learned by the classifier pipeline on training rows only.

#### 2.4.7 Data Preparation and Preprocessing

**Feature scaling.** Features are standardised with `StandardScaler`. The scaler lives inside the classifier pipeline, so it is fit inside each cross-validation fold and never sees validation or test rows.

**Label encoding.** The crop table already stores `label` as `1` (occupied) and `0` (not occupied), with `unknown` removed, so no separate categorical encoding is needed.

**Splits.** Splits are made **by lot or by whole day, never randomly by row**. Consecutive frames are almost identical, so a random split would put near-duplicate crops from the same photo on both sides and inflate the scores. The split function raises if a source image would appear on both sides. The presets are:

| Run | Train | Test | Test rows (images) | Test empty share |
|---|---|---|---:|---:|
| R1 | `pucpr` | `ufpr04` | 12,583 (450) | 53.1% |
| R2 | `pucpr` | `ufpr05` | 17,972 (450) | 66.9% |
| R3 | `ufpr04` | `pucpr` | 44,979 (450) | 76.3% |
| R4 | `ufpr05` | `pucpr` | 44,979 (450) | 76.3% |
| R5 | `pucpr`, first 70% of days | `pucpr`, last 30% of days | 13,594 (136) | 84.6% |

R1–R4 are **cross-lot** tests: the model is trained on one lot and scored on a different one. That is the honest protocol. R5 is an easier **in-lot** test, where whole days stay together and no image is split across the boundary.

**Class imbalance.** Each run trains on a deterministic, class-balanced sample of at most **15,000 rows** (7,500 per class) from the training lot. The test lot keeps its natural distribution. This keeps the RBF SVM fast and prevents the empty majority from dominating the fit.

#### 2.4.8 Object Recognition & Classification

Six experiments are reported. Each is a combination of feature set, classifier and enhancement condition:

| ID | Features | Classifier | CLAHE | Runs |
|---|---|---|---|---|
| **E1** | Edge density only | Single threshold | Yes | R1–R5 |
| **E2** | LBP only | SVM | Yes | R1 only |
| **E3** | HOG only | SVM | Yes | R1 only |
| **E4** | All 341 | **RBF SVM** | Yes | R1–R5 |
| **E5** | All 341 | RBF SVM | **No** | R1–R4 |
| **E6** | All 341 | **Random Forest** | Yes | R1–R5 |

**E1 — threshold baseline.** E1 picks one edge-density threshold that maximises occupied-class F1 on the **training rows**, then applies it unchanged to the test lot. It is the floor for the whole project and a check that the evaluation pipeline works.

**E4 — the main model.** The main classifier is a `StandardScaler` + RBF SVM pipeline with `class_weight="balanced"`. Hyperparameters are tuned with `GridSearchCV`, five-fold `GroupKFold` grouped by **date**, scoring occupied-class F1:

- `C ∈ {0.1, 1, 10, 100}`
- `gamma ∈ {"scale", 0.01, 0.001}`

**E5 — CLAHE ablation.** E5 pairs the CLAHE crops with their raw twins. For each run it reuses the `C` and `gamma` that E4 selected on the same training lot, refits both conditions on the same balanced sample, and asserts that the CLAHE reference reproduces E4's F1 exactly.

**E6 — Random Forest.** E6 uses the same features and splits, `class_weight="balanced"`, `random_state=42`, and five-fold `GroupKFold` by date. The grid was reduced to four configurations to fit the CPU and memory budget: `n_estimators=100`, `max_depth ∈ {None, 20}`, `min_samples_split=2`, `min_samples_leaf ∈ {1, 2}`.

**R1 model comparison:**

| Model | F1 (R1) |
|---|---:|
| E1 edge threshold | 0.6633 |
| RBF SVC (default) | 0.8170 |
| Linear SVC | 0.8481 |
| RBF SVC (tuned) | 0.8529 |

The tuned RBF SVM beats the default by **+0.0359** and the linear SVM by **+0.0048** on R1. The small margin over the linear model is itself a result: most of the gain comes from the feature representation and scaling, not from a complex kernel.

### 2.5 Evaluation Protocol and Metrics

Each run reports two levels:

- **Per spot:** accuracy, precision, recall and F1 for the occupied class, plus the full confusion matrix, broken down per lot and per weather.
- **Per image:** the predicted free-space count is compared with the true count, and the mean absolute error (MAE) is reported. This matches the intended use of the system: a wrong spot is a small error, but an off-by-30 count is not.

The occupied class is the positive class throughout. F1 on the occupied class punishes the failure that matters (calling an occupied spot free), and the majority-class baselines show why plain accuracy would be misleading.

The evaluation code is `src/evaluate.py`. `report(y_true, y_pred, name, df=test_frame)` returns the metric dictionary, saves the confusion figure, and writes the metric and count-error tables under `results/`.

### 2.6 Results and Discussion

Cells are occupied-class F1. Empty cells were not measured.

| ID | R1 | R2 | R3 | R4 | R5 | R1–R4 mean |
|---|---:|---:|---:|---:|---:|---:|
| E1 edge threshold | 0.6633 | 0.5878 | 0.4516 | 0.5335 | 0.5316 | 0.5590 |
| E2 LBP SVM | 0.7210 | | | | | — |
| E3 HOG SVM | 0.7881 | | | | | — |
| **E4 all-feature SVM** | **0.8529** | **0.7568** | **0.5832** | **0.9398** | **0.9983** | **0.7832** |
| E5 no-CLAHE SVM | 0.8671 | 0.8507 | 0.6395 | 0.9356 | — | 0.8232 |
| E6 Random Forest | 0.7855 | 0.9201 | 0.6090 | 0.8112 | 0.9962 | 0.7814 |

**E4 cross-lot detail:**

| Run | Train → Test | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| R1 | `pucpr` → `ufpr04` | 0.8433 | 0.7616 | 0.9692 | 0.8529 |
| R2 | `pucpr` → `ufpr05` | 0.7888 | 0.6120 | 0.9914 | 0.7568 |
| R3 | `ufpr04` → `pucpr` | 0.6682 | 0.4150 | 0.9807 | 0.5832 |
| R4 | `ufpr05` → `pucpr` | 0.9701 | 0.8972 | 0.9866 | 0.9398 |

**What the numbers say:**

1. **Features beat a hand-made threshold on every run.** E4 vs E1 is +0.1897 on R1, +0.1690 on R2, +0.1316 on R3 and +0.4062 on R4.
2. **Cross-lot transfer is the real difficulty, not in-lot fitting.** E6's grouped-CV F1 is 0.990–0.996 on all four runs, while its cross-lot F1 ranges from 0.6090 to 0.9201. R5 confirms it from the other side: on later days of the same lot, E4 jumps to **0.9983** and E6 to **0.9962**, about **+0.215** above their R1–R4 means. The features and classifier are strong; the loss comes from changing lot, camera and markings.
3. **Accuracy is a trap under class imbalance.** E4's R3 accuracy (0.6682) is below the always-empty baseline (0.763), while its occupied F1 is 0.5832. Conversely E1 has a lower error rate on R3/R4 but a much lower F1. The report therefore ranks models by occupied F1 and reports count error, not by accuracy.
4. **CLAHE is not the win it looks like.** The paired ablation puts no-CLAHE ahead by **0.0400** mean F1. The preprocessing stays in the pipeline as a documented choice, but the report does not credit it with the model's performance.
5. **Random Forest is a credible alternative, not a replacement.** Its mean F1 is within 0.002 of E4, but the per-run pattern is opposite on two of four runs, and its feature importance is descriptive rather than causal.

**Free-space count error (mean absolute error per image):**

| Run | E4 / CLAHE reference | E5 no-CLAHE | E6 Random Forest |
|---|---:|---:|---:|
| R1 | 4.12 | 3.76 | 6.94 |
| R2 | 8.38 | 4.60 | 2.18 |
| R3 | 32.28 | 24.71 | 27.34 |
| R4 | 2.74 | 2.85 | 10.42 |
| R5 | 0.04 | — | 0.10 |

R4 is nearly solved (2.7 spots wrong per image), while R3 is the hard case (24–32 spots wrong). The rank order of the models on count error does not match their F1 rank order, which is why both are reported.

### 2.7 Confusion Matrix Visualization & Implementation

The confusion matrix is generated by `src/evaluate.py` and saved as a figure for every measured run. It makes the precision/recall trade-off visible directly.

**E4, R1 (`pucpr → ufpr04`):** TN 4,893 · FP 1,790 · FN 182 · TP 5,718.

**E4, R3 (`ufpr04 → pucpr`):** TN 19,613 · FP 14,718 · FN 206 · TP 10,442. This is the run that trades precision for recall: many false positives on the empty-heavy `pucpr` test lot, but almost no false negatives.

![Confusion matrix — E4 R1](../results/figures/confusion_R1_tuned_RBF_SVM.png)

![Confusion matrix — E4 R3](../results/figures/confusion_R3_tuned_RBF_SVM.png)

![Confusion matrix — E4 R5 in-lot](../results/figures/confusion_E4_R5_in-lot_RBF_SVM.png)

### 2.8 Error Analysis

Notebook 05 replays the E1 and E4 predictions, collects the wrong crops, samples a readable set, and a human reviews each one against its image and label. The reviewed set is **24 unique crops** (32 model/run error rows), grouped into four causes:

| Cause | Unique crops | Error rows | FN | FP |
|---|---:|---:|---:|---:|
| Objects or vegetation covering the spot | 9 | 13 | 1 | 8 |
| Car partly inside the spot | 7 | 9 | 7 | 0 |
| Shadows or strong sunlight | 7 | 9 | 5 | 2 |
| Rain or wet asphalt reflection | 1 | 1 | 0 | 1 |
| **Total** | **24** | **32** | **13** | **11** |

- **Occlusion (9 crops).** Rails, kerbs, painted lines and vegetation cut across an empty spot and create organised edges. The SVM reads them as a car body; 8 of the 13 error rows here are false positives.
- **Partial or neighbouring car (7 crops).** A car clipped by the crop boundary, or a neighbour's bonnet entering the bay, produces fewer edges than a full car. All 7 reviewed cases are false negatives — the failure that matters most for a guidance system.
- **Shadows and sunlight (7 crops).** Hard shadow boundaries and strong highlights add edges and change the value channel. The review is mixed (5 FN, 2 FP).
- **Rain and wet reflections (1 crop).** Wet asphalt reflects the sky and nearby cars, producing bright, high-contrast patches. The reviewed case is a false positive.

![Error examples](../results/figures/error_examples.png)

![Error causes](../results/figures/error_causes.png)

The review is a small, purposive sample, not a random sample of all errors, so the category shares are indicative. It is strongest as a qualitative map of failure modes.

---

## 3. Web Application Deployment

The trained pipeline is exposed through a **Streamlit** web application. It reuses the same inference functions as the notebook demo (`src/demo.py`): load an image and its polygons, project each polygon, warp the crop, apply CLAHE, compute the 341-value feature vector, predict with the saved SVM, and draw the result.

- **Live application:** https://parking-occupancy-detectionn.streamlit.app/
- **Source code (GitHub):** https://github.com/omar-abass/Parking-occupancy-detection

The application has the following sections.

### 3.1 Home Section

The landing section introduces the project: the sensors-versus-computer-vision problem, the classical pipeline, and the headline measured results (E4 reaches 0.9398 F1 on R4 and 0.9983 on the in-lot R5 check). It gives a one-click path to the interactive prediction section.

![Home section — screenshot placeholder](images/home.png)

### 3.2 Visit & Project Sections

These sections present the project itself:

- **Pipeline** — the six stages, from acquisition to the coloured overlay.
- **Experiments & results** — the E1–E6 × R1–R5 table, confusion matrices, the CLAHE ablation and the Random Forest feature importance.
- **Error analysis** — the reviewed failure causes with example crops.
- **About** — the two developers, the course, the limitations and the future-work note (the CNN/YOLO comparison is not part of this submission).

![Project section — screenshot placeholder](images/project.png)

### 3.3 Prediction Section (Try it yourself!)

The interactive section lets a visitor choose a sample test image from one of the three lots (or upload one with spot polygons), runs the full pipeline, and shows:

- the **coloured overlay** — green for empty, red for occupied;
- the **free-space count** — "Free: X / Total";
- the **error against the ground-truth count** for the sample images.

The demo is an overlay on the PKLot annotations; it is **not** a parking-space detector. The polygons come from the dataset, and the application states this explicitly.

The three reference frames processed by the project, one per lot:

![Try it yourself — pucpr](../results/figures/demo_pucpr_2012-09-21_14_45_32.png)

![Try it yourself — ufpr04](../results/figures/demo_ufpr04_2013-01-22_08_10_03.png)

![Try it yourself — ufpr05](../results/figures/demo_ufpr05_2013-03-11_06_40_00.png)

**Prediction section — screenshot placeholder:**

![Prediction section — screenshot placeholder](images/prediction.png)

> Note: the saved model (`results/models/svm.joblib`) is not committed to the repository because model artefacts are regenerable; the application loads it locally at runtime. The `pucpr` example is in-lot (the reference model is the R1 artefact trained on `pucpr`), while the `ufpr04` and `ufpr05` examples are cross-lot single frames.

---

## 4. Limitations and Conclusion

### 4.1 Limitations

- **Classical pipeline only.** Hand-made features plus SVM / Random Forest; the CNN/YOLO comparison is future work and makes no accuracy claim here.
- **Annotated polygons required.** The system classifies already-localised spots; it does not detect parking spaces from pixels.
- **Fixed scope.** Three camera views, daytime images, 450 frames per lot (75,534 crops). A different camera height, marking style or night scene is untested.
- **Cross-lot spread.** E4 ranges from 0.5832 to 0.9398 F1. R3 is below the always-empty accuracy baseline, so deployment on a new lot needs a labelled sample from that lot.
- **The in-lot result is not a deployment result.** R5's 0.9983 is measured on later days of a lot the model trained on, and its test days are 84.6% empty against 72.8% in training.
- **CLAHE is not a demonstrated improvement.** E5 puts no-CLAHE ahead by 0.0400 mean F1.
- **Random Forest is mixed.** Mean F1 is essentially tied with the SVM (−0.0017), but no family wins every run.
- **Small error review.** 24 manually reviewed crops describe failure modes, not population error rates.

### 4.2 Conclusion

The project delivers a complete classical pipeline: PKLot acquisition and balanced sampling, CLAHE enhancement, perspective crop extraction, edge/morphology segmentation, a 341-value feature vector, a train-only threshold baseline, a tuned RBF SVM, a Random Forest alternative, cross-lot evaluation, a full-frame demo and a structured error analysis.

The main model is the tuned RBF SVM on all features. It beats the one-threshold baseline on every run (by +0.13 to +0.41 F1) and reaches 0.9398 F1 on R4, but transfers unevenly: 0.5832 on R3 is the honest worst case. The same model scores 0.9983 on later days of its own training lot, which separates representation quality from transfer loss: the features and classifier are strong, and the drop is caused by changing lot, camera and markings. The paired CLAHE ablation does not justify the enhancement on this subset, and the Random Forest is a comparable but not superior alternative. The free-space count error (2.7–32.3 spots per image cross-lot, 0.04 in-lot) shows the same pattern as F1 and is the number a deployment would have to improve first.

---

## References

1. Almeida, P. R. L., Oliveira, L. S., Britto Jr., A. S., Silva Jr., E. J., Koerich, A. L. (2015). *PKLot: A robust dataset for parking lot classification.* Expert Systems with Applications.
2. PKLot mirror on Hugging Face: https://huggingface.co/datasets/Voxel51/PKLot
3. FiftyOne documentation: https://docs.voxel51.com/
4. OpenCV documentation: https://docs.opencv.org/
5. scikit-learn documentation: https://scikit-learn.org/
6. Project repository (GitHub): https://github.com/omar-abass/Parking-occupancy-detection
7. Live web application: https://parking-occupancy-detectionn.streamlit.app/
