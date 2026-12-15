# Parking Occupancy Detection from PKLot Crops

**Report draft — Dev B sections**

**Authors:** Omar Abass, Mahmoud Sayed  
**Draft date:** 15 December 2026  
**Scope:** sections 5–7, 10 and the B-half of sections 9 and 13. Sections 1–4, 8, 11 and 12 are in [`A-half.md`](A-half.md).

Every measured number below traces to a CSV in `results/tables/`, a figure in `results/figures/`, or the code in `src/`. The traceability table at the end lists the exact sources.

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
| Segmentation steps and blob ratio definition | [`src/features.py`](../src/features.py), section 5 |
| 341-value vector, group counts, no NaNs | [`src/features.py`](../src/features.py), [`tests/test_features.py`](../tests/test_features.py) |
| E2/E3/E4 R1 feature-set F1 | [`results/tables/r1_feature_sets.csv`](../results/tables/r1_feature_sets.csv) |
| E6 feature importance | [`results/tables/e6_feature_importance.csv`](../results/tables/e6_feature_importance.csv), [`results/figures/e6_feature_importance.png`](../results/figures/e6_feature_importance.png) |
| E1 vs SVM R1 comparison | [`results/tables/r1_model_comparison.csv`](../results/tables/r1_model_comparison.csv) |
| E4 cross-lot F1, accuracy, precision, recall | [`results/tables/svm_cross_lot.csv`](../results/tables/svm_cross_lot.csv) |
| E5 paired CLAHE results and count MAE | [`results/tables/e5_clahe_ablation.csv`](../results/tables/e5_clahe_ablation.csv), [`results/figures/e5_clahe_ablation.png`](../results/figures/e5_clahe_ablation.png) |
| E6 Random Forest results and parameters | [`results/tables/e6_random_forest_cross_lot.csv`](../results/tables/e6_random_forest_cross_lot.csv) |
| R5 in-lot results and count MAE | [`results/tables/r5_in_lot.csv`](../results/tables/r5_in_lot.csv) |
| Error rates by run, lot and weather | [`results/tables/error_analysis_metrics.csv`](../results/tables/error_analysis_metrics.csv), [`error_by_lot.csv`](../results/tables/error_by_lot.csv), [`error_by_weather.csv`](../results/tables/error_by_weather.csv) |
| Reviewed failure causes | [`results/tables/error_review.csv`](../results/tables/error_review.csv), [`error_review_summary.csv`](../results/tables/error_review_summary.csv) |
| Split definitions and counts | [`results/tables/split_summary.csv`](../results/tables/split_summary.csv), [`src/data.py`](../src/data.py) |

## Review checklist for Dev A

- [ ] Sections 5–7 match `src/features.py`, `src/models.py` and the named tables
- [ ] Section 9 numbers match `svm_cross_lot.csv`, `e5_clahe_ablation.csv`, `e6_random_forest_cross_lot.csv` and `r5_in_lot.csv`
- [ ] Section 10 matches `error_*.csv` and the reviewed crops
- [ ] Merge into the main report, renumber, and remove the draft headers
