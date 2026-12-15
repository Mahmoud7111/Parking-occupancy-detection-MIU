# B7: CLAHE ablation and Random Forest

This page records the E5/E6 implementation in [`notebooks/04_svm_and_cross_lot.ipynb`](../notebooks/04_svm_and_cross_lot.ipynb). The experiments use the project's existing crop features, R1-R4 cross-lot splits and `src.evaluate.report()` metrics. They do not change E1-E4.

## E5: CLAHE ablation

E5 compares the A5 CLAHE crops (`data/crops.csv`) with their unenhanced twins (`data/crops_no_clahe.csv`). Before extracting features, the notebook checks that both tables have the same columns and row order after excluding `crop_path`, and that labels and feature-matrix rows align. Thus every pair uses the same source frame, spot, label, train/test assignment and feature definitions; only crop enhancement differs.

For each R1-R4 run:

1. Split using `data.get_run()`; no image crosses the training/test boundary.
2. Select the same deterministic, class-balanced training sample (up to 15,000 rows) as the SVM experiment.
3. Reuse the `C` and `gamma` that E4 selected on the same training lot with five-fold `GroupKFold` grouped by date and F1. Holding the classifier configuration fixed to E4 isolates the preprocessing change.
4. Fit both conditions using those same selected hyperparameters. Each condition's `StandardScaler` is fit on its training features only.
5. Score the untouched test lot with accuracy, occupied-class precision/recall/F1, confusion matrix, lot/weather breakdown and per-image free-space count MAE.

E4's search grid was `C = [0.1, 1, 10, 100]`, `gamma = ["scale", 0.01, 0.001]`, with an RBF kernel and `class_weight="balanced"`. The selected values are reused for both conditions, so the classifier configuration is constant; no test rows are used for tuning or preprocessing. E5 also asserts that its CLAHE reference F1 reproduces the saved E4 value. The no-CLAHE feature matrix is cached at `data/features_no_clahe.npz` (not tracked), so reruns skip the 75,534-image extraction.

When run successfully, E5 writes:

- `results/tables/e5_clahe_ablation.csv`: one row per run, both conditions' metrics, selected SVM parameters and signed differences (`no CLAHE - CLAHE`).
- `results/tables/metrics_E5_*.csv` and `count_error_E5_*.csv`: detailed metrics for each paired condition.
- `results/figures/e5_clahe_ablation.png`: held-out occupied-class F1 comparison by run.

## E6: Random Forest

E6 uses the same CLAHE feature matrix and R1-R4 splits. It selects the deterministic balanced training-only sample used by E4 and tunes a `RandomForestClassifier` with five-fold `GroupKFold` grouped by training date. The test lot is not passed to fitting or tuning. The classifier uses `class_weight="balanced"` and `random_state=config.SEED`; its search grid is:

| Parameter | Values |
|---|---|
| `n_estimators` | 100 |
| `max_depth` | `None`, 20 |
| `min_samples_split` | 2 |
| `min_samples_leaf` | 1, 2 |

The reduced grid keeps the four-run search within the project's CPU and memory budget while still tuning depth and leaf size.

E6 evaluates the best grouped-CV estimator using the same metrics as E4, and compares each run's F1 with the saved E4 cross-lot results. Feature importance values are checked against the canonical 341 names in `src.features.FEATURE_NAMES`, ranked per run, and written to CSV. The figure plots the top 20 mean importances across R1-R4 with run-to-run standard deviations. Impurity-based importance describes how the fitted forest uses splits; it is not causal evidence.

When run successfully, E6 writes:

- `results/tables/e6_random_forest_cross_lot.csv`: RF metrics, grouped-CV configuration/results and per-run E4 SVM F1 comparisons.
- `results/tables/e6_feature_importance.csv`: every feature's exact name, rank and importance for each run.
- `results/tables/metrics_E6_*.csv`, `count_error_E6_*.csv` and `confusion_E6_*.png`: detailed test-set evaluation.
- `results/figures/e6_feature_importance.png`: readable top-feature comparison across the run models.

## Measured results and limitations

E4's cross-lot SVM F1 values in `results/tables/svm_cross_lot.csv` are R1 **0.8529**, R2 **0.7568**, R3 **0.5832**, R4 **0.9398**. They are the reference values used by both E5 and E6.

### E5: CLAHE vs no CLAHE

E5 ran on R1–R4 with E4's training-only `C`/`gamma` held fixed per run (`R1`/`R2` `C=10.0, gamma=0.001`; `R3` `C=1.0, gamma=scale`; `R4` `C=10.0, gamma=scale`). The paired CLAHE reference column reproduces E4 exactly, and the notebook asserts that before reporting, so only the crop enhancement differs between the two conditions.

| Run | CLAHE F1 | no-CLAHE F1 | Δ F1 (no CLAHE − CLAHE) | CLAHE count MAE | no-CLAHE count MAE |
|---|---:|---:|---:|---:|---:|
| R1 | 0.8529 | 0.8671 | +0.0142 | 4.12 | 3.76 |
| R2 | 0.7568 | 0.8507 | +0.0939 | 8.38 | 4.60 |
| R3 | 0.5832 | 0.6395 | +0.0563 | 32.28 | 24.71 |
| R4 | 0.9398 | 0.9356 | −0.0042 | 2.74 | 2.85 |

No-CLAHE is better on R1–R3 and slightly worse on R4. Mean F1 change is **+0.0400**, and free-count MAE improves on R1–R3. The honest conclusion is that CLAHE does not help the cross-lot SVM on this subset; the report states that rather than presenting the enhancement as a win. Sources: `results/tables/e5_clahe_ablation.csv`, `results/figures/e5_clahe_ablation.png`, and the paired `metrics_E5_*.csv` / `count_error_E5_*.csv` files.

### E6: Random Forest

E6 used the same CLAHE features and R1–R4 splits, tuning depth and leaf size on the balanced training sample with grouped-CV.

| Run | RF grouped-CV F1 | RF test F1 | E4 SVM F1 | Δ F1 (RF − E4) | RF count MAE | Best params |
|---|---:|---:|---:|---:|---:|---|
| R1 | 0.9958 | 0.7855 | 0.8529 | −0.0674 | 6.94 | depth `None`, leaf 1 |
| R2 | 0.9958 | 0.9201 | 0.7568 | +0.1632 | 2.18 | depth `None`, leaf 1 |
| R3 | 0.9906 | 0.6090 | 0.5832 | +0.0258 | 27.34 | depth `None`, leaf 1 |
| R4 | 0.9905 | 0.8112 | 0.9398 | −0.1286 | 10.42 | depth 20, leaf 2 |

Random Forest is mixed: better than the E4 SVM on R2 and R3, worse on R1 and R4, mean F1 change **−0.0017**. The grouped-CV scores are near-perfect while cross-lot scores vary widely, which is the same in-lot vs cross-lot gap seen elsewhere and is a reason not to select on grouped-CV alone. Top mean impurity importances across the four run models are `hsv_value_std` 0.1012, `gray_std` 0.0743, `hog_139` 0.0308, `hog_229` 0.0291 and `blob_area_ratio` 0.0270; importance describes split usage, not causation. Sources: `results/tables/e6_random_forest_cross_lot.csv`, `results/tables/e6_feature_importance.csv`, `results/figures/e6_feature_importance.png`, and the `metrics_E6_*` / `count_error_E6_*` / `confusion_E6_*` files.

### R5: in-lot check

R5 trains on the first 70% of `pucpr` dates and tests on the remaining 30%, with whole days kept on one side. It was measured for E1, E4 and E6 in notebook 04 section 15; the thresholds and hyperparameters are tuned on the R5 training days only, so there is no test-day leakage.

| Experiment | R5 accuracy | R5 F1 | R5 count MAE | R1–R4 mean F1 |
|---|---:|---:|---:|---:|
| E1 edge threshold | 0.7350 | 0.5316 | 25.84 | 0.5590 |
| E4 all-feature SVM | 0.9995 | 0.9983 | 0.04 | 0.7832 |
| E6 Random Forest | 0.9988 | 0.9962 | 0.10 | 0.7814 |

E4 and E6 gain about **+0.215** F1 on the same lot, which shows the cross-lot loss is a transfer effect rather than underfitting. E1 does not improve and its accuracy is below the 84.6% always-empty baseline for the R5 test days. Source: `results/tables/r5_in_lot.csv` plus the `metrics_*R5*`, `count_error_*R5*` and `confusion_*R5*` files.

### Limitations

- `data/` is not tracked by Git, so a fresh clone must recreate the A5 crop sets before E5/E6/R5 can run. The no-CLAHE feature cache `data/features_no_clahe.npz` is local and untracked too.
- The E6 grid was reduced from 16 to 4 configurations to fit the project's CPU and memory budget, so its answer to "does Random Forest beat the SVM?" holds for this search, not an exhaustive one.
- E2/E3 were run on R1 only, E5 stays on R1–R4, and R5 covers E1/E4/E6 only.
