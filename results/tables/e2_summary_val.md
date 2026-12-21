# Experiment E2: 3-Department Calibration & Winner Lock (val)

## Dataset Hygiene & Slice Counts
- Train IT rows: `1050` (excluded NON_IT: `350`)
- Eval IT rows (`all_it`): `225` (excluded NON_IT: `75`)
- Eval Known IT rows (`known_it_only`): `183`
- Eval Unseen IT rows: `42`
- Winner selection slice: `known_it_only`
- Seeds: `[42, 101, 202, 303, 404]` | `C=1.0` | `cv_folds=5` | `n_bins=10`

## Mean ± Std Calibration Comparison
| Slice | Model | Eligible | Winner | Macro-F1 | ECE (10-bin) | Brier | NLL | Overconf Gap |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `all_it` | L2 Logistic Regression (`l2_lr`) | `True` | `False` | 0.7883 ± 0.0000 | 0.0657 ± 0.0000 | 0.2751 ± 0.0000 | 0.4862 ± 0.0000 | -0.0185 |
| `all_it` | Uncalibrated Linear SVM (`linear_svm_uncal`) | `False` | `False` | 0.8492 ± 0.0000 | 0.1355 ± 0.0000 | 0.2539 ± 0.0000 | 0.4816 ± 0.0000 | -0.1289 |
| `all_it` | Platt-Calibrated Linear SVM (`linear_svm_platt`) | `True` | `False` | 0.8338 ± 0.0024 | 0.0485 ± 0.0044 | 0.2345 ± 0.0013 | 0.4265 ± 0.0022 | -0.0173 |
| `known_it_only` | L2 Logistic Regression (`l2_lr`) | `True` | `False` | 0.8636 ± 0.0000 | 0.0976 ± 0.0000 | 0.2010 ± 0.0000 | 0.3797 ± 0.0000 | -0.0754 |
| `known_it_only` | Uncalibrated Linear SVM (`linear_svm_uncal`) | `False` | `False` | 0.9069 ± 0.0000 | 0.1656 ± 0.0000 | 0.1959 ± 0.0000 | 0.3972 ± 0.0000 | -0.1618 |
| `known_it_only` | Platt-Calibrated Linear SVM (`linear_svm_platt`) | `True` | `True` | 0.9036 ± 0.0030 | 0.0699 ± 0.0033 | 0.1616 ± 0.0012 | 0.3106 ± 0.0026 | -0.0656 |

## 5-Seed Paired Stability (Platt Linear SVM vs L2 Logistic Regression)
- Common seeds compared: `5`
- Seeds where Platt SVM has lower ECE: `5`
- Seeds where Platt SVM has lower Brier: `5`
- Mean ΔECE (Platt − LR): `-0.027715`
- Mean ΔBrier (Platt − LR): `-0.039449`

## Production Winner Lock (`model_versions` Mapping)
- Winning Model: **Platt-Calibrated Linear SVM** (`linear_svm_platt`)
- `classifier_type`: `LINEAR_SVM`
- `calibrator_type`: `PLATT_SIGMOID_CV5`
- Deciding Criterion: `ece_10bin_mean`
- Rationale: Selected 'linear_svm_platt' on slice 'known_it_only' via ece_10bin_mean (tolerance=0.005; linear_svm_uncal excluded as non-eligible). ECE=0.0699, Brier=0.1616, Macro-F1=0.9036, NLL=0.3106.
- Saved Artifact Path: `results\models\e2_winner_classifier.joblib`

## Winner 3×3 Confusion Matrix (`seed=42`, slice=`known_it_only`)
| True \ Pred | pred_IT_ACCESS | pred_NETWORK | pred_APPLICATION |
| :--- | ---: | ---: | ---: |
| `true_IT_ACCESS` | 56 | 3 | 2 |
| `true_NETWORK` | 3 | 52 | 6 |
| `true_APPLICATION` | 4 | 0 | 57 |
