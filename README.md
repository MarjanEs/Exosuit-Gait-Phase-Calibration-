# Exosuit-Gait-Phase-Calibration-
Fast Personalization of Exosuit Gait Phase Estimation via Bayesian Linear Calibration
# Fast Personalization of Exosuit Gait Phase Estimation via Bayesian Linear Calibration

Estimating continuous gait phase (`0%–100%` of the stride) from wearable kinematics is the core timing input for most robotic exosuit controllers. However, models trained on other people typically lose accuracy on a brand-new wearer—and nobody wants a long calibration session before using an exosuit.

This project investigates **how many strides from a new wearer are needed to close that personalization gap**, and whether a **Bayesian linear model** (with a prior learned from previous subjects) adapts faster than training a standard linear model from scratch.

---

## Project Goals

1. **Estimate continuous gait phase (`0%–100%`)** in real time from a short causal sliding window of hip and knee kinematics.
2. **Quantify the calibration curve:** Measure error as a function of $N \in \{0, 3, 5, 10, 30\}$ calibration strides from a new wearer using honest **Leave-One-Subject-Out (LOSO)** evaluation.
3. **Compare adaptation speed:** Benchmark a **Bayesian Linear Model** (prior from training subjects $\rightarrow$ posterior update on $N$ strides) against **Plain Linear Regression (No Prior)** trained only on the new wearer's $N$ strides.
4. **Stance vs. Swing by-product:** Evaluate stance/swing classification accuracy derived directly from the predicted continuous gait phase.

---

## Dataset & Data Acquisition

* **Source:** Georgia Tech EPIC Lab Open-Source Biomechanics Dataset — Camargo et al. (2021), *Journal of Biomechanics*, 119:110320 ([EPIC Lab Portal](https://www.epic.gatech.edu/opensource-biomechanics-camargo-et-al/)).
* **Raw Format Conversion:** The original dataset stores each trial as MATLAB `table` objects inside `.mat` files (including mixed filename casing across subjects, e.g. `treadmill_*.mat` and `Treadmill_*.mat`). These were batch-exported to clean `.csv` tables via MATLAB Online for the relevant treadmill modalities:
  * `ik/` (`200 Hz`): Right hip flexion (`hip_flexion_r`) and right knee angle (`knee_angle_r`)
  * `gcRight/` (`200 Hz`): Ground-truth right-leg gait phase (`HeelStrike`, `0%–100%`) and `ToeOff` (`0%–100%`)
  * `conditions/` (`1000 Hz`): Treadmill walking `Speed` (m/s), used **only** as a data filter (not as a model input)
  * `imu/` (`200 Hz`): Exported alongside for future wearable-only extensions
* **Subject Audit:** Out of 21 converted subject folders, Subject `8` was missing `conditions` speed metadata, leaving **20 complete subjects** (`Subjects 6, 7, 10–21, 23–25, 27, 28, 30`) with zero `NaN` rows.

---

## Data Preparation & Feature Engineering (`build_dataset.py`)

To prepare clean time-series data for linear modeling:

1. **Causal Filtering & Angular Velocity:**
   * Applied a causal 4th-order Butterworth low-pass filter (`10 Hz` cutoff at `200 Hz`) to `hip_flexion_r` and `knee_angle_r`.
   * Computed causal angular velocities (`hip_vel`, `knee_vel`) via `20 ms` backward finite differences so identical joint angles during bending vs. straightening can be distinguished.
2. **Causal Sliding Window (`20` Features):**
   * At each `200 Hz` step $t$, extracted `5` past snapshots (`0, 50, 100, 150, 200 ms` ago) across all `4` signals (`hip`, `knee`, `hip_vel`, `knee_vel`), giving `20` input features.
3. **Stride Segmentation & Filtering:**
   * Aligned `1000 Hz` treadmill speed onto `200 Hz` kinematics via linear interpolation.
   * Extracted complete Heel-Strike-to-Heel-Strike cycles (`0%` to `100%`) lasting `0.75–1.60 s` during steady comfortable walking (`1.00–1.40 m/s`, speed variation $\le 0.15\text{ m/s}$).
   * Labeled ground-truth `is_stance` (`1` from Heel Strike to Toe Off reset, `0` after Toe Off; kept physiological duty factors in `0.45–0.75`).
   * **Final processed dataset:** **20 subjects**, **241–273 strides per subject**, **1,064,676 total samples**, average stance duty factor **`61.0%`**.
4. **Unit-Circle Target Encoding:**
   * Because gait phase wraps discontinuously from `99.9%` back to `0.0%` at heel strike, targets are mapped onto the 2D unit circle:
     $$y_{\cos} = \cos\left(\frac{2\pi\phi}{100}\right), \qquad y_{\sin} = \sin\left(\frac{2\pi\phi}{100}\right)$$
   * Predictions are converted back to `[0, 100)%` via `atan2` (verified round-trip max error: `0.000000%`).

---

## How the Experiment Works (`run_calibration.py`)

Implemented in pure NumPy (without requiring `scikit-learn` C extensions):

1. **20-Fold Leave-One-Subject-Out (LOSO):**
   * In each fold, `1` subject is held out as the "new wearer" and the remaining `19` subjects form the training set.
   * Feature standardization (`mean`, `std`) and the stance threshold (`~61%` mean duty factor) are computed **strictly on the 19 training subjects**.
2. **Held-Out Subject Split (Zero Leakage):**
   * For the held-out wearer, `80` unseen test strides are reserved across `8` evenly spaced 10-stride blocks spanning the walking speeds.
   * A `1`-stride safety buffer is excluded around every test block so `200 ms` sliding windows never touch the test set.
   * Calibration sets of size $N \in \{0, 3, 5, 10, 30\}$ are randomly sampled (`10` repeats per $N$) from the remaining pool.
3. **Models Compared:**
   * **Bayesian Linear:** Fits individual Ridge regressions (`alpha = 50.0`) on each of the `19` training subjects to form an empirical prior mean $\boldsymbol{\mu}_0$ and regularized across-subject covariance $\boldsymbol{\Sigma}_0$ (`0.8 * cov + 0.2 * diag(cov) + 1e-4 * I`). Given $N$ calibration strides (with observation noise scaled by `corr_factor = 15.0` for `200 Hz` sample correlation), updates weights analytically into the posterior $\boldsymbol{\mu}_N$:
     $$\boldsymbol{\Sigma}_N^{-1} = \boldsymbol{\Sigma}_0^{-1} + \frac{1}{\sigma_{\text{eff}}^2} \mathbf{X}_{\text{cal}}^\top \mathbf{X}_{\text{cal}}, \qquad \boldsymbol{\mu}_N = \boldsymbol{\Sigma}_N \left(\boldsymbol{\Sigma}_0^{-1}\boldsymbol{\mu}_0 + \frac{1}{\sigma_{\text{eff}}^2} \mathbf{X}_{\text{cal}}^\top \mathbf{y}_{\text{cal}}\right)$$
   * **Linear Regression (No Prior):** Fits Ridge regression (`alpha = 50.0`) solely on the new wearer's $N$ calibration strides ($N \ge 3$).
4. **Metrics:**
   * **Circular Phase RMSE (`%` of stride):** Shortest angular distance on the `0–100%` gait loop.
   * **Stance vs. Swing Accuracy (`%`):** Percentage of samples correctly classified using `predicted_phase < stance_cutoff`.

---

## Results (20-Subject LOSO, Mean ± SEM)

| Calibration Strides ($N$) | Bayesian Linear — Phase RMSE | No Prior — Phase RMSE | Bayesian Linear — Stance Acc | No Prior — Stance Acc |
| :---: | :---: | :---: | :---: | :---: |
| **0** *(Zero-Shot)* | `4.45 ± 0.47%` | — | `94.24 ± 0.66%` | — |
| **3** *(~3 sec)* | **`1.73 ± 0.09%`** | `1.94 ± 0.09%` | **`96.89 ± 0.18%`** | `96.66 ± 0.20%` |
| **5** *(~5 sec)* | **`1.68 ± 0.08%`** | `1.81 ± 0.09%` | **`96.96 ± 0.18%`** | `96.84 ± 0.19%` |
| **10** *(~10 sec)* | **`1.61 ± 0.08%`** | `1.69 ± 0.08%` | **`97.08 ± 0.17%`** | `97.01 ± 0.18%` |
| **30** *(~30 sec)* | **`1.57 ± 0.08%`** | `1.59 ± 0.08%` | **`97.13 ± 0.16%`** | `97.11 ± 0.17%` |

### Key Findings
* **Fast gap closure:** Without calibration ($N=0$), phase RMSE averages `4.45%`. With the Bayesian linear update, **just `3` strides (~3 seconds of walking)** cuts error to `1.73%`—closing **>94%** of the total personalization gap—and `5–10` strides (`1.68%–1.61%`) approaches the `30`-stride floor (`1.57%`).
* **Value of the prior:** The Bayesian prior consistently outperforms training from scratch in the low-data regime (`N = 3, 5, 10`), while the no-prior model catches up once `30` strides (~6,500 samples) are available for the 21-parameter linear model.
* **Stance vs. Swing:** Accuracy reaches `~97%` after just `3–10` calibration strides as a free by-product of continuous phase prediction.

### Calibration & Diagnostic Figures

![Calibration Curve](calibration_curve_rmse.png)
![Diagnostic Phase Curves](diagnostic_phase_curves.png)
![Stance vs Swing Accuracy](calibration_curve_stance.png)

---

## Repository Structure

```text
├── build_dataset.py                 # Cleans CSVs, computes sliding-window features, saves processed dataset
├── run_calibration.py               # Runs 20-subject LOSO experiment, saves summary CSV & plots
├── make_pptx.py                     # Generates 12-slide PowerPoint presentation with speaker notes
├── calibration_summary.csv          # Aggregated LOSO results (Mean +/- SEM)
├── calibration_curve_rmse.png       # Central figure: Phase RMSE vs. N calibration strides
├── calibration_curve_stance.png     # By-product figure: Stance vs. Swing accuracy vs. N
└── diagnostic_phase_curves.png      # Example predictions on Subject 6 (N=0 vs. N=10)
