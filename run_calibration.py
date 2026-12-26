from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the clean dataset we built earlier
data_path = Path(r"C:\Users\meseh\OneDrive\Desktop\ML-Project\processed_gait_data.pkl")
out_dir = data_path.parent
df = pd.read_pickle(data_path)

feature_cols = [c for c in df.columns if "_lag" in c]
subjects = sorted(df["subject"].unique())
print("Subjects:", len(subjects), "| Features:", len(feature_cols))


# 2. Simple helper functions
def add_bias(X):
    # Add a column of 1s at the end for the intercept (b in y = mx + b)
    ones = np.ones((len(X), 1))
    return np.hstack([X, ones])


def fit_ridge(X, y, alpha):
    # Standard linear regression with L2 penalty (alpha) to prevent huge weights
    num_features = X.shape[1]
    penalty = np.eye(num_features) * alpha
    penalty[-1, -1] = 1e-6  # don't penalize the intercept
    w = np.linalg.solve(X.T @ X + penalty, X.T @ y)
    return w


def bayesian_update(mu0, sigma0_inv, X_cal, y_cal, noise_var):
    # Exact Bayesian posterior update:
    # Posterior precision = Prior precision + Data precision
    post_prec = sigma0_inv + (X_cal.T @ X_cal) / noise_var
    rhs = sigma0_inv @ mu0 + (X_cal.T @ y_cal) / noise_var
    w_post = np.linalg.solve(post_prec, rhs)
    return w_post


def predict_phase(X, w_cos, w_sin):
    # Predict (cos, sin) and convert back to 0 - 100% gait phase
    pred_cos = X @ w_cos
    pred_sin = X @ w_sin
    angle_rad = np.arctan2(pred_sin, pred_cos)
    phase_pct = (np.degrees(angle_rad) / 3.6) % 100.0
    return phase_pct


def circular_rmse(y_true, y_pred):
    # Shortest error around a 0-100% circle (so 99% vs 1% = 2%, not 98%)
    err = ((y_pred - y_true + 50.0) % 100.0) - 50.0
    return np.sqrt(np.mean(err ** 2))


def split_cal_and_test(subj_df):
    # Pick 80 unseen test strides spread evenly across the session (8 blocks of 10)
    # and keep the remaining non-adjacent strides in cal_pool
    stride_ids = sorted(subj_df["stride_id"].unique())
    n = len(stride_ids)
    starts = np.linspace(5, n - 15, 8, dtype=int)

    test_ids = []
    skip_ids = set()
    for start in starts:
        for i in range(start, start + 10):
            test_ids.append(stride_ids[i])
            skip_ids.add(stride_ids[i])
        # Leave 1 stride buffer on each side so sliding windows don't touch test data
        skip_ids.add(stride_ids[start - 1])
        skip_ids.add(stride_ids[start + 10])

    cal_pool = [sid for sid in stride_ids if sid not in skip_ids]
    return np.array(cal_pool), np.array(test_ids)


# 3. Main Leave-One-Subject-Out experiment
N_values = [0, 3, 5, 10, 30]
num_repeats = 10
corr_factor = 15.0  # accounts for consecutive 5ms samples being correlated

results = []
example_plot_data = {}

for fold, test_subj in enumerate(subjects):
    train_df = df[df["subject"] != test_subj]
    test_subj_df = df[df["subject"] == test_subj]

    # Standardize features using ONLY training subjects
    X_train_raw = train_df[feature_cols].values
    feat_mean = X_train_raw.mean(axis=0)
    feat_std = X_train_raw.std(axis=0)
    feat_std[feat_std == 0] = 1.0

    # Average stance duration from training subjects (~61%)
    stance_cutoff = train_df["is_stance"].mean() * 100.0

    # Step A: Fit one linear model per training subject to build the Bayesian Prior
    w_cos_list = []
    w_sin_list = []
    err_cos_list = []
    err_sin_list = []

    for s in subjects:
        if s == test_subj:
            continue
        sdf = train_df[train_df["subject"] == s]
        Xs = add_bias((sdf[feature_cols].values - feat_mean) / feat_std)
        y_cos = sdf["y_cos"].values
        y_sin = sdf["y_sin"].values

        wc = fit_ridge(Xs, y_cos, alpha=50.0)
        ws = fit_ridge(Xs, y_sin, alpha=50.0)

        w_cos_list.append(wc)
        w_sin_list.append(ws)
        err_cos_list.append(np.mean((y_cos - Xs @ wc) ** 2))
        err_sin_list.append(np.mean((y_sin - Xs @ ws) ** 2))

    W_cos_all = np.array(w_cos_list)  # shape: (19, 21)
    W_sin_all = np.array(w_sin_list)  # shape: (19, 21)
    num_feat = W_cos_all.shape[1]

    # Prior mean (average weights across 19 people)
    mu0_cos = W_cos_all.mean(axis=0)
    mu0_sin = W_sin_all.mean(axis=0)

    # Prior covariance (80% sample covariance + 20% diagonal so it is safe to invert)
    cov_cos = np.cov(W_cos_all, rowvar=False)
    cov_cos = 0.8 * cov_cos + 0.2 * np.diag(np.diag(cov_cos)) + 1e-4 * np.eye(num_feat)
    sigma0_inv_cos = np.linalg.inv(cov_cos)

    cov_sin = np.cov(W_sin_all, rowvar=False)
    cov_sin = 0.8 * cov_sin + 0.2 * np.diag(np.diag(cov_sin)) + 1e-4 * np.eye(num_feat)
    sigma0_inv_sin = np.linalg.inv(cov_sin)

    noise_var_cos = np.mean(err_cos_list) * corr_factor
    noise_var_sin = np.mean(err_sin_list) * corr_factor

    # Step B: Prepare the held-out subject's calibration pool and fixed test set
    cal_pool, test_ids = split_cal_and_test(test_subj_df)
    test_df = test_subj_df[test_subj_df["stride_id"].isin(test_ids)]
    X_test = add_bias((test_df[feature_cols].values - feat_mean) / feat_std)
    phi_true = test_df["phase"].values
    stance_true = test_df["is_stance"].values

    # Step C: Test different numbers of calibration strides N
    for N in N_values:
        if N == 0:
            # Zero-shot: use only the Prior mean (no data from the new person)
            phi_pred = predict_phase(X_test, mu0_cos, mu0_sin)
            rmse = circular_rmse(phi_true, phi_pred)
            acc = np.mean((phi_pred < stance_cutoff) == stance_true) * 100.0
            results.append([test_subj, "Bayesian Linear", 0, 0, rmse, acc])

            if fold == 0:
                example_plot_data["test_df"] = test_df.copy()
                example_plot_data["phi_N0"] = phi_pred.copy()
        else:
            for r in range(num_repeats):
                np.random.seed(1000 * fold + 100 * N + r)
                chosen = np.random.choice(cal_pool, size=N, replace=False)
                cal_df = test_subj_df[test_subj_df["stride_id"].isin(chosen)]

                X_cal = add_bias((cal_df[feature_cols].values - feat_mean) / feat_std)
                y_cal_cos = cal_df["y_cos"].values
                y_cal_sin = cal_df["y_sin"].values

                # Model 1: Bayesian Linear (update Prior with N calibration strides)
                w_b_cos = bayesian_update(mu0_cos, sigma0_inv_cos, X_cal, y_cal_cos, noise_var_cos)
                w_b_sin = bayesian_update(mu0_sin, sigma0_inv_sin, X_cal, y_cal_sin, noise_var_sin)
                phi_b = predict_phase(X_test, w_b_cos, w_b_sin)
                rmse_b = circular_rmse(phi_true, phi_b)
                acc_b = np.mean((phi_b < stance_cutoff) == stance_true) * 100.0
                results.append([test_subj, "Bayesian Linear", N, r, rmse_b, acc_b])

                # Model 2: Plain Linear Regression (No Prior, trained only on N strides)
                w_s_cos = fit_ridge(X_cal, y_cal_cos, alpha=50.0)
                w_s_sin = fit_ridge(X_cal, y_cal_sin, alpha=50.0)
                phi_s = predict_phase(X_test, w_s_cos, w_s_sin)
                rmse_s = circular_rmse(phi_true, phi_s)
                acc_s = np.mean((phi_s < stance_cutoff) == stance_true) * 100.0
                results.append([test_subj, "Linear Regression (No Prior)", N, r, rmse_s, acc_s])

                if fold == 0 and N == 10 and r == 0:
                    example_plot_data["phi_N10"] = phi_b.copy()

    print(f"Finished subject {test_subj} ({fold + 1}/{len(subjects)})")


# 4. Average results across repeats first, then across all 20 subjects
res_df = pd.DataFrame(results, columns=["subject", "model", "N", "repeat", "rmse", "stance_acc"])
per_subject = res_df.groupby(["subject", "model", "N"], as_index=False)[["rmse", "stance_acc"]].mean()

summary = per_subject.groupby(["model", "N"], as_index=False).agg(
    rmse_mean=("rmse", "mean"),
    rmse_sem=("rmse", "sem"),
    acc_mean=("stance_acc", "mean"),
    acc_sem=("stance_acc", "sem"),
)
summary.to_csv(out_dir / "calibration_summary.csv", index=False)

print("\n=== Final Results (Mean +/- SEM across 20 subjects) ===")
for m in ["Bayesian Linear", "Linear Regression (No Prior)"]:
    print(f"\n{m}:")
    sub = summary[summary["model"] == m]
    for _, row in sub.iterrows():
        print(f"  N={int(row['N']):>2} strides | Phase RMSE: {row['rmse_mean']:.2f} +/- {row['rmse_sem']:.2f}% | "
              f"Stance Acc: {row['acc_mean']:.2f} +/- {row['acc_sem']:.2f}%")


# 5. Plot the 3 clean figures
# Plot 1: Central Calibration Curve (RMSE vs N)
plt.figure(figsize=(8, 5))
for m, color in [("Bayesian Linear", "tab:blue"), ("Linear Regression (No Prior)", "tab:green")]:
    sub = summary[summary["model"] == m]
    plt.plot(sub["N"], sub["rmse_mean"], marker="o", linewidth=2.5, label=m, color=color)
    plt.fill_between(sub["N"],
                     sub["rmse_mean"] - sub["rmse_sem"],
                     sub["rmse_mean"] + sub["rmse_sem"],
                     alpha=0.2, color=color)

n0_err = summary[(summary["model"] == "Bayesian Linear") & (summary["N"] == 0)]["rmse_mean"].values[0]
plt.axhline(n0_err, linestyle="--", color="gray", alpha=0.7, label="Zero-Shot (N=0, No Calibration)")
plt.xlabel("Calibration Strides from New Wearer (N)", fontsize=12)
plt.ylabel("Gait Phase RMSE (% of stride)", fontsize=12)
plt.title("Calibration Curve: Error vs. Calibration Strides (20-Subject LOSO)", fontsize=13)
plt.xticks(N_values)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig(out_dir / "calibration_curve_rmse.png", dpi=200)

# Plot 2: Stance vs Swing Classification Accuracy
plt.figure(figsize=(8, 5))
for m, color in [("Bayesian Linear", "tab:blue"), ("Linear Regression (No Prior)", "tab:green")]:
    sub = summary[summary["model"] == m]
    plt.plot(sub["N"], sub["acc_mean"], marker="s", linewidth=2.5, label=m, color=color)
    plt.fill_between(sub["N"],
                     sub["acc_mean"] - sub["acc_sem"],
                     sub["acc_mean"] + sub["acc_sem"],
                     alpha=0.2, color=color)

plt.xlabel("Calibration Strides from New Wearer (N)", fontsize=12)
plt.ylabel("Stance vs. Swing Accuracy (%)", fontsize=12)
plt.title("Stance vs. Swing Classification Accuracy (20-Subject LOSO)", fontsize=13)
plt.xticks(N_values)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig(out_dir / "calibration_curve_stance.png", dpi=200)

# Plot 3: Example prediction on 3 test strides of Subject 6
tdf = example_plot_data["test_df"]
first_3 = sorted(tdf["stride_id"].unique())[:3]
mask = tdf["stride_id"].isin(first_3).values
time_sec = np.arange(mask.sum()) / 200.0

plt.figure(figsize=(9, 4))
plt.plot(time_sec, tdf["phase"].values[mask], "k-", linewidth=2, label="True Phase")
plt.plot(time_sec, example_plot_data["phi_N0"][mask], "--", color="tab:red", label="Bayesian N=0 (Before Calibration)")
plt.plot(time_sec, example_plot_data["phi_N10"][mask], "-", color="tab:blue", label="Bayesian N=10 (After Calibration)")
plt.xlabel("Time (s)", fontsize=11)
plt.ylabel("Gait Phase (%)", fontsize=11)
plt.title(f"Example Prediction on Held-Out Subject {subjects[0]}", fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=9)
plt.tight_layout()
plt.savefig(out_dir / "diagnostic_phase_curves.png", dpi=200)

plt.show()