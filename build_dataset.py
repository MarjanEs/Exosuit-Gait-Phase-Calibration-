from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter

csv_root = Path(r"C:\Users\meseh\OneDrive\Desktop\ML-Project\clean_csv")
out_file = Path(r"C:\Users\meseh\OneDrive\Desktop\ML-Project\processed_gait_data.pkl")

FS = 200.0  # 200 Hz sampling rate (0.005 s per row)
LAGS = [0, 10, 20, 30, 40]  # 0ms, 50ms, 100ms, 150ms, 200ms back in time
b_lp, a_lp = butter(4, 10.0 / (FS / 2.0), btype="low")  # causal 10 Hz low-pass filter

subjects = sorted(
    [p for p in csv_root.iterdir() if p.is_dir() and p.name.isdigit()],
    key=lambda p: int(p.name),
)

all_rows = []
summary = []

for subj in subjects:
    ik_dir = subj / "ik"
    gc_dir = subj / "gcRight"
    cond_dir = subj / "conditions"
    if not (ik_dir.exists() and gc_dir.exists() and cond_dir.exists()):
        continue

    cond_files = sorted(cond_dir.glob("treadmill*.csv"))
    if not cond_files:
        print(f"Skipping Subject {subj.name}: no conditions CSVs.")
        continue

    subj_stride_counter = 0

    for cond_f in cond_files:
        ik_f = ik_dir / cond_f.name
        gc_f = gc_dir / cond_f.name
        if not (ik_f.exists() and gc_f.exists()):
            continue

        ik = pd.read_csv(ik_f, usecols=["Header", "hip_flexion_r", "knee_angle_r"])
        gc = pd.read_csv(gc_f, usecols=["Header", "HeelStrike", "ToeOff"])
        cond = pd.read_csv(cond_f, usecols=["Header", "Speed"])

        if len(ik) != len(gc):
            continue

        t = ik["Header"].values
        hip = lfilter(b_lp, a_lp, ik["hip_flexion_r"].values)
        knee = lfilter(b_lp, a_lp, ik["knee_angle_r"].values)

        # Causal angular velocity (20 ms backward difference in deg/s)
        hip_vel = np.zeros_like(hip)
        knee_vel = np.zeros_like(knee)
        hip_vel[4:] = (hip[4:] - hip[:-4]) / (4.0 / FS)
        knee_vel[4:] = (knee[4:] - knee[:-4]) / (4.0 / FS)

        # Align 1000 Hz speed onto 200 Hz timestamps
        spd = np.interp(t, cond["Header"].values, cond["Speed"].values)
        hs = gc["HeelStrike"].values
        to = gc["ToeOff"].values

        # Build causal sliding-window feature matrix for the continuous trial
        feat_dict = {}
        for name, sig in [("hip", hip), ("knee", knee), ("hip_vel", hip_vel), ("knee_vel", knee_vel)]:
            for lag in LAGS:
                shifted = np.empty_like(sig)
                if lag == 0:
                    shifted[:] = sig
                else:
                    shifted[:lag] = sig[0]
                    shifted[lag:] = sig[:-lag]
                feat_dict[f"{name}_lag{lag}"] = shifted
        feat_df = pd.DataFrame(feat_dict)

        # Segment clean strides: find HeelStrike resets or 0 -> >0 starts
        drop_starts = np.where(np.diff(hs, prepend=hs[0]) < -50)[0]
        zero_starts = np.where((hs[:-1] == 0.0) & (hs[1:] > 0.0))[0]
        candidates = sorted(set(drop_starts.tolist() + zero_starts.tolist()))

        for idx_i, s in enumerate(candidates):
            if s < max(LAGS) + 5:
                continue  # skip very start before sliding window fills

            # Stride ends right before the next candidate or when hs reaches 100 / drops
            limit = candidates[idx_i + 1] if idx_i + 1 < len(candidates) else len(hs)
            e = s + 1
            while e < limit and hs[e] > hs[e - 1]:
                e += 1
            # e is now 1 past the peak (e.g. 100.0); check we reached near 100%
            if hs[s] > 5.0 or hs[e - 1] < 95.0:
                continue

            # If hs[e-1] is 100.0, stop at e-1 so 0% isn't duplicated as 100%
            end_idx = e - 1 if hs[e - 1] >= 99.9 else e
            n_samp = end_idx - s
            if not (150 <= n_samp <= 320):  # 0.75s to 1.60s stride duration
                continue

            # Keep steady comfortable walking speeds (1.00 - 1.40 m/s)
            stride_spd = spd[s:end_idx]
            if not (1.00 <= stride_spd.mean() <= 1.40 and (stride_spd.max() - stride_spd.min()) <= 0.15):
                continue

            # Extract Stance (1) vs Swing (0) from ToeOff reset inside this stride
            to_slice = to[s:end_idx]
            to_resets = np.where(np.diff(to_slice) < -50)[0]
            if len(to_resets) != 1:
                continue
            to_rel = int(to_resets[0]) + 1
            is_stance = np.zeros(n_samp, dtype=np.int32)
            is_stance[:to_rel] = 1
            duty = is_stance.mean()
            if not (0.45 <= duty <= 0.75):
                continue

            # Store valid stride
            phase = hs[s:end_idx].copy()
            theta = 2.0 * np.pi * phase / 100.0

            sub_df = feat_df.iloc[s:end_idx].copy()
            sub_df["subject"] = int(subj.name)
            sub_df["stride_id"] = subj_stride_counter
            sub_df["phase"] = phase
            sub_df["y_cos"] = np.cos(theta)
            sub_df["y_sin"] = np.sin(theta)
            sub_df["is_stance"] = is_stance
            sub_df["speed"] = stride_spd.mean()

            all_rows.append(sub_df)
            subj_stride_counter += 1

    if subj_stride_counter > 0:
        summary.append((int(subj.name), subj_stride_counter))
        print(f"Subject {subj.name:>2}: extracted {subj_stride_counter:>3} clean steady strides")

full_df = pd.concat(all_rows, ignore_index=True)

# Sanity check: verify atan2(y_sin, y_cos) recovers phase with ~0 error
recovered = (np.degrees(np.arctan2(full_df["y_sin"], full_df["y_cos"])) / 3.6) % 100.0
diff = ((recovered - full_df["phase"] + 50.0) % 100.0) - 50.0
print(f"\nUnit-circle sanity check max error: {np.abs(diff).max():.6f}%")
print(f"Average stance duty factor: {full_df['is_stance'].mean() * 100:.1f}%")
print(f"Total clean subjects: {len(summary)} | Total rows: {len(full_df):,}")

full_df.to_pickle(out_file)
print(f"Saved clean dataset to: {out_file}")