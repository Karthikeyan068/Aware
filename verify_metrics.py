"""Quick standalone script to double-check our v2 GBT metrics before trusting them."""
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import classification_report, roc_auc_score

df = pd.read_csv("drowsiness_dataset.csv")
# Drop noisy BCG windows so bad sensor contact doesn't confuse the model
df = df[df["bcg_sqi"] >= 0.3]

FEATURES = [
    "steering_entropy", "micro_correction_count", "steering_angle_std",
    "steering_variance", "torque_variance", "inactivity_duration",
    "reaction_latency", "lane_deviation_sdlp", "steering_micro_pause",
    "mean_hr", "sdnn", "rmssd", "pnn50", "hr_slope",
    "rr_interval_variance", "hr_baseline_dev",
    "mean_resp_rate", "resp_variability", "resp_amplitude", "resp_stability",
    "pressure_variance", "cop_shift", "posture_stability_dur",
    "pressure_change_rate",
    "drive_duration", "time_sin", "time_cos",
    "vehicle_speed", "speed_variance", "brake_count", "stop_count",
]

X = df[FEATURES].values
y = df["drowsiness_label"].values
g = df["participant_id"].values
c = df["driving_context"].values

# Group by participant_id so the same driver never leaks into both train & val (romba mukkiyam!)
gkf = GroupKFold(n_splits=5)
gbt = GradientBoostingClassifier(
    n_estimators=50, max_depth=4, learning_rate=0.1,
    min_samples_leaf=20, subsample=0.8, random_state=42
)

all_yt, all_yp, all_yb, all_c = [], [], [], []
for ti, vi in gkf.split(X, y, g):
    gbt.fit(X[ti], y[ti])
    yp = gbt.predict(X[vi])
    yb = gbt.predict_proba(X[vi])[:, 1]
    all_yt.extend(y[vi])
    all_yp.extend(yp)
    all_yb.extend(yb)
    all_c.extend(c[vi])

yt = np.array(all_yt)
yp = np.array(all_yp)
yb = np.array(all_yb)
ct = np.array(all_c)

r = classification_report(yt, yp, output_dict=True, zero_division=0)

with open("ml_outputs/metrics_v2.txt", "w") as f:
    f.write(f"Dataset: {len(df)} rows\n")
    f.write(f"Participants: {df['participant_id'].nunique()}\n")
    f.write(f"Sessions: {df['session_id'].nunique()}\n")
    f.write(f"Features: {len(FEATURES)}\n\n")
    f.write(f"OVERALL RESULTS:\n")
    f.write(f"  Sensitivity: {r['1']['recall']:.3f}\n")
    f.write(f"  Specificity: {r['0']['recall']:.3f}\n")
    f.write(f"  AUC-ROC: {roc_auc_score(yt, yb):.4f}\n\n")
    f.write(f"PER-CONTEXT RESULTS:\n")
    for ctx in sorted(set(ct)):
        m = ct == ctx
        rc = classification_report(yt[m], yp[m], output_dict=True, zero_division=0)
        s = rc.get("1", {}).get("recall", 0)
        sp = rc.get("0", {}).get("recall", 0)
        f.write(f"  {ctx:12s}  sens={s:.3f}  spec={sp:.3f}  FPR={1-sp:.3f}  n={m.sum()}\n")
    f.write(f"\nTOP 10 FEATURES:\n")
    # Fit on all data at the end just to inspect overall feature rankings — semma insights here
    gbt.fit(X, y)
    imp = pd.Series(gbt.feature_importances_, index=FEATURES).sort_values(ascending=False)
    for i, (n, v) in enumerate(imp.head(15).items(), 1):
        f.write(f"  {i:2d}. {n:30s} {v:.4f}\n")

print("Metrics written to ml_outputs/metrics_v2.txt")
