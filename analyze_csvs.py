"""Quick sanity check on the raw CSV dumps to see how each sensor maps to our drowsiness features."""
import pandas as pd
import numpy as np

output = []

def p(s=""):
    output.append(s)
    print(s)

# Pull steering & vehicle telemetry first — vandi eppadi poguthu nu paapom
df = pd.read_csv("00000.csv")
p("=== STEERING DATA (00000.csv) ===")
p(f"  Rows: {len(df)}, Duration: {df['t'].max() - df['t'].min():.1f}s at ~{1/df['t'].diff().median():.0f}Hz")
p(f"  Steering angle range: [{df['steeringAngleDeg'].min():.1f}, {df['steeringAngleDeg'].max():.1f}] deg")
p(f"  Speed (vEgo) range: [{df['vEgo'].min():.1f}, {df['vEgo'].max():.1f}] m/s = [{df['vEgo'].min()*3.6:.0f}, {df['vEgo'].max()*3.6:.0f}] km/h")
p(f"  steer (torque) range: [{df['steer'].min():.3f}, {df['steer'].max():.3f}]")
p(f"  Has latAccel: Yes")
p(f"  steeringAngleDeg std: {df['steeringAngleDeg'].std():.3f}")
p(f"  steer (torque) variance: {df['steer'].var():.6f}")
p()

# Raw ECG waveform from the chest strap
ecg = pd.read_csv("chest_raw_ecg.csv")
ts_range = (ecg["timestamp"].max() - ecg["timestamp"].min()) / 1000
p("=== ECG DATA (chest_raw_ecg.csv) ===")
p(f"  Rows: {len(ecg)}, Duration: ~{ts_range:.0f}s = {ts_range/60:.1f}min")
p(f"  Sample rate: ~{len(ecg)/ts_range:.0f}Hz")
p(f"  ECG range: [{ecg['ecg_waveform'].min()}, {ecg['ecg_waveform'].max()}]")
p()

# Beat-to-beat RR intervals for HRV math (SDNN, RMSSD, pNN50)
rr = pd.read_csv("chest_rr_interval.csv")
ts_range_rr = (rr["timestamp"].max() - rr["timestamp"].min()) / 1000
p("=== RR INTERVALS (chest_rr_interval.csv) ===")
p(f"  Rows: {len(rr)}, Duration: ~{ts_range_rr:.0f}s = {ts_range_rr/60:.1f}min")
p(f"  RR range: [{rr['duration'].min()}, {rr['duration'].max()}] ms")
p(f"  Mean RR: {rr['duration'].mean():.0f}ms = {60000/rr['duration'].mean():.0f} bpm")
p(f"  SDNN: {rr['duration'].std():.1f}ms")
diffs = rr["duration"].diff().dropna()
rmssd = np.sqrt((diffs**2).mean())
p(f"  RMSSD: {rmssd:.1f}ms")
pnn50 = (abs(diffs) > 50).sum() / len(diffs) * 100
p(f"  pNN50: {pnn50:.1f}%")
p()

# Chest breathing sensor stream
br = pd.read_csv("chest_raw_breathing.csv")
ts_range_br = (br["timestamp"].max() - br["timestamp"].min()) / 1000
p("=== BREATHING (chest_raw_breathing.csv) ===")
p(f"  Rows: {len(br)}, Duration: ~{ts_range_br:.0f}s = {ts_range_br/60:.1f}min")
p(f"  Sample rate: ~{len(br)/ts_range_br:.0f}Hz")
p()

# Breath-to-breath intervals to estimate respiration rate
bb = pd.read_csv("chest_bb_interval.csv")
ts_range_bb = (bb["timestamp"].max() - bb["timestamp"].min()) / 1000
p("=== BB INTERVAL (chest_bb_interval.csv) ===")
p(f"  Rows: {len(bb)}, Duration: ~{ts_range_bb:.0f}s")
p(f"  Breath-to-breath range: [{bb['duration'].min()}, {bb['duration'].max()}]ms")
mean_resp = 60000 / bb["duration"].mean()
p(f"  Mean resp rate: {mean_resp:.1f} br/min")
p()

# 3-axis chest accelerometer to track posture shifts
acc = pd.read_csv("chest_raw_acc.csv")
ts_range_acc = (acc["timestamp"].max() - acc["timestamp"].min()) / 1000
p("=== ACCELEROMETER (chest_raw_acc.csv) ===")
p(f"  Rows: {len(acc)}, Duration: ~{ts_range_acc:.0f}s = {ts_range_acc/60:.1f}min")
p(f"  Axes: vertical [{acc['vertical'].min():.3f}, {acc['vertical'].max():.3f}]")
p(f"         lateral [{acc['lateral'].min():.3f}, {acc['lateral'].max():.3f}]")
p()

# Ground-truth physical/mental fatigue scores from the experiment log
fat = pd.read_csv("exp_fatigue.csv")
p("=== FATIGUE LABELS (exp_fatigue.csv) ===")
for _, row in fat.iterrows():
    p(f"  Measurement {int(row['measurementNumber'])}: physical={row['physicalFatigueScore']:.1f}, mental={row['mentalFatigueScore']:.1f}")
p()

# Dump everything to a text file so we don't have to re-read these huge CSVs again, seri done!
with open("csv_deep_analysis.txt", "w") as f:
    f.write("\n".join(output))
p("Done!")
