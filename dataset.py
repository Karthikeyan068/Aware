"""
Synthetic Dataset Generator (v2) -- Context-Aware Driver Drowsiness

Why v2 exists:
  In v1, driving on an open highway looked "calm" and tricked the model into
  thinking an alert highway driver was nodding off. So here we added 4 CAN-bus
  context signals (speed, speed variance, brake & stop counts) plus road labels.

How it works:
  We simulate 25 virtual drivers (namma test subjects!) across 6 different
  drives each -- day/night highway, busy city, rural 4 AM, and post-lunch dip.
  Every feature depends on BOTH latent drowsiness and road context, forcing
  the model to separate "low steering at 100 km/h" from "low steering at 25 km/h".
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# Simulation timing and window size (60s window sliding every 30s)

N_PARTICIPANTS = 25
SESSION_DURATION_MIN = 75
WINDOW_SEC = 60
STEP_SEC = 30
WINDOWS_PER_SESSION = (SESSION_DURATION_MIN * 60) // STEP_SEC

# Six realistic scenarios per driver covering circadian highs and lows
SCENARIOS = [
    # (name, session_type, road_context, start_hour)
    ("alert_highway_day",     "A", "highway", 10),
    ("alert_urban_day",       "A", "urban",   15),
    ("drowsy_highway_night",  "B", "highway",  2),
    ("drowsy_urban_night",    "B", "urban",   23),
    ("drowsy_rural_morning",  "B", "rural",    4),
    ("alert_mixed_afternoon", "A", "mixed",   14),  # post-lunch dip
]

# Baseline road profiles so city traffic naturally looks busier than a highway
ROAD_PROFILES = {
    "highway": {"speed_mean": 100, "speed_std": 8,  "brake_rate": 0.5,
                "stop_rate": 0.0,  "steer_scale": 0.4,  "lane_available": True},
    "urban":   {"speed_mean": 35,  "speed_std": 15, "brake_rate": 8.0,
                "stop_rate": 3.0,  "steer_scale": 1.6,  "lane_available": False},
    "rural":   {"speed_mean": 65,  "speed_std": 12, "brake_rate": 2.0,
                "stop_rate": 0.3,  "steer_scale": 1.0,  "lane_available": True},
    "mixed":   {"speed_mean": 55,  "speed_std": 20, "brake_rate": 4.0,
                "stop_rate": 1.0,  "steer_scale": 1.2,  "lane_available": True},
}


def generate_driver_profile():
    return {
        "resting_hr": np.random.uniform(55, 90),
        "resting_sdnn": np.random.uniform(25, 80),
        "resting_rmssd": np.random.uniform(15, 60),
        "resting_resp_rate": np.random.uniform(12, 20),
        "steering_style": np.random.beta(2, 3),
        "body_mass_factor": np.random.uniform(0.6, 1.4),
        "drowsiness_susceptibility": np.random.uniform(0.7, 1.3),
        "age_factor": np.random.uniform(0.7, 1.2),
    }


def circadian_modulation(hour):
    primary = 0.2 * np.cos(2 * np.pi * (hour - 3.5) / 24)
    secondary = 0.1 * np.exp(-0.5 * ((hour - 14) / 1.5) ** 2)
    return 1.0 + primary + secondary


def drowsiness_curve(t_frac, session_type, susceptibility, circadian_mod):
    if session_type == "A":
        base = 0.05 + 0.30 * (1 / (1 + np.exp(-8 * (t_frac - 0.75))))
        noise = 0.04 * np.sin(2 * np.pi * 3 * t_frac) + np.random.normal(0, 0.03)
    else:
        base = 0.25 + 0.60 * (1 / (1 + np.exp(-6 * (t_frac - 0.4))))
        noise = 0.05 * np.sin(2 * np.pi * 2 * t_frac) + np.random.normal(0, 0.04)
    drowsiness = base * susceptibility * circadian_mod + noise
    return np.clip(drowsiness, 0.0, 1.0)


def generate_context_vehicle_features(road_context, drowsiness):
    """Simulate 4 CAN-bus context signals and flag whether the car is parked/at a light."""
    profile = ROAD_PROFILES[road_context]

    # Drowsy drivers tend to lose a few km/h and drift around their target speed
    speed = profile["speed_mean"] - drowsiness * 8 + np.random.normal(0, profile["speed_std"] * 0.5)
    speed = max(0, speed)

    # Occasional red-light stops in city driving (obviously not on highways)
    if road_context == "urban" and np.random.random() < 0.08:
        speed = np.random.uniform(0, 5)  # stopped at light

    speed_variance = profile["speed_std"] ** 2 * (1 + drowsiness * 0.3) + np.random.normal(0, 5)
    speed_variance = max(0, speed_variance)

    brake_count = max(0, int(
        profile["brake_rate"] + np.random.normal(0, 1.5) - drowsiness * 1.5
    ))

    stop_count = max(0, int(
        profile["stop_rate"] + np.random.normal(0, 0.8)
    ))

    is_stopped = speed < 5

    return {
        "vehicle_speed": round(speed, 1),
        "speed_variance": round(speed_variance, 2),
        "brake_count": brake_count,
        "stop_count": stop_count,
    }, is_stopped


def generate_steering_features(drowsiness, driver, road_context, is_stopped):
    d = drowsiness
    style = driver["steering_style"]
    profile = ROAD_PROFILES[road_context]
    sc = profile["steer_scale"]  # context scaling

    if is_stopped:
        # Car isn't moving, so steering values collapse to near-zero (don't flag as drowsy!)
        return {
            "steering_entropy": round(0.3 + np.random.normal(0, 0.1), 3),
            "micro_correction_count": 0,
            "steering_angle_std": round(0.2 + abs(np.random.normal(0, 0.1)), 3),
            "steering_variance": round(0.04 + abs(np.random.normal(0, 0.02)), 3),
            "torque_variance": round(0.1 + abs(np.random.normal(0, 0.05)), 3),
            "inactivity_duration": round(55 + np.random.normal(0, 3), 2),
            "reaction_latency": round(0.0, 3),  # no events to react to
            "lane_deviation_sdlp": 0.0,
            "steering_micro_pause": 0,
        }

    # Road context scales baseline steering: highway is calm even when wide awake, city is busy
    steering_entropy = (1.5 + style * 1.0) * sc + d * 2.5 + np.random.normal(0, 0.3)
    steering_entropy = np.clip(steering_entropy, 0.5, 6.5)

    micro_correction_count = int(
        (1 + style * 3) * sc + d * 12 + np.random.normal(0, 1.5)
    )
    micro_correction_count = max(0, micro_correction_count)

    steering_angle_std = (1.5 + style * 2.0) * sc + d * 7.0 + np.random.normal(0, 0.8)
    steering_angle_std = max(0.3, steering_angle_std)

    steering_variance = steering_angle_std ** 2 + np.random.normal(0, 2.0)
    steering_variance = max(0.1, steering_variance)

    # Grip loosens when drowsy; highway already has gentler torque swings
    torque_variance = (3.0 + style * 0.5) * (sc * 0.5 + 0.5) - d * 2.5 + np.random.normal(0, 0.3)
    torque_variance = max(0.05, torque_variance)

    # Long steady stretches happen naturally on highways without meaning fatigue
    inactivity_base = 0.5 / sc if sc > 0 else 0.5
    inactivity_duration = inactivity_base + d * 20 + np.random.normal(0, 2.0)
    inactivity_duration = max(0.0, min(55.0, inactivity_duration))

    # Reaction latency runs tighter in dense urban traffic where events happen constantly
    reaction_latency = (0.4 / (sc * 0.5 + 0.5)) + d * 2.5 + np.random.normal(0, 0.2)
    reaction_latency = max(0.15, min(5.0, reaction_latency))

    # Lane-keeping sensors usually need clear highway/rural markings, off in city streets
    if profile["lane_available"]:
        lane_deviation_sdlp = 0.06 + d * 0.35 + np.random.normal(0, 0.03)
        lane_deviation_sdlp = max(0.01, lane_deviation_sdlp)
    else:
        lane_deviation_sdlp = 0.0

    steering_micro_pause = int(d * 8 + np.random.normal(0, 1.2))
    steering_micro_pause = max(0, steering_micro_pause)

    return {
        "steering_entropy": round(steering_entropy, 3),
        "micro_correction_count": micro_correction_count,
        "steering_angle_std": round(steering_angle_std, 3),
        "steering_variance": round(steering_variance, 3),
        "torque_variance": round(torque_variance, 3),
        "inactivity_duration": round(inactivity_duration, 2),
        "reaction_latency": round(reaction_latency, 3),
        "lane_deviation_sdlp": round(lane_deviation_sdlp, 4),
        "steering_micro_pause": steering_micro_pause,
    }


def generate_hr_features(drowsiness, driver):
    d = drowsiness
    base_hr = driver["resting_hr"]
    age_f = driver["age_factor"]

    mean_hr = base_hr - d * 18 + np.random.normal(0, 3.0)
    mean_hr = np.clip(mean_hr, 42, 120)

    sdnn = (driver["resting_sdnn"] * age_f) + d * 40 + np.random.normal(0, 6.0)
    sdnn = max(10, sdnn)

    rmssd = (driver["resting_rmssd"] * age_f) + d * 30 + np.random.normal(0, 5.0)
    rmssd = max(5, rmssd)

    pnn50 = 8 + d * 30 + np.random.normal(0, 4.0)
    pnn50 = np.clip(pnn50, 0, 80)

    hr_slope = -d * 1.8 + np.random.normal(0, 0.3)
    hr_slope = np.clip(hr_slope, -4.0, 1.0)

    rr_interval_variance = sdnn ** 2 * 0.8 + np.random.normal(0, 200)
    rr_interval_variance = max(50, rr_interval_variance)

    hr_baseline_dev = -d * 2.0 + np.random.normal(0, 0.3)
    hr_baseline_dev = np.clip(hr_baseline_dev, -4.0, 2.0)

    return {
        "mean_hr": round(mean_hr, 1),
        "sdnn": round(sdnn, 2),
        "rmssd": round(rmssd, 2),
        "pnn50": round(pnn50, 2),
        "hr_slope": round(hr_slope, 3),
        "rr_interval_variance": round(rr_interval_variance, 1),
        "hr_baseline_dev": round(hr_baseline_dev, 3),
    }


def generate_respiration_features(drowsiness, driver):
    d = drowsiness
    base_resp = driver["resting_resp_rate"]

    mean_resp_rate = base_resp - d * 6 + np.random.normal(0, 1.0)
    mean_resp_rate = np.clip(mean_resp_rate, 5, 25)

    resp_variability = 0.15 + d * 0.55 + np.random.normal(0, 0.06)
    resp_variability = max(0.02, resp_variability)

    resp_amplitude = 0.85 - d * 0.5 + np.random.normal(0, 0.08)
    resp_amplitude = max(0.05, resp_amplitude)

    resp_stability = 0.08 + d * 0.25 + np.random.normal(0, 0.03)
    resp_stability = max(0.01, resp_stability)

    return {
        "mean_resp_rate": round(mean_resp_rate, 2),
        "resp_variability": round(resp_variability, 4),
        "resp_amplitude": round(resp_amplitude, 4),
        "resp_stability": round(resp_stability, 4),
    }


def generate_seat_pressure_features(drowsiness, driver):
    d = drowsiness
    bm = driver["body_mass_factor"]

    pressure_variance = (150 * bm) - d * 100 * bm + np.random.normal(0, 20)
    pressure_variance = max(2.0, pressure_variance)

    cop_shift = 0.5 + d * 6.0 * bm + np.random.normal(0, 0.8)
    cop_shift = max(0.0, cop_shift)

    posture_stability_dur = 25 + d * 25 + np.random.normal(0, 5.0)
    posture_stability_dur = np.clip(posture_stability_dur, 3, 58)

    pressure_change_rate = (30 * bm) - d * 22 * bm + np.random.normal(0, 4)
    pressure_change_rate = max(0.5, pressure_change_rate)

    return {
        "pressure_variance": round(pressure_variance, 2),
        "cop_shift": round(cop_shift, 3),
        "posture_stability_dur": round(posture_stability_dur, 2),
        "pressure_change_rate": round(pressure_change_rate, 3),
    }


def generate_time_features(window_idx, session_start_hour):
    drive_duration = (window_idx * STEP_SEC) / 60.0
    current_hour = (session_start_hour + drive_duration / 60.0) % 24
    time_sin = np.sin(2 * np.pi * current_hour / 24)
    time_cos = np.cos(2 * np.pi * current_hour / 24)
    return {
        "drive_duration": round(drive_duration, 2),
        "time_sin": round(time_sin, 5),
        "time_cos": round(time_cos, 5),
    }


def generate_quality_flags(drowsiness, road_context):
    if drowsiness > 0.7 and np.random.random() < 0.15:
        bcg_sqi = np.random.uniform(0.15, 0.45)
    else:
        bcg_sqi = np.random.uniform(0.55, 0.98)

    lane_available = ROAD_PROFILES[road_context]["lane_available"]

    return {
        "bcg_sqi": round(bcg_sqi, 3),
        "steering_available": True,
        "seat_pressure_available": True,
        "lane_deviation_available": lane_available,
    }


def main():
    print("=" * 60)
    print("  SYNTHETIC DATASET GENERATOR v2 (Context-Aware)")
    print("  25 Participants × 6 Scenarios × 75 min each")
    print("=" * 60)

    all_rows = []
    row_id = 0

    for p_id in range(1, N_PARTICIPANTS + 1):
        driver = generate_driver_profile()
        print(f"\nParticipant {p_id:02d}: "
              f"resting_hr={driver['resting_hr']:.0f}, "
              f"suscept={driver['drowsiness_susceptibility']:.2f}")

        for scenario_name, session_type, road_context, start_hour in SCENARIOS:
            # Jitter start hour slightly per driver so everyone isn't identical
            actual_start = (start_hour + np.random.randint(-1, 2)) % 24
            session_id = f"P{p_id:02d}_{scenario_name}"

            drowsy_count = 0
            alert_count = 0

            for w_idx in range(WINDOWS_PER_SESSION):
                t_frac = w_idx / WINDOWS_PER_SESSION
                current_hour = (actual_start + (w_idx * STEP_SEC) / 3600) % 24
                circ_mod = circadian_modulation(current_hour)

                drowsiness = drowsiness_curve(
                    t_frac, session_type,
                    driver["drowsiness_susceptibility"], circ_mod
                )

                # First grab road context so we know if the car is stopped
                ctx_features, is_stopped = generate_context_vehicle_features(
                    road_context, drowsiness
                )

                row = {
                    "row_id": row_id,
                    "participant_id": p_id,
                    "session_id": session_id,
                    "driving_context": road_context if not is_stopped else "stopped",
                }

                row.update(generate_steering_features(
                    drowsiness, driver, road_context, is_stopped
                ))
                row.update(generate_hr_features(drowsiness, driver))
                row.update(generate_respiration_features(drowsiness, driver))
                row.update(generate_seat_pressure_features(drowsiness, driver))
                row.update(generate_time_features(w_idx, actual_start))
                row.update(ctx_features)
                row.update(generate_quality_flags(drowsiness, road_context))

                # Only label drowsy after the 5-min baseline and while moving
                # (vandi parked-a irundha thookam nu alert adikka koodathu!)
                drive_min = (w_idx * STEP_SEC) / 60.0
                label = 1 if (drowsiness > 0.55 and drive_min > 5
                              and not is_stopped) else 0
                row["drowsiness_label"] = label
                row["_latent_drowsiness"] = round(drowsiness, 4)

                all_rows.append(row)
                row_id += 1
                if label == 1:
                    drowsy_count += 1
                else:
                    alert_count += 1

            print(f"  {scenario_name:<30s} alert={alert_count:3d}  drowsy={drowsy_count:3d}")

    df = pd.DataFrame(all_rows)

    feature_cols = [
        # Steering (9)
        "steering_entropy", "micro_correction_count", "steering_angle_std",
        "steering_variance", "torque_variance", "inactivity_duration",
        "reaction_latency", "lane_deviation_sdlp", "steering_micro_pause",
        # HR/HRV (7)
        "mean_hr", "sdnn", "rmssd", "pnn50", "hr_slope",
        "rr_interval_variance", "hr_baseline_dev",
        # Respiration (4)
        "mean_resp_rate", "resp_variability", "resp_amplitude", "resp_stability",
        # Seat Pressure (4)
        "pressure_variance", "cop_shift", "posture_stability_dur",
        "pressure_change_rate",
        # Context (7 — was 3)
        "drive_duration", "time_sin", "time_cos",
        "vehicle_speed", "speed_variance", "brake_count", "stop_count",
    ]
    meta_cols = ["row_id", "participant_id", "session_id", "driving_context"]
    quality_cols = ["bcg_sqi", "steering_available",
                    "seat_pressure_available", "lane_deviation_available"]
    label_col = ["drowsiness_label"]
    debug_col = ["_latent_drowsiness"]

    df = df[meta_cols + feature_cols + quality_cols + label_col + debug_col]
    df.to_csv("drowsiness_dataset.csv", index=False)

    # Summary
    print("\n" + "=" * 60)
    print("  DATASET SUMMARY")
    print("=" * 60)
    print(f"  Total rows:       {len(df)}")
    print(f"  Participants:     {df['participant_id'].nunique()}")
    print(f"  Sessions:         {df['session_id'].nunique()}")
    print(f"  Features:         {len(feature_cols)}")
    print(f"  Alert (0):        {(df['drowsiness_label']==0).sum()} "
          f"({(df['drowsiness_label']==0).mean()*100:.1f}%)")
    print(f"  Drowsy (1):       {(df['drowsiness_label']==1).sum()} "
          f"({(df['drowsiness_label']==1).mean()*100:.1f}%)")

    print(f"\n  CONTEXT BREAKDOWN:")
    for ctx in ["highway", "urban", "rural", "mixed", "stopped"]:
        subset = df[df["driving_context"] == ctx]
        if len(subset) == 0:
            continue
        d_rate = subset["drowsiness_label"].mean() * 100
        print(f"    {ctx:<12s}: {len(subset):5d} rows  "
              f"({d_rate:.1f}% drowsy)")

    print(f"\n  FEATURE RANGES:")
    print(f"  {'Feature':<30s} {'Alert Mean':>12s} {'Drowsy Mean':>12s}")
    print("  " + "-" * 56)
    alert_df = df[df["drowsiness_label"] == 0]
    drowsy_df = df[df["drowsiness_label"] == 1]
    for col in feature_cols:
        a = alert_df[col].mean()
        d = drowsy_df[col].mean()
        print(f"  {col:<30s} {a:>12.3f} {d:>12.3f}")

    print(f"\n  Saved: drowsiness_dataset.csv")
    return df


if __name__ == "__main__":
    main()
