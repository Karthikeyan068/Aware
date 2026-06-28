"""
Live Demo Server -- Aware Driver Drowsiness Detection

Serves the Flask dashboard and runs a real-time driving simulator that feeds
60-second sliding windows into our trained GBT model every 30 simulated seconds.
First 5 minutes act as the baseline calibration window before alerts kick in:
BASELINE -> ALERT -> MILD -> WARNING -> CRITICAL.

Run:  python demo_server.py
Open: http://localhost:5000
"""

import os
import time
import json
import threading
import numpy as np
import joblib
import pandas as pd
from flask import Flask, render_template, jsonify, request

app = Flask(__name__)

# Grab the trained GBT model and calibrated threshold on startup

MODEL_DIR = "ml_outputs"
model = joblib.load(os.path.join(MODEL_DIR, "drowsiness_model_gbt.pkl"))
config = joblib.load(os.path.join(MODEL_DIR, "model_config.pkl"))
FEATURES = config["feature_columns"]
THRESHOLD = config["threshold"]

# Shared simulation state protected by a thread lock

sim_state = {
    "running": False,
    "scenario": "alert_highway",
    "time_elapsed": 0.0,       # simulated seconds since trip start
    "baseline_done": False,
    "current_features": {},
    "prediction": {"probability": 0.0, "level": "BASELINE", "is_drowsy": False},
    "history": [],             # recent probability history for smoothing
    "raw_signals": {           # rolling points for the dashboard charts
        "hr": [], "steering": [], "respiration": [], "pressure": [],
    },
    "driver_profile": None,
    "baseline_stats": {},
}
sim_lock = threading.Lock()

BASELINE_DURATION = 300  # 5 min baseline before firing alerts
WINDOW_SEC = 60
PREDICTION_INTERVAL = 30  # evaluate once every 30 sim seconds
SIM_TICK = 2  # dashboard polls every 2s (~30 sim seconds per tick)


# Preset driver profiles and demo driving scenarios

SCENARIOS = {
    "alert_highway": {
        "label": "Alert — Highway (Day)",
        "session_type": "A", "road": "highway", "hour": 10,
        "description": "Well-rested driver on a daytime highway. Should stay GREEN.",
    },
    "drowsy_highway_night": {
        "label": "Drowsy — Highway (Night)",
        "session_type": "B", "road": "highway", "hour": 2,
        "description": "Sleep-deprived driver at 2 AM. Watch drowsiness climb.",
    },
    "alert_urban": {
        "label": "Alert — City Traffic (Day)",
        "session_type": "A", "road": "urban", "hour": 15,
        "description": "Active city driving. High steering, frequent stops.",
    },
    "drowsy_urban_night": {
        "label": "Drowsy — City (Night)",
        "session_type": "B", "road": "urban", "hour": 23,
        "description": "Drowsy driver navigating nighttime city streets.",
    },
    "drowsy_rural_dawn": {
        "label": "Drowsy — Rural (4 AM)",
        "session_type": "B", "road": "rural", "hour": 4,
        "description": "Circadian nadir. Worst-case drowsiness scenario.",
    },
    "microsleep_event": {
        "label": "Microsleep Event",
        "session_type": "B", "road": "highway", "hour": 3,
        "description": "Sudden microsleep after prolonged driving. Critical alert demo.",
    },
}

ROAD_PROFILES = {
    "highway": {"speed_mean": 100, "speed_std": 8, "brake_rate": 0.5,
                "stop_rate": 0.0, "steer_scale": 0.4},
    "urban":   {"speed_mean": 35,  "speed_std": 15, "brake_rate": 8.0,
                "stop_rate": 3.0, "steer_scale": 1.6},
    "rural":   {"speed_mean": 65,  "speed_std": 12, "brake_rate": 2.0,
                "stop_rate": 0.3, "steer_scale": 1.0},
}


def create_driver():
    return {
        "resting_hr": np.random.uniform(62, 78),
        "resting_sdnn": np.random.uniform(35, 65),
        "resting_rmssd": np.random.uniform(22, 50),
        "resting_resp_rate": np.random.uniform(14, 18),
        "steering_style": np.random.beta(2, 3),
        "body_mass_factor": np.random.uniform(0.8, 1.2),
        "drowsiness_susceptibility": 1.0,
        "age_factor": 1.0,
    }


def circadian_mod(hour):
    primary = 0.2 * np.cos(2 * np.pi * (hour - 3.5) / 24)
    secondary = 0.1 * np.exp(-0.5 * ((hour - 14) / 1.5) ** 2)
    return 1.0 + primary + secondary


def compute_drowsiness(t_frac, scenario_key, driver):
    sc = SCENARIOS[scenario_key]
    st = sc["session_type"]
    hour = sc["hour"]
    cm = circadian_mod(hour)

    if scenario_key == "microsleep_event":
        # Calm cruise at first, then sudden-a thookam vandhuruchu around 50-65%
        if t_frac < 0.5:
            base = 0.15 + 0.2 * t_frac
        elif t_frac < 0.65:
            base = 0.25 + (t_frac - 0.5) * 4.0  # sharp spike
        else:
            base = 0.85 + 0.1 * np.sin(10 * t_frac)  # stay in critical zone
    elif st == "A":
        base = 0.05 + 0.25 * (1 / (1 + np.exp(-8 * (t_frac - 0.8))))
    else:
        base = 0.25 + 0.60 * (1 / (1 + np.exp(-6 * (t_frac - 0.4))))

    noise = np.random.normal(0, 0.02)
    return np.clip(base * cm + noise, 0.0, 1.0)


def generate_features(drowsiness, driver, scenario_key, drive_minutes):
    sc = SCENARIOS[scenario_key]
    road = sc["road"]
    hour = sc["hour"]
    rp = ROAD_PROFILES[road]
    d = drowsiness
    style = driver["steering_style"]
    sc_s = rp["steer_scale"]
    bm = driver["body_mass_factor"]

    speed = rp["speed_mean"] - d * 8 + np.random.normal(0, rp["speed_std"] * 0.5)
    speed = max(0, speed)

    features = {
        # Steering
        "steering_entropy": np.clip((1.5 + style) * sc_s + d * 2.5 + np.random.normal(0, 0.3), 0.5, 6.5),
        "micro_correction_count": max(0, int((1 + style * 3) * sc_s + d * 12 + np.random.normal(0, 1.5))),
        "steering_angle_std": max(0.3, (1.5 + style * 2) * sc_s + d * 7 + np.random.normal(0, 0.8)),
        "steering_variance": 0,  # filled right after steering_angle_std settles
        "torque_variance": max(0.05, (3.0 + style * 0.5) * (sc_s * 0.5 + 0.5) - d * 2.5 + np.random.normal(0, 0.3)),
        "inactivity_duration": np.clip(0.5 / max(sc_s, 0.1) + d * 20 + np.random.normal(0, 2), 0, 55),
        "reaction_latency": np.clip(0.4 / (sc_s * 0.5 + 0.5) + d * 2.5 + np.random.normal(0, 0.2), 0.15, 5.0),
        "lane_deviation_sdlp": max(0.01, 0.06 + d * 0.35 + np.random.normal(0, 0.03)) if road != "urban" else 0.0,
        "steering_micro_pause": max(0, int(d * 8 + np.random.normal(0, 1.2))),
        # HR
        "mean_hr": np.clip(driver["resting_hr"] - d * 18 + np.random.normal(0, 3), 42, 120),
        "sdnn": max(10, driver["resting_sdnn"] * driver["age_factor"] + d * 40 + np.random.normal(0, 6)),
        "rmssd": max(5, driver["resting_rmssd"] * driver["age_factor"] + d * 30 + np.random.normal(0, 5)),
        "pnn50": np.clip(8 + d * 30 + np.random.normal(0, 4), 0, 80),
        "hr_slope": np.clip(-d * 1.8 + np.random.normal(0, 0.3), -4, 1),
        "rr_interval_variance": 0,  # derived from sdnn below
        "hr_baseline_dev": np.clip(-d * 2.0 + np.random.normal(0, 0.3), -4, 2),
        # Respiration
        "mean_resp_rate": np.clip(driver["resting_resp_rate"] - d * 6 + np.random.normal(0, 1), 5, 25),
        "resp_variability": max(0.02, 0.15 + d * 0.55 + np.random.normal(0, 0.06)),
        "resp_amplitude": max(0.05, 0.85 - d * 0.5 + np.random.normal(0, 0.08)),
        "resp_stability": max(0.01, 0.08 + d * 0.25 + np.random.normal(0, 0.03)),
        # Seat Pressure
        "pressure_variance": max(2, 150 * bm - d * 100 * bm + np.random.normal(0, 20)),
        "cop_shift": max(0, 0.5 + d * 6 * bm + np.random.normal(0, 0.8)),
        "posture_stability_dur": np.clip(25 + d * 25 + np.random.normal(0, 5), 3, 58),
        "pressure_change_rate": max(0.5, 30 * bm - d * 22 * bm + np.random.normal(0, 4)),
        # Context
        "drive_duration": round(drive_minutes, 2),
        "time_sin": np.sin(2 * np.pi * ((hour + drive_minutes / 60) % 24) / 24),
        "time_cos": np.cos(2 * np.pi * ((hour + drive_minutes / 60) % 24) / 24),
        "vehicle_speed": round(speed, 1),
        "speed_variance": max(0, rp["speed_std"] ** 2 * (1 + d * 0.3) + np.random.normal(0, 5)),
        "brake_count": max(0, int(rp["brake_rate"] + np.random.normal(0, 1.5) - d * 1.5)),
        "stop_count": max(0, int(rp["stop_rate"] + np.random.normal(0, 0.8))),
    }

    features["steering_variance"] = features["steering_angle_std"] ** 2 + np.random.normal(0, 2)
    features["rr_interval_variance"] = features["sdnn"] ** 2 * 0.8 + np.random.normal(0, 200)

    # Flask's jsonify chokes on numpy scalars, so cast everything to plain Python types
    for k in features:
        v = features[k]
        if isinstance(v, (np.integer,)):
            features[k] = int(v)
        elif isinstance(v, (np.floating,)):
            features[k] = round(float(v), 3)
        elif isinstance(v, (np.bool_,)):
            features[k] = bool(v)
        elif isinstance(v, float):
            features[k] = round(v, 3)

    return features


def predict_from_features(features):
    """Score a single 60s feature dict with the loaded GBT model."""
    X = pd.DataFrame([features])[FEATURES]
    prob = model.predict_proba(X)[:, 1][0]
    return float(prob)


def get_alert_level(smoothed_prob, baseline_done, speed):
    """Map smoothed probability to an alert tier (respecting baseline & parked gates)."""
    if not baseline_done:
        return "BASELINE"
    if speed < 15:
        return "STOPPED"
    if smoothed_prob < 0.40:
        return "ALERT"
    elif smoothed_prob < 0.60:
        return "MILD"
    elif smoothed_prob < 0.80:
        return "WARNING"
    else:
        return "CRITICAL"


# Flask routes & simulation control API

@app.route("/")
def index():
    return render_template("dashboard.html", scenarios=SCENARIOS)


@app.route("/api/scenarios")
def get_scenarios():
    return jsonify(SCENARIOS)


@app.route("/api/start", methods=["POST"])
def start_simulation():
    scenario = request.json.get("scenario", "alert_highway")
    with sim_lock:
        sim_state["running"] = True
        sim_state["scenario"] = scenario
        sim_state["time_elapsed"] = 0.0
        sim_state["baseline_done"] = False
        sim_state["current_features"] = {}
        sim_state["prediction"] = {"probability": 0.0, "level": "BASELINE", "is_drowsy": False}
        sim_state["history"] = []
        sim_state["raw_signals"] = {"hr": [], "steering": [], "respiration": [], "pressure": []}
        sim_state["driver_profile"] = create_driver()
    return jsonify({"status": "started", "scenario": scenario})


@app.route("/api/stop", methods=["POST"])
def stop_simulation():
    with sim_lock:
        sim_state["running"] = False
    return jsonify({"status": "stopped"})


@app.route("/api/tick")
def tick():
    """
    Polled every 2 seconds by the frontend.
    Advances the simulated drive by 30s and returns updated charts + alert tier.
    """
    with sim_lock:
        if not sim_state["running"]:
            return jsonify(sim_state)

        driver = sim_state["driver_profile"]
        scenario_key = sim_state["scenario"]
        sc = SCENARIOS[scenario_key]

        # Step forward 30 simulated seconds on each poll
        sim_state["time_elapsed"] += 30
        t = sim_state["time_elapsed"]
        drive_minutes = t / 60.0

        # Cap demo session at 75 minutes (4500 sim seconds)
        total_session = 75 * 60
        t_frac = min(t / total_session, 1.0)

        # Still in 5-min calibration window or ready to predict?
        if t < BASELINE_DURATION:
            sim_state["baseline_done"] = False
            phase = "baseline"
            progress = t / BASELINE_DURATION * 100
        else:
            sim_state["baseline_done"] = True
            phase = "active"
            progress = 100

        # Sample latent drowsiness and synthesize matching sensor features
        d = compute_drowsiness(t_frac, scenario_key, driver)
        features = generate_features(d, driver, scenario_key, drive_minutes)
        sim_state["current_features"] = features

        # Keep a rolling 30-point buffer for the live sparklines
        for sig_list in sim_state["raw_signals"].values():
            if len(sig_list) > 30:
                sig_list.pop(0)
        sim_state["raw_signals"]["hr"].append(round(features["mean_hr"], 1))
        sim_state["raw_signals"]["steering"].append(round(features["steering_entropy"], 2))
        sim_state["raw_signals"]["respiration"].append(round(features["mean_resp_rate"], 1))
        sim_state["raw_signals"]["pressure"].append(round(features["cop_shift"], 2))

        # Run inference once calibration is done
        if sim_state["baseline_done"]:
            prob = predict_from_features(features)
        else:
            prob = 0.0

        # Smooth out noisy single-window spikes (inga dhaan jitter kuraiyum — 5-pt EWA)
        sim_state["history"].append(prob)
        if len(sim_state["history"]) > 5:
            sim_state["history"] = sim_state["history"][-5:]

        if len(sim_state["history"]) >= 2 and sim_state["baseline_done"]:
            weights = np.array([0.1, 0.15, 0.2, 0.25, 0.3][-len(sim_state["history"]):])
            weights = weights / weights.sum()
            smoothed = float(np.dot(weights, sim_state["history"]))
        else:
            smoothed = float(prob)

        speed = features.get("vehicle_speed", 0)
        level = get_alert_level(smoothed, sim_state["baseline_done"], speed)

        sim_state["prediction"] = {
            "probability": round(float(smoothed), 4),
            "raw_probability": round(float(prob), 4),
            "is_drowsy": bool(smoothed >= THRESHOLD),
            "level": level,
            "latent_drowsiness": round(float(d), 3),
        }

        response = {
            "time_elapsed": round(float(t), 0),
            "drive_minutes": round(float(drive_minutes), 1),
            "phase": phase,
            "baseline_progress": round(float(progress), 1),
            "features": features,
            "prediction": sim_state["prediction"],
            "raw_signals": sim_state["raw_signals"],
            "road_context": sc["road"],
            "scenario_label": sc["label"],
            "threshold": float(THRESHOLD),
            "t_frac": round(float(t_frac), 3),
        }

        # Wrap up cleanly once the 75-min drive finishes
        if t >= total_session:
            sim_state["running"] = False
            response["session_complete"] = True

        return jsonify(response)


# Entry point — starts Flask on port 5000

if __name__ == "__main__":
    print("=" * 60)
    print("  DROWSINESS DETECTION — LIVE DEMO DASHBOARD")
    print("  Open: http://localhost:5000")
    print("=" * 60)
    app.run(debug=False, port=5000, host="0.0.0.0")
