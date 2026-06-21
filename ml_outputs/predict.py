"""
Inference helper for Aware -- loads the exported GBT model and runs a single prediction.
Just import predict_drowsiness() and pass in a feature dictionary.
"""
import os
import joblib
import pandas as pd

MODEL_DIR = "ml_outputs"


def load_model():
    # Load the trained GBT pipeline along with the calibrated threshold config
    model = joblib.load(os.path.join(MODEL_DIR, "drowsiness_model_gbt.pkl"))
    config = joblib.load(os.path.join(MODEL_DIR, "model_config.pkl"))
    return model, config


def predict_drowsiness(feature_dict):
    """
    Takes a feature dict and returns probability, drowsy flag, and confidence band.

    confidence_level:
        "HIGH"   -- probability > 0.75 or < 0.25 (clear call, tension illa)
        "MEDIUM" -- probability between 0.25-0.40 or 0.60-0.75
        "LOW"    -- probability between 0.40-0.60 (borderline, konjam doubt-a irukku)
    """
    model, config = load_model()
    X = pd.DataFrame([feature_dict])[config["feature_columns"]]
    prob = model.predict_proba(X)[:, 1][0]
    is_drowsy = prob >= config["threshold"]

    if prob > 0.75 or prob < 0.25:
        confidence = "HIGH"
    elif prob > 0.60 or prob < 0.40:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    return {
        "probability": round(prob, 4),
        "is_drowsy": bool(is_drowsy),
        "confidence": confidence,
        "threshold_used": config["threshold"],
    }


if __name__ == "__main__":
    # Quick sample input to verify inference works standalone
    sample = {
        "steering_entropy": 3.5, "micro_correction_count": 8,
        "steering_angle_std": 5.2, "steering_variance": 27.0,
        "torque_variance": 1.5, "inactivity_duration": 12.0,
        "reaction_latency": 1.8, "lane_deviation_sdlp": 0.22,
        "steering_micro_pause": 4,
        "mean_hr": 62.0, "sdnn": 65.0, "rmssd": 48.0,
        "pnn50": 28.0, "hr_slope": -1.2, "rr_interval_variance": 3200.0,
        "hr_baseline_dev": -1.5,
        "mean_resp_rate": 11.0, "resp_variability": 0.45,
        "resp_amplitude": 0.55, "resp_stability": 0.22,
        "pressure_variance": 45.0, "cop_shift": 4.5,
        "posture_stability_dur": 42.0, "pressure_change_rate": 12.0,
        "drive_duration": 75.0, "time_sin": -0.5, "time_cos": -0.866,
    }

    result = predict_drowsiness(sample)
    print(f"Probability: {result['probability']}")
    print(f"Is Drowsy:   {result['is_drowsy']}")
    print(f"Confidence:  {result['confidence']}")
