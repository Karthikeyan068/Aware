# AWARE — Context-Aware Driver Drowsiness Detection

A camera-free, multi-modal driver monitoring and drowsiness alerting system powered by a Gradient Boosting classifier (`GradientBoostingClassifier`) and a live Flask + Chart.js dashboard.

## Overview

AWARE combines 31 features across five signal modalities and road-context inputs:
- **Steering & CAN telemetry** (9 features): steering entropy, micro-corrections, angle std/variance, torque variance, inactivity duration, reaction latency, lane deviation (SDLP), micro-pauses
- **Heart Rate & HRV** (7 features): mean HR, SDNN, RMSSD, pNN50, HR slope, RR interval variance, baseline deviation
- **Respiration** (4 features): mean respiration rate, variability, amplitude, stability
- **Seat Pressure / Posture** (4 features): pressure variance, center-of-pressure (CoP) shift, posture stability duration, pressure change rate
- **Driving Context** (7 features): drive duration, cyclical time of day (`time_sin`, `time_cos`), vehicle speed, speed variance, brake count, stop count

## Project Structure

- `demo_server.py` — Flask server and real-time driving simulator (`/`, `/api/scenarios`, `/api/start`, `/api/tick`, `/api/stop`)
- `templates/dashboard.html` — Live dashboard UI with radial drowsiness gauge, modality health indicators, feature snapshot, and Chart.js timelines
- `dataset.py` — Synthetic context-aware dataset generator (25 virtual drivers × 6 scenarios, 31 features)
- `train_model.py` — End-to-end training, GroupKFold evaluation, SHAP explainability, hyperparameter tuning, threshold calibration, and model export
- `verify_metrics.py` — Standalone 5-fold `GroupKFold` verification script (`ml_outputs/metrics_v2.txt`)
- `analyze_csvs.py` — Exploratory summary script for raw CSV sensor dumps
- `test_api.py` / `test_verbose.py` — Smoke tests for the Flask simulation API
- `ml_outputs/` — Trained model artifacts (`drowsiness_model_gbt.pkl`, `model_config.pkl`), inference helper (`predict.py`), and evaluation plots
- `screenshot/` — Live dashboard screenshots across alert, mild, warning, and critical states

## Screenshots

### Idle Dashboard
![Idle Dashboard](screenshot/01_idle_dashboard.png)

### Alert — City Traffic (Day) (`ALERT` · 1%)
![Alert City Day](screenshot/02_alert_city_day.png)

### Drowsy — City (Night) (`MILD` · 46%)
![Mild City Night](screenshot/03_mild_city_night.png)

### Drowsy — Highway (Night) (`WARNING` · 62%)
![Warning Highway Night](screenshot/04_warning_highway_night.png)

### Drowsy — Rural (4 AM) (`CRITICAL` · 82%)
![Critical Rural 4AM](screenshot/05_critical_rural_4am.png)

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the live demo dashboard:**
   ```bash
   python demo_server.py
   ```
   Then open `http://localhost:5000` in your browser, pick a driving scenario (e.g., *Alert — Highway (Day)*, *Drowsy — Highway (Night)*, *Microsleep Event*), and click **START**.

3. **Run API smoke tests** (with the server running):
   ```bash
   python test_api.py
   ```

4. **Regenerate dataset and retrain the model (optional):**
   ```bash
   python dataset.py
   python train_model.py
   python verify_metrics.py
   ```
