"""
ML Training Pipeline (v2) -- Context-Aware Drowsiness Detection (31 Features)

Trains and compares Logistic Regression, Gradient Boosted Trees, and Random
Forest using participant-grouped CV, runs SHAP explainability, tunes the GBT
model, calibrates the decision threshold, and exports everything to ml_outputs/.

Run dataset.py first if drowsiness_dataset.csv isn't generated yet.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GroupKFold, GridSearchCV, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, balanced_accuracy_score, ConfusionMatrixDisplay
)
import joblib

warnings.filterwarnings("ignore")
np.random.seed(42)

OUTPUT_DIR = "ml_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Full 31-feature list used by both training and live inference

FEATURE_COLS = [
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
    # Context (7)
    "drive_duration", "time_sin", "time_cos",
    "vehicle_speed", "speed_variance", "brake_count", "stop_count",
]

NORMALIZE_COLS = [
    "steering_entropy", "micro_correction_count", "steering_angle_std",
    "steering_variance", "torque_variance", "inactivity_duration",
    "reaction_latency", "steering_micro_pause",
    "mean_hr", "sdnn", "rmssd", "pnn50", "hr_slope",
    "rr_interval_variance", "mean_resp_rate", "resp_variability",
    "resp_amplitude", "resp_stability", "pressure_variance",
    "cop_shift", "posture_stability_dur", "pressure_change_rate",
]
# Keep time, speed, brakes, and baseline-dev unnormalized so context stays meaningful

LABEL_COL = "drowsiness_label"
GROUP_COL = "participant_id"


# Step 2: Filter out bad sensor quality & impossible physiological readings

def clean_data(df):
    print("\n" + "=" * 70)
    print("  STEP 2: DATA CLEANING")
    print("=" * 70)
    initial = len(df)

    df = df[df["bcg_sqi"] >= 0.3].copy()
    print(f"  After BCG SQI filter: {len(df)} (removed {initial - len(df)})")

    mask = ((df["mean_hr"] >= 40) & (df["mean_hr"] <= 200) &
            (df["sdnn"] >= 5) & (df["sdnn"] <= 300) &
            (df["mean_resp_rate"] >= 4) & (df["mean_resp_rate"] <= 40))
    df = df[mask].copy()
    print(f"  After physiology filter: {len(df)}")

    alert = (df[LABEL_COL] == 0).sum()
    drowsy = (df[LABEL_COL] == 1).sum()
    print(f"  Class balance: Alert={alert} ({alert/len(df)*100:.1f}%), "
          f"Drowsy={drowsy} ({drowsy/len(df)*100:.1f}%)")

    if "driving_context" in df.columns:
        print(f"\n  Context breakdown:")
        for ctx in df["driving_context"].unique():
            sub = df[df["driving_context"] == ctx]
            dr = sub[LABEL_COL].mean() * 100
            print(f"    {ctx:<12s}: {len(sub):5d} rows ({dr:.1f}% drowsy)")

    return df


# Step 3: Z-score physiology & steering against each drive's first 5 minutes
# (Every driver's resting heart rate is different, adhaan per-session norm!)

def session_normalize(df, baseline_minutes=5):
    print("\n" + "=" * 70)
    print("  STEP 3: PER-SESSION NORMALIZATION")
    print("=" * 70)

    def _norm(group_df):
        baseline = group_df[group_df["drive_duration"] <= baseline_minutes]
        if len(baseline) < 3:
            baseline = group_df.head(10)
        for col in NORMALIZE_COLS:
            mu = baseline[col].mean()
            sigma = baseline[col].std()
            if sigma < 1e-6:
                sigma = 1.0
            group_df[col] = (group_df[col] - mu) / sigma
        return group_df

    df = df.groupby("session_id", group_keys=False).apply(_norm)
    print(f"  ✓ Normalized {len(NORMALIZE_COLS)} features per-session")
    return df


# Step 4: Quick EDA plots (correlation heatmap + alert/drowsy histograms)

def run_eda(df):
    print("\n" + "=" * 70)
    print("  STEP 4: EDA")
    print("=" * 70)

    X = df[FEATURE_COLS]

    corr = X.corr()
    fig, ax = plt.subplots(figsize=(18, 15))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.3, ax=ax)
    ax.set_title("Feature Correlation Matrix (31 Features)", fontsize=14,
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_matrix.png"), dpi=150)
    plt.close()
    print(f"  ✓ Saved correlation_matrix.png")

    print("\n  High correlations (|r| > 0.7):")
    for i in range(len(corr)):
        for j in range(i + 1, len(corr)):
            r = corr.iloc[i, j]
            if abs(r) > 0.7:
                print(f"    {corr.index[i]:30s} ↔ {corr.columns[j]:30s} r={r:+.3f}")

    fig, axes = plt.subplots(8, 4, figsize=(22, 32))
    axes = axes.ravel()
    for idx, col in enumerate(FEATURE_COLS):
        if idx >= len(axes):
            break
        ax = axes[idx]
        ax.hist(df[df[LABEL_COL] == 0][col], bins=30, alpha=0.6,
                label="Alert", color="#2196F3", density=True)
        ax.hist(df[df[LABEL_COL] == 1][col], bins=30, alpha=0.6,
                label="Drowsy", color="#F44336", density=True)
        ax.set_title(col, fontsize=9)
        ax.legend(fontsize=7)
    for idx in range(len(FEATURE_COLS), len(axes)):
        axes[idx].set_visible(False)
    plt.suptitle("Feature Distributions: Alert vs Drowsy", fontsize=14,
                 fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_distributions.png"), dpi=150)
    plt.close()
    print(f"  ✓ Saved feature_distributions.png")


# Steps 5-8: Benchmark 3 candidate models with 5-fold GroupKFold (no driver leakage)

def train_and_evaluate(df):
    print("\n" + "=" * 70)
    print("  STEPS 5-8: MODEL TRAINING")
    print("=" * 70)

    X = df[FEATURE_COLS].values
    y = df[LABEL_COL].values
    groups = df[GROUP_COL].values
    contexts = df["driving_context"].values if "driving_context" in df.columns else None

    gkf = GroupKFold(n_splits=5)

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(C=1.0, class_weight="balanced",
                                         max_iter=1000, solver="lbfgs"))
        ]),
        "Gradient Boosted Trees": Pipeline([
            ("model", GradientBoostingClassifier(
                n_estimators=50, max_depth=4, learning_rate=0.1,
                min_samples_leaf=20, subsample=0.8, random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("model", RandomForestClassifier(
                n_estimators=100, max_depth=6, min_samples_leaf=15,
                class_weight="balanced", random_state=42))
        ]),
    }

    results = {}
    for name, pipeline in models.items():
        print(f"\n  ── {name} ──")
        all_y_true, all_y_pred, all_y_prob, all_ctx = [], [], [], []

        for fold, (ti, vi) in enumerate(gkf.split(X, y, groups)):
            pipeline.fit(X[ti], y[ti])
            yp = pipeline.predict(X[vi])
            yb = pipeline.predict_proba(X[vi])[:, 1]
            r = classification_report(y[vi], yp, output_dict=True, zero_division=0)
            print(f"    Fold {fold+1}: Sens={r['1']['recall']:.3f}  "
                  f"Spec={r['0']['recall']:.3f}  "
                  f"AUC={roc_auc_score(y[vi], yb):.3f}")
            all_y_true.extend(y[vi])
            all_y_pred.extend(yp)
            all_y_prob.extend(yb)
            if contexts is not None:
                all_ctx.extend(contexts[vi])

        yt, yp_, yb_ = np.array(all_y_true), np.array(all_y_pred), np.array(all_y_prob)
        r = classification_report(yt, yp_, output_dict=True, zero_division=0)
        results[name] = {
            "sensitivity": r["1"]["recall"],
            "specificity": r["0"]["recall"],
            "auc": roc_auc_score(yt, yb_),
            "balanced_accuracy": balanced_accuracy_score(yt, yp_),
            "y_true": yt, "y_pred": yp_, "y_prob": yb_,
            "contexts": np.array(all_ctx) if all_ctx else None,
        }
        print(f"  ► OVERALL: Sens={r['1']['recall']:.3f}  "
              f"Spec={r['0']['recall']:.3f}  AUC={roc_auc_score(yt, yb_):.3f}")

    # Side-by-side summary table
    print("\n" + "=" * 70)
    print("  MODEL COMPARISON")
    print("=" * 70)
    print(f"  {'Model':<25s} {'Sens':>7s}  {'Spec':>7s}  {'AUC':>7s}  {'BalAcc':>7s}")
    print("  " + "-" * 55)
    for name, r in results.items():
        print(f"  {name:<25s} {r['sensitivity']:>6.3f}  {r['specificity']:>6.3f}  "
              f"{r['auc']:>6.3f}  {r['balanced_accuracy']:>6.3f}")

    # Break down GBT accuracy by road context to catch false-alarm hotspots
    best = results["Gradient Boosted Trees"]
    if best["contexts"] is not None:
        print(f"\n  PER-CONTEXT ACCURACY (GBT):")
        print(f"  {'Context':<12s} {'Sens':>7s}  {'Spec':>7s}  {'Count':>7s}")
        print("  " + "-" * 40)
        for ctx in np.unique(best["contexts"]):
            mask = best["contexts"] == ctx
            yt_c = best["y_true"][mask]
            yp_c = best["y_pred"][mask]
            rc = classification_report(yt_c, yp_c, output_dict=True, zero_division=0)
            sens = rc.get("1", {}).get("recall", 0)
            spec = rc.get("0", {}).get("recall", 0)
            print(f"  {ctx:<12s} {sens:>6.3f}  {spec:>6.3f}  {mask.sum():>7d}")

    # Plots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for idx, (name, r) in enumerate(results.items()):
        cm = confusion_matrix(r["y_true"], r["y_pred"])
        ConfusionMatrixDisplay(cm, display_labels=["Alert", "Drowsy"]).plot(
            ax=axes[idx], cmap="Blues", values_format="d")
        axes[idx].set_title(name, fontsize=12, fontweight="bold")
    plt.suptitle("Confusion Matrices", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"), dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2196F3", "#4CAF50", "#FF9800"]
    for idx, (name, r) in enumerate(results.items()):
        fpr, tpr, _ = roc_curve(r["y_true"], r["y_prob"])
        ax.plot(fpr, tpr, label=f"{name} (AUC={r['auc']:.3f})",
                color=colors[idx], linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("ROC Curves", fontsize=14, fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "roc_curves.png"), dpi=150)
    plt.close()
    print(f"\n  ✓ Saved confusion_matrices.png, roc_curves.png")

    return results


# Step 9: Feature importance + SHAP plots for explainability

def feature_importance_analysis(df):
    print("\n" + "=" * 70)
    print("  STEP 9: FEATURE IMPORTANCE")
    print("=" * 70)

    X, y = df[FEATURE_COLS], df[LABEL_COL]
    gbt = GradientBoostingClassifier(
        n_estimators=50, max_depth=4, learning_rate=0.1,
        min_samples_leaf=20, subsample=0.8, random_state=42)
    gbt.fit(X, y)

    importances = pd.Series(gbt.feature_importances_, index=FEATURE_COLS)
    importances = importances.sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 12))
    colors = ["#4CAF50" if v > 0.02 else "#9E9E9E" for v in importances.values]
    importances.plot(kind="barh", color=colors, ax=ax)
    ax.set_title("Feature Importance (31 Features)", fontsize=14, fontweight="bold")
    ax.axvline(x=0.02, color="red", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance_gbt.png"), dpi=150)
    plt.close()

    print(f"\n  Ranking:")
    for rank, (f, imp) in enumerate(importances[::-1].items(), 1):
        print(f"  {'★' if imp > 0.02 else ' '} {rank:2d}. {f:<30s} {imp:.4f}")

    try:
        import shap
        explainer = shap.TreeExplainer(gbt)
        shap_values = explainer.shap_values(X)
        fig, ax = plt.subplots(figsize=(10, 12))
        shap.summary_plot(shap_values, X, show=False, max_display=31)
        plt.title("SHAP Summary", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "shap_summary.png"), dpi=150,
                    bbox_inches="tight")
        plt.close()
        fig, ax = plt.subplots(figsize=(10, 12))
        shap.summary_plot(shap_values, X, plot_type="bar", show=False, max_display=31)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "shap_bar.png"), dpi=150,
                    bbox_inches="tight")
        plt.close()
        print(f"  ✓ Saved SHAP plots")
    except ImportError:
        print("  (shap not installed)")

    return gbt, importances


# Step 10: Grid search on GBT (405 fits total — konjam patience venum!)

def tune_hyperparameters(df):
    print("\n" + "=" * 70)
    print("  STEP 10: HYPERPARAMETER TUNING")
    print("=" * 70)

    X = df[FEATURE_COLS].values
    y = df[LABEL_COL].values
    groups = df[GROUP_COL].values
    gkf = GroupKFold(n_splits=5)

    pipeline = Pipeline([("model", GradientBoostingClassifier(random_state=42))])
    param_grid = {
        "model__n_estimators": [30, 50, 80],
        "model__max_depth": [3, 4, 5],
        "model__learning_rate": [0.05, 0.1, 0.2],
        "model__min_samples_leaf": [10, 20, 30],
    }
    total = np.prod([len(v) for v in param_grid.values()])
    print(f"  Grid: {total} combos × 5 folds = {total*5} fits")

    grid = GridSearchCV(pipeline, param_grid, cv=gkf, scoring="roc_auc",
                        n_jobs=-1, verbose=0, refit=True)
    grid.fit(X, y, groups=groups)

    print(f"  ✓ Best AUC: {grid.best_score_:.4f}")
    for k, v in grid.best_params_.items():
        print(f"    {k}: {v}")

    return grid.best_estimator_


# Step 11: Pick a probability threshold that keeps sensitivity >= 0.85 without spamming alerts

def calibrate_threshold(df, best_model):
    print("\n" + "=" * 70)
    print("  STEP 11: THRESHOLD CALIBRATION")
    print("=" * 70)

    X = df[FEATURE_COLS].values
    y = df[LABEL_COL].values
    groups = df[GROUP_COL].values
    gkf = GroupKFold(n_splits=5)

    y_prob = cross_val_predict(best_model, X, y, cv=gkf, groups=groups,
                               method="predict_proba")[:, 1]

    print(f"\n  {'Threshold':>9s} {'Sens':>7s} {'Spec':>7s} {'F1':>6s}")
    print("  " + "-" * 35)
    best_threshold, best_f1 = 0.5, 0
    for thresh in [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]:
        yp = (y_prob >= thresh).astype(int)
        r = classification_report(y, yp, output_dict=True, zero_division=0)
        s, f = r["1"]["recall"], r["1"]["f1-score"]
        marker = " ◄" if s >= 0.85 else ""
        print(f"  {thresh:>9.2f} {s:>7.3f} {r['0']['recall']:>7.3f} {f:>6.3f}{marker}")

    for t in np.arange(0.2, 0.8, 0.01):
        yp = (y_prob >= t).astype(int)
        r = classification_report(y, yp, output_dict=True, zero_division=0)
        if r["1"]["recall"] >= 0.85 and r["1"]["f1-score"] > best_f1:
            best_f1 = r["1"]["f1-score"]
            best_threshold = t

    print(f"\n  ✓ Selected threshold: {best_threshold:.2f}")

    # Threshold tradeoff plot
    fig, ax = plt.subplots(figsize=(8, 6))
    thresholds = np.arange(0.1, 0.9, 0.01)
    sl, pl = [], []
    for t in thresholds:
        yp = (y_prob >= t).astype(int)
        r = classification_report(y, yp, output_dict=True, zero_division=0)
        sl.append(r["1"]["recall"])
        pl.append(r["0"]["recall"])
    ax.plot(thresholds, sl, label="Sensitivity", color="#F44336", linewidth=2)
    ax.plot(thresholds, pl, label="Specificity", color="#2196F3", linewidth=2)
    ax.axvline(x=best_threshold, color="black", linestyle=":", label=f"Threshold={best_threshold:.2f}")
    ax.axhline(y=0.85, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Threshold"); ax.set_ylabel("Score")
    ax.set_title("Threshold Calibration", fontsize=14, fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "threshold_calibration.png"), dpi=150)
    plt.close()

    return best_threshold, y_prob


# Step 12: Final cross-validated evaluation at the chosen threshold

def final_evaluation(df, best_model, threshold):
    print("\n" + "=" * 70)
    print("  STEP 12: FINAL EVALUATION")
    print("=" * 70)

    X = df[FEATURE_COLS].values
    y = df[LABEL_COL].values
    groups = df[GROUP_COL].values
    gkf = GroupKFold(n_splits=5)

    y_prob = cross_val_predict(best_model, X, y, cv=gkf, groups=groups,
                               method="predict_proba")[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    print(f"\n  Threshold: {threshold:.2f}")
    print(classification_report(y, y_pred, target_names=["Alert", "Drowsy"], digits=3))
    auc = roc_auc_score(y, y_prob)
    bal_acc = balanced_accuracy_score(y, y_pred)
    print(f"  AUC-ROC: {auc:.4f}  |  Balanced Acc: {bal_acc:.4f}")

    # Per-context breakdown
    if "driving_context" in df.columns:
        print(f"\n  PER-CONTEXT RESULTS (threshold={threshold:.2f}):")
        print(f"  {'Context':<12s} {'Sens':>7s}  {'Spec':>7s}  {'FPR':>7s}  {'N':>6s}")
        print("  " + "-" * 45)
        for ctx in sorted(df["driving_context"].unique()):
            mask = df["driving_context"].values == ctx
            yt_c, yp_c = y[mask], y_pred[mask]
            rc = classification_report(yt_c, yp_c, output_dict=True, zero_division=0)
            sens = rc.get("1", {}).get("recall", 0)
            spec = rc.get("0", {}).get("recall", 0)
            fpr = 1 - spec
            print(f"  {ctx:<12s} {sens:>6.3f}  {spec:>6.3f}  {fpr:>6.3f}  {mask.sum():>6d}")

    # Confusion matrix
    cm = confusion_matrix(y, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=["Alert", "Drowsy"]).plot(
        ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"Final (threshold={threshold:.2f})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "final_confusion_matrix.png"), dpi=150)
    plt.close()

    return {"auc": auc, "balanced_accuracy": bal_acc, "threshold": threshold}


# Step 13: Refit on full data and save model + config artifacts

def export_model(df, best_model, threshold):
    print("\n" + "=" * 70)
    print("  STEP 13: MODEL EXPORT")
    print("=" * 70)

    X, y = df[FEATURE_COLS].values, df[LABEL_COL].values
    best_model.fit(X, y)

    model_path = os.path.join(OUTPUT_DIR, "drowsiness_model_gbt.pkl")
    joblib.dump(best_model, model_path)

    config = {
        "threshold": threshold,
        "feature_columns": FEATURE_COLS,
        "n_features": len(FEATURE_COLS),
        "model_type": "GradientBoostingClassifier",
    }
    config_path = os.path.join(OUTPUT_DIR, "model_config.pkl")
    joblib.dump(config, config_path)

    print(f"  ✓ Model: {model_path} ({os.path.getsize(model_path)/1024:.0f} KB)")
    print(f"  ✓ Config: {config_path}")
    print(f"  Features: {len(FEATURE_COLS)}")
    print(f"  Threshold: {threshold:.2f}")


# Entry point — runs the whole pipeline end to end

def main():
    print("\n" + "█" * 70)
    print("  DROWSINESS DETECTION — ML PIPELINE v2 (Context-Aware)")
    print("  31 features | 3 models | GroupKFold | Per-Context Eval")
    print("█" * 70)

    csv_path = "drowsiness_dataset.csv"
    if not os.path.exists(csv_path):
        print(f"\n  ERROR: {csv_path} not found. Run generate_dataset.py first.")
        return

    df = pd.read_csv(csv_path)
    print(f"\n  Loaded {len(df)} rows × {len(df.columns)} cols")

    df = clean_data(df)
    df = session_normalize(df)
    run_eda(df)
    results = train_and_evaluate(df)
    gbt, imp = feature_importance_analysis(df)
    best_model = tune_hyperparameters(df)
    threshold, y_prob = calibrate_threshold(df, best_model)
    metrics = final_evaluation(df, best_model, threshold)
    export_model(df, best_model, threshold)

    print("\n" + "█" * 70)
    print("  COMPLETE")
    print("█" * 70)
    print(f"  AUC: {metrics['auc']:.4f}  |  BalAcc: {metrics['balanced_accuracy']:.4f}")
    print(f"  Threshold: {metrics['threshold']:.2f}")
    print(f"  Outputs: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
