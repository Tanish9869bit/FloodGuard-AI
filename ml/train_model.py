"""
FloodGuard AI - simulated rain/flow dataset + ML model trainer.

The dataset is physics-based SYNTHETIC data for the scale model
(30 x 20 cm tank, 10 cm critical level). It is not field/real flood data.

Virtual sensors:
  rain inflow (L/min)  = rain intensity (mm/hr) x catchment factor
  drain flow (L/min)   = max drain x (1 - blockage) x sqrt(level / critical)
  rate of rise (cm/min)= (inflow - drain flow) x 1000 / tank area (cm^2)

Small random variations in catchment/drain capacity and sensor noise are
added so the model learns a relationship, not one exact formula.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

HERE = Path(__file__).resolve().parent
SEED = 42
N_ROWS = 12_000
CRITICAL_LEVEL_CM = 10.0
TANK_AREA_CM2 = 30 * 20  # 600 cm^2
FEATURES = [
    "water_level_cm",
    "rate_of_rise_cm_min",
    "rain_intensity_mm_hr",
    "drain_blockage_pct",
    "simulated_drain_flow_l_min",
]
LABELS = ["SAFE", "WATCH", "DANGER"]


def generate_dataset(n=N_ROWS, seed=SEED):
    rng = np.random.default_rng(seed)

    level = rng.beta(2.0, 2.0, n) * 11.5

    rain = np.empty(n)
    r = rng.random(n)
    rain[r < 0.25] = rng.uniform(0, 5, (r < 0.25).sum())
    rain[(r >= 0.25) & (r < 0.60)] = rng.uniform(5, 30, ((r >= 0.25) & (r < 0.60)).sum())
    rain[(r >= 0.60) & (r < 0.85)] = rng.uniform(30, 65, ((r >= 0.60) & (r < 0.85)).sum())
    rain[r >= 0.85] = rng.uniform(65, 110, (r >= 0.85).sum())

    blockage = np.empty(n)
    b = rng.random(n)
    blockage[b < 0.30] = rng.uniform(0, 20, (b < 0.30).sum())
    blockage[(b >= 0.30) & (b < 0.70)] = rng.uniform(20, 60, ((b >= 0.30) & (b < 0.70)).sum())
    blockage[b >= 0.70] = rng.uniform(60, 100, (b >= 0.70).sum())

    # Site-to-site variation (not given to the model).
    catchment_factor = rng.uniform(0.028, 0.034, n)   # L/min per mm/hr, demo scale
    max_drain = rng.uniform(2.0, 2.4, n)              # L/min, demo scale

    inflow = rain * catchment_factor
    drain_true = max_drain * (1 - blockage / 100) * np.sqrt(np.clip(level / CRITICAL_LEVEL_CM, 0, 1))
    rate_true = (inflow - drain_true) * 1000 / TANK_AREA_CM2

    # Observed values = true values + sensor noise.
    level_obs = np.clip(level + rng.normal(0, 0.08, n), 0, 12)
    rain_obs = np.clip(rain + rng.normal(0, np.maximum(0.5, rain * 0.03)), 0, 120)
    blockage_obs = np.clip(blockage + rng.normal(0, 2.0, n), 0, 100)
    drain_obs = np.clip(drain_true * (1 + rng.normal(0, 0.05, n)) + rng.normal(0, 0.02, n), 0, None)
    rate_obs = rate_true + rng.normal(0, 0.05, n)

    minutes = np.where(
        level >= CRITICAL_LEVEL_CM, 0.0,
        np.where(rate_true <= 0.03, 60.0,
                 np.minimum(60.0, (CRITICAL_LEVEL_CM - level) / np.maximum(rate_true, 1e-9))),
    )
    risk = np.where(
        (level >= 8.5) | (minutes <= 2), "DANGER",
        np.where((level >= 5.0) | (minutes <= 10), "WATCH", "SAFE"),
    )

    return pd.DataFrame({
        "sample_id": np.arange(1, n + 1),
        "water_level_cm": level_obs.round(3),
        "rate_of_rise_cm_min": rate_obs.round(3),
        "rain_intensity_mm_hr": rain_obs.round(2),
        "drain_blockage_pct": blockage_obs.round(2),
        "simulated_drain_flow_l_min": drain_obs.round(3),
        "simulated_rain_inflow_l_min": inflow.round(3),  # info only, not a model input
        "minutes_to_critical": minutes.round(2),
        "risk_label": risk,
    })


def tree_to_c(tree, feature_vars, leaf_value, indent="  "):
    """Export a fitted sklearn decision tree as nested if/else C code."""
    t = tree.tree_

    def rec(node, depth):
        pad = indent * depth
        if t.children_left[node] == t.children_right[node]:  # leaf
            return f"{pad}return {leaf_value(t.value[node][0])};\n"
        var = feature_vars[t.feature[node]]
        thr = t.threshold[node]
        return (
            f"{pad}if ({var} <= {thr:.4f}f) {{\n"
            + rec(t.children_left[node], depth + 1)
            + f"{pad}}} else {{\n"
            + rec(t.children_right[node], depth + 1)
            + f"{pad}}}\n"
        )

    return rec(0, 1)


def export_esp32_header(clf_tree, reg_tree, path):
    feature_vars = ["waterLevelCm", "rateOfRiseCmMin", "rainIntensityMmHr",
                    "drainBlockagePct", "drainFlowLMin"]
    params = ("float waterLevelCm, float rateOfRiseCmMin, float rainIntensityMmHr, "
              "float drainBlockagePct, float drainFlowLMin")
    header = f"""#pragma once
// FloodGuard AI - ML model exported for ESP32 (decision trees, depth <= 7).
// Trained on physics-based synthetic data for the scale model.
// Thresholds are configurable demo values, not certified safety limits.
// Risk classes: 0 = SAFE, 1 = WATCH, 2 = DANGER.

inline int predictFloodRiskClass({params}) {{
{tree_to_c(clf_tree, feature_vars, lambda v: str({{"SAFE": 0, "WATCH": 1, "DANGER": 2}}[clf_tree.classes_[int(np.argmax(v))]]))}}}

inline float predictMinutesToCritical({params}) {{
{tree_to_c(reg_tree, feature_vars, lambda v: f"{v[0]:.2f}f")}}}

inline const char* floodRiskName(int riskClass) {{
  if (riskClass == 2) return "DANGER";
  if (riskClass == 1) return "WATCH";
  return "SAFE";
}}
"""
    path.write_text(header)


def main():
    df = generate_dataset()
    df.to_csv(HERE / "floodguard_dataset.csv", index=False)

    X = df[FEATURES]
    y_class = df["risk_label"]
    y_minutes = df["minutes_to_critical"]
    X_train, X_test, yc_train, yc_test, ym_train, ym_test = train_test_split(
        X, y_class, y_minutes, test_size=0.20, random_state=SEED, stratify=y_class)

    # Main model (laptop/dashboard): Random Forest.
    rf_clf = RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2,
                                    random_state=SEED, n_jobs=-1)
    rf_clf.fit(X_train, yc_train)
    rf_reg = RandomForestRegressor(n_estimators=200, max_depth=16, min_samples_leaf=2,
                                   random_state=SEED, n_jobs=-1)
    rf_reg.fit(X_train, ym_train)

    # ESP32 model: small decision trees that export to plain C if/else.
    tree_clf = DecisionTreeClassifier(max_depth=7, min_samples_leaf=20, random_state=SEED)
    tree_clf.fit(X_train, yc_train)
    tree_reg = DecisionTreeRegressor(max_depth=7, min_samples_leaf=20, random_state=SEED)
    tree_reg.fit(X_train, ym_train)
    export_esp32_header(tree_clf, tree_reg, HERE / "esp32_model.h")

    joblib.dump({
        "classifier": rf_clf,
        "regressor": rf_reg,
        "features": FEATURES,
        "labels": LABELS,
        "critical_level_cm": CRITICAL_LEVEL_CM,
        "note": "Trained on physics-based synthetic scale-model data, not field data.",
    }, HERE / "floodguard_model.joblib")

    pred_class = rf_clf.predict(X_test)
    pred_minutes = rf_reg.predict(X_test)
    near = ym_test < 30
    metrics = {
        "dataset_rows": int(len(df)),
        "class_distribution": df["risk_label"].value_counts().to_dict(),
        "random_forest_accuracy": round(float(accuracy_score(yc_test, pred_class)), 4),
        "esp32_tree_accuracy": round(float(accuracy_score(yc_test, tree_clf.predict(X_test))), 4),
        "classification_report": classification_report(yc_test, pred_class, output_dict=True),
        "minutes_mae_all": round(float(mean_absolute_error(ym_test, pred_minutes)), 3),
        "minutes_mae_under_30min": round(float(mean_absolute_error(ym_test[near], pred_minutes[near])), 3),
        "feature_importance": {f: round(float(v), 4)
                               for f, v in zip(FEATURES, rf_clf.feature_importances_)},
    }
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
