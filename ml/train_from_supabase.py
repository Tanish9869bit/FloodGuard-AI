"""
FloodGuard AI - retrain ML model with real Supabase readings.

How it works:
  1. Loads the 12,000-row synthetic dataset (../FloodGuard-AI-ML/).
  2. Downloads real readings your ESP32 uploaded to Supabase.
  3. Labels real rows with the same safety rules used for the synthetic
     data (level / rate thresholds). NOTE: we never train on the model's
     own past predictions - that would be circular.
  4. Trains Random Forest (laptop) + small decision trees (ESP32),
     weighting real rows x5 so your tank's behaviour matters.
  5. Exports esp32_model_v2.h - copy it into the sketch folder as
     esp32_model.h and re-upload.
  6. Records the run in the Supabase training_runs table.

Setup (laptop only, never on ESP32):
  pip install numpy pandas scikit-learn requests
  export SUPABASE_URL=https://YOUR_PROJECT_REF.supabase.co
  export SUPABASE_SERVICE_ROLE_KEY=...   # from Project Settings -> API
  python train_from_supabase.py
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

HERE = Path(__file__).resolve().parent
SYNTHETIC_CSV = HERE.parent / "FloodGuard-AI-ML" / "floodguard_dataset.csv"
FEATURES = [
    "water_level_cm",
    "rate_of_rise_cm_min",
    "rain_intensity_mm_hr",
    "drain_blockage_pct",
    "simulated_drain_flow_l_min",
]
CRITICAL_CM = 10.0
REAL_ROW_WEIGHT = 5


def supabase_headers(key):
    # Secret/service_role key on apikey header only (new sb_secret_
    # keys are rejected as Authorization Bearer - "Invalid JWT").
    return {
        "apikey": key,
        "Content-Type": "application/json",
    }


def fetch_readings(url, key):
    rows, offset, page = [], 0, 1000
    while True:
        r = requests.get(
            f"{url}/rest/v1/readings",
            headers=supabase_headers(key),
            params={
                "select": "level_cm,rate_cm_min,rain_mm_hr,blockage_pct,"
                          "drain_flow_l_min,fault,mode",
                "fault": "eq.false",
                # Only electrode-mode rows are real tank data. Simulation
                # rows prove cloud logging works but must never train.
                "mode": "eq.electrode",
                "order": "created_at.asc",
                "limit": page,
                "offset": offset,
            },
            timeout=30,
        )
        r.raise_for_status()
        batch = r.json()
        rows.extend(batch)
        if len(batch) < page:
            return rows
        offset += page


def label_rows(df):
    """Same labelling rules as the synthetic dataset generator."""
    rate = df["rate_of_rise_cm_min"].to_numpy()
    level = df["water_level_cm"].to_numpy()
    minutes = np.where(
        level >= CRITICAL_CM, 0.0,
        np.where(rate <= 0.03, 60.0,
                 np.minimum(60.0, (CRITICAL_CM - level) / np.maximum(rate, 1e-9))),
    )
    risk = np.where(
        (level >= 8.5) | (minutes <= 2), "DANGER",
        np.where((level >= 5.0) | (minutes <= 10), "WATCH", "SAFE"),
    )
    df = df.copy()
    df["minutes_to_critical"] = np.round(minutes, 2)
    df["risk_label"] = risk
    return df


def tree_to_c(tree, feature_vars, leaf_value, indent="  "):
    t = tree.tree_

    def rec(node, depth):
        pad = indent * depth
        if t.children_left[node] == t.children_right[node]:
            return f"{pad}return {leaf_value(t.value[node][0])};\n"
        var = feature_vars[t.feature[node]]
        return (
            f"{pad}if ({var} <= {t.threshold[node]:.4f}f) {{\n"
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
    # Map through the trained class order - never assume alphabetical.
    code = {"SAFE": 0, "WATCH": 1, "DANGER": 2}
    header = f"""#pragma once
// FloodGuard AI - ML model v2, retrained with Supabase readings.
// Risk classes: 0 = SAFE, 1 = WATCH, 2 = DANGER.

inline int predictFloodRiskClass({params}) {{
{tree_to_c(clf_tree, feature_vars, lambda v: str(code[clf_tree.classes_[int(np.argmax(v))]]))}}}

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
    url = os.environ["SUPABASE_URL"].rstrip("/")
    key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]

    synthetic = pd.read_csv(SYNTHETIC_CSV)[FEATURES + ["minutes_to_critical", "risk_label"]]
    synthetic["source"] = "synthetic"

    raw = fetch_readings(url, key)
    print(f"Downloaded {len(raw)} readings from Supabase")
    if raw:
        real = pd.DataFrame(raw).rename(columns={
            "level_cm": "water_level_cm",
            "rate_cm_min": "rate_of_rise_cm_min",
            "rain_mm_hr": "rain_intensity_mm_hr",
            "blockage_pct": "drain_blockage_pct",
            "drain_flow_l_min": "simulated_drain_flow_l_min",
        })[FEATURES].dropna()
        real = real[(real["water_level_cm"] >= 0) & (real["water_level_cm"] <= 12)]
        real = label_rows(real)
        real["source"] = "real"
    else:
        real = synthetic.iloc[0:0].copy()

    if len(real) < 200:
        print(f"WARNING: only {len(real)} usable real rows. Model will mostly "
              "reflect synthetic data - run more tank tests and retrain.")

    data = pd.concat([synthetic, real], ignore_index=True)
    weights = np.where(data["source"] == "real", REAL_ROW_WEIGHT, 1)

    X_train, X_test, yc_train, yc_test, ym_train, ym_test, w_train, _ = train_test_split(
        data[FEATURES], data["risk_label"], data["minutes_to_critical"], weights,
        test_size=0.20, random_state=42, stratify=data["risk_label"])

    rf_clf = RandomForestClassifier(n_estimators=200, max_depth=16,
                                    min_samples_leaf=2, random_state=42, n_jobs=-1)
    rf_clf.fit(X_train, yc_train, sample_weight=w_train)
    rf_reg = RandomForestRegressor(n_estimators=200, max_depth=16,
                                   min_samples_leaf=2, random_state=42, n_jobs=-1)
    rf_reg.fit(X_train, ym_train, sample_weight=w_train)

    tree_clf = DecisionTreeClassifier(max_depth=7, min_samples_leaf=20, random_state=42)
    tree_clf.fit(X_train, yc_train, sample_weight=w_train)
    tree_reg = DecisionTreeRegressor(max_depth=7, min_samples_leaf=20, random_state=42)
    tree_reg.fit(X_train, ym_train, sample_weight=w_train)
    export_esp32_header(tree_clf, tree_reg, HERE / "esp32_model_v2.h")

    metrics = {
        "synthetic_rows": int(len(synthetic)),
        "real_rows": int(len(real)),
        "random_forest_accuracy": round(float(accuracy_score(yc_test, rf_clf.predict(X_test))), 4),
        "esp32_tree_accuracy": round(float(accuracy_score(yc_test, tree_clf.predict(X_test))), 4),
        "minutes_mae": round(float(mean_absolute_error(ym_test, rf_reg.predict(X_test))), 3),
        "note": "Held-out synthetic+real mix, rule-labelled. Not field accuracy.",
    }
    (HERE / "metrics_v2.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print("Wrote esp32_model_v2.h - copy into sketch folder as esp32_model.h")

    r = requests.post(
        f"{url}/rest/v1/training_runs",
        headers={**supabase_headers(key), "Prefer": "return=minimal"},
        json={
            "model_version": "v2-supabase",
            "synthetic_rows": metrics["synthetic_rows"],
            "real_rows": metrics["real_rows"],
            "accuracy": metrics["esp32_tree_accuracy"],
            "minutes_mae": metrics["minutes_mae"],
            "notes": metrics["note"],
        },
        timeout=30,
    )
    print("training_runs insert:", r.status_code)


if __name__ == "__main__":
    main()
