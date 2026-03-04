#!/usr/bin/env python3
"""
Early Breast Cancer Risk Predictor
===================================
Flask web application using ML models + Explainable AI (SHAP & LIME)
to predict breast cancer risk and explain WHY the prediction was made.

Dataset: Wisconsin Breast Cancer (30 cell nucleus features)
Models:  XGBoost, Random Forest, Logistic Regression
XAI:     SHAP (global + local), LIME (per-instance)
"""

import json
import logging
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import shap
from lime.lime_tabular import LimeTabularExplainer

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# Feature descriptions (medical meaning of each feature)
# ---------------------------------------------------------------------------
FEATURE_DESCRIPTIONS = {
    "mean radius": "Average distance from center to perimeter of the cell nucleus",
    "mean texture": "Standard deviation of gray-scale values in the cell image",
    "mean perimeter": "Average perimeter of the cell nucleus",
    "mean area": "Average area of the cell nucleus",
    "mean smoothness": "Local variation in radius lengths",
    "mean compactness": "Perimeter² / Area − 1.0 (shape regularity)",
    "mean concavity": "Severity of concave portions of the nucleus contour",
    "mean concave points": "Number of concave portions of the nucleus contour",
    "mean symmetry": "Symmetry of the cell nucleus",
    "mean fractal dimension": "Coastline approximation of the nucleus boundary",
    "radius error": "Standard error of distances from center to perimeter",
    "texture error": "Standard error of gray-scale values",
    "perimeter error": "Standard error of the cell perimeter",
    "area error": "Standard error of the cell area",
    "smoothness error": "Standard error of local radius variation",
    "compactness error": "Standard error of perimeter²/area − 1.0",
    "concavity error": "Standard error of concave contour severity",
    "concave points error": "Standard error of concave portion count",
    "symmetry error": "Standard error of nucleus symmetry",
    "fractal dimension error": "Standard error of coastline approximation",
    "worst radius": "Largest distance from center to perimeter (worst cell)",
    "worst texture": "Largest standard deviation of gray-scale values",
    "worst perimeter": "Largest perimeter measurement",
    "worst area": "Largest area measurement",
    "worst smoothness": "Largest local radius variation",
    "worst compactness": "Largest perimeter²/area − 1.0",
    "worst concavity": "Largest concave contour severity",
    "worst concave points": "Largest number of concave portions",
    "worst symmetry": "Largest symmetry measurement",
    "worst fractal dimension": "Largest coastline approximation",
}

# ---------------------------------------------------------------------------
# Global ML state
# ---------------------------------------------------------------------------
ml_state = {
    "models": {},
    "scaler": None,
    "X_train": None,
    "X_test": None,
    "X_train_raw": None,
    "X_test_raw": None,
    "y_train": None,
    "y_test": None,
    "feature_names": None,
    "shap_explainer": None,
    "lime_explainer": None,
    "metrics": {},
    "best_model_name": None,
    "feature_stats": None,
}


# =========================================================================
# ML Pipeline
# =========================================================================
def train_all_models():
    """Train XGBoost, Random Forest, and Logistic Regression on the
    Wisconsin Breast Cancer dataset.  Compute evaluation metrics for each
    model and set up SHAP + LIME explainers."""

    log.info("Loading Wisconsin Breast Cancer dataset …")
    data = load_breast_cancer()
    X = data.data
    y = data.target  # 0 = malignant, 1 = benign
    feature_names = list(data.feature_names)

    # Store raw feature statistics for the UI (min, max, mean, median)
    stats_df = pd.DataFrame(X, columns=feature_names)
    feature_stats = {}
    for col in feature_names:
        feature_stats[col] = {
            "min": float(stats_df[col].min()),
            "max": float(stats_df[col].max()),
            "mean": float(stats_df[col].mean()),
            "median": float(stats_df[col].median()),
            "std": float(stats_df[col].std()),
        }

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    log.info("Training %d samples, testing %d samples", len(X_train), len(X_test))

    # ------- Models -------
    models = {
        "XGBoost": xgb.XGBClassifier(
            eval_metric="logloss",
            random_state=42,
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            use_label_encoder=False,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=10000, random_state=42
        ),
    }

    metrics = {}
    best_auc = -1
    best_model_name = None

    for name, model in models.items():
        log.info("Training %s …", name)
        model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]

        m = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        }
        metrics[name] = m
        log.info("  %s  AUC=%.4f  Acc=%.4f", name, m["roc_auc"], m["accuracy"])

        if m["roc_auc"] > best_auc:
            best_auc = m["roc_auc"]
            best_model_name = name

    log.info("Best model: %s (AUC=%.4f)", best_model_name, best_auc)

    # ------- SHAP explainer (on best model) -------
    best_model = models[best_model_name]
    if best_model_name in ("XGBoost", "Random Forest"):
        shap_explainer = shap.TreeExplainer(best_model)
    else:
        shap_explainer = shap.LinearExplainer(
            best_model, X_train_scaled, feature_names=feature_names
        )

    # ------- LIME explainer -------
    lime_explainer = LimeTabularExplainer(
        training_data=X_train_scaled,
        feature_names=feature_names,
        class_names=["Malignant", "Benign"],
        mode="classification",
        random_state=42,
    )

    # ------- Persist state -------
    ml_state.update(
        {
            "models": models,
            "scaler": scaler,
            "X_train": X_train_scaled,
            "X_test": X_test_scaled,
            "X_train_raw": X_train,
            "X_test_raw": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "feature_names": feature_names,
            "shap_explainer": shap_explainer,
            "lime_explainer": lime_explainer,
            "metrics": metrics,
            "best_model_name": best_model_name,
            "feature_stats": feature_stats,
        }
    )

    log.info("All models trained and explainers initialised.")


def predict_and_explain(feature_values: list[float]) -> dict:
    """Given 30 feature values, predict cancer risk and generate
    SHAP + LIME explanations.

    Returns a dict with prediction, probabilities, per-model results,
    SHAP values, LIME explanation, and top risk factors.
    """
    scaler = ml_state["scaler"]
    models = ml_state["models"]
    feature_names = ml_state["feature_names"]
    best_name = ml_state["best_model_name"]
    best_model = models[best_name]

    # Scale input
    raw = np.array(feature_values).reshape(1, -1)
    scaled = scaler.transform(raw)

    # ------ Per-model predictions ------
    per_model = {}
    for name, model in models.items():
        proba = model.predict_proba(scaled)[0]
        pred = int(model.predict(scaled)[0])
        per_model[name] = {
            "prediction": pred,
            "label": "Benign" if pred == 1 else "Malignant",
            "prob_malignant": round(float(proba[0]), 4),
            "prob_benign": round(float(proba[1]), 4),
        }

    # ------ Best model result ------
    best_pred = per_model[best_name]
    risk_pct = round(best_pred["prob_malignant"] * 100, 1)

    # ------ SHAP explanation ------
    shap_explainer = ml_state["shap_explainer"]
    shap_vals = shap_explainer.shap_values(scaled)

    # shap_vals may be a list (for tree models with binary output) or ndarray
    if isinstance(shap_vals, list):
        # For malignant class (index 0)
        sv = shap_vals[0][0] if len(shap_vals) > 1 else shap_vals[0][0]
    else:
        sv = shap_vals[0]

    # Build per-feature SHAP data
    shap_features = []
    for i, fname in enumerate(feature_names):
        shap_features.append(
            {
                "feature": fname,
                "value": round(float(feature_values[i]), 4),
                "shap_value": round(float(sv[i]), 4),
                "description": FEATURE_DESCRIPTIONS.get(fname, ""),
                "direction": "Increases Risk"
                if sv[i] > 0
                else "Decreases Risk"
                if sv[i] < 0
                else "Neutral",
            }
        )

    # Sort by absolute SHAP value
    shap_features.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

    # ------ LIME explanation ------
    lime_explainer = ml_state["lime_explainer"]
    lime_exp = lime_explainer.explain_instance(
        scaled[0],
        best_model.predict_proba,
        num_features=15,
        num_samples=1000,
    )
    lime_list = lime_exp.as_list()
    lime_features = [
        {"rule": rule, "weight": round(float(weight), 4)} for rule, weight in lime_list
    ]

    # ------ Top risk factors ------
    risk_increasing = [f for f in shap_features if f["shap_value"] > 0][:5]
    risk_decreasing = [f for f in shap_features if f["shap_value"] < 0][:5]

    # ------ Model agreement ------
    predictions = [v["prediction"] for v in per_model.values()]
    agreement = sum(1 for p in predictions if p == best_pred["prediction"]) / len(
        predictions
    )

    return {
        "prediction": best_pred["label"],
        "risk_percentage": risk_pct,
        "prob_malignant": best_pred["prob_malignant"],
        "prob_benign": best_pred["prob_benign"],
        "best_model": best_name,
        "model_agreement": round(agreement * 100, 1),
        "per_model": per_model,
        "shap_features": shap_features,
        "lime_features": lime_features,
        "risk_increasing": risk_increasing,
        "risk_decreasing": risk_decreasing,
        "timestamp": datetime.now().isoformat(),
    }


# =========================================================================
# Routes
# =========================================================================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Accept JSON with 30 feature values and return prediction + explanations."""
    try:
        data = request.get_json(force=True)
        features = data.get("features")
        if features is None or len(features) != 30:
            return jsonify({"error": "Exactly 30 feature values required"}), 400

        features = [float(f) for f in features]
        result = predict_and_explain(features)
        return jsonify(result)
    except Exception as e:
        log.exception("Prediction error")
        return jsonify({"error": str(e)}), 500


@app.route("/api/model-info")
def model_info():
    """Return model performance metrics."""
    return jsonify(
        {
            "metrics": ml_state["metrics"],
            "best_model": ml_state["best_model_name"],
            "feature_count": len(ml_state["feature_names"]),
            "train_size": len(ml_state["X_train"]),
            "test_size": len(ml_state["X_test"]),
        }
    )


@app.route("/api/feature-names")
def feature_names():
    """Return feature names, descriptions, and statistics."""
    names = ml_state["feature_names"]
    stats = ml_state["feature_stats"]
    result = []
    for name in names:
        result.append(
            {
                "name": name,
                "description": FEATURE_DESCRIPTIONS.get(name, ""),
                "stats": stats.get(name, {}),
            }
        )
    return jsonify(result)


@app.route("/api/sample-patients")
def sample_patients():
    """Return a few sample patients from the test set for demo purposes."""
    X_raw = ml_state["X_test_raw"]
    y = ml_state["y_test"]
    feature_names_list = ml_state["feature_names"]

    samples = []
    # Pick 1 malignant and 2 benign
    mal_idx = np.where(y == 0)[0]
    ben_idx = np.where(y == 1)[0]

    chosen = []
    if len(mal_idx) > 0:
        chosen.append(("Sample Patient A (High Risk)", int(mal_idx[0])))
    if len(mal_idx) > 1:
        chosen.append(("Sample Patient B (High Risk)", int(mal_idx[1])))
    if len(ben_idx) > 0:
        chosen.append(("Sample Patient C (Low Risk)", int(ben_idx[0])))
    if len(ben_idx) > 1:
        chosen.append(("Sample Patient D (Low Risk)", int(ben_idx[1])))

    for label, idx in chosen:
        row = X_raw[idx]
        samples.append(
            {
                "label": label,
                "actual": "Malignant" if y[idx] == 0 else "Benign",
                "features": {
                    fname: round(float(row[i]), 4)
                    for i, fname in enumerate(feature_names_list)
                },
            }
        )

    return jsonify(samples)


# =========================================================================
# Startup
# =========================================================================
if __name__ == "__main__":
    train_all_models()
    log.info("Starting Flask server on http://127.0.0.1:5000")
    app.run(debug=False, host="127.0.0.1", port=5000)
