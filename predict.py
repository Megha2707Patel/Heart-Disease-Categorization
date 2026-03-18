"""
Heart Disease Categorization — Inference Script
Load saved models and predict on new patient data.
"""

import numpy as np
import pandas as pd
import joblib
import argparse
import os


# Feature columns expected by the scaler (must match training order after one-hot encoding)
FEATURE_INFO = {
    "age":      "Age of patient (years)",
    "sex":      "Sex: 1 = male, 0 = female",
    "cp":       "Chest pain type: 0=typical angina, 1=atypical angina, 2=non-anginal pain, 3=asymptomatic",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol":     "Serum cholesterol (mg/dL)",
    "fbs":      "Fasting blood sugar > 120 mg/dL: 1=true, 0=false",
    "restecg":  "Resting ECG results: 0=normal, 1=ST-T wave abnormality, 2=left ventricular hypertrophy",
    "thalach":  "Maximum heart rate achieved (bpm)",
    "exang":    "Exercise-induced angina: 1=yes, 0=no",
    "oldpeak":  "ST depression induced by exercise relative to rest",
    "slope":    "Slope of peak exercise ST segment: 0=upsloping, 1=flat, 2=downsloping",
    "ca":       "Number of major vessels colored by fluoroscopy (0–3)",
    "thal":     "Thalassemia: 0=normal, 1=fixed defect, 2=reversible defect",
}


def load_models(models_dir: str = "models"):
    mlp   = joblib.load(os.path.join(models_dir, "mlp.pkl"))
    rf    = joblib.load(os.path.join(models_dir, "random_forest.pkl"))
    xgb   = joblib.load(os.path.join(models_dir, "xgboost.pkl"))
    scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
    return mlp, rf, xgb, scaler


def preprocess_input(raw_input: dict, scaler) -> np.ndarray:
    """
    Convert raw feature dict → one-hot encoded + scaled array.
    Must mirror the preprocessing in train.py.
    """
    df = pd.DataFrame([raw_input])

    cat_cols = ["cp", "restecg", "thal", "slope"]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=False)

    # Align with training columns (fill missing dummies with 0)
    expected_columns = scaler.feature_names_in_ if hasattr(scaler, "feature_names_in_") else None
    if expected_columns is not None:
        for col in expected_columns:
            if col not in df.columns:
                df[col] = 0
        df = df[expected_columns]

    scaled = scaler.transform(df)
    return scaled


def ensemble_predict(mlp, rf, xgb, X, weights=(0.2, 0.4, 0.4), threshold=0.5):
    proba = (
        weights[0] * mlp.predict_proba(X)[:, 1] +
        weights[1] * rf.predict_proba(X)[:, 1] +
        weights[2] * xgb.predict_proba(X)[:, 1]
    )
    pred = (proba >= threshold).astype(int)
    return pred, proba


def predict_single(patient: dict, models_dir: str = "models"):
    """Predict heart disease for a single patient record."""
    mlp, rf, xgb, scaler = load_models(models_dir)
    X = preprocess_input(patient, scaler)
    pred, proba = ensemble_predict(mlp, rf, xgb, X)
    result = "Heart Disease Detected" if pred[0] == 1 else "No Heart Disease"
    print(f"\n[PREDICTION]  {result}")
    print(f"[PROBABILITY] {proba[0]:.4f}")
    return pred[0], proba[0]


def predict_csv(input_csv: str, output_csv: str, models_dir: str = "models"):
    """Predict heart disease for all rows in a CSV file."""
    mlp, rf, xgb, scaler = load_models(models_dir)
    df = pd.read_csv(input_csv)
    preds = []
    probas = []
    for _, row in df.iterrows():
        X = preprocess_input(row.to_dict(), scaler)
        pred, proba = ensemble_predict(mlp, rf, xgb, X)
        preds.append(pred[0])
        probas.append(round(proba[0], 4))
    df["predicted_label"] = preds
    df["predicted_proba"]  = probas
    df["diagnosis"] = df["predicted_label"].map({0: "No Disease", 1: "Heart Disease"})
    df.to_csv(output_csv, index=False)
    print(f"[INFO] Predictions saved to '{output_csv}'")


# ─── Interactive CLI demo ─────────────────────────────────────────────────────

EXAMPLE_PATIENT = {
    "age": 54,
    "sex": 1,
    "cp": 0,
    "trestbps": 130,
    "chol": 250,
    "fbs": 0,
    "restecg": 1,
    "thalach": 140,
    "exang": 0,
    "oldpeak": 1.5,
    "slope": 1,
    "ca": 0,
    "thal": 2,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Heart Disease Prediction Inference")
    parser.add_argument("--input",  type=str, default=None, help="Input CSV file path")
    parser.add_argument("--output", type=str, default="results/predictions.csv")
    parser.add_argument("--models", type=str, default="models")
    args = parser.parse_args()

    if args.input:
        predict_csv(args.input, args.output, args.models)
    else:
        print("[INFO] Running demo prediction on example patient:")
        for k, v in EXAMPLE_PATIENT.items():
            print(f"  {k:12s}: {v}  ({FEATURE_INFO.get(k, '')})")
        predict_single(EXAMPLE_PATIENT, args.models)
