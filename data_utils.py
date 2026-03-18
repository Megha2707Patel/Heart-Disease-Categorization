"""
Heart Disease Categorization — Data Utilities
Helper functions for loading, validating, and splitting the UCI Heart Disease dataset.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE


COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

CATEGORICAL_FEATURES = ["cp", "restecg", "thal", "slope"]

FEATURE_DESCRIPTIONS = {
    "age":      "Age (years)",
    "sex":      "Sex (1=M, 0=F)",
    "cp":       "Chest Pain Type (0–3)",
    "trestbps": "Resting Blood Pressure (mm Hg)",
    "chol":     "Serum Cholesterol (mg/dL)",
    "fbs":      "Fasting Blood Sugar >120mg/dL (1=T, 0=F)",
    "restecg":  "Resting ECG Results",
    "thalach":  "Max Heart Rate Achieved (bpm)",
    "exang":    "Exercise-Induced Angina (1=Y, 0=N)",
    "oldpeak":  "ST Depression (exercise vs. rest)",
    "slope":    "Slope of Peak ST Segment",
    "ca":       "# Major Vessels by Fluoroscopy (0–3)",
    "thal":     "Thalassemia",
    "target":   "Diagnosis (0=No Disease, 1=Disease)",
}


def load_uci_dataset(filepath: str) -> pd.DataFrame:
    """
    Load UCI Heart Disease CSV.
    Accepts both header-less (original UCI format) and headered CSVs.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'.\n"
            "Download it from: https://archive.ics.uci.edu/ml/datasets/Heart+Disease\n"
            "or use: python src/download_data.py"
        )

    # Try to detect header
    first_row = pd.read_csv(filepath, nrows=1, header=None).iloc[0, 0]
    has_header = not str(first_row).replace(".", "").lstrip("-").isdigit()

    if has_header:
        df = pd.read_csv(filepath, na_values="?")
        # Rename to standard names if different
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    else:
        df = pd.read_csv(filepath, header=None, names=COLUMN_NAMES, na_values="?")

    # Binarize multi-class target → 0 or 1
    df["target"] = (df["target"] > 0).astype(int)
    return df


def validate_dataframe(df: pd.DataFrame) -> None:
    """Run basic sanity checks on the dataset."""
    assert "target" in df.columns, "Missing 'target' column."
    assert df.shape[1] >= 14, f"Expected ≥14 columns, got {df.shape[1]}."
    assert df["target"].nunique() <= 2, "Target column has more than 2 unique values after binarization."
    missing_pct = df.isnull().mean() * 100
    high_missing = missing_pct[missing_pct > 30]
    if not high_missing.empty:
        print(f"[WARNING] Features with >30% missing values:\n{high_missing}")


def get_preprocessing_pipeline(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    apply_smote: bool = True,
):
    """
    Full preprocessing pipeline.
    Returns X_train, X_test, y_train, y_test, fitted scaler, feature names.
    """
    X = df.drop("target", axis=1).copy()
    y = df["target"].copy()

    # Impute
    num_cols = [c for c in X.columns if c not in CATEGORICAL_FEATURES]
    cat_cols  = [c for c in CATEGORICAL_FEATURES if c in X.columns]

    X[num_cols] = SimpleImputer(strategy="median").fit_transform(X[num_cols])
    if cat_cols:
        X[cat_cols] = SimpleImputer(strategy="most_frequent").fit_transform(X[cat_cols])

    # One-hot encode
    X = pd.get_dummies(X, columns=cat_cols, drop_first=False)
    feature_names = X.columns.tolist()

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # SMOTE
    if apply_smote:
        smote = SMOTE(random_state=random_state)
        X_train, y_train = smote.fit_resample(X_train, y_train)

    return X_train, X_test, y_train, y_test, scaler, feature_names


def print_class_balance(y, label=""):
    counts = pd.Series(y).value_counts()
    total  = len(y)
    print(f"\n[Class Balance] {label}")
    for cls, cnt in sorted(counts.items()):
        name = "No Disease" if cls == 0 else "Disease"
        print(f"  {name} (class {cls}): {cnt} ({100*cnt/total:.1f}%)")
