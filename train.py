"""
Heart Disease Categorization - Main Training Pipeline
Authors: Kanishk Devda, Megha Patel, Yash Pol
Dataset: UCI Heart Disease Dataset (303 records, 14 attributes)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, classification_report
)
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE

import xgboost as xgb
import joblib


# ─────────────────────────────────────────────
# 1. Data Loading
# ─────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """Load the UCI Heart Disease dataset."""
    columns = [
        "age", "sex", "cp", "trestbps", "chol",
        "fbs", "restecg", "thalach", "exang",
        "oldpeak", "slope", "ca", "thal", "target"
    ]
    df = pd.read_csv(filepath, header=None, names=columns, na_values="?")
    # Binarize target: 0 = no disease, 1 = disease
    df["target"] = (df["target"] > 0).astype(int)
    print(f"[INFO] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


# ─────────────────────────────────────────────
# 2. EDA
# ─────────────────────────────────────────────

def run_eda(df: pd.DataFrame, output_dir: str = "results/eda") -> None:
    """Generate EDA plots and save them."""
    os.makedirs(output_dir, exist_ok=True)

    # Age distribution
    plt.figure(figsize=(8, 4))
    sns.histplot(df["age"], bins=20, kde=True, color="steelblue")
    plt.title("Age Distribution of Patients")
    plt.xlabel("Age")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/age_distribution.png", dpi=150)
    plt.close()

    # Cholesterol distribution
    plt.figure(figsize=(8, 4))
    sns.histplot(df["chol"], bins=25, kde=True, color="tomato")
    plt.title("Cholesterol Distribution")
    plt.xlabel("Serum Cholesterol (mg/dL)")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/cholesterol_distribution.png", dpi=150)
    plt.close()

    # Correlation heatmap
    plt.figure(figsize=(10, 8))
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/correlation_matrix.png", dpi=150)
    plt.close()

    # Target distribution
    plt.figure(figsize=(5, 4))
    df["target"].value_counts().plot(kind="bar", color=["steelblue", "tomato"], edgecolor="black")
    plt.title("Target Class Distribution")
    plt.xticks([0, 1], ["No Disease", "Disease"], rotation=0)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/target_distribution.png", dpi=150)
    plt.close()

    # Chest pain type vs target
    plt.figure(figsize=(8, 5))
    sns.countplot(x="cp", hue="target", data=df, palette=["steelblue", "tomato"])
    plt.title("Chest Pain Type vs Heart Disease")
    plt.xlabel("Chest Pain Type (0–3)")
    plt.legend(["No Disease", "Disease"])
    plt.tight_layout()
    plt.savefig(f"{output_dir}/chest_pain_vs_target.png", dpi=150)
    plt.close()

    print(f"[INFO] EDA plots saved to '{output_dir}/'")


# ─────────────────────────────────────────────
# 3. Preprocessing
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    """
    Steps:
      1. Impute missing values (median for numeric, mode for categorical)
      2. One-hot encode categorical features (cp, restecg, thal, slope)
      3. StandardScaler on numeric features
      4. SMOTE to address class imbalance
    Returns X_train, X_test, y_train, y_test, scaler
    """
    # Separate features and target
    X = df.drop("target", axis=1)
    y = df["target"]

    # Impute missing values
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = ["cp", "restecg", "thal", "slope"]

    num_imputer = SimpleImputer(strategy="median")
    X[num_cols] = num_imputer.fit_transform(X[num_cols])

    cat_imputer = SimpleImputer(strategy="most_frequent")
    X[cat_cols] = cat_imputer.fit_transform(X[cat_cols])

    # One-hot encode categorical features
    X = pd.get_dummies(X, columns=cat_cols, drop_first=False)

    # Train/test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Standard scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # SMOTE on training set
    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    print(f"[INFO] After SMOTE — Training: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, scaler, list(X.columns)


# ─────────────────────────────────────────────
# 4. Model Training
# ─────────────────────────────────────────────

def train_mlp(X_train, y_train) -> MLPClassifier:
    """
    Multi-Layer Perceptron:
      Input → 128 ReLU → 64 ReLU + Dropout(0.5 via alpha) → Sigmoid Output
    """
    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=0.001,          # L2 regularization (approximates dropout effect)
        max_iter=100,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
        verbose=False
    )
    mlp.fit(X_train, y_train)
    print("[INFO] MLP training complete.")
    return mlp


def train_random_forest(X_train, y_train) -> RandomForestClassifier:
    """Random Forest with GridSearchCV hyperparameter tuning."""
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 5, 10, 15],
        "min_samples_split": [2, 5],
    }
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(rf, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
    grid_search.fit(X_train, y_train)
    best_rf = grid_search.best_estimator_
    print(f"[INFO] Random Forest best params: {grid_search.best_params_}")
    return best_rf


def train_xgboost(X_train, y_train) -> xgb.XGBClassifier:
    """XGBoost classifier with cross-validation tuning."""
    xgb_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        verbosity=0
    )
    xgb_model.fit(X_train, y_train)
    print("[INFO] XGBoost training complete.")
    return xgb_model


# ─────────────────────────────────────────────
# 5. Ensemble (Weighted Average)
# ─────────────────────────────────────────────

def ensemble_predict_proba(models, weights, X):
    """
    Weighted average of predicted probabilities from multiple models.
    models  : list of fitted classifiers
    weights : list of floats (must sum to 1)
    """
    assert len(models) == len(weights), "Number of models and weights must match."
    weighted_proba = np.zeros(len(X))
    for model, w in zip(models, weights):
        weighted_proba += w * model.predict_proba(X)[:, 1]
    return weighted_proba


def ensemble_predict(models, weights, X, threshold=0.5):
    proba = ensemble_predict_proba(models, weights, X)
    return (proba >= threshold).astype(int)


# ─────────────────────────────────────────────
# 6. Evaluation
# ─────────────────────────────────────────────

def evaluate_model(name, y_true, y_pred, y_proba=None):
    """Print and return a dictionary of evaluation metrics."""
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    auc  = roc_auc_score(y_true, y_proba) if y_proba is not None else float("nan")

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(classification_report(y_true, y_pred, target_names=["No Disease", "Disease"]))

    return {"model": name, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "roc_auc": auc}


def plot_confusion_matrix(name, y_true, y_pred, output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"])
    plt.title(f"Confusion Matrix — {name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    safe_name = name.replace(" ", "_").lower()
    plt.savefig(f"{output_dir}/cm_{safe_name}.png", dpi=150)
    plt.close()


def plot_roc_curves(model_results: dict, y_true, output_dir="results"):
    """Plot ROC curves for all models on a single figure."""
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(8, 6))
    for name, proba in model_results.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — All Models")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/roc_curves.png", dpi=150)
    plt.close()
    print(f"[INFO] ROC curves saved to '{output_dir}/roc_curves.png'")


def plot_feature_importance(rf_model, feature_names, output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(indices)), importances[indices], color="steelblue")
    plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha="right")
    plt.title("Top 15 Feature Importances (Random Forest)")
    plt.ylabel("Importance")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/feature_importance.png", dpi=150)
    plt.close()
    print(f"[INFO] Feature importance plot saved.")


# ─────────────────────────────────────────────
# 7. Main
# ─────────────────────────────────────────────

def main():
    DATA_PATH   = "data/heart.csv"
    MODELS_DIR  = "models"
    RESULTS_DIR = "results"
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Load data
    df = load_data(DATA_PATH)
    print("\n[INFO] Data Overview:")
    print(df.describe())
    print(f"\n[INFO] Missing values:\n{df.isnull().sum()}")

    # EDA
    run_eda(df, output_dir=f"{RESULTS_DIR}/eda")

    # Preprocess
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(df)

    # Train individual models
    print("\n[INFO] Training models...")
    mlp = train_mlp(X_train, y_train)
    rf  = train_random_forest(X_train, y_train)
    xgb_model = train_xgboost(X_train, y_train)

    # Individual predictions
    models = {
        "MLP":           (mlp,       mlp.predict(X_test),       mlp.predict_proba(X_test)[:, 1]),
        "Random Forest": (rf,        rf.predict(X_test),        rf.predict_proba(X_test)[:, 1]),
        "XGBoost":       (xgb_model, xgb_model.predict(X_test), xgb_model.predict_proba(X_test)[:, 1]),
    }

    # Ensemble
    weights = [0.2, 0.4, 0.4]   # MLP gets lower weight due to lower performance
    ens_proba = ensemble_predict_proba([mlp, rf, xgb_model], weights, X_test)
    ens_pred  = ensemble_predict([mlp, rf, xgb_model], weights, X_test)

    # Evaluate all
    all_metrics = []
    roc_data = {}

    for name, (model, y_pred, y_proba) in models.items():
        metrics = evaluate_model(name, y_test, y_pred, y_proba)
        all_metrics.append(metrics)
        plot_confusion_matrix(name, y_test, y_pred, RESULTS_DIR)
        roc_data[name] = y_proba

    # Ensemble evaluation
    ens_metrics = evaluate_model("Ensemble (Final)", y_test, ens_pred, ens_proba)
    all_metrics.append(ens_metrics)
    plot_confusion_matrix("Ensemble (Final)", y_test, ens_pred, RESULTS_DIR)
    roc_data["Ensemble"] = ens_proba

    # Summary table
    results_df = pd.DataFrame(all_metrics)
    results_df = results_df.round(4)
    print("\n\n[RESULTS SUMMARY]")
    print(results_df.to_string(index=False))
    results_df.to_csv(f"{RESULTS_DIR}/model_comparison.csv", index=False)

    # Plots
    plot_roc_curves(roc_data, y_test, RESULTS_DIR)
    plot_feature_importance(rf, feature_names, RESULTS_DIR)

    # Save models
    joblib.dump(mlp,       f"{MODELS_DIR}/mlp.pkl")
    joblib.dump(rf,        f"{MODELS_DIR}/random_forest.pkl")
    joblib.dump(xgb_model, f"{MODELS_DIR}/xgboost.pkl")
    joblib.dump(scaler,    f"{MODELS_DIR}/scaler.pkl")
    print(f"\n[INFO] Models saved to '{MODELS_DIR}/'")


if __name__ == "__main__":
    main()
