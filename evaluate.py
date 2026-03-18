"""
Heart Disease Categorization — Evaluation Utilities
Metrics, plots, and reporting helpers shared across training and inference.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)


# ─────────────────────────────────────────────────────────────────────────────
# Metric Calculation
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Compute classification metrics and return as a dict."""
    return {
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_true, y_proba), 4) if y_proba is not None else None,
    }


def print_metrics(name: str, metrics: dict) -> None:
    width = 50
    print(f"\n{'='*width}")
    print(f"  {name}")
    print(f"{'='*width}")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1 Score  : {metrics['f1']:.4f}")
    if metrics.get("roc_auc"):
        print(f"  ROC-AUC   : {metrics['roc_auc']:.4f}")


def evaluate_and_print(name: str, y_true, y_pred, y_proba=None) -> dict:
    """Compute metrics, print them, and return the dict."""
    metrics = compute_metrics(y_true, y_pred, y_proba)
    print_metrics(name, metrics)
    print(classification_report(y_true, y_pred,
                                 target_names=["No Disease", "Heart Disease"]))
    return {"model": name, **metrics}


# ─────────────────────────────────────────────────────────────────────────────
# Confusion Matrix
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    name: str, y_true, y_pred, output_dir: str = "results", show: bool = False
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Disease", "Disease"],
        yticklabels=["No Disease", "Disease"],
        ax=ax,
        linewidths=1, linecolor="white"
    )
    ax.set_title(f"Confusion Matrix — {name}")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")

    # Annotate with derived stats
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    plt.figtext(0.5, -0.04,
                f"Sensitivity (Recall): {sensitivity:.3f}   Specificity: {specificity:.3f}",
                ha="center", fontsize=9, color="gray")

    plt.tight_layout()
    safe = name.replace(" ", "_").replace("(", "").replace(")", "").lower()
    path = os.path.join(output_dir, f"cm_{safe}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# ROC Curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_curves(
    model_probas: dict,     # {"Model Name": y_proba_array, ...}
    y_true,
    output_dir: str = "results",
    show: bool = False,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    colors = ["#4C8CBF", "#E8A838", "#E05C5C", "#2ECC71", "#9B59B6"]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier (AUC = 0.50)")

    for (name, proba), color in zip(model_probas.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC = {auc:.3f})")

    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
    ax.set_title("ROC Curves — Model Comparison", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "roc_curves.png"), dpi=150)
    if show:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Feature Importance
# ─────────────────────────────────────────────────────────────────────────────

def plot_feature_importance(
    model,
    feature_names: list,
    top_n: int = 15,
    output_dir: str = "results",
    title: str = "Feature Importances",
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        range(len(indices)),
        importances[indices],
        color=plt.cm.Blues(np.linspace(0.4, 0.9, len(indices)))[::-1],
        edgecolor="black", linewidth=0.5
    )
    ax.set_xticks(range(len(indices)))
    ax.set_xticklabels([feature_names[i] for i in indices], rotation=45, ha="right")
    ax.set_ylabel("Relative Importance")
    ax.set_title(f"Top {top_n} {title}", fontsize=13, fontweight="bold")

    # Value labels on bars
    for bar, imp in zip(bars, importances[indices]):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.001,
                f"{imp:.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "feature_importance.png"), dpi=150)
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Summary Table
# ─────────────────────────────────────────────────────────────────────────────

def save_results_table(results: list, output_dir: str = "results") -> pd.DataFrame:
    """Save a DataFrame of model metrics to CSV and print a formatted table."""
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(results).round(4)

    # Highlight best values
    print("\n\n[RESULTS SUMMARY]")
    print(df.to_string(index=False))

    df.to_csv(os.path.join(output_dir, "model_comparison.csv"), index=False)
    print(f"\n[INFO] Results table saved to '{output_dir}/model_comparison.csv'")
    return df
