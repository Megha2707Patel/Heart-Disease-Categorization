"""
Heart Disease Categorization — Exploratory Data Analysis
Generates visualizations for the UCI Heart Disease dataset.
Run this before training to understand the data.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_utils import load_uci_dataset, FEATURE_DESCRIPTIONS


OUTPUT_DIR = "results/eda"


def setup():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    sns.set_style("whitegrid")
    plt.rcParams.update({"font.size": 11})


# ─────────────────────────────────────────────────────────────────────────────

def plot_target_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    counts = df["target"].value_counts().sort_index()
    labels = ["No Disease", "Heart Disease"]
    colors = ["#4C8CBF", "#E05C5C"]

    axes[0].bar(labels, counts.values, color=colors, edgecolor="black", width=0.5)
    axes[0].set_title("Class Distribution (Count)")
    axes[0].set_ylabel("Number of Patients")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 2, str(v), ha="center", fontweight="bold")

    axes[1].pie(counts.values, labels=labels, colors=colors, autopct="%1.1f%%",
                startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[1].set_title("Class Distribution (%)")

    plt.suptitle("Target Variable Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/01_target_distribution.png", dpi=150)
    plt.close()
    print("  ✓ Target distribution")


def plot_age_analysis(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Histogram
    axes[0].hist(df["age"], bins=20, color="#4C8CBF", edgecolor="white", linewidth=0.5)
    axes[0].set_title("Age Distribution")
    axes[0].set_xlabel("Age (years)")
    axes[0].set_ylabel("Count")

    # Boxplot by target
    df.boxplot(column="age", by="target", ax=axes[1],
               boxprops=dict(color="#4C8CBF"),
               medianprops=dict(color="red", linewidth=2))
    axes[1].set_title("Age by Diagnosis")
    axes[1].set_xticklabels(["No Disease", "Heart Disease"])
    axes[1].set_xlabel("")

    # KDE by target
    for label, color in zip([0, 1], ["#4C8CBF", "#E05C5C"]):
        subset = df[df["target"] == label]["age"]
        subset.plot.kde(ax=axes[2], label=["No Disease", "Heart Disease"][label], color=color)
    axes[2].set_title("Age Density by Diagnosis")
    axes[2].set_xlabel("Age (years)")
    axes[2].legend()

    plt.suptitle("Age Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/02_age_analysis.png", dpi=150)
    plt.close()
    print("  ✓ Age analysis")


def plot_cholesterol_analysis(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(df["chol"], bins=25, color="#E8A838", edgecolor="white")
    axes[0].set_title("Cholesterol Distribution")
    axes[0].set_xlabel("Serum Cholesterol (mg/dL)")
    axes[0].set_ylabel("Count")
    axes[0].axvline(200, color="green", linestyle="--", label="Desirable (<200)")
    axes[0].axvline(239, color="orange", linestyle="--", label="Borderline (200–239)")
    axes[0].axvline(240, color="red", linestyle="--", label="High (≥240)")
    axes[0].legend(fontsize=9)

    sns.boxplot(x="target", y="chol", data=df, ax=axes[1],
                palette=["#4C8CBF", "#E05C5C"])
    axes[1].set_xticklabels(["No Disease", "Heart Disease"])
    axes[1].set_title("Cholesterol by Diagnosis")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Serum Cholesterol (mg/dL)")

    plt.suptitle("Cholesterol Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/03_cholesterol_analysis.png", dpi=150)
    plt.close()
    print("  ✓ Cholesterol analysis")


def plot_chest_pain(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    cp_labels = {0: "Typical\nAngina", 1: "Atypical\nAngina", 2: "Non-Anginal\nPain", 3: "Asymptomatic"}
    df["cp_label"] = df["cp"].map(cp_labels)

    # Count plot
    counts = df.groupby(["cp_label", "target"]).size().unstack()
    counts.plot(kind="bar", ax=axes[0], color=["#4C8CBF", "#E05C5C"], edgecolor="black")
    axes[0].set_title("Chest Pain Type vs Diagnosis")
    axes[0].set_xlabel("Chest Pain Type")
    axes[0].set_ylabel("Count")
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)
    axes[0].legend(["No Disease", "Heart Disease"])

    # Disease rate
    rate = df.groupby("cp_label")["target"].mean() * 100
    axes[1].bar(rate.index, rate.values, color="#9B59B6", edgecolor="black")
    axes[1].set_title("Heart Disease Rate by Chest Pain Type (%)")
    axes[1].set_ylabel("Disease Rate (%)")
    axes[1].set_xlabel("Chest Pain Type")
    for i, v in enumerate(rate.values):
        axes[1].text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")

    plt.suptitle("Chest Pain Type Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/04_chest_pain_analysis.png", dpi=150)
    plt.close()
    print("  ✓ Chest pain analysis")


def plot_blood_pressure(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(df["trestbps"], bins=20, color="#2ECC71", edgecolor="white")
    axes[0].set_title("Resting Blood Pressure Distribution")
    axes[0].set_xlabel("Blood Pressure (mm Hg)")
    axes[0].set_ylabel("Count")

    sns.violinplot(x="target", y="trestbps", data=df, ax=axes[1],
                   palette=["#4C8CBF", "#E05C5C"])
    axes[1].set_xticklabels(["No Disease", "Heart Disease"])
    axes[1].set_title("Blood Pressure by Diagnosis")
    axes[1].set_xlabel("")

    plt.suptitle("Resting Blood Pressure Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/05_blood_pressure_analysis.png", dpi=150)
    plt.close()
    print("  ✓ Blood pressure analysis")


def plot_correlation_matrix(df):
    fig, ax = plt.subplots(figsize=(12, 10))
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="RdYlBu_r", center=0,
        linewidths=0.5, square=True, ax=ax,
        annot_kws={"size": 9}
    )
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/06_correlation_matrix.png", dpi=150)
    plt.close()
    print("  ✓ Correlation matrix")


def plot_numeric_distributions(df):
    numeric_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for i, col in enumerate(numeric_cols):
        for label, color in zip([0, 1], ["#4C8CBF", "#E05C5C"]):
            subset = df[df["target"] == label][col].dropna()
            subset.plot.kde(ax=axes[i], label=["No Disease", "Disease"][label], color=color)
        axes[i].set_title(FEATURE_DESCRIPTIONS.get(col, col))
        axes[i].legend(fontsize=9)
        axes[i].set_xlabel(col)

    axes[-1].set_visible(False)
    plt.suptitle("Feature Distributions by Diagnosis Class", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/07_numeric_distributions.png", dpi=150)
    plt.close()
    print("  ✓ Numeric distributions")


def generate_summary_stats(df):
    summary = df.describe().T
    summary["missing"] = df.isnull().sum()
    summary["missing_%"] = (df.isnull().mean() * 100).round(2)
    summary.to_csv(f"{OUTPUT_DIR}/00_summary_statistics.csv")
    print("  ✓ Summary statistics CSV")
    print("\n[Dataset Overview]")
    print(f"  Records    : {df.shape[0]}")
    print(f"  Features   : {df.shape[1] - 1}")
    print(f"  Target 0   : {(df['target']==0).sum()} ({100*(df['target']==0).mean():.1f}%)")
    print(f"  Target 1   : {(df['target']==1).sum()} ({100*(df['target']==1).mean():.1f}%)")
    print(f"  Missing    : {df.isnull().sum().sum()} values total")


# ─────────────────────────────────────────────────────────────────────────────

def run_full_eda(data_path: str = "data/heart.csv"):
    setup()
    print(f"\n[EDA] Loading data from '{data_path}'...")
    df = load_uci_dataset(data_path)

    print("\n[EDA] Generating plots...")
    generate_summary_stats(df)
    plot_target_distribution(df)
    plot_age_analysis(df)
    plot_cholesterol_analysis(df)
    plot_chest_pain(df)
    plot_blood_pressure(df)
    plot_correlation_matrix(df)
    plot_numeric_distributions(df)

    print(f"\n[EDA] All outputs saved to '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/heart.csv")
    args = parser.parse_args()
    run_full_eda(args.data)
