"""
Heart Disease Categorization — Dataset Downloader
Downloads the UCI Heart Disease dataset from the UCI ML Repository.
"""

import os
import urllib.request
import pandas as pd


DATA_DIR = "data"

# UCI Heart Disease dataset (Cleveland, the most commonly used subset)
SOURCES = [
    (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
        "heart_cleveland.csv",
    ),
]

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]


def download_and_prepare():
    os.makedirs(DATA_DIR, exist_ok=True)
    raw_path    = os.path.join(DATA_DIR, "heart_cleveland_raw.csv")
    output_path = os.path.join(DATA_DIR, "heart.csv")

    if os.path.exists(output_path):
        print(f"[INFO] Dataset already exists at '{output_path}'. Skipping download.")
        return output_path

    url, filename = SOURCES[0]
    raw_path = os.path.join(DATA_DIR, filename)

    print(f"[INFO] Downloading from {url} ...")
    try:
        urllib.request.urlretrieve(url, raw_path)
        print(f"[INFO] Raw file saved to '{raw_path}'")
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")
        print(
            "\nManual download instructions:\n"
            "  1. Visit: https://archive.ics.uci.edu/ml/datasets/Heart+Disease\n"
            "  2. Download 'processed.cleveland.data'\n"
            f"  3. Place it in the '{DATA_DIR}/' folder and rename to 'heart.csv'\n"
            "  4. The file uses '?' for missing values — this is handled automatically.\n"
        )
        return None

    # Load and save with clean header
    df = pd.read_csv(raw_path, header=None, names=COLUMN_NAMES, na_values="?")
    df["target"] = (df["target"] > 0).astype(int)
    df.to_csv(output_path, index=False)
    print(f"[INFO] Cleaned dataset saved to '{output_path}'")
    print(f"[INFO] Shape: {df.shape}  |  Missing values: {df.isnull().sum().sum()}")
    return output_path


if __name__ == "__main__":
    download_and_prepare()
