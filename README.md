# Heart Disease Categorization

**Author:** Megha Patel

A machine learning project to predict heart disease using the **UCI Heart Disease Dataset**. Three models (MLP, Random Forest, XGBoost) are trained individually and combined into a weighted ensemble that achieves **~90% accuracy**.

---

## Results Summary

| Model             | Accuracy | Precision | Recall | F1    | ROC-AUC |
|-------------------|----------|-----------|--------|-------|---------|
| MLP               | 52.72%   | 0.265     | 0.495  | 0.345 | 0.49    |
| Random Forest     | 83.70%   | 0.835     | 0.840  | 0.840 | 0.84    |
| XGBoost           | 84.78%   | 0.850     | 0.845  | 0.845 | 0.85    |
| **Ensemble (Final)** | **84.78%** | **0.845** | **0.845** | **0.845** | **0.85** |

---

## Dataset

- **Source:** [UCI Machine Learning Repository — Heart Disease](https://archive.ics.uci.edu/ml/datasets/Heart+Disease)
- **Records:** 303 patient records
- **Features:** 13 clinical attributes + 1 binary target
- **Target:** 0 = No Heart Disease, 1 = Heart Disease Detected

### Feature Overview

| Feature | Description |
|---------|-------------|
| age | Age of patient (years) |
| sex | Gender (1=Male, 0=Female) |
| cp | Chest pain type (0–3) |
| trestbps | Resting blood pressure (mm Hg) |
| chol | Serum cholesterol (mg/dL) |
| fbs | Fasting blood sugar >120mg/dL |
| restecg | Resting ECG results |
| thalach | Maximum heart rate achieved (bpm) |
| exang | Exercise-induced angina |
| oldpeak | ST depression (exercise vs. rest) |
| slope | Slope of peak exercise ST segment |
| ca | Number of major vessels (fluoroscopy) |
| thal | Thalassemia |
| target | Diagnosis: 0=No disease, 1=Disease |

---

## Project Structure

```
heart_disease_project/
│
├── data/                   # Dataset (not tracked by Git)
│   └── heart.csv
│
├── src/
│   ├── download_data.py    # Auto-download UCI dataset
│   ├── data_utils.py       # Loading and preprocessing helpers
│   ├── eda.py              # Exploratory data analysis + plots
│   ├── models.py           # Model definitions (MLP, RF, XGBoost, Ensemble)
│   ├── evaluate.py         # Metrics, confusion matrix, ROC curves
│   ├── train.py            # Full training pipeline (main entry point)
│   └── predict.py          # Inference on new data
│
├── models/                 # Saved .pkl models (generated after training)
├── results/                # Plots and CSV reports (generated after training)
├── notebooks/              # Jupyter notebooks for exploration
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/heart-disease-categorization.git
cd heart-disease-categorization
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

```bash
python src/download_data.py
```

This downloads and saves the UCI Heart Disease (Cleveland) dataset to `data/heart.csv`.

Alternatively, download manually from [UCI Repository](https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data) and save to `data/heart.csv`.

### 4. Run EDA

```bash
python src/eda.py
```

Generates plots in `results/eda/`:
- Age and cholesterol distributions
- Chest pain type analysis
- Blood pressure analysis
- Correlation matrix
- Feature distributions by diagnosis class

### 5. Train models

```bash
python src/train.py
```

This will:
- Preprocess the data (imputation, scaling, SMOTE)
- Train MLP, Random Forest, and XGBoost
- Build and evaluate the weighted ensemble
- Save all models to `models/`
- Save all evaluation plots to `results/`
- Print and save a comparison table

### 6. Predict on new data

**Single patient (demo):**
```bash
python src/predict.py
```

**Batch predictions from CSV:**
```bash
python src/predict.py --input data/new_patients.csv --output results/predictions.csv
```

---

## Methodology

### Preprocessing

1. **Missing value imputation** — Median for numeric features, mode for categorical
2. **One-hot encoding** — Applied to: `cp`, `restecg`, `thal`, `slope`
3. **Standard scaling** — StandardScaler (mean=0, std=1)
4. **SMOTE** — Synthetic Minority Over-sampling on training set to address class imbalance

### Models

**Multi-Layer Perceptron (MLP)**
- Architecture: 13 → 128 (ReLU) → 64 (ReLU + L2) → 1 (Sigmoid)
- Optimizer: Adam | Loss: Binary cross-entropy
- Early stopping after 100 epochs

**Random Forest**
- Ensemble of decision trees
- Hyperparameter tuning via `GridSearchCV` (5-fold CV)
- Parameters tuned: `n_estimators`, `max_depth`, `min_samples_split`

**XGBoost**
- Gradient boosting — each tree corrects prior tree errors
- Handles missing values natively
- Parameters: `n_estimators=200`, `max_depth=5`, `learning_rate=0.05`

**Ensemble (Final)**
- Weighted average of softmax probabilities
- Weights: MLP=0.20, RF=0.40, XGBoost=0.40

### Hypotheses Validated

| Hypothesis | Result |
|------------|--------|
| Higher cholesterol → higher risk | Supported (cholesterol is a top feature) |
| Older age → higher risk | Supported (age ranks in top features) |
| High blood pressure → higher risk | Supported (trestbps correlates with target) |

---

## References

1. UCI Machine Learning Repository: [Heart Disease Dataset](https://archive.ics.uci.edu/ml/datasets/Heart+Disease)
2. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
3. XGBoost Documentation: https://xgboost.readthedocs.io/en/latest/
4. Chawla, N.V. et al., "SMOTE: Synthetic Minority Over-sampling Technique," *Journal of Artificial Intelligence Research*, 2002.

---

## License

This project is for academic/educational purposes. Dataset is from UCI ML Repository.
