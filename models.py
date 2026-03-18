"""
Heart Disease Categorization — Model Definitions
Centralized model configurations for MLP, Random Forest, XGBoost, and Ensemble.
"""

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import xgboost as xgb


# ─────────────────────────────────────────────────────────────────────
# MLP
# ─────────────────────────────────────────────────────────────────────

def build_mlp(random_state: int = 42) -> MLPClassifier:
    """
    Architecture:
        Input  → 128 neurons (ReLU)
               → 64  neurons (ReLU, L2 regularization ≈ Dropout 0.5)
               → 1   neuron  (Sigmoid for binary classification)
    Optimizer : Adam
    Loss      : Binary Cross-Entropy (log_loss)
    """
    return MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=0.001,           # L2 weight penalty (regularization)
        learning_rate="adaptive",
        max_iter=100,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=random_state,
        verbose=False,
    )


# ─────────────────────────────────────────────────────────────────────
# Random Forest
# ─────────────────────────────────────────────────────────────────────

RF_PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth":    [None, 5, 10, 15],
    "min_samples_split": [2, 5],
    "min_samples_leaf":  [1, 2],
}


def build_random_forest(
    X_train,
    y_train,
    param_grid: dict = RF_PARAM_GRID,
    cv: int = 5,
    random_state: int = 42,
) -> RandomForestClassifier:
    """
    Random Forest with GridSearchCV hyperparameter tuning.
    Robustness against overfitting + handles non-linear patterns.
    """
    base_rf = RandomForestClassifier(random_state=random_state)
    grid_search = GridSearchCV(
        base_rf,
        param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
    )
    grid_search.fit(X_train, y_train)
    print(f"[RF] Best params : {grid_search.best_params_}")
    print(f"[RF] Best CV acc : {grid_search.best_score_:.4f}")
    return grid_search.best_estimator_


# ─────────────────────────────────────────────────────────────────────
# XGBoost
# ─────────────────────────────────────────────────────────────────────

def build_xgboost(random_state: int = 42) -> xgb.XGBClassifier:
    """
    Gradient Boosting via XGBoost.
    Iteratively builds trees; each tree corrects prior tree errors.
    Handles missing values natively.
    """
    return xgb.XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0,
        reg_alpha=0.1,
        reg_lambda=1.0,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=random_state,
        verbosity=0,
    )


# ─────────────────────────────────────────────────────────────────────
# Ensemble Wrapper
# ─────────────────────────────────────────────────────────────────────

class WeightedEnsemble:
    """
    Weighted-average soft-voting ensemble of fitted classifiers.
    Lower-performing models receive lower weights.

    Default weights: MLP=0.2, RF=0.4, XGBoost=0.4
    """

    DEFAULT_WEIGHTS = [0.2, 0.4, 0.4]

    def __init__(self, models: list, weights: list = None, threshold: float = 0.5):
        self.models    = models
        self.weights   = weights or self.DEFAULT_WEIGHTS
        self.threshold = threshold
        assert len(self.models) == len(self.weights), "models/weights length mismatch"
        assert abs(sum(self.weights) - 1.0) < 1e-6, "weights must sum to 1"

    def predict_proba(self, X) -> np.ndarray:
        """Return weighted-average probability of positive class."""
        proba = np.zeros(len(X))
        for model, w in zip(self.models, self.weights):
            proba += w * model.predict_proba(X)[:, 1]
        return proba

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def score(self, X, y) -> float:
        from sklearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))
