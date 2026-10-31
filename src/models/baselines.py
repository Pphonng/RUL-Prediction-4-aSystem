"""
Tabular Machine Learning Baseline Models for RUL Prediction.
NASA C-MAPSS FD001 Benchmark.

This module provides Scikit-learn, XGBoost, and LightGBM baseline models
fitted on time-domain summary statistics (102 rolling features).
Models supported:
  1. Ridge Regression (L2 regularized linear baseline)
  2. Random Forest Regressor (ensemble decision trees)
  3. XGBoost Regressor (gradient boosting on decision trees)
  4. LightGBM Regressor (fast histogram-based gradient boosting)
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb


NON_FEATURE_COLS = [
    "unit_number",
    "time_cycles",
    "RUL_linear",
    "RUL_piecewise",
    "RUL_ground_truth",
]


class BaseTabularModel(ABC):
    """Abstract base class for tabular RUL regression models."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model: Any = None
        self.feature_names: List[str] = []

    def fit(self, X: Union[np.ndarray, pd.DataFrame], y: Union[np.ndarray, pd.Series]) -> "BaseTabularModel":
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
            X_arr = X.values
        else:
            X_arr = np.asarray(X)
        y_arr = np.asarray(y).ravel()

        self.model.fit(X_arr, y_arr)
        return self

    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            X_arr = X.values
        else:
            X_arr = np.asarray(X)
        preds = self.model.predict(X_arr)
        # RUL is non-negative and capped at piecewise clipping threshold (125 in C-MAPSS)
        return np.clip(preds, 0.0, None)

    def save(self, file_path: Union[str, Path]) -> Path:
        out_p = Path(file_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "feature_names": self.feature_names, "name": self.model_name}, out_p)
        return out_p

    def load(self, file_path: Union[str, Path]) -> "BaseTabularModel":
        data = joblib.load(file_path)
        self.model = data["model"]
        self.feature_names = data.get("feature_names", [])
        self.model_name = data.get("name", self.model_name)
        return self

    @property
    def feature_importances_(self) -> Optional[np.ndarray]:
        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        if hasattr(self.model, "coef_"):
            return np.abs(self.model.coef_)
        return None


class RidgeBaseline(BaseTabularModel):
    """Ridge (L2 regularized linear regression) baseline."""

    def __init__(self, alpha: float = 1.0, random_state: int = 42, **kwargs):
        super().__init__(model_name="Ridge")
        self.model = Ridge(alpha=alpha, random_state=random_state, **kwargs)


class RandomForestBaseline(BaseTabularModel):
    """Random Forest regressor baseline with parallel execution and regularization."""

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: Optional[int] = 12,
        min_samples_split: int = 4,
        min_samples_leaf: int = 2,
        random_state: int = 42,
        n_jobs: int = -1,
        **kwargs
    ):
        super().__init__(model_name="RandomForest")
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs
        )


class XGBoostBaseline(BaseTabularModel):
    """
    XGBoost gradient boosting regressor baseline.
    Tuned with shallow trees (max_depth=4) and L1/L2 regularization to prevent
    overfitting on the 80 training engine units.
    """

    def __init__(
        self,
        n_estimators: int = 250,
        learning_rate: float = 0.04,
        max_depth: int = 4,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        n_jobs: int = -1,
        **kwargs
    ):
        super().__init__(model_name="XGBoost")
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=n_jobs,
            tree_method="hist",
            **kwargs
        )


class LightGBMBaseline(BaseTabularModel):
    """LightGBM fast histogram gradient boosting regressor with conservative depth."""

    def __init__(
        self,
        n_estimators: int = 250,
        learning_rate: float = 0.04,
        max_depth: int = 4,
        num_leaves: int = 15,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        n_jobs: int = -1,
        verbose: int = -1,
        **kwargs
    ):
        super().__init__(model_name="LightGBM")
        self.model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
            **kwargs
        )


def get_baseline_model(model_name: str, **kwargs) -> BaseTabularModel:
    """
    Factory function to instantiate tabular baseline models by name.

    Args:
        model_name: One of 'ridge', 'random_forest', 'rf', 'xgboost', 'xgb', 'lightgbm', 'lgb'.
        **kwargs: Hyperparameters passed to model constructor.

    Returns:
        BaseTabularModel instance.
    """
    key = model_name.strip().lower()
    if key in ("ridge", "linear"):
        return RidgeBaseline(**kwargs)
    elif key in ("random_forest", "rf", "randomforest"):
        return RandomForestBaseline(**kwargs)
    elif key in ("xgboost", "xgb"):
        return XGBoostBaseline(**kwargs)
    elif key in ("lightgbm", "lgb"):
        return LightGBMBaseline(**kwargs)
    else:
        raise ValueError(
            f"Unsupported baseline model: '{model_name}'. "
            f"Supported models: ['ridge', 'random_forest', 'xgboost', 'lightgbm']."
        )


def prepare_tabular_data(
    train_path: Union[str, Path],
    val_path: Union[str, Path],
    test_path: Union[str, Path],
    target_col: str = "RUL_piecewise"
) -> Tuple[
    Tuple[pd.DataFrame, np.ndarray],
    Tuple[pd.DataFrame, np.ndarray],
    Tuple[pd.DataFrame, np.ndarray],
    List[str]
]:
    """
    Load tabular datasets from CSV and extract feature matrices X and targets y,
    ensuring exact feature alignment and zero target leakage.

    Args:
        train_path: Path to 'data/train/train_tabular.csv'.
        val_path: Path to 'data/val/val_tabular.csv'.
        test_path: Path to 'data/test/test_tabular_last.csv'.
        target_col: Target column name in train/val (default: 'RUL_piecewise').

    Returns:
        (X_train, y_train), (X_val, y_val), (X_test, y_test), feature_names
    """
    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)

    # Identify clean features: exclude non-feature metadata and target columns
    feature_cols = [c for c in df_train.columns if c not in NON_FEATURE_COLS]

    # Verify features exist in test
    missing_in_test = [c for c in feature_cols if c not in df_test.columns]
    if missing_in_test:
        raise KeyError(f"Feature mismatch: {len(missing_in_test)} features missing in test set: {missing_in_test[:5]}")

    X_train = df_train[feature_cols]
    y_train = df_train[target_col].values.astype(np.float32)

    X_val = df_val[feature_cols]
    y_val = df_val[target_col].values.astype(np.float32)

    X_test = df_test[feature_cols]
    # Ground truth in test_tabular_last is named 'RUL_ground_truth' or fallback
    if "RUL_ground_truth" in df_test.columns:
        y_test = df_test["RUL_ground_truth"].values.astype(np.float32)
    elif target_col in df_test.columns:
        y_test = df_test[target_col].values.astype(np.float32)
    else:
        raise KeyError("Could not find test ground truth target column ('RUL_ground_truth').")

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), feature_cols
