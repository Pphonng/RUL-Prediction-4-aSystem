"""
Models:
  1. XGBoost Regressor (Primary tabular champion with regularization)
  2. Ridge Regression (L2 regularized linear lower-bound benchmark)
  3. Random Forest Regressor (Ensemble bagging benchmark)
  4. LightGBM Regressor (Fast histogram boosting)
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

# Loại các cột không chứa đặc trưng
NON_FEATURE_COLS = [
    "unit_number",
    "time_cycles",
    "RUL_linear",
    "RUL_piecewise",
    "RUL",
    "subset",
    "orig_unit_number",
    "regime_cluster",
    "_cluster",
    "t_knee",
]

# Class call tổng quát -> để tránh DRY - "Don't Repeat Yourself" -> Đã duyệt
class BaseTabularModel(ABC):
    """Abstract base class for tabular RUL regression models."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model: Any = None
        self.feature_names: List[str] = []
        self.metadata: Dict[str, Any] = {}

    def fit(self, X: Union[np.ndarray, pd.DataFrame], y: Union[np.ndarray, pd.Series]) -> "BaseTabularModel":
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
            X_arr = X.values
        else: # Bắt lỗi -> nếu X không phải data frames của Pandas thì chuẩn hóa thành mảng Numpy 2 chiều.
            X_arr = np.asarray(X)
        y_arr = np.asarray(y).ravel() # Hàm ravel() để chuyển mảng 2 chiều thành mảng 1 chiều.

        self.model.fit(X_arr, y_arr)
        return self

    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            X_arr = X.values
        else:
            X_arr = np.asarray(X)
        preds = self.model.predict(X_arr)
        return np.clip(preds, 0.0, None) # Giữ giá trị dự đoán không âm

    def save(self, file_path: Union[str, Path], metadata: Optional[Dict[str, Any]] = None) -> Path:
        return save_baseline_model(self, file_path, metadata=metadata)

    def load(self, file_path: Union[str, Path]) -> "BaseTabularModel":
        loaded = load_baseline_model(file_path)
        self.model = loaded.model
        self.feature_names = loaded.feature_names
        self.model_name = loaded.model_name
        self.metadata = getattr(loaded, "metadata", {})
        return self

    @property
    def feature_importances_(self) -> Optional[np.ndarray]:
        if isinstance(self.model, Pipeline):
            last_step = list(self.model.named_steps.values())[-1]
            if hasattr(last_step, "coef_"):
                return np.abs(last_step.coef_)
            if hasattr(last_step, "feature_importances_"):
                return last_step.feature_importances_
        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        if hasattr(self.model, "coef_"):
            return np.abs(self.model.coef_)
        return None

# Đã duyệt
class RidgeBaseline(BaseTabularModel):
    """
    Ridge (L2 regularized linear regression) baseline wrapped with StandardScaler.
    
    Args:
        1. alpha: float = 1.0 -> IMPORTANT - càng lớn thì điểm phạt rmse càng nặng
        2. random_state: int = 42
        3. **kwargs: dict
    """

    def __init__(self, alpha: float = 1.0, random_state: int = 42, **kwargs):
        super().__init__(model_name="Ridge")
        # [DEPRECATED/REPLACED - P0: Bọc StandardScaler trước Ridge để chuẩn hóa các cột diff/std/mean]
        # self.model = Ridge(alpha=alpha, random_state=random_state, **kwargs)
        self.model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=alpha, random_state=random_state, **kwargs),
        )

# Đã duyệt
class RandomForestBaseline(BaseTabularModel):
    """
    Random Forest regressor baseline with parallel execution and regularization.
    
    Args:
        1. n_estimators: int = 100 -> Số lượng cây (càng nhiều mô hình càng ổn định)
        2. max_depth: Optional[int] = 12 -> Độ sâu tối đa của cây (quá sâu sẽ bị Overfitting)
        3. min_samples_split: int = 4 -> Số lượng mẫu tối thiểu để tách một nút (quá nhỏ sẽ bị Overfitting)
        4. min_samples_leaf: int = 2 -> Số lượng mẫu tối thiểu trong một lá (quá nhỏ sẽ bị Overfitting)
        5. random_state: int = 42
        6. n_jobs: int = -1 -> Sử dụng tất cả các lõi CPU
        7. **kwargs: dict
    """

    def __init__(
        self,
        n_estimators: int = 100,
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

# Đã duyệt
class XGBoostBaseline(BaseTabularModel):
    """
    Tuned XGBoost Regressor with shallow trees and L1/L2 regularization
    specifically formulated to avoid memorization and overfitting.

    Args:
        1. n_estimators: int = 200.
        2. learning_rate: float = 0.05.
        3. max_depth: int = 4.
        4. subsample: float = 0.8.
        5. colsample_bytree: float = 0.8.
        6. reg_alpha: float = 1.0.
        7. reg_lambda: float = 2.0.
        8. random_state: int = 42.
        9. n_jobs: int = -1.
        10. **kwargs.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        max_depth: int = 4,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 1.0,
        reg_lambda: float = 2.0,
        random_state: int = 42,
        n_jobs: int = -1,
        early_stopping_rounds: Optional[int] = None,
        **kwargs
    ):
        super().__init__(model_name="XGBoost")
        self.early_stopping_rounds = early_stopping_rounds
        xgb_kwargs: Dict[str, Any] = dict(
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
        if early_stopping_rounds is not None:
            xgb_kwargs["early_stopping_rounds"] = early_stopping_rounds
        self.model = xgb.XGBRegressor(**xgb_kwargs)

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        eval_set: Optional[List[Tuple[Any, Any]]] = None,
        verbose: bool = False,
    ) -> "XGBoostBaseline":
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
            X_arr = X.values
        else:
            X_arr = np.asarray(X)
        y_arr = np.asarray(y).ravel()

        if eval_set is not None and self.early_stopping_rounds is not None:
            eval_arrs = [
                (ex.values if isinstance(ex, pd.DataFrame) else np.asarray(ex), np.asarray(ey).ravel())
                for ex, ey in eval_set
            ]
            self.model.fit(X_arr, y_arr, eval_set=eval_arrs, verbose=verbose)
        else:
            self.model.fit(X_arr, y_arr)
        return self

# Đã duyệt
class LightGBMBaseline(BaseTabularModel):
    """
    Fast histogram-based LightGBM regressor baseline.
    
    Args:
        1. n_estimators: int = 200.
        2. learning_rate: float = 0.05.
        3. num_leaves: int = 31.
        4. max_depth: int = 6.
        5. subsample: float = 0.8.
        6. colsample_bytree: float = 0.8.
        7. random_state: int = 42.
        8. n_jobs: int = -1.
        9. verbose: int = -1.
        10. **kwargs.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        max_depth: int = 6,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
        n_jobs: int = -1,
        verbose: int = -1,
        **kwargs
    ):
        super().__init__(model_name="LightGBM")
        self.model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
            **kwargs
        )

# Hàm này lấy "đặc trưng & nhãn" từ dataFrame đã qua các bước "Tiền xử lý & xử lý đặc trưng" để tạo (X,Y) -> đã duyệt 
def prepare_tabular_data(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "RUL_piecewise",
    feature_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """
    Extract strictly feature matrices X and ground truth label vectors y
    from tabular feature dataframes.
    """
    if feature_cols is None:
        feature_cols = [
            c for c in train_df.columns
            if c not in NON_FEATURE_COLS and not c.startswith("op_setting_")
        ]

    X_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].values.astype(np.float32)

    X_val = val_df[feature_cols].copy()
    y_val = val_df[target_col].values.astype(np.float32)

    X_test = test_df[feature_cols].copy()
    if target_col in test_df.columns:
        y_test = test_df[target_col].values.astype(np.float32)
    elif "RUL" in test_df.columns:
        y_test = test_df["RUL"].values.astype(np.float32)
    else:
        y_test = np.empty(len(test_df), dtype=np.float32)

    return X_train, y_train, X_val, y_val, X_test, y_test

# Gọi model -> đã duyệt
def get_baseline_model(model_name: str, **kwargs) -> BaseTabularModel:
    name_clean = model_name.strip().lower().replace("-", "_").replace(" ", "_")
    if name_clean.endswith("_baseline"):
        name_clean = name_clean[:-9]
    elif name_clean.endswith("baseline"):
        name_clean = name_clean[:-8]

    if name_clean in ("ridge", "linear"):
        return RidgeBaseline(**kwargs)
    elif name_clean in ("random_forest", "rf", "randomforest"):
        return RandomForestBaseline(**kwargs)
    elif name_clean in ("xgboost", "xgb"):
        return XGBoostBaseline(**kwargs)
    elif name_clean in ("lightgbm", "lgb"):
        return LightGBMBaseline(**kwargs)
    else:
        raise ValueError(f"Unknown tabular baseline: '{model_name}'. Choose from: ridge, random_forest, xgboost, lightgbm")

# Đã duyệt
def save_baseline_model(
    model: BaseTabularModel,
    filepath: Union[str, Path],
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Args:
        model: Đối tượng BaseTabularModel (XGBoostBaseline, RidgeBaseline, v.v.).
        filepath: Đường dẫn lưu file (.joblib).
        metadata: Từ điển chứa siêu tham số và thông tin bổ sung (metrics, dataset, v.v.).

    Returns:
        Path: Đường dẫn file đã lưu.
    """
    save_path = Path(filepath)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": model.model,
        "feature_names": getattr(model, "feature_names", []),
        "name": getattr(model, "model_name", "xgboost"),
        "model_class": model.__class__.__name__,
    }

    model_metadata = getattr(model, "metadata", {})
    if model_metadata:
        payload["metadata"] = dict(model_metadata)
    if metadata:
        payload.setdefault("metadata", {}).update(metadata)

    joblib.dump(payload, save_path)
    print(f"[Tabular Model Saved] Đã lưu thành công {payload['name']} tại: {save_path.resolve()}")
    return save_path

# Đã duyệt
def load_baseline_model(
    filepath: Union[str, Path],
) -> BaseTabularModel:
    """
    Args:
        filepath: Đường dẫn đến file checkpoint (.joblib).

    Returns:
        BaseTabularModel: Đối tượng mô hình đã nạp trọng số và danh sách đặc trưng.
    """
    load_path = Path(filepath)
    if not load_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file checkpoint: {load_path.resolve()}")

    payload = joblib.load(load_path)

    if isinstance(payload, dict) and "model" in payload:
        model_name = payload.get("name") or payload.get("model_class", "xgboost")
        wrapper = get_baseline_model(model_name)
        wrapper.model = payload["model"]
        wrapper.feature_names = payload.get("feature_names", [])
        wrapper.metadata = payload.get("metadata", {})
    else:
        # Trường hợp file joblib chỉ lưu trực tiếp raw model của sklearn/xgboost
        raw_model = payload
        raw_name = raw_model.__class__.__name__.lower()
        wrapper = get_baseline_model(raw_name)
        wrapper.model = raw_model
        wrapper.feature_names = []
        wrapper.metadata = {}

    print(f"[Tabular Model Loaded] Đã nạp thành công {wrapper.model_name} từ: {load_path.name}")
    return wrapper


# Aliases tiện dụng theo thói quen đặt tên
save_tabular_model = save_baseline_model
load_tabular_model = load_baseline_model


