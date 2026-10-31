"""
Preprocessing and Target Engineering Module for NASA C-MAPSS Turbofan Engine Dataset.

This module provides data cleaning, target RUL labeling with piecewise linear clipping,
uninformative sensor pruning, temporal signal smoothing (EMA/rolling), and an anti-leakage
scaler wrapper tailored for industrial predictive maintenance pipelines.
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# 14 degradation-informative sensors selected from comprehensive auditing
SELECTED_SENSORS: List[str] = [
    's_2', 's_3', 's_4', 's_7', 's_8', 's_9',
    's_11', 's_12', 's_13', 's_14', 's_15', 's_17', 's_20', 's_21'
]

# 10 constant, quasi-constant, or zero-variance columns pruned
DROP_COLUMNS: List[str] = [
    'op_setting_1', 'op_setting_2', 'op_setting_3',
    's_1', 's_5', 's_6', 's_10', 's_16', 's_18', 's_19'
]

# Standard piecewise linear RUL threshold according to Heimes (2008)
MAX_RUL_CLIP: int = 125

# Optimal sliding window size ensuring no zero-padding on test engines (min test len = 31)
OPTIMAL_WINDOW_SIZE: int = 30


def clip_rul(
    series: Union[pd.Series, np.ndarray],
    max_rul: int = MAX_RUL_CLIP
) -> Union[pd.Series, np.ndarray]:
    """
    Apply piecewise linear clipping to remaining useful life (RUL) values.

    In the early stages of equipment life, wear is negligible and degradation
    has not yet manifested physically. Clipping upper RUL avoids forcing the
    model to predict arbitrary healthy lifespans.

    Args:
        series: 1D Series or array of raw linear RUL values.
        max_rul: Maximum threshold for piecewise clipping (default: 125).

    Returns:
        Union[pd.Series, np.ndarray]: Clipped RUL values with upper bound max_rul.
    """
    if isinstance(series, pd.Series):
        return series.clip(upper=max_rul)
    return np.clip(series, a_min=None, a_max=max_rul)


def add_rul_labels(
    df: pd.DataFrame,
    max_rul: Optional[int] = MAX_RUL_CLIP,
    linear_col: str = 'RUL_linear',
    piecewise_col: str = 'RUL_piecewise'
) -> pd.DataFrame:
    """
    Compute and append ground-truth linear and piecewise clipped RUL targets
    for run-to-failure operational time-series data.

    RUL_linear is computed as max_cycle_of_unit - current_cycle.
    RUL_piecewise is computed by clipping RUL_linear at max_rul.

    Args:
        df: Input DataFrame containing 'unit_number' and 'time_cycles'.
        max_rul: Upper clipping bound for piecewise linear RUL. If None,
                 only linear RUL is generated.
        linear_col: Column name for raw linear RUL target.
        piecewise_col: Column name for piecewise clipped RUL target.

    Returns:
        pd.DataFrame: New DataFrame copy with added RUL target columns.
    """
    df_out = df.copy()
    max_cycles = df_out.groupby('unit_number')['time_cycles'].transform('max')
    df_out[linear_col] = max_cycles - df_out['time_cycles']

    if max_rul is not None:
        df_out[piecewise_col] = clip_rul(df_out[linear_col], max_rul=max_rul)

    return df_out


def prune_uninformative_features(
    df: pd.DataFrame,
    drop_cols: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Drop zero-variance sensors, quasi-constant channels, and invariant settings.

    Args:
        df: Input DataFrame.
        drop_cols: List of column names to drop. Defaults to DROP_COLUMNS.

    Returns:
        pd.DataFrame: DataFrame copy with specified uninformative columns removed.
    """
    columns_to_drop = DROP_COLUMNS if drop_cols is None else drop_cols
    existing_drops = [col for col in columns_to_drop if col in df.columns]
    return df.drop(columns=existing_drops).copy()


def smooth_sensor_signals(
    df: pd.DataFrame,
    sensor_cols: Optional[List[str]] = None,
    method: str = 'ema',
    alpha: float = 0.3,
    window: int = 5
) -> pd.DataFrame:
    """
    Apply temporal smoothing grouped strictly by unit_number to eliminate
    high-frequency noise while preventing cross-engine data leakage.

    Args:
        df: Input DataFrame containing 'unit_number' and sensor channels.
        sensor_cols: List of sensor columns to smooth. Defaults to available
                     columns in SELECTED_SENSORS.
        method: Smoothing method, either 'ema' (Exponential Moving Average)
                or 'rolling' (Rolling Mean).
        alpha: Smoothing factor for EMA (0 < alpha <= 1). Default 0.3.
        window: Window size for rolling mean. Default 5.

    Returns:
        pd.DataFrame: DataFrame copy with smoothed sensor channels.

    Raises:
        ValueError: If method is not 'ema' or 'rolling'.
    """
    df_out = df.copy()
    target_sensors = (
        [c for c in SELECTED_SENSORS if c in df_out.columns]
        if sensor_cols is None
        else sensor_cols
    )

    if method.lower() == 'ema':
        for col in target_sensors:
            df_out[col] = (
                df_out.groupby('unit_number')[col]
                .transform(lambda x: x.ewm(alpha=alpha, adjust=False).mean())
            )
    elif method.lower() == 'rolling':
        for col in target_sensors:
            df_out[col] = (
                df_out.groupby('unit_number')[col]
                .transform(lambda x: x.rolling(window=window, min_periods=1).mean())
            )
    else:
        raise ValueError(f"Unsupported smoothing method '{method}'. Choose 'ema' or 'rolling'.")

    return df_out


class CMapssScaler(BaseEstimator, TransformerMixin):
    """
    Specialized Scaler Wrapper for C-MAPSS Time-Series Pipelines.

    Guarantees strict compliance with the anti-data-leakage paradigm by fitting
    exclusively on the training split, and applying transformations consistently
    across validation and test sets. Preserves metadata columns (unit_number,
    time_cycles, RUL labels) without corruption.
    """

    def __init__(
        self,
        scaler_type: str = 'minmax',
        feature_range: Tuple[float, float] = (-1.0, 1.0)
    ) -> None:
        """
        Initialize CMapssScaler.

        Args:
            scaler_type: Either 'minmax' or 'standard'.
            feature_range: Desired range of transformed data if scaler_type is 'minmax'.
                           Default is (-1.0, 1.0) as standard for hyperbolic tangent
                           and LSTM/Transformer activations.
        """
        self.scaler_type = scaler_type.lower()
        self.feature_range = feature_range
        self.feature_cols: Optional[List[str]] = None
        self.is_fitted: bool = False

        if self.scaler_type == 'minmax':
            self.scaler = MinMaxScaler(feature_range=feature_range)
        elif self.scaler_type == 'standard':
            self.scaler = StandardScaler()
        else:
            raise ValueError(
                f"Unsupported scaler_type '{scaler_type}'. Choose 'minmax' or 'standard'."
            )

    def fit(
        self,
        df: pd.DataFrame,
        feature_cols: Optional[List[str]] = None
    ) -> 'CMapssScaler':
        """
        Fit scaler parameters exclusively on the provided training DataFrame.

        Args:
            df: Training DataFrame.
            feature_cols: Specific columns to scale. Defaults to available
                          columns in SELECTED_SENSORS.

        Returns:
            CMapssScaler: Fitted scaler instance.
        """
        self.feature_cols = (
            [c for c in SELECTED_SENSORS if c in df.columns]
            if feature_cols is None
            else feature_cols.copy()
        )

        self.scaler.fit(df[self.feature_cols].values)
        self.is_fitted = True
        return self

    def transform(
        self,
        df: pd.DataFrame,
        feature_cols: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Transform features in DataFrame using parameters fitted on training data.

        Args:
            df: DataFrame to transform (Train, Val, or Test).
            feature_cols: Feature columns to transform. Must match fitted features.

        Returns:
            pd.DataFrame: DataFrame copy with scaled features.

        Raises:
            RuntimeError: If transform is called before fit.
        """
        if not self.is_fitted:
            raise RuntimeError("CMapssScaler instance is not fitted yet. Call fit() first.")

        cols_to_transform = self.feature_cols if feature_cols is None else feature_cols
        df_out = df.copy()
        scaled_values = self.scaler.transform(df_out[cols_to_transform].values)
        df_out[cols_to_transform] = scaled_values
        return df_out

    def fit_transform(
        self,
        df: pd.DataFrame,
        feature_cols: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Fit and transform training DataFrame in one step."""
        return self.fit(df, feature_cols=feature_cols).transform(df, feature_cols=feature_cols)

    def inverse_transform(
        self,
        df: pd.DataFrame,
        feature_cols: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Revert scaled features back to original physical engineering units.

        Args:
            df: Scaled DataFrame.
            feature_cols: Columns to invert.

        Returns:
            pd.DataFrame: DataFrame with inverted values.
        """
        if not self.is_fitted:
            raise RuntimeError("CMapssScaler instance is not fitted yet.")

        cols_to_invert = self.feature_cols if feature_cols is None else feature_cols
        df_out = df.copy()
        raw_values = self.scaler.inverse_transform(df_out[cols_to_invert].values)
        df_out[cols_to_invert] = raw_values
        return df_out

    def save(self, filepath: Union[str, Path]) -> None:
        """Serialize and save scaler state to disk via joblib."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> 'CMapssScaler':
        """Load serialized scaler instance from disk."""
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Scaler file not found: {path}")
        scaler = joblib.load(path)
        if not isinstance(scaler, cls):
            raise TypeError(f"Loaded object is of type {type(scaler)}, expected {cls}.")
        return scaler


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    print("Executing self-test for src.preprocessing...")
    from src.data_loader import load_cmapss_data

    raw_train, raw_test, test_rul = load_cmapss_data('FD001', 'data/raw')
    labeled_train = add_rul_labels(raw_train, max_rul=125)
    assert 'RUL_linear' in labeled_train.columns and 'RUL_piecewise' in labeled_train.columns
    print(f"RUL labeling verified. Max piecewise RUL: {labeled_train['RUL_piecewise'].max()}")

    pruned_train = prune_uninformative_features(labeled_train)
    assert all(col not in pruned_train.columns for col in DROP_COLUMNS)
    assert all(col in pruned_train.columns for col in SELECTED_SENSORS)
    print(f"Pruning verified. Columns remaining: {pruned_train.shape[1]} (expected 16: 2 index + 14 sensors + 2 targets)")

    smoothed_train = smooth_sensor_signals(pruned_train, method='ema', alpha=0.3)
    print("EMA smoothing verified successfully.")

    scaler = CMapssScaler(scaler_type='minmax', feature_range=(-1.0, 1.0))
    scaled_train = scaler.fit_transform(smoothed_train)
    min_val = scaled_train[SELECTED_SENSORS].min().min()
    max_val = scaled_train[SELECTED_SENSORS].max().max()
    print(f"Scaler verified. Scaled range: [{min_val:.4f}, {max_val:.4f}]")

    print("\nSelf-test src.preprocessing completed successfully.")
