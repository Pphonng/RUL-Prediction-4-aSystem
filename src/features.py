"""
Feature Engineering and Sequence Windowing Module for NASA C-MAPSS Dataset.

This module provides tabular time-domain statistical feature extraction for classical ML
(XGBoost, Random Forest, Ridge), sliding-window 3D tensor extraction (N, W, D) for deep
learning sequence models (CNN, LSTM, BiLSTM, Transformer), engine-level train/validation
splitting, and artifact persistence utilities.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
project_root = r"C:/Users/phong/Documents/GitHub/RUL-Prediction-4-aSystem"

try:
    from src.data_loader import load_cmapss_data
    from src.preprocessing import (
        CMapssScaler,
        DROP_COLUMNS,
        MAX_RUL_CLIP,
        OPTIMAL_WINDOW_SIZE,
        SELECTED_SENSORS,
        add_rul_labels,
        prune_uninformative_features,
        smooth_sensor_signals,
    )
except (ImportError, ModuleNotFoundError):
    from data_loader import load_cmapss_data
    from preprocessing import (
        CMapssScaler,
        DROP_COLUMNS,
        MAX_RUL_CLIP,
        OPTIMAL_WINDOW_SIZE,
        SELECTED_SENSORS,
        add_rul_labels,
        prune_uninformative_features,
        smooth_sensor_signals,
    )


def split_train_val_units(
    df: pd.DataFrame,
    val_ratio: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split time-series dataset into training and validation subsets partitioned strictly
    by unique unit_number (engine entity) to eliminate cross-cycle temporal data leakage.

    Args:
        df: Input DataFrame containing 'unit_number'.
        val_ratio: Fraction of engines to allocate to validation split (default: 0.2).
        random_state: Random seed for reproducible unit partitioning.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]:
            - train_df: Training DataFrame containing (1 - val_ratio) of engines.
            - val_df: Validation DataFrame containing val_ratio of engines.
    """
    unique_units = np.sort(df['unit_number'].unique())
    n_total = len(unique_units)
    n_val = int(np.round(n_total * val_ratio))

    rng = np.random.RandomState(random_state)
    val_units = set(rng.choice(unique_units, size=n_val, replace=False))
    train_units = [u for u in unique_units if u not in val_units]

    train_df = df[df['unit_number'].isin(train_units)].copy().reset_index(drop=True)
    val_df = df[df['unit_number'].isin(val_units)].copy().reset_index(drop=True)

    return train_df, val_df


def extract_time_domain_features(
    df: pd.DataFrame,
    sensor_cols: Optional[List[str]] = None,
    window: int = 10
) -> pd.DataFrame:
    """
    Extract rolling time-domain statistical summary features per engine unit for
    traditional tabular machine learning models (Ridge, Random Forest, XGBoost, LightGBM).

    For each sensor channel, computes:
      - Rolling mean (local level)
      - Rolling standard deviation (local volatility)
      - Rolling min and max (local envelope)
      - Difference between current value and rolling mean (local anomaly signal)
      - Trend / rate of change over the window (degradation velocity)

    Args:
        df: Input DataFrame containing 'unit_number', 'time_cycles', and sensor columns.
        sensor_cols: List of sensor columns to process. Defaults to SELECTED_SENSORS.
        window: Window size for rolling statistics (default: 10).

    Returns:
        pd.DataFrame: New DataFrame containing original columns plus engineered statistical features.
    """
    df_out = df.copy()
    sensors = (
        [c for c in SELECTED_SENSORS if c in df_out.columns]
        if sensor_cols is None
        else sensor_cols
    )

    feature_dfs = []

    for sensor in sensors:
        grouped = df_out.groupby('unit_number')[sensor]

        roll_mean = grouped.transform(lambda x: x.rolling(window=window, min_periods=1).mean())
        roll_std = grouped.transform(
            lambda x: x.rolling(window=window, min_periods=1).std().fillna(0.0)
        )
        roll_min = grouped.transform(lambda x: x.rolling(window=window, min_periods=1).min())
        roll_max = grouped.transform(lambda x: x.rolling(window=window, min_periods=1).max())
        diff = df_out[sensor] - roll_mean

        # Trend over window: (current - first in window) / step
        trend = grouped.transform(
            lambda x: (x - x.shift(window - 1)).fillna(0.0) / float(window)
        )

        sensor_features = pd.DataFrame(
            {
                f'{sensor}_mean': roll_mean,
                f'{sensor}_std': roll_std,
                f'{sensor}_min': roll_min,
                f'{sensor}_max': roll_max,
                f'{sensor}_diff': diff,
                f'{sensor}_trend': trend,
            },
            index=df_out.index,
        )
        feature_dfs.append(sensor_features)

    all_engineered = pd.concat(feature_dfs, axis=1)
    return pd.concat([df_out, all_engineered], axis=1)


def create_sliding_windows_3d(
    df: pd.DataFrame,
    sequence_length: int = OPTIMAL_WINDOW_SIZE,
    feature_cols: Optional[List[str]] = None,
    target_col: Optional[str] = 'RUL_piecewise'
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Generate 3D sliding window tensors of shape (N_samples, sequence_length, n_features)
    and 1D target arrays for time-series neural networks (1D-CNN, LSTM, BiLSTM, Transformer).

    For each engine with lifespan T >= sequence_length:
      - Exactly (T - sequence_length + 1) overlapping windows are generated.
      - The target for each window is the RUL value at the final cycle of that window.

    Args:
        df: DataFrame containing multivariate time-series data.
        sequence_length: Sliding window length (W, default: 30).
        feature_cols: List of feature columns. Defaults to SELECTED_SENSORS.
        target_col: Column name of target variable. If None, target array is None.

    Returns:
        Tuple[np.ndarray, Optional[np.ndarray]]:
            - X: 3D float32 array of shape (N, sequence_length, n_features).
            - y: 1D float32 array of shape (N,) containing corresponding RUL targets.
    """
    features = (
        [c for c in SELECTED_SENSORS if c in df.columns]
        if feature_cols is None
        else feature_cols
    )

    x_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []

    for _, unit_df in df.groupby('unit_number'):
        num_cycles = len(unit_df)
        if num_cycles < sequence_length:
            continue

        feat_values = unit_df[features].values.astype(np.float32)

        if target_col is not None and target_col in unit_df.columns:
            target_values = unit_df[target_col].values.astype(np.float32)

        n_windows = num_cycles - sequence_length + 1
        for i in range(n_windows):
            x_list.append(feat_values[i : i + sequence_length])
            if target_col is not None and target_col in unit_df.columns:
                y_list.append(target_values[i + sequence_length - 1])

    if not x_list:
        n_feat = len(features)
        return (
            np.empty((0, sequence_length, n_feat), dtype=np.float32),
            np.empty((0,), dtype=np.float32) if target_col else None,
        )

    x_arr = np.array(x_list, dtype=np.float32)
    y_arr = np.array(y_list, dtype=np.float32) if y_list else None

    return x_arr, y_arr


def create_test_sliding_windows_3d(
    test_df: pd.DataFrame,
    test_rul_df: pd.DataFrame,
    sequence_length: int = OPTIMAL_WINDOW_SIZE,
    feature_cols: Optional[List[str]] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract the official NASA C-MAPSS benchmark evaluation windows for censored test engines.

    For each test engine, takes the final `sequence_length` cycles before censorship
    (the point of inspection) and pairs it with the true ground-truth RUL at that endpoint.

    Args:
        test_df: Censored test DataFrame containing 'unit_number' and features.
        test_rul_df: Ground-truth RUL DataFrame containing ['unit_number', 'RUL_ground_truth'].
        sequence_length: Sliding window length (W, default: 30).
        feature_cols: List of feature columns. Defaults to SELECTED_SENSORS.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]:
            - X_test_last: 3D array of shape (N_test_engines, sequence_length, n_features).
            - y_test_last: 1D array of shape (N_test_engines,) containing ground-truth RUL.
            - unit_ids: 1D array of engine IDs in matching order.

    Raises:
        ValueError: If any test engine has fewer cycles than sequence_length.
    """
    features = (
        [c for c in SELECTED_SENSORS if c in test_df.columns]
        if feature_cols is None
        else feature_cols
    )

    rul_dict = dict(zip(test_rul_df['unit_number'], test_rul_df['RUL_ground_truth']))
    sorted_units = np.sort(test_df['unit_number'].unique())

    x_test_list: List[np.ndarray] = []
    y_test_list: List[float] = []
    unit_id_list: List[int] = []

    for unit in sorted_units:
        unit_df = test_df[test_df['unit_number'] == unit]
        if len(unit_df) < sequence_length:
            raise ValueError(
                f"Test engine #{unit} has only {len(unit_df)} cycles, "
                f"which is less than sequence_length={sequence_length}."
            )

        # Extract last sequence_length cycles
        last_window = unit_df.iloc[-sequence_length:][features].values.astype(np.float32)
        x_test_list.append(last_window)
        y_test_list.append(float(rul_dict[unit]))
        unit_id_list.append(int(unit))

    x_test_arr = np.array(x_test_list, dtype=np.float32)
    y_test_arr = np.array(y_test_list, dtype=np.float32)
    unit_ids_arr = np.array(unit_id_list, dtype=np.int32)

    return x_test_arr, y_test_arr, unit_ids_arr


def save_processed_artifacts(
    output_base_dir: Union[str, Path],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    scaler: CMapssScaler,
    train_tabular: Optional[pd.DataFrame] = None,
    val_tabular: Optional[pd.DataFrame] = None,
    test_tabular_last: Optional[pd.DataFrame] = None
) -> Dict[str, Path]:
    """
    Persist preprocessed tensors, tabular DataFrames, and fitted scaler to data/ subdirectories.

    Directories created:
      - output_base_dir/train/
      - output_base_dir/val/
      - output_base_dir/test/

    Returns:
        Dict[str, Path]: Paths to saved files.
    """
    base = Path(output_base_dir)
    train_dir = base / 'train'
    val_dir = base / 'val'
    test_dir = base / 'test'

    for d in (train_dir, val_dir, test_dir):
        d.mkdir(parents=True, exist_ok=True)

    saved_paths: Dict[str, Path] = {}

    # Save 3D Tensors
    np.save(train_dir / 'X_train.npy', x_train)
    np.save(train_dir / 'y_train.npy', y_train)
    np.save(val_dir / 'X_val.npy', x_val)
    np.save(val_dir / 'y_val.npy', y_val)
    np.save(test_dir / 'X_test_last.npy', x_test)
    np.save(test_dir / 'y_test_last.npy', y_test)

    saved_paths['X_train'] = train_dir / 'X_train.npy'
    saved_paths['y_train'] = train_dir / 'y_train.npy'
    saved_paths['X_val'] = val_dir / 'X_val.npy'
    saved_paths['y_val'] = val_dir / 'y_val.npy'
    saved_paths['X_test_last'] = test_dir / 'X_test_last.npy'
    saved_paths['y_test_last'] = test_dir / 'y_test_last.npy'

    # Save Scaler
    scaler_path = project_root + '/experiments/scaler/cmapss_scaler_FD001.joblib'
    scaler.save(scaler_path)
    saved_paths['scaler'] = scaler_path

    # Save Tabular DataFrames if provided
    if train_tabular is not None:
        p = train_dir / 'train_tabular.csv'
        train_tabular.to_csv(p, index=False)
        saved_paths['train_tabular'] = p

    if val_tabular is not None:
        p = val_dir / 'val_tabular.csv'
        val_tabular.to_csv(p, index=False)
        saved_paths['val_tabular'] = p

    if test_tabular_last is not None:
        p = test_dir / 'test_tabular_last.csv'
        test_tabular_last.to_csv(p, index=False)
        saved_paths['test_tabular_last'] = p

    return saved_paths


def run_fd001_pipeline(
    raw_dir: Union[str, Path] = 'data/raw',
    output_dir: Union[str, Path] = 'data',
    sequence_length: int = OPTIMAL_WINDOW_SIZE,
    max_rul: int = MAX_RUL_CLIP,
    val_ratio: float = 0.2,
    random_state: int = 42,
    scaler_type: str = 'minmax',
    feature_range: Tuple[float, float] = (-1.0, 1.0),
    smoothing_method: str = 'ema',
    smoothing_alpha: float = 0.3
) -> Dict[str, Union[Tuple, Dict]]:
    """
    Execute the complete end-to-end preprocessing, scaling, smoothing, and feature engineering
    pipeline for NASA C-MAPSS FD001.

    Guarantees:
      1. Zero cross-engine data leakage (scaler fit on train units only).
      2. Zero padding on test sequences (sequence_length <= min test trajectory = 31).
      3. Piecewise linear RUL clipping at max_rul (125).
      4. Complete uninformative feature pruning (10 columns dropped, 14 sensors retained).
      5. Full artifact persistence to data/train, data/val, data/test.

    Returns:
        Dict: Pipeline execution summary and array shapes.
    """
    # 1. Ingestion
    raw_train, raw_test, test_rul = load_cmapss_data('FD001', raw_dir=raw_dir)

    # 2. Target Engineering (Train only)
    train_labeled = add_rul_labels(raw_train, max_rul=max_rul)

    # 3. Pruning
    train_pruned = prune_uninformative_features(train_labeled)
    test_pruned = prune_uninformative_features(raw_test)

    # 4. Signal Smoothing
    train_smoothed = smooth_sensor_signals(
        train_pruned, method=smoothing_method, alpha=smoothing_alpha
    )
    test_smoothed = smooth_sensor_signals(
        test_pruned, method=smoothing_method, alpha=smoothing_alpha
    )

    # 5. Engine-level Train/Val Split
    train_split, val_split = split_train_val_units(
        train_smoothed, val_ratio=val_ratio, random_state=random_state
    )

    # 6. Anti-Leakage Scaling (Fit on Train ONLY)
    scaler = CMapssScaler(scaler_type=scaler_type, feature_range=feature_range)
    train_scaled = scaler.fit_transform(train_split, feature_cols=SELECTED_SENSORS)
    val_scaled = scaler.transform(val_split, feature_cols=SELECTED_SENSORS)
    test_scaled = scaler.transform(test_smoothed, feature_cols=SELECTED_SENSORS)

    # 7. Sliding Window 3D Tensors
    x_train, y_train = create_sliding_windows_3d(
        train_scaled, sequence_length=sequence_length, feature_cols=SELECTED_SENSORS
    )
    x_val, y_val = create_sliding_windows_3d(
        val_scaled, sequence_length=sequence_length, feature_cols=SELECTED_SENSORS
    )
    x_test_last, y_test_last, test_units = create_test_sliding_windows_3d(
        test_scaled, test_rul, sequence_length=sequence_length, feature_cols=SELECTED_SENSORS
    )

    # 8. Tabular Feature Engineering (Rolling statistics)
    train_tab = extract_time_domain_features(train_scaled, sensor_cols=SELECTED_SENSORS)
    val_tab = extract_time_domain_features(val_scaled, sensor_cols=SELECTED_SENSORS)
    test_tab_full = extract_time_domain_features(test_scaled, sensor_cols=SELECTED_SENSORS)

    # For test tabular baseline, extract last cycle for each test unit
    test_tab_last = (
        test_tab_full.groupby('unit_number').last().reset_index()
    )
    test_tab_last['RUL_ground_truth'] = test_tab_last['unit_number'].map(
        dict(zip(test_rul['unit_number'], test_rul['RUL_ground_truth']))
    )

    # 9. Save Artifacts
    saved_files = save_processed_artifacts(
        output_base_dir=output_dir,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test_last,
        y_test=y_test_last,
        scaler=scaler,
        train_tabular=train_tab,
        val_tabular=val_tab,
        test_tabular_last=test_tab_last,
    )

    return {
        'shapes': {
            'X_train': x_train.shape,
            'y_train': y_train.shape,
            'X_val': x_val.shape,
            'y_val': y_val.shape,
            'X_test_last': x_test_last.shape,
            'y_test_last': y_test_last.shape,
            'train_tabular': train_tab.shape,
            'val_tabular': val_tab.shape,
            'test_tabular_last': test_tab_last.shape,
        },
        'units': {
            'train_units': int(train_split['unit_number'].nunique()),
            'val_units': int(val_split['unit_number'].nunique()),
            'test_units': int(len(test_units)),
        },
        'saved_files': {k: str(v) for k, v in saved_files.items()},
    }


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    print("Executing self-test for src.features...")
    summary = run_fd001_pipeline(
        raw_dir= str(project_root + "/data/raw"),
        output_dir= str(project_root + "/data"),
        sequence_length=OPTIMAL_WINDOW_SIZE,
        max_rul=MAX_RUL_CLIP,
        val_ratio=0.2,
        random_state=42
    )

    print("\nPipeline execution summary:")
    for category, details in summary.items():
        print(f"  {category}:")
        if isinstance(details, dict):
            for k, v in details.items():
                print(f"    {k}: {v}")
        else:
            print(f"    {details}")

    print("\nSelf-test src.features completed successfully.")
