"""
Feature Engineering and Sequence Windowing Module for NASA C-MAPSS.

This module provides:
  1. Engine-level Train / Validation splitting (Anti-leakage).
  2. Tabular time-domain statistical feature extraction for ML models (XGBoost, Ridge).
  3. Sliding-window 3D tensor extraction (N, W, C) for deep sequence models (CNN-LSTM, LSTM).
  4. End-to-end dataset caching into data/processed/<SUBSET>/.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

from src.config import (
    ALL_SENSORS_21,
    MAX_RUL_CLIP,
    PROCESSED_DATA_DIR,
    SELECTED_SENSORS_14,
    WINDOW_SIZES,
)
from src.preprocessing import preprocess_dataset

# Đã duyệt
def split_train_val_units(
    df: pd.DataFrame,
    val_ratio: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Args:
        df: Input DataFrame containing 'unit_number'.
        val_ratio: Proportion of engine units allocated to validation (default: 0.2).
        random_state: Seed for reproducible random splitting.

    Returns:
        Tuple of (train_df, val_df).
    """
    unique_units = df["unit_number"].unique()
    rng = np.random.RandomState(random_state)
    shuffled_units = rng.permutation(unique_units) # -> trộn các unit (engines) lại ngẫu nhiên

    val_count = int(np.ceil(len(unique_units) * val_ratio))
    val_units = set(shuffled_units[:val_count])
    train_units = set(shuffled_units[val_count:])

    train_df = df[df["unit_number"].isin(train_units)].copy().reset_index(drop=True)
    val_df = df[df["unit_number"].isin(val_units)].copy().reset_index(drop=True)

    return train_df, val_df

# Tạo các đặc trưng mới (các đại lượng thống kê w=10) -> đã duyệt
def extract_time_domain_features(
    df: pd.DataFrame,
    sensor_cols: Optional[List[str]] = None,
    window: int = 10,
) -> pd.DataFrame:
    """
    Trích xuất đặc trưng thống kê dạng trượt (Mean, Std, Min, Max, Diff, Trend)
    mỗi đơn vị động cơ cho Tabular Machine Learning models (e.g. XGBoost).

    Args:
        df: DataFrame chứa 'unit_number', 'time_cycles' và sensor columns.
        sensor_cols: Danh sách sensor cần trích xuất đặc trưng.
        window: Rolling window size (default: 10 cycles).

    Returns:
        pd.DataFrame: Tabular DataFrame enriched with rolling features.
    """
    cols = sensor_cols or [c for c in df.columns if c.startswith("s_")]
    df_out = df.copy()

    # Sort để đảm bảo thứ tự (đặc thù kiểu dữ liệu chuỗi thời gian)
    df_out = df_out.sort_values(by=["unit_number", "time_cycles"]).reset_index(drop=True)
    grouped = df_out.groupby("unit_number")[cols]

    # 1. Rolling Mean
    roll_mean = grouped.transform(lambda x: x.rolling(window=window, min_periods=1).mean())
    roll_mean.columns = [f"{c}_roll_mean" for c in cols]

    # 2. Rolling Std
    roll_std = grouped.transform(lambda x: x.rolling(window=window, min_periods=1).std()).fillna(0.0)
    roll_std.columns = [f"{c}_roll_std" for c in cols]

    # 3. Rolling Min
    roll_min = grouped.transform(lambda x: x.rolling(window=window, min_periods=1).min())
    roll_min.columns = [f"{c}_roll_min" for c in cols]

    # 4. Rolling Max
    roll_max = grouped.transform(lambda x: x.rolling(window=window, min_periods=1).max())
    roll_max.columns = [f"{c}_roll_max" for c in cols]

    # 5. Immediate Difference (x_t - x_{t-1})
    roll_diff = grouped.transform(lambda x: x.diff().fillna(0.0))
    roll_diff.columns = [f"{c}_roll_diff" for c in cols]

    # 6. Trend over window (x_t - x_{t-W})
    roll_trend = grouped.transform(lambda x: (x - x.shift(window)).fillna(0.0))
    roll_trend.columns = [f"{c}_roll_trend" for c in cols]

    feature_blocks = [df_out, roll_mean, roll_std, roll_min, roll_max, roll_diff, roll_trend]
    enriched_df = pd.concat(feature_blocks, axis=1)

    return enriched_df

# Tạo cửa sổ trượt 3D -> đã duyệt
def create_sliding_windows_3d(
    df: pd.DataFrame,
    sequence_length: int = 30,
    sensor_cols: Optional[List[str]] = None,
    target_col: str = "RUL_piecewise",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tạo cửa sổ trượt 3D cho mô hình deep learning sử dụng sliding_window_view
    kết hợp cấp phát bộ nhớ tĩnh (pre-allocation) để đạt hiệu năng C-level tối đa.

    Args:
        df: Input DataFrame chứa 'unit_number', sensor columns và target_col.
        sequence_length: Chiều dài cửa sổ trượt temporal (W).
        sensor_cols: Danh sách các cột cảm biến đưa vào tensor 3D.
        target_col: Tên cột nhãn RUL tại điểm cắt của cửa sổ.

    Returns:
        Tuple of (X_arr, y_arr):
            - X_arr: Mảng 3D shape (N_samples, sequence_length, num_sensors), float32.
            - y_arr: Mảng 1D shape (N_samples,), float32.
    """
    cols = sensor_cols or [c for c in df.columns if c.startswith("s_")]
    num_sensors = len(cols)
    has_target = target_col in df.columns

    if df.empty:
        return (
            np.empty((0, sequence_length, num_sensors), dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )

    # Đảm bảo dữ liệu được gom cụm liên tục theo unit_number
    if not df["unit_number"].is_monotonic_increasing:
        sort_cols = ["unit_number", "time_cycles"] if "time_cycles" in df.columns else ["unit_number"]
        df = df.sort_values(sort_cols)

    unit_col = df["unit_number"].values
    sensor_data = np.ascontiguousarray(df[cols].values, dtype=np.float32)

    # 1. Tìm các điểm chia cắt giữa các unit_number bằng vectorization
    split_indices = np.where(unit_col[:-1] != unit_col[1:])[0] + 1
    engine_sensor_splits = np.split(sensor_data, split_indices)

    # 2. Tính số lượng cửa sổ hợp lệ cho từng động cơ
    engine_lengths = np.diff(np.concatenate(([0], split_indices, [len(unit_col)])))
    valid_counts = np.maximum(0, engine_lengths - sequence_length + 1)
    total_windows = int(np.sum(valid_counts))

    if total_windows == 0:
        return (
            np.empty((0, sequence_length, num_sensors), dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )

    # 3. Cấp phát trước toàn bộ mảng đích (Pre-allocation)
    X_arr = np.empty((total_windows, sequence_length, num_sensors), dtype=np.float32)
    y_arr = np.empty(total_windows, dtype=np.float32) if has_target else np.empty(0, dtype=np.float32)

    if has_target:
        target_data = df[target_col].values.astype(np.float32)
        engine_target_splits = np.split(target_data, split_indices)
    else:
        engine_target_splits = [None] * len(engine_sensor_splits)

    # 4. Trích xuất cửa sổ ở tầng C bằng sliding_window_view và ghi trực tiếp
    curr_idx = 0
    for ev, tv, k in zip(engine_sensor_splits, engine_target_splits, valid_counts):
        if k <= 0:
            continue
        windows = sliding_window_view(ev, (sequence_length, num_sensors))[:, 0, :, :]
        X_arr[curr_idx : curr_idx + k] = windows
        if has_target:
            y_arr[curr_idx : curr_idx + k] = tv[sequence_length - 1 :]
        curr_idx += k

    return X_arr, y_arr

# Đã duyệt
def create_test_sliding_windows_3d(
    test_df: pd.DataFrame,
    test_rul_df: pd.DataFrame,
    sequence_length: int = 30,
    sensor_cols: Optional[List[str]] = None,
    max_rul: int = MAX_RUL_CLIP,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract the EXACT LAST sliding window of length W for each test engine.

    Args:
        test_df: Test DataFrame with censored engine trajectories.
        test_rul_df: Ground truth RUL values for each test engine.
        sequence_length: Length of window (W).
        sensor_cols: List of sensor columns.
        max_rul: Upper clip boundary for piecewise RUL.

    Returns:
        Tuple of (X_test, y_test):
            - X_test: Shape (N_engines, sequence_length, num_sensors), float32.
            - y_test: Shape (N_engines,), float32 clipped RUL.
    """
    cols = sensor_cols or [c for c in test_df.columns if c.startswith("s_")]
    X_test_list = []
    y_test_list = []

    # Map unit_number to ground truth RUL
    rul_map = dict(zip(test_rul_df["unit_number"], test_rul_df["RUL"]))

    for unit_id, engine_df in test_df.groupby("unit_number"):
        engine_values = engine_df[cols].values
        n_cycles = len(engine_values)

        if n_cycles < sequence_length:
            # Replicate first frame if trajectory is unexpectedly shorter than W
            pad_len = sequence_length - n_cycles
            pad_block = np.repeat(engine_values[:1], pad_len, axis=0)
            window = np.vstack([pad_block, engine_values])
        else:
            window = engine_values[-sequence_length:]

        X_test_list.append(window)

        true_rul = rul_map.get(unit_id, 0.0)
        clipped_rul = min(float(true_rul), float(max_rul))
        y_test_list.append(clipped_rul)

    X_test = np.asarray(X_test_list, dtype=np.float32)
    y_test = np.asarray(y_test_list, dtype=np.float32)

    return X_test, y_test

# Đã duyệt
def prepare_and_cache_dataset(
    subset: str = "FD001",
    sequence_length: Optional[int] = None,
    sensor_mode: str = "all",
    use_regime_clustering: bool = False,
    val_ratio: float = 0.2,
) -> Dict[str, Union[np.ndarray, pd.DataFrame]]:
    """
    Full pipeline execution: Clean -> Split -> Extract Tabular & 3D Tensors -> Cache.

    Args:
        subset: One of ('FD001', 'FD002', 'FD003', 'FD004', 'ALL', 'UNIFIED').
        sequence_length: Window size W. If None, chosen automatically from WINDOW_SIZES.
        sensor_mode: 'all' (21 sensors) or 'selected14' (14 sensors).
        use_regime_clustering: Whether to force K-Means normalization.
        val_ratio: Validation split ratio (default: 0.2).

    Returns:
        Dictionary of prepared arrays and tabular dataframes.
    """
    subset_upper = subset.upper()
    if subset_upper == "UNIFIED":
        subset_upper = "ALL"

    valid_options = ("FD001", "FD002", "FD003", "FD004", "ALL")
    if subset_upper not in valid_options:
        raise ValueError(f"Subset '{subset}' không hợp lệ. Phải là một trong {valid_options} hoặc 'UNIFIED'.")

    is_universal = (subset_upper == "ALL")

    # Xử lý đặc thù cho trường hợp subset = 'ALL' (Universal General Model):
    if is_universal:
        # 1. Bắt buộc kích hoạt Regime Clustering (K-Means, k=6) vì ALL chứa đa chế độ bay (FD002, FD004)
        use_regime_clustering = True

        # 2. Bắt buộc sử dụng trọn vẹn 21 cảm biến để không làm mất biomarker s_10 và các kênh đảo cực của FD003/FD004
        if sensor_mode == "selected14":
            print("[Warning] Universal Model (ALL) yêu cầu đủ 21 kênh cảm biến. Tự động chuyển sensor_mode sang 'all'.")
            sensor_mode = "all"

        # 3. Khống chế cửa sổ trượt chuẩn W=15 để tuân thủ 100% Zero-Padding = 0 trên toàn bộ 4 tập test (T_min FD004 = 19)
        if sequence_length is not None and sequence_length > 15:
            print(
                f"[Warning] sequence_length={sequence_length} vượt quá T_min của FD004 (19 chu kỳ). "
                f"Tự động đặt lại W=15 để đảm bảo 100% test engines không bị padding."
            )
            seq_len = 15
        else:
            seq_len = sequence_length or WINDOW_SIZES.get("ALL", 15)
    else:
        # Tự động kích hoạt regime clustering cho các tập đa chế độ bay FD002, FD004
        if subset_upper in ("FD002", "FD004"):
            use_regime_clustering = True
        seq_len = sequence_length or WINDOW_SIZES.get(subset_upper, 15)

    if sensor_mode == "selected14":
        sensor_cols = SELECTED_SENSORS_14.copy()
    else:
        sensor_cols = ALL_SENSORS_21.copy()

    print(f"\n==================================================================")
    print(f" Preparing Artifacts: Subset={subset_upper}, W={seq_len}, Sensors={len(sensor_cols)}, RegimeClustering={use_regime_clustering}")
    print(f"==================================================================")

    # 1. Preprocess & Normalize
    train_df, test_df, test_rul_df, scaler, clusterer = preprocess_dataset(
        subset=subset_upper,
        use_regime_clustering=use_regime_clustering,
        sensor_cols=sensor_cols,
    )

    # 2. Train / Val Engine Split (Phân tầng theo từng subset nếu là ALL để đảm bảo cân bằng)
    if is_universal and "subset" in train_df.columns:
        print("[Split] Thực hiện Stratified Engine Split theo từng subset con (FD001-FD004)...")
        train_parts, val_parts = [], []
        for sub_name, sub_df in train_df.groupby("subset"):
            tr_part, val_part = split_train_val_units(sub_df, val_ratio=val_ratio)
            train_parts.append(tr_part)
            val_parts.append(val_part)
        train_split = pd.concat(train_parts, ignore_index=True)
        val_split = pd.concat(val_parts, ignore_index=True)
    else:
        train_split, val_split = split_train_val_units(train_df, val_ratio=val_ratio)

    print(f"[Split] Train engines: {train_split['unit_number'].nunique()}, Val engines: {val_split['unit_number'].nunique()}")

    # 3. 3D Sequence Tensors
    print(f"[Windowing] Building 3D sequence tensors (W={seq_len})...")
    X_train, y_train = create_sliding_windows_3d(train_split, sequence_length=seq_len, sensor_cols=sensor_cols)
    X_val, y_val = create_sliding_windows_3d(val_split, sequence_length=seq_len, sensor_cols=sensor_cols)
    X_test, y_test = create_test_sliding_windows_3d(test_df, test_rul_df, sequence_length=seq_len, sensor_cols=sensor_cols)

    print(f"[Tensors] X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"[Tensors] X_val:   {X_val.shape}, y_val:   {y_val.shape}")
    print(f"[Tensors] X_test:  {X_test.shape}, y_test:  {y_test.shape}")

    # 4. Tabular Feature Extraction (for XGBoost)
    print(f"[Tabular] Extracting rolling statistical features...")
    train_tab = extract_time_domain_features(train_split, sensor_cols=sensor_cols)
    val_tab = extract_time_domain_features(val_split, sensor_cols=sensor_cols)
    test_tab = extract_time_domain_features(test_df, sensor_cols=sensor_cols)

    # Lấy chu kỳ quan sát cuối cùng cho tập test dạng bảng và gán nhãn ground truth RUL
    test_tab_last = test_tab.groupby("unit_number").last().reset_index()
    rul_map = dict(zip(test_rul_df["unit_number"], test_rul_df["RUL"]))
    test_tab_last["RUL"] = test_tab_last["unit_number"].map(rul_map).astype(float)
    test_tab_last["RUL_piecewise"] = test_tab_last["RUL"].clip(upper=MAX_RUL_CLIP)

    # 5. Persist to data/processed/<SUBSET>/
    out_dir = PROCESSED_DATA_DIR / subset_upper
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "X_train.npy", X_train)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "X_val.npy", X_val)
    np.save(out_dir / "y_val.npy", y_val)
    np.save(out_dir / "X_test_last.npy", X_test)
    np.save(out_dir / "y_test_last.npy", y_test)

    train_tab.to_parquet(out_dir / "train_tabular.parquet", index=False)
    val_tab.to_parquet(out_dir / "val_tabular.parquet", index=False)
    test_tab_last.to_parquet(out_dir / "test_tabular_last.parquet", index=False)

    print(f"[Storage] Successfully cached processed arrays in: {out_dir}")

    # Đồng bộ sang UNIFIED nếu là ALL để đảm bảo tính tương thích chéo
    if is_universal:
        unified_dir = PROCESSED_DATA_DIR / "UNIFIED"
        unified_dir.mkdir(parents=True, exist_ok=True)
        for fname in ["X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy", "X_test_last.npy", "y_test_last.npy"]:
            np.save(unified_dir / fname, np.load(out_dir / fname))
        train_tab.to_parquet(unified_dir / "train_tabular.parquet", index=False)
        val_tab.to_parquet(unified_dir / "val_tabular.parquet", index=False)
        test_tab_last.to_parquet(unified_dir / "test_tabular_last.parquet", index=False)
        print(f"[Storage] Mirrored cache to UNIFIED directory: {unified_dir}")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "train_tabular": train_tab,
        "val_tabular": val_tab,
        "test_tabular_last": test_tab_last,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare Features & Tensors for NASA C-MAPSS")
    parser.add_argument("--dataset", type=str, default="FD001", choices=["FD001", "FD002", "FD003", "FD004", "ALL", "UNIFIED"])
    parser.add_argument("--sequence_length", type=int, default=None)
    parser.add_argument("--sensor_mode", type=str, default="all", choices=["all", "selected14"])
    args = parser.parse_args()

    prepare_and_cache_dataset(
        subset=args.dataset,
        sequence_length=args.sequence_length,
        sensor_mode=args.sensor_mode,
    )

