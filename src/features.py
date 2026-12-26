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
    MULTI_SCALE_WINDOWS,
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

# Tạo các đặc trưng mới (Multi-scale rolling windows P3)
def extract_time_domain_features(
    df: pd.DataFrame,
    sensor_cols: Optional[List[str]] = None,
    window: int = 10,
    windows: Tuple[int, ...] = MULTI_SCALE_WINDOWS,
) -> pd.DataFrame:
    """
    Trích xuất đặc trưng thống kê nhân quả đa khung trượt (P3: Multi-scale Rolling Features)
    cho mô hình bảng (XGBoost, Ridge, LightGBM, RF):
      - Giá trị tức thời (raw / _rz)
      - Sai phân bậc 1 (diff)
      - Trung bình trượt (roll_mean_w{W}) & Độ lệch chuẩn trượt (roll_std_w{W}) trên windows=(10, 20, 30)

    Args:
        df: DataFrame chứa 'unit_number', 'time_cycles' và sensor columns.
        sensor_cols: Danh sách sensor cần trích xuất đặc trưng.
        window: Tham số cũ (giữ tương thích chữ ký).
        windows: Tuple các kích thước cửa sổ trượt đa tỷ lệ (mặc định: (10, 20, 30)).

    Returns:
        pd.DataFrame: Tabular DataFrame enriched with multi-scale causal rolling features.
    """
    if sensor_cols is not None:
        base_cols = [c for c in sensor_cols if c in df.columns]
        rz_cols = [f"{c}_rz" for c in base_cols if f"{c}_rz" in df.columns]
        cols = base_cols + rz_cols
    else:
        cols = [c for c in df.columns if c.startswith("s_")]
    df_out = df.copy()

    # Sort để đảm bảo thứ tự (đặc thù kiểu dữ liệu chuỗi thời gian)
    df_out = df_out.sort_values(by=["unit_number", "time_cycles"]).reset_index(drop=True)
    grouped = df_out.groupby("unit_number")[cols]

    # [DEPRECATED/REPLACED - P3: Trước đây chỉ dùng 1 cửa sổ w=10]
    # # 1. Rolling Mean
    # roll_mean = grouped.transform(lambda x: x.rolling(window=window, min_periods=1).mean())
    # roll_mean.columns = [f"{c}_roll_mean" for c in cols]
    #
    # # 2. Rolling Std
    # roll_std = grouped.transform(lambda x: x.rolling(window=window, min_periods=1).std()).fillna(0.0)
    # roll_std.columns = [f"{c}_roll_std" for c in cols]
    #
    # # 3. Rolling Min
    # roll_min = grouped.transform(lambda x: x.rolling(window=window, min_periods=1).min())
    # roll_min.columns = [f"{c}_roll_min" for c in cols]
    #
    # # 4. Rolling Max
    # roll_max = grouped.transform(lambda x: x.rolling(window=window, min_periods=1).max())
    # roll_max.columns = [f"{c}_roll_max" for c in cols]
    #
    # # 5. Immediate Difference (x_t - x_{t-1})
    # roll_diff = grouped.transform(lambda x: x.diff().fillna(0.0))
    # roll_diff.columns = [f"{c}_roll_diff" for c in cols]
    #
    # # 6. Trend over window (x_t - x_{t-W})
    # roll_trend = grouped.transform(lambda x: (x - x.shift(window)).fillna(0.0))
    # roll_trend.columns = [f"{c}_roll_trend" for c in cols]
    #
    # feature_blocks = [df_out, roll_mean, roll_std, roll_min, roll_max, roll_diff, roll_trend]

    feature_blocks = [df_out]

    # 1. Immediate Difference (đạo hàm bậc 1: x_t - x_{t-1})
    roll_diff = grouped.transform(lambda x: x.diff().fillna(0.0))
    roll_diff.columns = [f"{c}_roll_diff" for c in cols]
    feature_blocks.append(roll_diff)

    # 2. Multi-scale causal Rolling Mean & Std trên các cửa sổ (10, 20, 30)
    for w in windows:
        r_mean = grouped.transform(lambda x: x.rolling(window=w, min_periods=1).mean())
        r_mean.columns = [f"{c}_roll_mean_w{w}" for c in cols]

        r_std = grouped.transform(lambda x: x.rolling(window=w, min_periods=1).std(ddof=0)).fillna(0.0)
        r_std.columns = [f"{c}_roll_std_w{w}" for c in cols]

        feature_blocks.extend([r_mean, r_std])

    enriched_df = pd.concat(feature_blocks, axis=1)

    return enriched_df

# Tạo cửa sổ trượt 3D (P1: Right-Padding + Lengths Masking)
def create_sliding_windows_3d(
    df: pd.DataFrame,
    sequence_length: int = 50,
    sensor_cols: Optional[List[str]] = None,
    target_col: str = "RUL_piecewise",
    right_pad: bool = True,
    pad_value: float = 0.0,
    return_lengths: bool = False,
) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Tạo cửa sổ trượt 3D cho mô hình deep learning hỗ trợ Right-Padding & Lengths Masking (P1):
      - Với mọi chu kỳ t = 1..L của mỗi động cơ:
        + Nếu t < W (hoặc động cơ ngắn hơn W): lấy đoạn [0:t] và đệm phải (right-pad) về độ dài W bằng pad_value=0.0,
          đồng thời ghi nhận độ dài thực tế length = t vào mảng lengths_arr.
        + Nếu t >= W: lấy đủ W bước [t-W:t] bằng sliding_window_view tốc độ C, length = W.

    Returns:
        (X_arr, y_arr) nếu return_lengths=False, hoặc (X_arr, y_arr, lengths_arr) nếu return_lengths=True.
    """
    cols = sensor_cols or [c for c in df.columns if c.startswith("s_")]
    num_sensors = len(cols)
    has_target = target_col in df.columns

    if df.empty:
        empty_x = np.empty((0, sequence_length, num_sensors), dtype=np.float32)
        empty_y = np.empty(0, dtype=np.float32)
        empty_l = np.empty(0, dtype=np.int64)
        return (empty_x, empty_y, empty_l) if return_lengths else (empty_x, empty_y)

    # Đảm bảo dữ liệu được gom cụm liên tục theo unit_number
    if not df["unit_number"].is_monotonic_increasing:
        sort_cols = ["unit_number", "time_cycles"] if "time_cycles" in df.columns else ["unit_number"]
        df = df.sort_values(sort_cols)

    unit_col = df["unit_number"].values
    sensor_data = np.ascontiguousarray(df[cols].values, dtype=np.float32)

    # 1. Tìm các điểm chia cắt giữa các unit_number bằng vectorization
    split_indices = np.where(unit_col[:-1] != unit_col[1:])[0] + 1
    engine_sensor_splits = np.split(sensor_data, split_indices)
    engine_lengths = np.diff(np.concatenate(([0], split_indices, [len(unit_col)])))

    if has_target:
        target_data = df[target_col].values.astype(np.float32)
        engine_target_splits = np.split(target_data, split_indices)
    else:
        engine_target_splits = [None] * len(engine_sensor_splits)

    if not right_pad:
        # [DEPRECATED/REPLACED - P1: Chế độ cũ chỉ lấy các động cơ >= W, bỏ sót động cơ ngắn]
        valid_counts = np.maximum(0, engine_lengths - sequence_length + 1)
        total_windows = int(np.sum(valid_counts))
        if total_windows == 0:
            empty_x = np.empty((0, sequence_length, num_sensors), dtype=np.float32)
            empty_y = np.empty(0, dtype=np.float32)
            empty_l = np.empty(0, dtype=np.int64)
            return (empty_x, empty_y, empty_l) if return_lengths else (empty_x, empty_y)

        X_arr = np.empty((total_windows, sequence_length, num_sensors), dtype=np.float32)
        y_arr = np.empty(total_windows, dtype=np.float32) if has_target else np.empty(0, dtype=np.float32)
        lengths_arr = np.full(total_windows, sequence_length, dtype=np.int64)

        curr_idx = 0
        for ev, tv, k in zip(engine_sensor_splits, engine_target_splits, valid_counts):
            if k <= 0:
                continue
            windows = sliding_window_view(ev, (sequence_length, num_sensors))[:, 0, :, :]
            X_arr[curr_idx : curr_idx + k] = windows
            if has_target:
                y_arr[curr_idx : curr_idx + k] = tv[sequence_length - 1 :]
            curr_idx += k
        return (X_arr, y_arr, lengths_arr) if return_lengths else (X_arr, y_arr)

    # 2. Chế độ mới (P1): Right-padding cho toàn bộ L bước của mỗi động cơ
    total_windows = int(np.sum(engine_lengths))
    X_arr = np.full((total_windows, sequence_length, num_sensors), pad_value, dtype=np.float32)
    y_arr = np.empty(total_windows, dtype=np.float32) if has_target else np.empty(0, dtype=np.float32)
    lengths_arr = np.empty(total_windows, dtype=np.int64)

    curr_idx = 0
    for ev, tv, L in zip(engine_sensor_splits, engine_target_splits, engine_lengths):
        prefix_len = min(L, sequence_length - 1)
        # Các bước đầu đời t = 1..min(L, W-1): đệm phải bằng 0.0
        for t in range(1, prefix_len + 1):
            X_arr[curr_idx, :t, :] = ev[:t, :]
            lengths_arr[curr_idx] = t
            if has_target:
                y_arr[curr_idx] = tv[t - 1]
            curr_idx += 1

        # Các bước đủ cửa sổ W: dùng sliding_window_view C-level
        if L >= sequence_length:
            k = L - sequence_length + 1
            windows = sliding_window_view(ev, (sequence_length, num_sensors))[:, 0, :, :]
            X_arr[curr_idx : curr_idx + k] = windows
            lengths_arr[curr_idx : curr_idx + k] = sequence_length
            if has_target:
                y_arr[curr_idx : curr_idx + k] = tv[sequence_length - 1 :]
            curr_idx += k

    return (X_arr, y_arr, lengths_arr) if return_lengths else (X_arr, y_arr)

# Đã duyệt (P1: Right-Padding + Lengths cho Test Set)
def create_test_sliding_windows_3d(
    test_df: pd.DataFrame,
    test_rul_df: pd.DataFrame,
    sequence_length: int = 50,
    sensor_cols: Optional[List[str]] = None,
    max_rul: int = MAX_RUL_CLIP,
    pad_value: float = 0.0,
    return_lengths: bool = False,
) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Extract the EXACT LAST sliding window of length W for each test engine
    using Right-Padding (0.0) and recording valid sequence lengths when L < W.
    """
    cols = sensor_cols or [c for c in test_df.columns if c.startswith("s_")]
    num_sensors = len(cols)
    X_test_list = []
    y_test_list = []
    lengths_list = []

    # Map unit_number to ground truth RUL
    rul_map = dict(zip(test_rul_df["unit_number"], test_rul_df["RUL"]))

    for unit_id, engine_df in test_df.groupby("unit_number"):
        engine_values = engine_df[cols].values.astype(np.float32)
        n_cycles = len(engine_values)

        if n_cycles < sequence_length:
            # [DEPRECATED/REPLACED - P1: Bỏ cách nhân bản frame đầu gây méo tín hiệu; dùng right-pad = 0.0 + mask]
            # pad_len = sequence_length - n_cycles
            # pad_block = np.repeat(engine_values[:1], pad_len, axis=0)
            # window = np.vstack([pad_block, engine_values])
            window = np.full((sequence_length, num_sensors), pad_value, dtype=np.float32)
            window[:n_cycles, :] = engine_values
            valid_len = n_cycles
        else:
            window = engine_values[-sequence_length:]
            valid_len = sequence_length

        X_test_list.append(window)
        lengths_list.append(valid_len)

        true_rul = rul_map.get(unit_id, 0.0)
        clipped_rul = min(float(true_rul), float(max_rul))
        y_test_list.append(clipped_rul)

    X_test = np.asarray(X_test_list, dtype=np.float32)
    y_test = np.asarray(y_test_list, dtype=np.float32)
    lengths_test = np.asarray(lengths_list, dtype=np.int64)

    return (X_test, y_test, lengths_test) if return_lengths else (X_test, y_test)

# Đã duyệt
def prepare_and_cache_dataset(
    subset: str = "FD001",
    sequence_length: Optional[int] = None,
    sensor_mode: str = "all",
    use_regime_clustering: bool = False,
    val_ratio: float = 0.2,
    regime_mode: str = "auto",
    disable_regime: bool = False,
    disable_ema: bool = False,
    processed_root: Optional[Path] = None,
    interim_root: Optional[Path] = None,
    scalers_root: Optional[Path] = None,
) -> Dict[str, Union[np.ndarray, pd.DataFrame]]:
    """
    Full pipeline execution: Clean -> Split -> Extract Tabular & 3D Tensors (with Lengths) -> Cache.

    [ABLATION] disable_regime / disable_ema tắt từng thành phần; processed_root / interim_root / scalers_root
    chuyển toàn bộ cache sang thư mục riêng. Không truyền gì thì chạy y hệt benchmark.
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

        # [DEPRECATED/REPLACED - P1: Cho phép W=50 trên ALL và FD004 nhờ cơ chế right-padding + masking]
        # # 3. Khống chế cửa sổ trượt chuẩn W=15 để tuân thủ 100% Zero-Padding = 0 trên toàn bộ 4 tập test (T_min FD004 = 19)
        # if sequence_length is not None and sequence_length > 15:
        #     print(
        #         f"[Warning] sequence_length={sequence_length} vượt quá T_min của FD004 (19 chu kỳ). "
        #         f"Tự động đặt lại W=15 để đảm bảo 100% test engines không bị padding."
        #     )
        #     seq_len = 15
        # else:
        #     seq_len = sequence_length or WINDOW_SIZES.get("ALL", 15)
        seq_len = sequence_length or WINDOW_SIZES.get("ALL", 50)
    else:
        # Tự động kích hoạt regime clustering cho các tập đa chế độ bay FD002, FD004
        if subset_upper in ("FD002", "FD004"):
            use_regime_clustering = True
        seq_len = sequence_length or WINDOW_SIZES.get(subset_upper, 50)

    # [ABLATION] Tắt hẳn K-Means + Regime Z-Score (ghi đè cả phần ép bật ở trên)
    if disable_regime:
        use_regime_clustering = False

    # P3: Tự động chọn regime_mode='both' cho FD004 và ALL để mô hình bảng tận dụng cả tín hiệu gốc lẫn _rz
    resolved_regime_mode = regime_mode
    if resolved_regime_mode == "auto":
        resolved_regime_mode = "both" if subset_upper in ("FD004", "ALL") else "replace"

    if sensor_mode == "selected14":
        sensor_cols = SELECTED_SENSORS_14.copy()
    else:
        sensor_cols = ALL_SENSORS_21.copy()

    print(f"\n==================================================================")
    print(f" Preparing Artifacts: Subset={subset_upper}, W={seq_len}, RegimeClustering={use_regime_clustering}, RegimeMode={resolved_regime_mode}")
    if disable_regime or disable_ema or processed_root is not None:
        print(f" [Ablation] disable_regime={disable_regime}, disable_ema={disable_ema}, processed_root={processed_root}")
    print(f"==================================================================")

    # 1. Preprocess & Normalize (bao gồm lọc cảm biến hằng số var < 1e-6 trên Train)
    train_df, test_df, test_rul_df, scaler, clusterer = preprocess_dataset(
        subset=subset_upper,
        use_regime_clustering=use_regime_clustering,
        sensor_cols=sensor_cols,
        regime_mode=resolved_regime_mode,
        disable_regime=disable_regime,
        disable_ema=disable_ema,
        interim_root=interim_root,
        scalers_root=scalers_root,
    )
    active_cols = scaler.sensor_cols or sensor_cols
    # Nếu ở chế độ 'both', tensor 3D dùng các cột chuẩn hóa cụm (_rz) để giữ biên độ đồng nhất cho mạng sâu
    seq_cols = [f"{c}_rz" for c in active_cols] if (use_regime_clustering and resolved_regime_mode == "both") else active_cols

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

    # 3. 3D Sequence Tensors + Lengths (Right-Padded)
    print(f"[Windowing] Building 3D sequence tensors with Right-Padding & Lengths (W={seq_len}, C={len(seq_cols)})...")
    X_train, y_train, len_train = create_sliding_windows_3d(
        train_split, sequence_length=seq_len, sensor_cols=seq_cols, return_lengths=True
    )
    X_val, y_val, len_val = create_sliding_windows_3d(
        val_split, sequence_length=seq_len, sensor_cols=seq_cols, return_lengths=True
    )
    X_test, y_test, len_test = create_test_sliding_windows_3d(
        test_df, test_rul_df, sequence_length=seq_len, sensor_cols=seq_cols, return_lengths=True
    )

    print(f"[Tensors] X_train: {X_train.shape}, y_train: {y_train.shape}, lengths: {len_train.shape}")
    print(f"[Tensors] X_val:   {X_val.shape}, y_val:   {y_val.shape}, lengths: {len_val.shape}")
    print(f"[Tensors] X_test:  {X_test.shape}, y_test:  {y_test.shape}, lengths: {len_test.shape}")

    # 4. Tabular Feature Extraction (Multi-scale windows 10, 20, 30)
    print(f"[Tabular] Extracting multi-scale rolling statistical features (windows={MULTI_SCALE_WINDOWS})...")
    train_tab = extract_time_domain_features(train_split, sensor_cols=active_cols)
    val_tab = extract_time_domain_features(val_split, sensor_cols=active_cols)
    test_tab = extract_time_domain_features(test_df, sensor_cols=active_cols)

    # Lấy chu kỳ quan sát cuối cùng cho tập test dạng bảng và gán nhãn ground truth RUL
    test_tab_last = test_tab.groupby("unit_number").last().reset_index()
    rul_map = dict(zip(test_rul_df["unit_number"], test_rul_df["RUL"]))
    test_tab_last["RUL"] = test_tab_last["unit_number"].map(rul_map).astype(float)
    test_tab_last["RUL_piecewise"] = test_tab_last["RUL"].clip(upper=MAX_RUL_CLIP)

    # 5. Persist to data/processed/<SUBSET>/
    out_dir = (Path(processed_root) if processed_root is not None else PROCESSED_DATA_DIR) / subset_upper
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "X_train.npy", X_train)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "lengths_train.npy", len_train)
    np.save(out_dir / "X_val.npy", X_val)
    np.save(out_dir / "y_val.npy", y_val)
    np.save(out_dir / "lengths_val.npy", len_val)
    np.save(out_dir / "X_test_last.npy", X_test)
    np.save(out_dir / "y_test_last.npy", y_test)
    np.save(out_dir / "lengths_test_last.npy", len_test)

    train_tab.to_parquet(out_dir / "train_tabular.parquet", index=False)
    val_tab.to_parquet(out_dir / "val_tabular.parquet", index=False)
    test_tab_last.to_parquet(out_dir / "test_tabular_last.parquet", index=False)

    print(f"[Storage] Successfully cached processed arrays in: {out_dir}")

    # Đồng bộ sang UNIFIED nếu là ALL để đảm bảo tính tương thích chéo
    # [ABLATION] Không nhân bản sang UNIFIED khi chạy ablation (tốn đĩa, không ai đọc).
    if is_universal and processed_root is None:
        unified_dir = PROCESSED_DATA_DIR / "UNIFIED"
        unified_dir.mkdir(parents=True, exist_ok=True)
        for fname in [
            "X_train.npy", "y_train.npy", "lengths_train.npy",
            "X_val.npy", "y_val.npy", "lengths_val.npy",
            "X_test_last.npy", "y_test_last.npy", "lengths_test_last.npy",
        ]:
            np.save(unified_dir / fname, np.load(out_dir / fname))
        train_tab.to_parquet(unified_dir / "train_tabular.parquet", index=False)
        val_tab.to_parquet(unified_dir / "val_tabular.parquet", index=False)
        test_tab_last.to_parquet(unified_dir / "test_tabular_last.parquet", index=False)
        print(f"[Storage] Mirrored cache to UNIFIED directory: {unified_dir}")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "lengths_train": len_train,
        "X_val": X_val,
        "y_val": y_val,
        "lengths_val": len_val,
        "X_test": X_test,
        "y_test": y_test,
        "lengths_test": len_test,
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

