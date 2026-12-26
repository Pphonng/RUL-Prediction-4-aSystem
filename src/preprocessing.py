"""
This module provides data cleaning, target RUL labeling with piecewise linear clipping,
optional Operating Regime Normalization (K-Means), temporal signal smoothing (EMA),
and an anti-leakage scaler wrapper tailored for industrial predictive maintenance pipelines.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import (
    ALL_SENSORS_21,
    INDEX_COLUMNS,
    INTERIM_DATA_DIR,
    MAX_RUL_CLIP,
    SCALERS_DIR,
    SELECTED_SENSORS_14,
    SETTING_COLUMNS,
    SINGLE_REGIME_SUBSETS,
    VARIANCE_THRESHOLD_DEFAULT,
)
from src.data_loader import load_cmapss_data
from src.regime_clustering import OperatingRegimeClusterer
#==================================================================================================
# THUẬT TOÁN DYNAMIC KNEE POINT (PHƯƠNG ÁN 2: SENSOR HEALTH INDEX & CUSUM CHANGEPOINT DETECTION)
#==================================================================================================

def detect_sensor_knee_point(
    engine_df: pd.DataFrame,
    sensor_cols: Optional[List[str]] = None,
    baseline_ratio: float = 0.20,
    max_baseline_cycles: int = 25,
    min_baseline_cycles: int = 10,
    threshold_sigma: float = 2.0,
    consecutive_cycles: int = 3,
) -> int:
    """
    Xác định điểm gãy động t_knee (chu kỳ bắt đầu xuất hiện suy thoái cơ học vi mô)
    của một động cơ dựa trên độ trôi dạt chỉ số sức khỏe tổng hợp (Composite Health Drift Index).

    Nguyên lý vật lý & Khoa học dữ liệu:
      1. Khởi tạo Healthy Baseline từ N_0 chu kỳ đầu đời của động cơ.
      2. Lọc bỏ các cảm biến hằng số (zero-variance / flat sensors, ví dụ std <= 1e-4).
      3. Chuẩn hóa độ lệch tuyệt đối z-score theo từng kênh cảm biến hoạt động.
      4. Tổng hợp thành chỉ số suy thoái trung bình Health Index (HI_t).
      5. Áp dụng kiểm định vượt dải chuẩn liên tục (Persistent Threshold Exceedance):
         Nếu HI_t > threshold_sigma liên tục trong `consecutive_cycles` chu kỳ,
         thời điểm đầu tiên vượt ngưỡng được xác nhận là chu kỳ bắt đầu suy thoái (t_knee).

    Args:
        engine_df: DataFrame của duy nhất 1 động cơ (sắp xếp theo 'time_cycles').
        sensor_cols: Danh sách cột cảm biến để theo dõi độ trôi (mặc định: tất cả cột s_*).
        baseline_ratio: Tỷ lệ chu kỳ đầu đời lành lặn (mặc định: 20%).
        max_baseline_cycles: Số chu kỳ baseline tối đa (mặc định: 25).
        min_baseline_cycles: Số chu kỳ baseline tối thiểu (mặc định: 10).
        threshold_sigma: Ngưỡng trôi dạt z-score (mặc định: 2.0).
        consecutive_cycles: Số chu kỳ liên tiếp vượt ngưỡng để chống nhiễu đơn lẻ (mặc định: 3).

    Returns:
        int: Chu kỳ bắt đầu suy thoái t_knee.
    """
    sensors = sensor_cols or [c for c in engine_df.columns if c.startswith("s_")]
    if not sensors:
        return int(len(engine_df) * 0.4)

    arr = engine_df[sensors].values
    n_cycles = len(arr)

    # 1. Xác định độ dài giai đoạn Baseline lành lặn
    base_len = min(max_baseline_cycles, max(min_baseline_cycles, int(n_cycles * baseline_ratio)))
    if base_len >= n_cycles:
        base_len = max(1, n_cycles // 2)

    # 2. Lọc cảm biến có biến thiên (loại bỏ cảm biến phẳng có std ~ 0)
    stds = np.std(arr, axis=0)
    active_idx = np.where(stds > 1e-4)[0]
    if len(active_idx) == 0:
        return int(engine_df["time_cycles"].iloc[int(n_cycles * 0.4)])

    base_data = arr[:base_len, active_idx]
    mu = np.mean(base_data, axis=0)
    sigma = np.std(base_data, axis=0) + 1e-4

    # 3. Tính Composite Health Drift Index
    z_scores = np.abs((arr[:, active_idx] - mu) / sigma)
    health_drift = np.mean(z_scores, axis=1)

    # 4. Kiểm tra điều kiện vượt ngưỡng liên tiếp k chu kỳ
    for i in range(base_len, n_cycles - consecutive_cycles + 1):
        if np.all(health_drift[i : i + consecutive_cycles] > threshold_sigma):
            return int(engine_df["time_cycles"].iloc[i])

    # Fallback an toàn nếu động cơ hao mòn cực kỳ đều đặn
    return int(engine_df["time_cycles"].iloc[int(n_cycles * 0.4)])


def clip_rul(
    series: Union[pd.Series, np.ndarray],
    max_rul: Union[int, float, pd.Series, np.ndarray] = MAX_RUL_CLIP,
) -> Union[pd.Series, np.ndarray]:
    """
    Kẹp nhãn RUL theo ngưỡng trần (hỗ trợ cả ngưỡng vô hướng cố định hoặc mảng/Series ngưỡng động).
    """
    if isinstance(series, pd.Series):
        if isinstance(max_rul, pd.Series):
            return np.minimum(series, max_rul)
        return series.clip(upper=max_rul)
    if isinstance(max_rul, np.ndarray):
        return np.minimum(series, max_rul)
    return np.clip(series, a_min=None, a_max=max_rul)


def add_rul_labels(
    df: pd.DataFrame,
    method: str = "sensor_cusum",
    max_rul: int = MAX_RUL_CLIP,
    min_clip: int = 90,
    max_clip: int = 140,
    sensor_cols: Optional[List[str]] = None,
    threshold_sigma: float = 2.0,
    consecutive_cycles: int = 3,
) -> pd.DataFrame:
    """
    Tính nhãn RUL Piecewise theo cơ chế Dynamic Knee Point (Phương án 2: Sensor CUSUM)
    hoặc tương thích ngược với Static Clip.

    Args:
        df: DataFrame chứa 'unit_number', 'time_cycles', và các cột cảm biến.
        method:
            - 'sensor_cusum' (Mặc định - Phương án 2): Clip động theo điểm gãy trôi dạt cảm biến.
            - 'static': Clip cố định theo max_rul (125 chu kỳ).
            - 'dynamic_ratio': Clip động theo tỷ lệ vòng đời (mặc định 60% T_max).
        max_rul: Ngưỡng trần cố định khi dùng method='static' (mặc định: 125).
        min_clip: Cận dưới an toàn của RUL_max động (mặc định: 90 chu kỳ).
        max_clip: Cận trên an toàn của RUL_max động (mặc định: 140 chu kỳ).
        sensor_cols: Danh sách cảm biến dùng để tính Health Index.
        threshold_sigma: Ngưỡng trôi dạt z-score (mặc định: 2.0).
        consecutive_cycles: Số chu kỳ liên tiếp vượt ngưỡng (mặc định: 3).

    Returns:
        pd.DataFrame: DataFrame kèm các cột 'RUL_linear', 'RUL_piecewise', và 't_knee'.
    """
    df_out = df.copy()
    max_cycles = df_out.groupby("unit_number")["time_cycles"].transform("max")
    df_out["RUL_linear"] = (max_cycles - df_out["time_cycles"]).astype(float)

    method_clean = method.lower().strip()

    if method_clean == "static":
        df_out["RUL_piecewise"] = clip_rul(df_out["RUL_linear"], max_rul=max_rul)
        df_out["t_knee"] = np.maximum(0, max_cycles - max_rul).astype(int)

    elif method_clean == "dynamic_ratio":
        # Tỷ lệ 60% vòng đời suy thoái
        rul_max_dyn = (max_cycles * 0.60).round().clip(lower=min_clip, upper=max_clip)
        df_out["RUL_piecewise"] = np.minimum(df_out["RUL_linear"].values, rul_max_dyn.values).astype(float)
        df_out["t_knee"] = np.maximum(0, max_cycles - rul_max_dyn).astype(int)

    elif method_clean in ("sensor_cusum", "dynamic", "cusum"):
        rul_piecewise_chunks = []
        t_knee_chunks = []

        for unit_id, group in df_out.groupby("unit_number", sort=False):
            t_knee = detect_sensor_knee_point(
                group,
                sensor_cols=sensor_cols,
                threshold_sigma=threshold_sigma,
                consecutive_cycles=consecutive_cycles,
            )
            t_max_unit = group["time_cycles"].max()
            rul_max_unit = float(np.clip(t_max_unit - t_knee, min_clip, max_clip))

            pw = np.minimum(group["RUL_linear"].values, rul_max_unit).astype(float)
            rul_piecewise_chunks.append(pw)
            t_knee_chunks.append(np.full(len(group), t_knee, dtype=int))

        df_out["RUL_piecewise"] = np.concatenate(rul_piecewise_chunks)
        df_out["t_knee"] = np.concatenate(t_knee_chunks)

    else:
        raise ValueError(
            f"Unknown RUL clip method '{method}'. Choose from: 'sensor_cusum', 'static', 'dynamic_ratio'."
        )

    return df_out


#==================================================================================================
# Hàm làm mượt - EMA -> đã duyệt
def smooth_sensor_signals(
    df: pd.DataFrame,
    sensor_cols: Optional[List[str]] = None,
    method: str = "ema",
    alpha: float = 0.3,
) -> pd.DataFrame:
    """
    Args:
        df: Input DataFrame containing 'unit_number' and sensor columns.
        sensor_cols: List of sensor columns to smooth (defaults to all present sensors).
        method: Smoothing method (default: 'ema').
        alpha: Smoothing factor (0 < alpha <= 1). Smaller alpha yields smoother trajectories.

    Returns:
        pd.DataFrame: Transformed copy of df with smoothed sensor columns.
    """
    cols = sensor_cols or [c for c in df.columns if c.startswith("s_")]
    df_out = df.copy()

    if method.lower() == "ema":
        smoothed_sensors = (
            df_out.groupby("unit_number")[cols]
            .transform(lambda group: group.ewm(alpha=alpha, adjust=False).mean())
        )
        df_out[cols] = smoothed_sensors
    elif method.lower() == "rolling":
        smoothed_sensors = (
            df_out.groupby("unit_number")[cols]
            .transform(lambda group: group.rolling(window=5, min_periods=1).mean())
        )
        df_out[cols] = smoothed_sensors
    else:
        raise ValueError(f"Unsupported smoothing method: '{method}'. Choose 'ema' or 'rolling'.")

    return df_out

# Scaler
class UnifiedScaler(BaseEstimator, TransformerMixin):
    """
    Anti-leakage scaler wrapper for NASA C-MAPSS.
    
    Guarantees strict separation of concerns: statistical distributions (min/max or mean/std)
    are fitted exclusively on the training set, then applied consistently to Validation and Test splits.
    """

    def __init__(
        self,
        scaler_type: str = "minmax",
        feature_range: Tuple[float, float] = (0.0, 1.0),
    ) -> None:
        """
            Variables:
                self.scaler_type - tên loại scaler.
                self.feature_range - tuple chứa khoảng đặc trưng.
                self.sensor_cols - danh sách các cột sensor.
        """

        self.scaler_type: str = scaler_type.lower()
        self.feature_range: Tuple[float, float] = feature_range
        self.sensor_cols: List[str] = []

        if self.scaler_type == "minmax":
            self.internal_scaler = MinMaxScaler(feature_range=self.feature_range)
        elif self.scaler_type == "standard":
            self.internal_scaler = StandardScaler()
        elif self.scaler_type == "none":
            self.internal_scaler = None
        else:
            raise ValueError(f"Unknown scaler_type: '{scaler_type}'. Choose 'minmax', 'standard', or 'none'.")

        self.is_fitted: bool = False

# Tạo bộ scaler cho tập dữ liệu đó.
    def fit(
        self,
        df: pd.DataFrame,
        sensor_cols: Optional[List[str]] = None,
    ) -> "UnifiedScaler":
        """
        Fit scaler parameters exclusively on the provided training dataframe.

        Args:
            df: Training DataFrame.
            sensor_cols: Sensor column names to normalize.

        Returns:
            self: Fitted scaler instance.
        """
        self.sensor_cols = sensor_cols or [c for c in df.columns if c.startswith("s_")]
        if self.internal_scaler is not None:
            self.internal_scaler.fit(df[self.sensor_cols].values)
        self.is_fitted = True
        return self

# Biến đổi data sau khi đã fit ra bộ scaler
    def transform(
        self,
        df: pd.DataFrame,
        sensor_cols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Transform sensor columns using pre-fitted parameters.

        Args:
            df: Target DataFrame (Train, Val, or Test).
            sensor_cols: Optional column list (must match fit cols).

        Returns:
            pd.DataFrame: Copy of df with normalized sensor columns.
        """
        if not self.is_fitted:
            raise RuntimeError("UnifiedScaler must be fitted before calling transform.")

        cols = sensor_cols or self.sensor_cols
        df_out = df.copy()
        if self.internal_scaler is not None:
            df_out[cols] = self.internal_scaler.transform(df_out[cols].values) # dòng này có ý nghĩa gì???
        return df_out

# Tích hợp fit và transform trong một lần gọi
    def fit_transform(
        self,
        df: pd.DataFrame,
        sensor_cols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Fit and transform in a single call."""
        return self.fit(df, sensor_cols).transform(df, sensor_cols)

# Lưu trọng số của bộ scaler.
    def save(self, filepath: Union[str, Path]) -> None:
        """Persist scaler weights to disk."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod # tại sao để "@classmethod ở đây?"
    def load(cls, filepath: Union[str, Path]) -> "UnifiedScaler":
        """Load fitted scaler weights from disk."""
        return joblib.load(Path(filepath))

    def show_internal_scaler(self):
        print(f"Internal scaler có dạng như sau: {self.internal_scaler}")

# Alias for backward compatibility
CMapssScaler = UnifiedScaler    


def filter_low_variance_sensors(
    train_df: pd.DataFrame,
    sensor_cols: List[str],
    threshold: float = VARIANCE_THRESHOLD_DEFAULT,
) -> List[str]:
    """
    Lọc bỏ các cảm biến hằng số / gần như hằng số (var < threshold)
    chỉ dựa trên tập Train để chống rò rỉ dữ liệu.
    """
    variances = train_df[sensor_cols].var(ddof=0)
    kept_cols = [c for c in sensor_cols if float(variances.get(c, 0.0)) >= threshold]
    dropped_cols = [c for c in sensor_cols if c not in kept_cols]
    if dropped_cols:
        print(f"[Preprocessing] Pruned {len(dropped_cols)} constant/low-variance sensors (var < {threshold}): {dropped_cols}")
    return kept_cols if kept_cols else sensor_cols


def preprocess_dataset(
    subset: str = "FD001",
    use_regime_clustering: bool = False,
    sensor_cols: Optional[List[str]] = None,
    max_rul: int = MAX_RUL_CLIP,
    rul_clip_method: str = "static",
    alpha: float = 0.3,
    save_interim: bool = True,
    apply_variance_filter: bool = True,
    variance_threshold: float = VARIANCE_THRESHOLD_DEFAULT,
    ema_only_single_regime: bool = True,
    regime_mode: str = "replace",
    scaler_type: str = "standard",
    disable_regime: bool = False,
    disable_ema: bool = False,
    interim_root: Optional[Path] = None,
    scalers_root: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, UnifiedScaler, Optional[OperatingRegimeClusterer]]:
    """
    Workflow:
      1. Nạp data.
      2. Lọc cảm biến hằng số (var < 1e-6) trên tập Train.
      3. (Optional) Gom cụm chế độ vận hành (K-Means, k=6) -> z-score cụm (replace hoặc both).
      4. Làm mượt nhiễu bằng EMA (alpha=0.3), mặc định chỉ bật cho tập đơn chế độ (FD001, FD003).
      5. Thêm nhãn RUL theo cơ chế Static Clip (125) hoặc Dynamic Knee Point.
      6. Chuẩn hóa chống rò rỉ (tránh Double Scaling sau K-Means z-score).
      7. Lưu dữ liệu đã chuẩn hóa dưới dạng ".parquet" và lưu bộ scaler dưới dạng ".joblib".

    [ABLATION] Các tham số bổ sung (mặc định giữ nguyên hành vi benchmark):
      - disable_regime: bỏ hẳn K-Means + Regime Z-Score (kể cả với FD002/FD004/ALL) -> dùng StandardScaler chung.
      - disable_ema: bỏ bước làm mượt EMA (kể cả với FD001/FD003).
      - interim_root / scalers_root: thư mục lưu interim/scaler thay cho thư mục mặc định (để không ghi đè benchmark).

    Returns:
        Tuple of (train_clean, test_clean, test_rul_df, scaler, clusterer).
    """
    subset_upper = subset.upper()
    print(f"\n[Preprocessing] Đang xử lí tập dữ liệu: {subset_upper}")

    # tự động kích hoạt "regime clustering" cho multi-regime datasets nếu không được quy định
    if subset_upper in ("FD002", "FD004", "ALL"):
        use_regime_clustering = True
    if disable_regime:
        print("[Ablation] disable_regime=True -> BỎ K-Means + Regime Z-Score, chuẩn hóa chung bằng StandardScaler.")
        use_regime_clustering = False

    # 1. Nạp raw data
    train_df, test_df, test_rul_df = load_cmapss_data(subset=subset_upper)

    # Xác định các sensors cần xử lí
    # [DEPRECATED/REPLACED - P0: Thêm bước lọc cảm biến có phương sai < 1e-6]
    # cols = sensor_cols or [c for c in train_df.columns if c.startswith("s_")]
    raw_cols = sensor_cols or [c for c in train_df.columns if c.startswith("s_")]
    if apply_variance_filter and subset_upper != "ALL":
        cols = filter_low_variance_sensors(train_df, raw_cols, threshold=variance_threshold)
    else:
        cols = raw_cols

    # 2. Clustering chế độ vận hành (Khử nhiễu bước nhảy chế độ bay trước)
    clusterer: Optional[OperatingRegimeClusterer] = None
    keep_raw = (regime_mode.lower() == "both")
    if use_regime_clustering and regime_mode.lower() != "off":
        print(f"[Preprocessing] Applying Operating Regime Clustering (K-Means, k=6, mode='{regime_mode}')...")
        clusterer = OperatingRegimeClusterer()
        train_df = clusterer.fit_transform(train_df, sensor_cols=cols, keep_raw=keep_raw)
        test_df = clusterer.transform(test_df, sensor_cols=cols, keep_raw=keep_raw)

    # 3. EMA Smoothing (Chỉ áp dụng cho tập đơn chế độ khi ema_only_single_regime=True để tránh nhòe chuyển cụm)
    # [DEPRECATED/REPLACED - P0: Trước đây chạy EMA mù cho cả FD002/FD004/ALL]
    # print(f"[Preprocessing] Applying causal EMA smoothing (alpha={alpha})...")
    # train_df = smooth_sensor_signals(train_df, sensor_cols=cols, alpha=alpha)
    # test_df = smooth_sensor_signals(test_df, sensor_cols=cols, alpha=alpha)
    should_apply_ema = (not ema_only_single_regime) or (subset_upper in SINGLE_REGIME_SUBSETS)
    if disable_ema:
        print("[Ablation] disable_ema=True -> BỎ bước làm mượt EMA.")
        should_apply_ema = False
    if should_apply_ema:
        print(f"[Preprocessing] Applying causal EMA smoothing (alpha={alpha})...")
        train_df = smooth_sensor_signals(train_df, sensor_cols=cols, alpha=alpha)
        test_df = smooth_sensor_signals(test_df, sensor_cols=cols, alpha=alpha)
    elif not disable_ema:
        print(f"[Preprocessing] Skipping EMA smoothing for multi-regime dataset '{subset_upper}' (prevents cross-regime smearing).")

    # 4. Thêm nhãn RUL (sau khi cảm biến đã được khử nhiễu chế độ bay và làm mượt)
    print(f"[Preprocessing] Generating RUL labels with Knee Point (method='{rul_clip_method}')...")
    train_df = add_rul_labels(
        train_df,
        method=rul_clip_method,
        max_rul=max_rul,
        sensor_cols=cols,
    )

    # 5. Anti-leakage Scaling (Tránh Double Scaling: không chạy MinMax đè lên sau Cluster Z-Score)
    # [DEPRECATED/REPLACED - P0: MinMaxScaler đè lên z-score cụm làm bẹp dải suy thoái]
    # print(f"[Preprocessing] Fitting UnifiedScaler (MinMax [0, 1]) on Train set...")
    # scaler = UnifiedScaler(scaler_type="minmax", feature_range=(0.0, 1.0))
    # train_df = scaler.fit_transform(train_df, sensor_cols=cols)
    # test_df = scaler.transform(test_df, sensor_cols=cols)
    if use_regime_clustering and regime_mode.lower() == "replace":
        print("[Preprocessing] Skipping secondary scaling (Cluster Z-Score already standardized per regime).")
        scaler = UnifiedScaler(scaler_type="none")
        scaler.fit(train_df, sensor_cols=cols)
    else:
        print(f"[Preprocessing] Fitting UnifiedScaler ({scaler_type.upper()}) on Train set...")
        scaler = UnifiedScaler(scaler_type=scaler_type)
        train_df = scaler.fit_transform(train_df, sensor_cols=cols)
        test_df = scaler.transform(test_df, sensor_cols=cols)

    # 6. Persist interim cleaned data if requested
    if save_interim:
        interim_dir = (Path(interim_root) if interim_root is not None else INTERIM_DATA_DIR) / subset_upper
        interim_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_parquet(interim_dir / "train_clean.parquet", index=False)
        test_df.to_parquet(interim_dir / "test_clean.parquet", index=False)
        test_rul_df.to_parquet(interim_dir / "test_rul.parquet", index=False)

        scaler_dir = (Path(scalers_root) if scalers_root is not None else SCALERS_DIR) / subset_upper
        scaler_dir.mkdir(parents=True, exist_ok=True)
        scaler.save(scaler_dir / f"unified_scaler_{subset_upper}.joblib")
        if clusterer is not None:
            clusterer.save(scaler_dir / f"regime_clusterer_{subset_upper}.joblib")
        print(f"[Preprocessing] Artifacts cached in {interim_dir} and {scaler_dir}")

    return train_df, test_df, test_rul_df, scaler, clusterer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess NASA C-MAPSS Datasets")
    parser.add_argument("--dataset", type=str, default="FD001", choices=["FD001", "FD002", "FD003", "FD004", "ALL"])
    parser.add_argument("--use_regime_clustering", action="store_true", help="Force enable K-Means regime normalization")
    args = parser.parse_args()

    tr, te, rul, sc, cl = preprocess_dataset(
        subset=args.dataset,
        use_regime_clustering=args.use_regime_clustering,
    )
    print(f"[Done] Train shape: {tr.shape}, Test shape: {te.shape}, Test RUL count: {len(rul)}")

