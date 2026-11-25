from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.config import (
    COLUMN_NAMES,
    INDEX_COLUMNS,
    RAW_DATA_DIR,
    SENSOR_COLUMNS,
    SETTING_COLUMNS,
    VALID_SUBSETS,
)

# Hàm xác định thư mục 
def _resolve_raw_dir(raw_dir: Optional[Union[str, Path]] = None) -> Path:
    """Xác định đường dẫn thư mục dữ liệu gốc một cách linh hoạt theo ngữ cảnh thực thi."""
    if raw_dir is not None:
        p = Path(raw_dir)
        if p.exists() and p.is_dir():
            return p.resolve() #.resolve(): chuẩn hóa thành đường dẫn tuyệt đối

    if RAW_DATA_DIR.exists() and RAW_DATA_DIR.is_dir():
        return RAW_DATA_DIR.resolve()

    raise FileNotFoundError(
        f"Không thể tìm thấy thư mục dữ liệu gốc. Kiểm tra tại: {raw_dir} và {RAW_DATA_DIR}"
    )

# Hàm load dữ liệu 1 từng subset của dataset
def load_subset_raw(
    subset: str,
    raw_dir: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Nạp một subset của C-MAPSS từ đĩa

    Tham số:
        subset: Một trong số ('FD001', 'FD002', 'FD003', 'FD004').
        raw_dir: Thư mục chứa dữ liệu gốc

    Trả về: tuple 3 data frames
        Tuple of (train_df, test_df, test_rul_df).
    """
    subset_upper = subset.upper()
    if subset_upper not in ("FD001", "FD002", "FD003", "FD004"):
        raise ValueError(f"Subset '{subset}' không hợp lệ. Phải là một trong số các subset FD001 - FD004.")

    data_path = _resolve_raw_dir(raw_dir)
    train_file = data_path / f"train_{subset_upper}.txt"
    test_file = data_path / f"test_{subset_upper}.txt"
    rul_file = data_path / f"RUL_{subset_upper}.txt"

    for fpath in (train_file, test_file, rul_file):
        if not fpath.exists():
            raise FileNotFoundError(f"Không tìm thấy file C-MAPSS: {fpath}")

    # Đọc file văn bản phân tách bằng khoảng trắng
    train_df = pd.read_csv(train_file, sep=r"\s+", header=None, names=COLUMN_NAMES)
    test_df = pd.read_csv(test_file, sep=r"\s+", header=None, names=COLUMN_NAMES)
    test_rul_df = pd.read_csv(rul_file, sep=r"\s+", header=None, names=["RUL"])

    # Ensure correct integer index types
    train_df["unit_number"] = train_df["unit_number"].astype(int)
    train_df["time_cycles"] = train_df["time_cycles"].astype(int)
    test_df["unit_number"] = test_df["unit_number"].astype(int)
    test_df["time_cycles"] = test_df["time_cycles"].astype(int)

    # Attach unit_number explicitly to test_rul_df for easy merging
    test_rul_df["unit_number"] = np.arange(1, len(test_rul_df) + 1)
    test_rul_df["RUL"] = test_rul_df["RUL"].astype(float)

    return train_df, test_df, test_rul_df

# Hàm nạp tất cả subsets
def load_all_subsets(
    raw_dir: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # """
    # Ingest and concatenate all 4 C-MAPSS subsets into a single unified dataset,
    # re-indexing engine units globally to avoid ID collisions.

    # Engine unit offsets:
    #   - FD001: units 1..100 (offset = 0)
    #   - FD002: units 101..360 (offset = 100)
    #   - FD003: units 361..460 (offset = 360)
    #   - FD004: units 461..709 (offset = 460)

    # Returns:
    #     Tuple of (train_all, test_all, test_rul_all).
    # """
    """
    Nạp tất cả các subset lại thành một dataset để huấn luyện "Universal Model"

    Tất cả các engine sẽ được cộng dồn - không trộn lẫn giữa các subset.

    Trả về:
        Tuple of (train_all, test_all, test_rul_all).
    """
    train_list = []
    test_list = []
    rul_list = []

    unit_train_offset = 0
    unit_test_offset = 0

    for sub in ("FD001", "FD002", "FD003", "FD004"):
        tr_df, te_df, rul_df = load_subset_raw(sub, raw_dir=raw_dir)

        # Track originating subset
        tr_df["subset"] = sub
        te_df["subset"] = sub
        rul_df["subset"] = sub

        # Shift unit_number to guarantee global uniqueness
        tr_df["orig_unit_number"] = tr_df["unit_number"]
        tr_df["unit_number"] += unit_train_offset
        unit_train_offset += tr_df["orig_unit_number"].nunique()

        te_df["orig_unit_number"] = te_df["unit_number"]
        te_df["unit_number"] += unit_test_offset

        rul_df["orig_unit_number"] = rul_df["unit_number"]
        rul_df["unit_number"] += unit_test_offset
        unit_test_offset += rul_df["orig_unit_number"].nunique()

        train_list.append(tr_df)
        test_list.append(te_df)
        rul_list.append(rul_df)

    train_all = pd.concat(train_list, ignore_index=True)
    test_all = pd.concat(test_list, ignore_index=True)
    test_rul_all = pd.concat(rul_list, ignore_index=True)

    return train_all, test_all, test_rul_all

# Hàm nạp theo options
def load_cmapss_data(
    subset: str = "FD001",
    raw_dir: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Cú pháp: load_cmapss_data(<Tên subset>, <Đường dẫn đến nơi chứa dữ liệu>)

    Returns:
        Tuple of (train_df, test_df, test_rul_df).
    """
    subset_upper = subset.upper()
    if subset_upper not in VALID_SUBSETS:
        raise ValueError(f"Invalid subset '{subset}'. Must be one of {VALID_SUBSETS}")

    if subset_upper == "ALL":
        return load_all_subsets(raw_dir=raw_dir)
    else:
        return load_subset_raw(subset_upper, raw_dir=raw_dir)

# Hàm in thống kê dữ liệu
def summarize_dataset(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_rul_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Tạo bảng đối sánh giữ tập Train và Test
    """
    train_units = train_df["unit_number"].nunique()
    test_units = test_df["unit_number"].nunique()

    train_engine_lens = train_df.groupby("unit_number")["time_cycles"].max()
    test_engine_lens = test_df.groupby("unit_number")["time_cycles"].max()

    summary = {
        "Metric": [
            "Total Observations (Rows)",
            "Engine Units Count",
            "Min Trajectory Length (Cycles)",
            "Mean Trajectory Length (Cycles)",
            "Max Trajectory Length (Cycles)",
            "Total Sensor Channels",
        ],
        "Train Set": [
            len(train_df),
            train_units,
            int(train_engine_lens.min()),
            round(train_engine_lens.mean(), 2),
            int(train_engine_lens.max()),
            len([c for c in train_df.columns if c.startswith("s_")]),
        ],
        "Test Set (Censored)": [
            len(test_df),
            test_units,
            int(test_engine_lens.min()),
            round(test_engine_lens.mean(), 2),
            int(test_engine_lens.max()),
            len([c for c in test_df.columns if c.startswith("s_")]),
        ],
    }
    return pd.DataFrame(summary)


if __name__ == "__main__":

    import argparse #Thư viện tạo các tùy chọn CLI dạng "--tên tham số"
    parser = argparse.ArgumentParser(description="Test NASA C-MAPSS Data Ingestion Module")
    parser.add_argument("--subset", type=str, default="FD001", choices=list(VALID_SUBSETS))
    args = parser.parse_args()

    print(f"--> Loading C-MAPSS subset: {args.subset}...")
    tr, te, rul = load_cmapss_data(subset=args.subset)
    print(f"Loaded successfully!")
    print(summarize_dataset(tr, te, rul).to_string(index=False))

