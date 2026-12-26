from pathlib import Path
from typing import Dict, List, Tuple

# Base Project Paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
INTERIM_DATA_DIR: Path = DATA_DIR / "interim" # Bản nháp để tránh ghi đè lên RAW hay nhầm lẫn các bước xử lí !!!!
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"
FIGURES_DIR: Path = EXPERIMENTS_DIR / "figures"
MODELS_DIR: Path = EXPERIMENTS_DIR / "models"
SCALERS_DIR: Path = EXPERIMENTS_DIR / "scalers"
LEADERBOARD_DIR: Path = EXPERIMENTS_DIR / "leaderboard"
LEADERBOARD_PATH: Path = EXPERIMENTS_DIR / "leaderboard.csv"

# [ABLATION] Thư mục riêng cho ablation study: không bao giờ đụng vào cache/checkpoint/leaderboard của benchmark.
#   - Cache dữ liệu của từng biến thể:  data/ablation/<khóa cấu hình dữ liệu>/{processed,interim,scalers}/<TẬP>/
#   - Checkpoint, biểu đồ, kết quả:     experiments/ablation/<tag>/<TẬP>/
#   - Bảng tổng hợp mọi lượt ablation:  experiments/ablation/ablation_results.csv
ABLATION_DATA_DIR: Path = DATA_DIR / "ablation"
ABLATION_DIR: Path = EXPERIMENTS_DIR / "ablation"
ABLATION_RESULTS_PATH: Path = ABLATION_DIR / "ablation_results.csv"

# Dataset Subsets
VALID_SUBSETS: Tuple[str, ...] = ("FD001", "FD002", "FD003", "FD004", "ALL")

# 26-cột trong datasets
INDEX_COLUMNS: List[str] = ["unit_number", "time_cycles"]
SETTING_COLUMNS: List[str] = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLUMNS: List[str] = [f"s_{i}" for i in range(1, 22)]
COLUMN_NAMES: List[str] = INDEX_COLUMNS + SETTING_COLUMNS + SENSOR_COLUMNS

# Kỹ thuật gán nhãn RUL -> Gắn điểm knee cố định.
MAX_RUL_CLIP: int = 125

# Kích cỡ cửa sổ trượt chuẩn cho mỗi "DATASET"
# [DEPRECATED/REPLACED - P1: Chuyển sang W=50 đồng nhất nhờ cơ chế right-padding + masking]
# WINDOW_SIZES: Dict[str, int] = {
#     "FD001": 30,
#     "FD002": 20,
#     "FD003": 30,
#     "FD004": 15,
#     "ALL": 15,
# }
WINDOW_SIZES: Dict[str, int] = {
    "FD001": 50,
    "FD002": 50,
    "FD003": 50,
    "FD004": 50,
    "ALL": 50,
}

# Các tham số chuẩn hóa & trích xuất đặc trưng nâng cao (Fine-tuning P0-P3)
VARIANCE_THRESHOLD_DEFAULT: float = 1e-6
MULTI_SCALE_WINDOWS: Tuple[int, ...] = (10, 20, 30)
SINGLE_REGIME_SUBSETS: Tuple[str, ...] = ("FD001", "FD003")
DEFAULT_ENSEMBLE_SEEDS: Tuple[int, ...] = (17, 42, 1337, 2024, 31337)

# 14 Common degradation-informative sensors (legacy baseline on sea-level)
SELECTED_SENSORS_14: List[str] = [
    "s_2", "s_3", "s_4", "s_7", "s_8", "s_9",
    "s_11", "s_12", "s_13", "s_14", "s_15", "s_17", "s_20", "s_21"
]

# 15 sensors including fan-fault biomarker s_10
SELECTED_SENSORS_15: List[str] = SELECTED_SENSORS_14 + ["s_10"]

# 21 Sensors (recommended for Universal Model with Regime-wise Normalization)
ALL_SENSORS_21: List[str] = SENSOR_COLUMNS.copy()

# Operating Regime Clustering Settings
REGIME_CLUSTERS_DEFAULT: int = 6
REGIME_RANDOM_STATE: int = 42

# Safety buffer margin for aviation risk control (in cycles)
# [DEPRECATED/REPLACED - P0: Đặt 0.0 cho chế độ Benchmark chuẩn RMSE; truyền --safety_margin 2.5 khi cần chế độ vận hành an toàn]
# DEFAULT_SAFETY_MARGIN: float = 2.5
DEFAULT_SAFETY_MARGIN: float = 0.0


def ensure_directories() -> None:
    """tạo các thư mục -> nếu chưa tồn tại."""
    for path in [
        RAW_DATA_DIR,
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        EXPERIMENTS_DIR,
        FIGURES_DIR,
        MODELS_DIR,
        SCALERS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True) #tạo đệ quy thư mục cha và con mà không gây crash khi xung đột vì thư mục đã có từ trước

if __name__=="__main__":
    print(COLUMN_NAMES)


