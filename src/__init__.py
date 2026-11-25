"""
Root package for NASA C-MAPSS RUL Prediction System.
Single Engine Unified Architecture.
"""

from src.config import (
    ALL_SENSORS_21,
    COLUMN_NAMES,
    DATA_DIR,
    EXPERIMENTS_DIR,
    INDEX_COLUMNS,
    MAX_RUL_CLIP,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SELECTED_SENSORS_14,
    SETTING_COLUMNS,
    VALID_SUBSETS,
    WINDOW_SIZES,
)

__version__ = "2.0.0"

__all__ = [
    "COLUMN_NAMES",
    "INDEX_COLUMNS",
    "SETTING_COLUMNS",
    "ALL_SENSORS_21",
    "SELECTED_SENSORS_14",
    "MAX_RUL_CLIP",
    "VALID_SUBSETS",
    "WINDOW_SIZES",
    "DATA_DIR",
    "RAW_DATA_DIR",
    "PROCESSED_DATA_DIR",
    "EXPERIMENTS_DIR",
]
