"""
Data Ingestion and Schema Management Module for NASA C-MAPSS Turbofan Engine Dataset.

This module provides robust utilities for loading and structuring multivariate time-series
sensor data and remaining useful life (RUL) ground-truth labels across all C-MAPSS subsets (FD001 - FD004).
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union
import numpy as np
import pandas as pd

# Standard 26-column schema defined by NASA C-MAPSS dataset
INDEX_COLUMNS: List[str] = ['unit_number', 'time_cycles']
SETTING_COLUMNS: List[str] = ['op_setting_1', 'op_setting_2', 'op_setting_3']
SENSOR_COLUMNS: List[str] = [f's_{i}' for i in range(1, 22)]
COLUMN_NAMES: List[str] = INDEX_COLUMNS + SETTING_COLUMNS + SENSOR_COLUMNS

VALID_SUBSETS: Tuple[str, ...] = ('FD001', 'FD002', 'FD003', 'FD004')


def get_column_names() -> List[str]:
    """
    Return a copy of the standardized 26-column schema list for C-MAPSS.

    Returns:
        List[str]: List of 26 column names.
    """
    return COLUMN_NAMES.copy()


def _resolve_raw_dir(raw_dir: Union[str, Path]) -> Path:
    """
    Resolve raw data directory path flexibly across different execution contexts
    (e.g., project root, notebooks directory, or absolute paths).

    Args:
        raw_dir: Given path to raw data folder.

    Returns:
        Path: Resolved existing directory path.

    Raises:
        FileNotFoundError: If the directory cannot be found.
    """
    p = Path(raw_dir)
    if p.exists() and p.is_dir():
        return p.resolve()

    # Try relative to this file's root directory (project root / raw_dir)
    module_root = Path(__file__).resolve().parent.parent
    candidate_root = module_root / raw_dir
    if candidate_root.exists() and candidate_root.is_dir():
        return candidate_root.resolve()

    # Try relative to current working directory
    cwd_candidate = Path.cwd() / raw_dir
    if cwd_candidate.exists() and cwd_candidate.is_dir():
        return cwd_candidate.resolve()

    # Try parent of current working directory (e.g. inside notebooks/)
    cwd_parent_candidate = Path.cwd().parent / raw_dir
    if cwd_parent_candidate.exists() and cwd_parent_candidate.is_dir():
        return cwd_parent_candidate.resolve()

    raise FileNotFoundError(
        f"Raw data directory could not be located at '{raw_dir}'. "
        f"Checked: {[str(p), str(candidate_root), str(cwd_candidate), str(cwd_parent_candidate)]}"
    )


def load_cmapss_data(
    subset: str = 'FD001',
    raw_dir: Union[str, Path] = 'data/raw'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load raw C-MAPSS training, testing, and ground-truth RUL files for a specified subset.

    Args:
        subset: C-MAPSS subset identifier ('FD001', 'FD002', 'FD003', or 'FD004').
        raw_dir: Path to directory containing raw text files.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
            - train_df: Run-to-failure operational time series with 26 standard columns.
            - test_df: Censored operational time series with 26 standard columns.
            - test_rul_df: Ground-truth RUL values for test engines with columns
              ['unit_number', 'RUL_ground_truth'].

    Raises:
        ValueError: If subset is not in VALID_SUBSETS.
        FileNotFoundError: If any required raw text file is missing.
    """
    subset_upper = subset.upper()
    if subset_upper not in VALID_SUBSETS:
        raise ValueError(
            f"Invalid subset '{subset}'. Supported subsets are: {VALID_SUBSETS}"
        )

    resolved_raw = _resolve_raw_dir(raw_dir)
    train_path = resolved_raw / f'train_{subset_upper}.txt'
    test_path = resolved_raw / f'test_{subset_upper}.txt'
    rul_path = resolved_raw / f'RUL_{subset_upper}.txt'

    for file_path in (train_path, test_path, rul_path):
        if not file_path.is_file():
            raise FileNotFoundError(f"Required C-MAPSS raw file not found: {file_path}")

    # Read train and test text files separated by whitespace
    train_df = pd.read_csv(train_path, sep=r'\s+', header=None, names=COLUMN_NAMES)
    test_df = pd.read_csv(test_path, sep=r'\s+', header=None, names=COLUMN_NAMES)

    # Read ground truth RUL for test units
    test_rul_df = pd.read_csv(
        rul_path, sep=r'\s+', header=None, names=['RUL_ground_truth']
    )
    test_rul_df.insert(0, 'unit_number', np.arange(1, len(test_rul_df) + 1))

    return train_df, test_df, test_rul_df


def summarize_dataset(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_rul_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Generate an executive summary table comparing train and test subsets.

    Args:
        train_df: Training DataFrame.
        test_df: Test DataFrame.
        test_rul_df: Ground truth RUL DataFrame for test.

    Returns:
        pd.DataFrame: Summary table comparing indicators.
    """
    train_lifespans = train_df.groupby('unit_number')['time_cycles'].max()
    test_lengths = test_df.groupby('unit_number')['time_cycles'].max()

    summary = pd.DataFrame({
        'Indicator': [
            'Number of Engines (Units)',
            'Total Record Count (Rows)',
            'Minimum Sequence Length',
            'Median Sequence Length',
            'Maximum Sequence Length',
            'Number of Columns'
        ],
        'Train (Run-to-failure)': [
            train_df['unit_number'].nunique(),
            len(train_df),
            int(train_lifespans.min()),
            int(train_lifespans.median()),
            int(train_lifespans.max()),
            train_df.shape[1]
        ],
        'Test (Censored Trajectory)': [
            test_df['unit_number'].nunique(),
            len(test_df),
            int(test_lengths.min()),
            int(test_lengths.median()),
            int(test_lengths.max()),
            test_df.shape[1]
        ]
    }).set_index('Indicator')

    return summary


if __name__ == '__main__':
    print("Executing self-test for src.data_loader...")
    train, test, rul = load_cmapss_data(subset='FD001', raw_dir='data/raw')
    print(f"Train Shape: {train.shape}")
    print(f"Test Shape:  {test.shape}")
    print(f"RUL Shape:   {rul.shape}")
    print("\nSummary Table:")
    print(summarize_dataset(train, test, rul))
    print("\nSelf-test src.data_loader completed successfully.")
