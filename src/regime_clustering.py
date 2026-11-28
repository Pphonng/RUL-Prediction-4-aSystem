"""
Operating Regime Clustering and Normalization Module for NASA C-MAPSS.

This module resolves the Operating Condition Dominance problem present in
FD002 and FD004 (6 flight regimes) by:
  1. Standardizing the 3 operating setting parameters (Altitude, Mach, TRA).
  2. Clustering flight conditions using K-Means (k=6).
  3. Standardizing sensor signals regime-wise (per-cluster mean and std),
     neutralizing flight dynamics and exposing true mechanical degradation.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.config import (
    REGIME_CLUSTERS_DEFAULT,
    REGIME_RANDOM_STATE,
    SETTING_COLUMNS,
    SENSOR_COLUMNS,
)


class OperatingRegimeClusterer:
    """
    Clusterer and Regime-wise Normalizer for multi-regime turbofan datasets.
    """

    def __init__(
        self,
        n_clusters: int = REGIME_CLUSTERS_DEFAULT,
        random_state: int = REGIME_RANDOM_STATE,
        setting_cols: Optional[List[str]] = None,
    ) -> None:
        self.n_clusters: int = n_clusters
        self.random_state: int = random_state
        self.setting_cols: List[str] = setting_cols or SETTING_COLUMNS.copy()

        self.setting_scaler: StandardScaler = StandardScaler()
        self.kmeans: KMeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10,
        )

        # Dictionary storing {cluster_id: {'mean': Series, 'std': Series}}
        self.regime_stats: Dict[int, Dict[str, pd.Series]] = {}
        self.sensor_cols: List[str] = []
        self.is_fitted: bool = False

    def fit(
        self,
        df: pd.DataFrame,
        sensor_cols: Optional[List[str]] = None,
    ) -> "OperatingRegimeClusterer":
        """
        Fit the K-Means regime model on operating settings and learn per-cluster
        sensor statistics strictly on the training set (zero data leakage).

        Args:
            df: Training dataframe containing setting and sensor columns.
            sensor_cols: List of sensor columns to calculate statistics for.

        Returns:
            Self: Fitted clusterer instance.
        """
        self.sensor_cols = sensor_cols or SENSOR_COLUMNS.copy()

        # Step 1: Standardize settings so altitude (0-42,000) doesn't drown Mach (0-0.84)
        scaled_settings = self.setting_scaler.fit_transform(df[self.setting_cols])

        # Step 2: Fit K-Means
        clusters = self.kmeans.fit_predict(scaled_settings)
        # df_temp = df.copy()
        # df_temp["_cluster"] = clusters

        # Step 3: Compute regime-wise mean and std for each sensor
        self.regime_stats = {}
        for c in range(self.n_clusters):
            # cluster_subset = df_temp[df_temp["_cluster"] == c]
            cluster_subset = df.loc[clusters == c, self.sensor_cols]
            if len(cluster_subset) > 0:
                mean_s = cluster_subset[self.sensor_cols].mean()
                std_s = cluster_subset[self.sensor_cols].std(ddof=0)
                # Replace zero std with 1.0 to avoid division by zero on flat sensors
                std_s = std_s.replace(0.0, 1.0).fillna(1.0)
            else:
                mean_s = pd.Series(0.0, index=self.sensor_cols)
                std_s = pd.Series(1.0, index=self.sensor_cols)

            self.regime_stats[c] = {"mean": mean_s, "std": std_s}

        self.is_fitted = True
        return self

    def predict_cluster(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict cluster labels for given observations.

        Args:
            df: Dataframe with setting columns.

        Returns:
            np.ndarray: Array of cluster integers (0..k-1).
        """
        if not self.is_fitted:
            raise RuntimeError("OperatingRegimeClusterer must be fitted before predict_cluster.")
        scaled_settings = self.setting_scaler.transform(df[self.setting_cols])
        return self.kmeans.predict(scaled_settings)

    def transform(
        self,
        df: pd.DataFrame,
        sensor_cols: Optional[List[str]] = None,
        eps: float = 1e-8,
        keep_raw: bool = False,
    ) -> pd.DataFrame:
        """
        Normalize sensor signals regime-wise using pre-learned cluster statistics.

        Args:
            df: Input dataframe (Train, Val, or Test).
            sensor_cols: Specific sensor columns to transform (defaults to fitted sensors).
            eps: Small epsilon to prevent division by zero.
            keep_raw: If True, keep original sensor columns and write normalized values
                      to '<col>_rz' columns (regime_mode='both'). If False, replace in-place.

        Returns:
            pd.DataFrame: Transformed copy of df with normalized sensor columns
                          and an added 'regime_cluster' column.
        """
        if not self.is_fitted:
            raise RuntimeError("OperatingRegimeClusterer must be fitted before transform.")

        cols_to_transform = sensor_cols or self.sensor_cols
        df_out = df.copy()

        # Assign cluster ids
        clusters = self.predict_cluster(df_out)
        df_out["regime_cluster"] = clusters

        # [DEPRECATED/REPLACED - P3: Thay thế bằng logic hỗ trợ cả chế độ replace lẫn both (_rz)]
        # # Cast sensor columns to float to avoid pandas 2.x LossySetitemError
        # df_out[cols_to_transform] = df_out[cols_to_transform].astype(float)
        #
        # # Apply regime-wise z-score normalization
        # for c in range(self.n_clusters):
        #     idx = df_out["regime_cluster"] == c
        #     if not idx.any():
        #         continue
        #     mean_vals = self.regime_stats[c]["mean"][cols_to_transform]
        #     std_vals = self.regime_stats[c]["std"][cols_to_transform]
        #
        #     df_out.loc[idx, cols_to_transform] = (
        #         df_out.loc[idx, cols_to_transform] - mean_vals
        #     ) / (std_vals + eps)

        target_cols = [f"{col}_rz" for col in cols_to_transform] if keep_raw else cols_to_transform
        if keep_raw:
            for src_col, dst_col in zip(cols_to_transform, target_cols):
                df_out[dst_col] = df_out[src_col].astype(float)
        else:
            df_out[target_cols] = df_out[cols_to_transform].astype(float)

        # Apply regime-wise z-score normalization
        for c in range(self.n_clusters):
            idx = df_out["regime_cluster"] == c
            if not idx.any():
                continue
            mean_vals = self.regime_stats[c]["mean"][cols_to_transform].values
            std_vals = self.regime_stats[c]["std"][cols_to_transform].values

            df_out.loc[idx, target_cols] = (
                df_out.loc[idx, cols_to_transform].values - mean_vals
            ) / (std_vals + eps)
        return df_out

    def fit_transform(
        self,
        df: pd.DataFrame,
        sensor_cols: Optional[List[str]] = None,
        keep_raw: bool = False,
    ) -> pd.DataFrame:
        """Convenience method to fit and transform training data."""
        return self.fit(df, sensor_cols).transform(df, sensor_cols, keep_raw=keep_raw)

    def save(self, file_path: Union[str, Path]) -> None:
        """Save fitted clusterer to disk using joblib."""
        p = Path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p)

    @classmethod
    def load(cls, file_path: Union[str, Path]) -> "OperatingRegimeClusterer":
        """Load a saved clusterer from disk."""
        return joblib.load(Path(file_path))
