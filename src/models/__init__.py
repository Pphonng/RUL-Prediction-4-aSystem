"""
Model architectures and baselines for Remaining Useful Life (RUL) prediction.
NASA C-MAPSS FD001.
"""

from src.models.baselines import (
    BaseTabularModel,
    RidgeBaseline,
    RandomForestBaseline,
    XGBoostBaseline,
    LightGBMBaseline,
    get_baseline_model,
    prepare_tabular_data,
)
from src.models.deep_models import (
    CNN1DModel,
    LSTMModel,
    BiLSTMModel,
    CNNLSTMModel,
    TemporalTransformerModel,
    get_deep_model,
    count_parameters,
)

__all__ = [
    "BaseTabularModel",
    "RidgeBaseline",
    "RandomForestBaseline",
    "XGBoostBaseline",
    "LightGBMBaseline",
    "get_baseline_model",
    "prepare_tabular_data",
    "CNN1DModel",
    "LSTMModel",
    "BiLSTMModel",
    "CNNLSTMModel",
    "TemporalTransformerModel",
    "get_deep_model",
    "count_parameters",
]
