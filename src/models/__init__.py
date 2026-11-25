"""
Models package for NASA C-MAPSS RUL Prediction.

Exposes Tabular Baselines (XGBoost, Ridge) and Deep Sequence Architectures (CNN-LSTM, LSTM).
"""

from src.models.baseline_models import (
    BaseTabularModel,
    LightGBMBaseline,
    RandomForestBaseline,
    RidgeBaseline,
    XGBoostBaseline,
    get_baseline_model,
    load_baseline_model,
    load_tabular_model,
    prepare_tabular_data,
    save_baseline_model,
    save_tabular_model,
)
from src.models.deep_models import (
    AsymmetricSmoothL1Loss,
    BiLSTMModel,
    CNN1DModel,
    CNNLSTMModel,
    LSTMModel,
    TemporalTransformerModel,
    count_parameters,
    get_deep_model,
    load_deep_model,
    load_model,
    save_deep_model,
    save_model,
    show_nums_of_params,
)

# Alias tương thích cả 2 cách đặt tên show_nums_of_params và show_nums_of_parameter
show_nums_of_parameter = show_nums_of_params

__all__ = [
    "BaseTabularModel",
    "RidgeBaseline",
    "RandomForestBaseline",
    "XGBoostBaseline",
    "LightGBMBaseline",
    "prepare_tabular_data",
    "get_baseline_model",
    "save_baseline_model",
    "load_baseline_model",
    "save_tabular_model",
    "load_tabular_model",
    "CNN1DModel",
    "LSTMModel",
    "BiLSTMModel",
    "CNNLSTMModel",
    "TemporalTransformerModel",
    "AsymmetricSmoothL1Loss",
    "count_parameters",
    "get_deep_model",
    "show_nums_of_params",
    "show_nums_of_parameter",
    "save_deep_model",
    "load_deep_model",
    "save_model",
    "load_model",
]
