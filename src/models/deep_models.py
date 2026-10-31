"""
Deep Learning Sequence Architectures for Turbofan Engine RUL Prediction.
NASA C-MAPSS FD001 Benchmark.

This module provides PyTorch neural network architectures tailored for 3D time-series tensors
of shape (Batch_Size, Sequence_Length=30, Num_Features=14):
  1. CNN1D: Multi-layer 1D Temporal Convolution with BatchNorm & Global Pooling
  2. LSTMModel: 2-layer stacked Recurrent Neural Network
  3. BiLSTMModel: Bidirectional LSTM capturing forward & backward temporal dynamics
  4. CNNLSTMModel: Hybrid SOTA coupling spatial sensor convolution with LSTM recurrence
  5. TemporalTransformerModel: Multi-Head Self-Attention model with positional encoding
"""

import math
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN1DModel(nn.Module):
    """
    1D Dilated Temporal Convolutional Neural Network for sensor degradation patterns.
    Uses dilated temporal convolutions (dilations=1, 2, 4) to expand the effective
    receptive field across the entire 30-cycle degradation trajectory.

    Accepts input shape (Batch, Sequence_Length=30, Num_Features=14).
    Internally permutes to (Batch, Channels=14, Length=30) for PyTorch Conv1d.
    """

    def __init__(
        self,
        sequence_length: int = 30,
        num_features: int = 14,
        filters: Tuple[int, ...] = (32, 64, 128),
        kernel_size: int = 3,
        dilations: Tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.2,
        **kwargs
    ):
        super().__init__()
        self.sequence_length = sequence_length
        self.num_features = num_features

        layers = []
        in_c = num_features
        for i, out_c in enumerate(filters):
            d = dilations[i] if i < len(dilations) else 1
            p = d * (kernel_size - 1) // 2
            layers.extend([
                nn.Conv1d(in_c, out_c, kernel_size=kernel_size, padding=p, dilation=d),
                nn.BatchNorm1d(out_c),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            in_c = out_c

        self.conv_net = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(filters[-1], 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Expected input: (Batch, Seq_Len, Features)
        if x.dim() == 3 and x.size(1) == self.sequence_length and x.size(2) == self.num_features:
            x = x.transpose(1, 2)  # (Batch, Features, Seq_Len)
        elif x.dim() == 3 and x.size(1) == self.num_features and x.size(2) == self.sequence_length:
            pass  # Already in (Batch, Channels, Length)
        else:
            raise ValueError(f"Unexpected input shape: {x.shape}")

        feat = self.conv_net(x)
        pooled = self.global_pool(feat).squeeze(-1)  # (Batch, filters[-1])
        out = self.head(pooled).squeeze(-1)          # (Batch,)
        return out


class LSTMModel(nn.Module):
    """
    Multi-layer Stacked LSTM Regressor for Sequential Degradation Modeling.

    Accepts input shape (Batch, Sequence_Length=30, Num_Features=14).
    """

    def __init__(
        self,
        sequence_length: int = 30,
        num_features: int = 14,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = False,
        **kwargs
    ):
        super().__init__()
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        direction_factor = 2 if bidirectional else 1
        fc_in = hidden_dim * direction_factor

        self.head = nn.Sequential(
            nn.Linear(fc_in, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Expects: (Batch, Seq_Len, Features)
        if x.dim() == 3 and x.size(1) == self.num_features and x.size(2) == self.sequence_length:
            x = x.transpose(1, 2)  # Transpose to (Batch, Seq_Len, Features)

        lstm_out, _ = self.lstm(x)  # (Batch, Seq_Len, hidden_dim * direction_factor)
        # Extract last time step representation
        last_step = lstm_out[:, -1, :]  # (Batch, hidden_dim * direction_factor)
        out = self.head(last_step).squeeze(-1)  # (Batch,)
        return out


class BiLSTMModel(LSTMModel):
    """Bidirectional LSTM model subclass."""

    def __init__(
        self,
        sequence_length: int = 30,
        num_features: int = 14,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        **kwargs
    ):
        super().__init__(
            sequence_length=sequence_length,
            num_features=num_features,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=True,
            **kwargs
        )


class CNNLSTMModel(nn.Module):
    """
    State-of-the-art Hybrid CNN-LSTM Architecture.

    1. Temporal 1D Convolutions extract local sensor morphological motifs.
    2. Stacked LSTM tracks cumulative long-term degradation momentum.
    3. Fully Connected Head with Dropout outputs the remaining useful life.
    """

    def __init__(
        self,
        sequence_length: int = 30,
        num_features: int = 14,
        cnn_filters: Tuple[int, ...] = (32, 64),
        lstm_hidden_dim: int = 64,
        lstm_layers: int = 2,
        dropout: float = 0.3,
        **kwargs
    ):
        super().__init__()
        self.sequence_length = sequence_length
        self.num_features = num_features

        # 1D Convolutional Front-End (keeps sequence length unchanged via padding=1, k=3)
        layers = []
        in_c = num_features
        for out_c in cnn_filters:
            layers.extend([
                nn.Conv1d(in_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm1d(out_c),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout * 0.5),
            ])
            in_c = out_c

        self.conv_front = nn.Sequential(*layers)

        # Recurrent Core
        self.lstm = nn.LSTM(
            input_size=cnn_filters[-1],
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        # Fully-connected Head
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden_dim, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Expects: (Batch, Seq_Len=30, Features=14)
        if x.dim() == 3 and x.size(1) == self.sequence_length and x.size(2) == self.num_features:
            x_conv = x.transpose(1, 2)  # (Batch, 14, 30)
        else:
            x_conv = x

        conv_out = self.conv_front(x_conv)   # (Batch, 64, 30)
        conv_out = conv_out.transpose(1, 2)  # (Batch, 30, 64) for LSTM

        lstm_out, _ = self.lstm(conv_out)    # (Batch, 30, 64)
        last_step = lstm_out[:, -1, :]       # (Batch, 64)
        out = self.head(last_step).squeeze(-1)  # (Batch,)
        return out


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for temporal Transformer."""

    def __init__(self, d_model: int, max_len: int = 100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (Batch, Seq_Len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


class TemporalTransformerModel(nn.Module):
    """
    Self-Attention Temporal Transformer for Long-range Degradation Dynamics.
    """

    def __init__(
        self,
        sequence_length: int = 30,
        num_features: int = 14,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
        **kwargs
    ):
        super().__init__()
        self.sequence_length = sequence_length
        self.num_features = num_features

        self.input_proj = nn.Linear(num_features, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=sequence_length + 10)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3 and x.size(1) == self.num_features and x.size(2) == self.sequence_length:
            x = x.transpose(1, 2)

        x_proj = self.input_proj(x)
        x_enc = self.pos_encoder(x_proj)
        encoded = self.transformer_encoder(x_enc)  # (Batch, Seq_Len, d_model)
        # Global temporal pooling
        pooled = encoded.mean(dim=1)  # (Batch, d_model)
        out = self.head(pooled).squeeze(-1)  # (Batch,)
        return out


def get_deep_model(
    model_name: str,
    sequence_length: int = 30,
    num_features: int = 14,
    **kwargs
) -> nn.Module:
    """
    Factory function to instantiate PyTorch deep learning models by name.

    Args:
        model_name: One of 'cnn', 'cnn1d', 'lstm', 'bilstm', 'cnn_lstm', 'transformer'.
        sequence_length: Temporal sequence window length (default: 30).
        num_features: Number of sensor channels (default: 14).
        **kwargs: Additional hyperparameters.

    Returns:
        nn.Module instance.
    """
    key = model_name.strip().lower().replace("-", "_")
    if key in ("cnn", "1d_cnn", "cnn1d", "1dcnn"):
        return CNN1DModel(sequence_length=sequence_length, num_features=num_features, **kwargs)
    elif key in ("lstm",):
        return LSTMModel(sequence_length=sequence_length, num_features=num_features, **kwargs)
    elif key in ("bilstm", "bi_lstm"):
        return BiLSTMModel(sequence_length=sequence_length, num_features=num_features, **kwargs)
    elif key in ("cnn_lstm", "cnnlstm", "hybrid"):
        return CNNLSTMModel(sequence_length=sequence_length, num_features=num_features, **kwargs)
    elif key in ("transformer", "self_attention", "attention"):
        return TemporalTransformerModel(sequence_length=sequence_length, num_features=num_features, **kwargs)
    else:
        raise ValueError(
            f"Unsupported deep learning model: '{model_name}'. "
            f"Supported models: ['cnn1d', 'lstm', 'bilstm', 'cnn_lstm', 'transformer']."
        )


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters of a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    print("Executing self-test for src.models.deep_models...")
    dummy_input = torch.randn(8, 30, 14)  # (Batch=8, Window=30, Sensors=14)

    models_to_test = ["cnn1d", "lstm", "bilstm", "cnn_lstm", "transformer"]
    for m_name in models_to_test:
        model = get_deep_model(m_name, sequence_length=30, num_features=14)
        out = model(dummy_input)
        params = count_parameters(model)
        assert out.shape == torch.Size([8]), f"Expected shape [8], got {out.shape}"
        print(f"  [OK] Model: {m_name:<12} | Parameters: {params:>7,d} | Output Shape: {list(out.shape)}")

    print("\nSelf-test src.models.deep_models passed with 100% success!")
