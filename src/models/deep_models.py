"""
Deep Learning Sequence Architectures for Turbofan Engine RUL Prediction.

This module provides PyTorch neural network architectures tailored for 3D time-series tensors
of shape (Batch_Size, Sequence_Length, Num_Features):
  1. CNNLSTMModel: Hybrid SOTA coupling spatial sensor convolution with stacked LSTM recurrence
  2. LSTMModel: 2-layer stacked Recurrent Neural Network
  3. BiLSTMModel: Bidirectional LSTM capturing forward & backward temporal dynamics
  4. CNN1DModel: Multi-layer 1D Temporal Convolution with BatchNorm & Global Pooling
  5. TemporalTransformerModel: Multi-Head Self-Attention model with positional encoding
  6. AsymmetricSmoothL1Loss: Asymmetric Huber loss penalizing late predictions heavily
"""

import math
from pathlib import Path
import time
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# Đã duyệt
class AsymmetricSmoothL1Loss(nn.Module):
    """
    Asymmetric Smooth L1 (Huber) Loss aligned with NASA PHM Scoring Function.
    """

    def __init__(self, alpha_late: float = 2.0, beta: float = 1.0):
        super().__init__()
        self.alpha_late = alpha_late
        self.beta = beta

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        diff = y_pred - y_true
        abs_diff = torch.abs(diff)

        # Smooth L1 base
        smooth_l1 = torch.where(
            abs_diff < self.beta,
            0.5 * (diff ** 2) / self.beta,
            abs_diff - 0.5 * self.beta,
        )

        # Asymmetric penalty weighting
        weights = torch.where(diff > 0, self.alpha_late, 1.0)
        loss = weights * smooth_l1
        return loss.mean()

# Đã duyệt
class CNN1DModel(nn.Module):
    """
    1D Temporal Convolutional Neural Network for sensor degradation patterns.

    Siêu tham số (Hyperparameters):
        - sequence_length (int): Độ dài chuỗi thời gian của cửa sổ trượt (sliding window size, mặc định: 15 chu kỳ).
        - num_features (int): Số lượng kênh cảm biến/đặc trưng đầu vào tại mỗi bước thời gian (mặc định: 21 kênh).
        - filters (Tuple[int, ...]): Tuple quy định số lượng bộ lọc (channels/feature maps) cho từng tầng tích chập 1D liên tiếp (mặc định: (32, 64, 128)), giúp học biểu diễn từ đặc trưng cục bộ đến trừu tượng.
        - kernel_size (int): Kích thước cửa sổ trượt của nhân tích chập 1D quét dọc theo trục thời gian (mặc định: 3 bước).
        - dilations (Tuple[int, ...]): Hệ số giãn nở (dilation rates) tương ứng cho từng tầng Conv1D (mặc định: (1, 2, 4)), giúp mở rộng trường tiếp nhận (receptive field) để nắm bắt phụ thuộc thời gian dài mà không làm tăng số lượng trọng số.
        - dropout (float): Tỷ lệ ngắt kết nối ngẫu nhiên (dropout rate) sau mỗi tầng Conv1D và trong Fully Connected Head nhằm chống quá khớp (mặc định: 0.2).
    """

    def __init__(
        self,
        sequence_length: int = 15,
        num_features: int = 21,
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

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Expected input: (Batch, Seq_Len, Features)
        if x.dim() == 3 and x.size(-1) == self.num_features:
            x_conv = x.transpose(1, 2)  # (Batch, Features, Seq_Len)
        else:
            x_conv = x

        features = self.conv_net(x_conv)
        # [DEPRECATED/REPLACED - P1: Bổ sung masked average pooling khi có lengths để bỏ qua phần đệm phải]
        # pooled = self.global_pool(features).squeeze(-1)
        if lengths is not None:
            seq_len = features.size(2)
            idx = torch.arange(seq_len, device=features.device).unsqueeze(0)
            valid_mask = (idx < lengths.unsqueeze(1)).unsqueeze(1).float()
            pooled = (features * valid_mask).sum(dim=2) / valid_mask.sum(dim=2).clamp(min=1.0)
        else:
            pooled = self.global_pool(features).squeeze(-1)
        out = self.head(pooled).squeeze(-1)
        return out

# Đã duyệt
class LSTMModel(nn.Module):
    """
    2-Layer Stacked Long Short-Term Memory (LSTM) for cumulative wear modeling.

    Siêu tham số (Hyperparameters):
        - sequence_length (int): Độ dài chuỗi thời gian của cửa sổ trượt (sliding window size, mặc định: 15 chu kỳ).
        - num_features (int): Số lượng kênh cảm biến/đặc trưng đầu vào tại mỗi bước thời gian (mặc định: 21).
        - hidden_dim (int): Số chiều trạng thái ẩn (hidden state size) của mỗi tế bào LSTM (mặc định: 64).
        - num_layers (int): Số lượng tầng LSTM xếp chồng lên nhau (stacked layers, mặc định: 2 tầng).
        - dropout (float): Tỷ lệ ngắt kết nối ngẫu nhiên giữa các tầng LSTM và trong Fully Connected Head nhằm chống quá khớp (mặc định: 0.2).
        - bidirectional (bool): Cờ xác định chế độ học đơn hướng (False) hay hai chiều (True) (mặc định: False).
    """

    def __init__(
        self,
        sequence_length: int = 15,
        num_features: int = 21,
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

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Expected input: (Batch, Seq_Len, Features)
        if x.dim() == 3 and x.size(1) == self.num_features and x.size(2) != self.num_features:
            x = x.transpose(1, 2)

        # [DEPRECATED/REPLACED - P1: Sử dụng pack_padded_sequence khi có lengths để không đọc các bước đệm phải]
        # lstm_out, _ = self.lstm(x)
        # last_step = lstm_out[:, -1, :]
        if lengths is not None:
            lengths_clamped = lengths.clamp(min=1, max=x.size(1)).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths_clamped, batch_first=True, enforce_sorted=False
            )
            _, (h_n, _) = self.lstm(packed)
            if self.bidirectional:
                last_step = torch.cat((h_n[-2], h_n[-1]), dim=-1)
            else:
                last_step = h_n[-1]
        else:
            lstm_out, _ = self.lstm(x)
            last_step = lstm_out[:, -1, :]
        out = self.head(last_step).squeeze(-1)
        return out

# Đã duyệt
class BiLSTMModel(LSTMModel):
    """
    Bidirectional LSTM model subclass.

    Siêu tham số (Hyperparameters):
        - sequence_length (int): Độ dài chuỗi thời gian của cửa sổ trượt (mặc định: 15 chu kỳ).
        - num_features (int): Số lượng kênh cảm biến đầu vào (mặc định: 21).
        - hidden_dim (int): Số chiều trạng thái ẩn cho mỗi hướng duyệt thời gian (mặc định: 64; đầu ra tổng hợp nối 2 hướng sẽ là hidden_dim * 2 = 128).
        - num_layers (int): Số tầng BiLSTM xếp chồng (mặc định: 2 tầng).
        - dropout (float): Tỷ lệ dropout chống quá khớp (mặc định: 0.2).
    """

    def __init__(
        self,
        sequence_length: int = 15,
        num_features: int = 21,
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

# Đã duyệt
class CNNLSTMModel(nn.Module):
    """
    State-of-the-art Hybrid CNN-LSTM Architecture.

    1. Temporal 1D Convolutions extract inter-sensor cross-channel spatial representations.
    2. Stacked LSTM tracks cumulative degradation momentum over time.
    3. Fully Connected Head with Dropout outputs the predicted RUL.

    Siêu tham số (Hyperparameters):
        - sequence_length (int): Độ dài chuỗi thời gian của cửa sổ trượt (mặc định: 15 chu kỳ).
        - num_features (int): Số lượng kênh cảm biến đầu vào (mặc định: 21 kênh).
        - cnn_filters (Tuple[int, ...]): Tuple xác định số kênh đầu ra (filters/channels) cho từng tầng tích chập 1D liên tiếp (mặc định: (32, 64)), giúp bóc tách tương quan không gian giữa các cảm biến.
        - lstm_hidden_dim (int): Số chiều trạng thái ẩn của các tế bào LSTM tiếp nhận đặc trưng từ khối CNN (mặc định: 64).
        - lstm_layers (int): Số tầng LSTM xếp chồng để nắm bắt quán tính suy thoái động học tích lũy theo thời gian (mặc định: 2 tầng).
        - dropout (float): Tỷ lệ dropout áp dụng cho khối tích chập (nhân hệ số 0.5) và Fully Connected Head (mặc định: 0.3) để chống học vẹt.
    """

    def __init__(
        self,
        sequence_length: int = 15,
        num_features: int = 21,
        cnn_filters: Tuple[int, ...] = (32, 64),
        lstm_hidden_dim: int = 64,
        lstm_layers: int = 2,
        dropout: float = 0.3,
        **kwargs
    ):
        super().__init__()
        self.sequence_length = sequence_length
        self.num_features = num_features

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

        self.lstm = nn.LSTM(
            input_size=cnn_filters[-1],
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Linear(lstm_hidden_dim, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Expected input: (Batch, Seq_Len, Features)
        if x.dim() == 3 and x.size(-1) == self.num_features:
            x_conv = x.transpose(1, 2)  # (Batch, Features, Seq_Len)
        else:
            x_conv = x

        conv_out = self.conv_front(x_conv)   # (Batch, 64, Seq_Len)
        conv_out = conv_out.transpose(1, 2)  # (Batch, Seq_Len, 64) for LSTM

        # [DEPRECATED/REPLACED - P1: Dùng pack_padded_sequence khi có lengths]
        # lstm_out, _ = self.lstm(conv_out)    # (Batch, Seq_Len, hidden_dim)
        # last_step = lstm_out[:, -1, :]       # (Batch, hidden_dim)
        if lengths is not None:
            lengths_clamped = lengths.clamp(min=1, max=conv_out.size(1)).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                conv_out, lengths_clamped, batch_first=True, enforce_sorted=False
            )
            _, (h_n, _) = self.lstm(packed)
            last_step = h_n[-1]
        else:
            lstm_out, _ = self.lstm(conv_out)    # (Batch, Seq_Len, hidden_dim)
            last_step = lstm_out[:, -1, :]       # (Batch, hidden_dim)
        out = self.head(last_step).squeeze(-1)
        return out

# Đã duyệt
class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for Temporal Transformer.

    Siêu tham số (Hyperparameters):
        - d_model (int): Số chiều vector nhúng của mô hình (embedding/feature dimension, cần khớp với d_model của Transformer, ví dụ: 64).
        - max_len (int): Độ dài chuỗi tối đa có thể mã hóa vị trí thời gian (mặc định: 200 bước).
        - dropout (float): Tỷ lệ dropout áp dụng lên vector sau khi cộng vị trí (mặc định: 0.1).
    """

    def __init__(self, d_model: int, max_len: int = 200, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# Đã duyệt
class TemporalTransformerModel(nn.Module):
    """
    Self-Attention Temporal Transformer for long-range sensor interdependencies.

    Siêu tham số (Hyperparameters):
        - sequence_length (int): Độ dài chuỗi thời gian của cửa sổ trượt (mặc định: 15 chu kỳ).
        - num_features (int): Số lượng kênh cảm biến đầu vào (mặc định: 21 kênh).
        - d_model (int): Kích thước không gian biểu diễn ẩn sau tầng chiếu tuyến tính (linear projection, mặc định: 64).
        - nhead (int): Số lượng đầu chú ý song song trong cơ chế Multi-Head Self-Attention (mặc định: 4 heads).
        - num_layers (int): Số lượng tầng mã hóa TransformerEncoderLayer xếp chồng liên tiếp (mặc định: 2 tầng).
        - dim_feedforward (int): Số chiều nơ-ron trong tầng mạng truyền thẳng (Feedforward Network - FFN) của mỗi khối Transformer (mặc định: 128).
        - dropout (float): Tỷ lệ dropout áp dụng trong cơ chế chú ý và mạng FFN nhằm giảm thiểu overfitting (mặc định: 0.1).
    """

    def __init__(
        self,
        # [DEPRECATED/REPLACED - P1 & P2: Mở rộng W=50 mặc định & kiến trúc gọn ~26k params chuẩn compare.md]
        # sequence_length: int = 15,
        # num_features: int = 21,
        # d_model: int = 64,
        # nhead: int = 4,
        # num_layers: int = 2,
        # dim_feedforward: int = 128,
        # dropout: float = 0.1,
        sequence_length: int = 50,
        num_features: int = 21,
        d_model: int = 64,
        nhead: int = 8,
        num_layers: int = 1,
        dim_feedforward: int = 64,
        dropout: float = 0.0,
        **kwargs
    ):
        super().__init__()
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.d_model = d_model

        self.input_projection = nn.Linear(num_features, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=sequence_length + 20, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Expected input: (Batch, Seq_Len, Features)
        if x.dim() == 3 and x.size(1) == self.num_features and x.size(2) != self.num_features:
            x = x.transpose(1, 2)

        proj = self.input_projection(x) * math.sqrt(self.d_model)
        encoded = self.pos_encoder(proj)
        # [DEPRECATED/REPLACED - P1: Thêm src_key_padding_mask và đọc tại timestep hợp lệ cuối cùng (lengths - 1)]
        # trans_out = self.transformer_encoder(encoded)
        # last_step = trans_out[:, -1, :]
        if lengths is not None:
            seq_len = encoded.size(1)
            positions = torch.arange(seq_len, device=encoded.device).unsqueeze(0)
            # True = vị trí bị pad (bị bỏ qua trong Multi-Head Attention)
            key_padding_mask = positions >= lengths.unsqueeze(1)
            trans_out = self.transformer_encoder(encoded, src_key_padding_mask=key_padding_mask)
            batch_idx = torch.arange(encoded.size(0), device=encoded.device)
            valid_last_idx = lengths.clamp(min=1, max=seq_len) - 1
            last_step = trans_out[batch_idx, valid_last_idx, :]
        else:
            trans_out = self.transformer_encoder(encoded)
            last_step = trans_out[:, -1, :]
        out = self.head(last_step).squeeze(-1)
        return out

def count_parameters(model: nn.Module, only_trainable: bool = True) -> int:
    """Return total number of parameters in a PyTorch module."""
    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())

def show_nums_of_params(model: nn.Module):
    trainable = count_parameters(model, only_trainable=True)
    total = count_parameters(model, only_trainable=False)
    print(f"Model {model.__class__.__name__} có {trainable:,} trainable params (Tổng: {total:,}) <3")

def get_deep_model(
    model_name: str,
    sequence_length: int = 15,
    num_features: int = 21,
    **kwargs
) -> nn.Module:
    """Factory getter for deep learning sequence models."""
    name_clean = model_name.strip().lower().replace("-", "_").replace(" ", "_")
    if name_clean.endswith("_model"):
        name_clean = name_clean[:-6]
    elif name_clean.endswith("model") and name_clean != "model":
        name_clean = name_clean[:-5]

    tb_thanh_cong = f"Đã gọi thành công {name_clean} model..."
    if name_clean in ("cnn_lstm", "cnnlstm", "cnn"):
        notification(tb_thanh_cong)
        return CNNLSTMModel(sequence_length=sequence_length, num_features=num_features, **kwargs)
    elif name_clean in ("lstm", "stacked_lstm"):
        notification(tb_thanh_cong)
        return LSTMModel(sequence_length=sequence_length, num_features=num_features, **kwargs)
    elif name_clean in ("bilstm", "bi_lstm"):
        notification(tb_thanh_cong)
        return BiLSTMModel(sequence_length=sequence_length, num_features=num_features, **kwargs)
    elif name_clean in ("cnn1d", "cnn_1d", "conv1d"):
        notification(tb_thanh_cong)
        return CNN1DModel(sequence_length=sequence_length, num_features=num_features, **kwargs)
    elif name_clean in ("transformer", "temporal_transformer", "temporaltransformer", "attention"):
        notification(tb_thanh_cong)
        return TemporalTransformerModel(sequence_length=sequence_length, num_features=num_features, **kwargs)
    else:
        raise ValueError(
            f"Unknown deep model '{model_name}'. Choose from: cnn_lstm, lstm, bilstm, cnn1d, transformer"
        )

def notification(tb:str):
    print(tb)

# Đã duyệt
def save_deep_model(
    model: nn.Module,
    filepath: Union[str, Path],
    model_name: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Lưu trọng số và metadata của mô hình Deep Learning PyTorch xuống đĩa.

    Args:
        model: Đối tượng PyTorch module cần lưu.
        filepath: Đường dẫn file lưu (ví dụ: 'experiments/models/FD001/cnn_lstm_best.pth').
        model_name: Tên mô hình (nếu None, tự lấy từ model.__class__.__name__).
        metadata: Từ điển chứa siêu tham số và thông tin bổ sung (loss, epoch, dataset...).

    Returns:
        Path: Đường dẫn file đã lưu.
    """
    save_path = Path(filepath)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    m_name = model_name or getattr(model, "model_name", None) or model.__class__.__name__
    seq_len = getattr(model, "sequence_length", 15)
    num_feats = getattr(model, "num_features", 21)
    n_params = count_parameters(model, only_trainable=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_name": m_name,
        "sequence_length": seq_len,
        "num_features": num_feats,
        "n_params": n_params,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    if metadata:
        checkpoint.update(metadata)

    torch.save(checkpoint, save_path)
    print(f"[Model Saved] Checkpoint đã được lưu thành công tại: {save_path.resolve()}")
    return save_path

# Đã duyệt
def load_deep_model(
    filepath: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
    weights_only: bool = False,
    **override_kwargs,
) -> nn.Module:
    """
    Tự động đọc checkpoint, khôi phục kiến trúc mạng PyTorch và nạp trọng số đã huấn luyện.

    Args:
        filepath: Đường dẫn đến file checkpoint (.pth).
        device: Thiết bị chạy ('cpu', 'cuda', hoặc None để tự động chọn).
        weights_only: Cờ bảo mật của PyTorch (mặc định False để đọc đầy đủ metadata).
        **override_kwargs: Cho phép ghi đè các tham số kiến trúc nếu cần.

    Returns:
        nn.Module: Mô hình PyTorch đã nạp trọng số và đặt ở chế độ eval().
    """
    ckpt_path = Path(filepath)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file checkpoint mô hình: {ckpt_path.resolve()}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=weights_only)

    model_name = checkpoint.get("model_name", "cnn_lstm")
    seq_len = override_kwargs.pop("sequence_length", checkpoint.get("sequence_length", 15))
    num_feats = override_kwargs.pop("num_features", checkpoint.get("num_features", 21))

    # Tự động nạp lại các tham số cấu hình kiến trúc đã lưu trong checkpoint
    saved_kwargs = checkpoint.get("model_kwargs", {})
    init_kwargs = {**saved_kwargs, **override_kwargs}

    model = get_deep_model(
        model_name=model_name,
        sequence_length=seq_len,
        num_features=num_feats,
        **init_kwargs,
    )

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    model.device = device

    # Gắn metadata vào model để tiện tra cứu khi cần
    model.metadata = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
    print(f"[Model Loaded] Đã nạp thành công {model.__class__.__name__} từ: {ckpt_path.name} (Device: {device})")
    return model


# Aliases tiện dụng theo thói quen đặt tên
save_model = save_deep_model
load_model = load_deep_model



