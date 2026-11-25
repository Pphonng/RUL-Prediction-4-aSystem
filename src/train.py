"""
Training Module 
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    DEFAULT_SAFETY_MARGIN,
    EXPERIMENTS_DIR,
    FIGURES_DIR,
    LEADERBOARD_PATH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    WINDOW_SIZES,
)
from src.evaluate import evaluate_and_report, log_to_leaderboard
from src.features import prepare_and_cache_dataset
from src.models import (
    AsymmetricSmoothL1Loss,
    show_nums_of_params,
    count_parameters,
    get_baseline_model,
    get_deep_model,
    prepare_tabular_data,
    save_baseline_model,
    load_baseline_model,
    save_deep_model,
    load_deep_model,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# Đã duyệt
class EarlyStopping:
    def __init__(self, patience: int = 12, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False
        self.best_state: Optional[Dict[str, Any]] = None
        self.best_epoch = 0

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

    def restore(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)

# Đã duyệt
def ensure_processed_data_exists(
    dataset: str,
    sequence_length: Optional[int] = None,
    use_regime_clustering: bool = False,
) -> Path:
    """Check if processed arrays exist for the dataset, otherwise compute them on-the-fly."""
    dataset_upper = dataset.upper()
    processed_dir = PROCESSED_DATA_DIR / dataset_upper

    required_files = [
        processed_dir / "X_train.npy",
        processed_dir / "y_train.npy",
        processed_dir / "X_val.npy",
        processed_dir / "y_val.npy",
        processed_dir / "X_test_last.npy",
        processed_dir / "y_test_last.npy",
        processed_dir / "train_tabular.parquet",
        processed_dir / "val_tabular.parquet",
        processed_dir / "test_tabular_last.parquet",
    ]

    missing = [f for f in required_files if not f.exists()]
    if missing:
        print(f"[Data Check] Processed artifacts missing for {dataset_upper}. Extracting now...")
        prepare_and_cache_dataset(
            subset=dataset_upper,
            sequence_length=sequence_length,
            use_regime_clustering=use_regime_clustering,
        )

    return processed_dir

# Đã duyệt
def train_tabular_pipeline(
    dataset: str,
    model_name: str,
    save_dir: Path,
    safety_bias: float = DEFAULT_SAFETY_MARGIN,
    seed: int = 42,
    **model_kwargs,
) -> Dict[str, Any]:
    """Train and evaluate tabular machine learning baseline model."""
    set_seed(seed)
    dataset_upper = dataset.upper()
    print(f"\n=======================================================")
    print(f"  Training Tabular Model: {model_name.upper()} [{dataset_upper}]")
    print(f"=======================================================")

    processed_dir = ensure_processed_data_exists(dataset_upper)
    train_df = pd.read_parquet(processed_dir / "train_tabular.parquet")
    val_df = pd.read_parquet(processed_dir / "val_tabular.parquet")
    test_df = pd.read_parquet(processed_dir / "test_tabular_last.parquet")

    X_train, y_train, X_val, y_val, X_test, y_test = prepare_tabular_data(
        train_df=train_df, val_df=val_df, test_df=test_df
    )

    print(f"Features: {X_train.shape[1]} columns | Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    model = get_baseline_model(model_name, **model_kwargs)
    start_t = time.time()
    model.fit(X_train, y_train)
    fit_duration = time.time() - start_t
    print(f"Model fitted in {fit_duration:.2f} seconds.")

    # Validation prediction
    y_val_pred = model.predict(X_val)
    val_rmse = np.sqrt(np.mean((y_val_pred - y_val) ** 2))
    print(f"Validation RMSE: {val_rmse:.2f} cycles")

    # Test prediction with safety margin
    y_test_pred_raw = model.predict(X_test)
    y_test_pred_safe = np.clip(y_test_pred_raw - safety_bias, 0.0, 125.0)

    # Save model checkpoint using modularized save_baseline_model
    model_save_dir = save_dir / dataset_upper
    saved_model_path = model_save_dir / f"{model.model_name.lower()}_model.joblib"
    save_baseline_model(
        model=model,
        filepath=saved_model_path,
        metadata={
            "dataset": dataset_upper,
            "val_rmse": float(val_rmse),
            "fit_duration_sec": fit_duration,
            "model_kwargs": model_kwargs,
        },
    )

    # Evaluation & reporting
    report = evaluate_and_report(
        y_true=y_test,
        y_pred=y_test_pred_safe,
        model_name=model.model_name,
        dataset=dataset_upper,
        output_dir=model_save_dir,
        make_plots=True,
    )

    # Log to leaderboard
    log_to_leaderboard(LEADERBOARD_PATH, model_name=model.model_name, metrics=report, dataset=dataset_upper)
    report["model"] = model
    return report


# Đã duyệt
def plot_learning_curve(
    train_losses: List[float],
    val_losses: List[float],
    best_epoch: int,
    model_name: str,
    dataset: str,
    save_dir: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Path:
    """
    Vẽ và lưu biểu đồ đường cong học tập (Learning Curve) của mô hình Deep Learning.

    Args:
        train_losses: Danh sách loss trên tập huấn luyện qua từng epoch.
        val_losses: Danh sách loss trên tập validation qua từng epoch.
        best_epoch: Epoch đạt checkpoint tối ưu nhất (Early Stopping).
        model_name: Tên mô hình (ví dụ: 'cnn_lstm', 'lstm'...).
        dataset: Tên tập dữ liệu (ví dụ: 'FD001', 'ALL'...).
        save_dir: Thư mục lưu biểu đồ (mặc định: FIGURES_DIR / dataset).
        show: Có hiển thị biểu đồ trực tiếp (plt.show()) hay không.

    Returns:
        Path: Đường dẫn file ảnh biểu đồ đã lưu.
    """
    dataset_upper = dataset.upper()
    fig_curve, ax_c = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    epochs_range = range(1, len(train_losses) + 1)

    ax_c.plot(epochs_range, train_losses, label="Train Loss", color="#2B6CB0", lw=2)
    ax_c.plot(epochs_range, val_losses, label="Val Loss", color="#DD6B20", lw=2)
    ax_c.axvline(
        best_epoch,
        color="#E53E3E",
        linestyle="--",
        label=f"Best Checkpoint (Ep {best_epoch})",
    )
    ax_c.set_title(f"Learning Curve — {model_name} [{dataset_upper}]", fontsize=11, fontweight="bold")
    ax_c.set_xlabel("Epoch", fontsize=10)
    ax_c.set_ylabel("Loss", fontsize=10)
    ax_c.legend()
    ax_c.grid(True, linestyle="--", alpha=0.5)

    out_dir = Path(save_dir) if save_dir is not None else (FIGURES_DIR / dataset_upper)
    out_dir.mkdir(parents=True, exist_ok=True)
    curve_path = out_dir / f"{model_name.lower()}_training_curve.png"
    fig_curve.savefig(curve_path, dpi=150)

    if show:
        plt.show()
    plt.close(fig_curve)

    print(f"[Figure Saved] Đã lưu đường cong học tập tại: {curve_path.resolve()}")
    return curve_path


# Đã duyệt -> Training -> tự động lưu checkpoint -> tự động vẽ và lưu learning curve -> 
def train_deep_pipeline(
    dataset: str,
    model_name: str,
    save_dir: Path,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 0.001,
    patience: int = 12,
    seed: int = 42,
    device_arg: Optional[str] = None,
    loss_type: str = "asymmetric",
    alpha_late: float = 2.0,
    safety_bias: float = DEFAULT_SAFETY_MARGIN,
    sequence_length: Optional[int] = None,
    use_regime_clustering: bool = False,
    **model_kwargs,
) -> Dict[str, Any]:
    """Train and evaluate PyTorch deep learning sequence model."""
    # 1. Cố định random seed để kết quả khởi tạo và chia batch có thể tái lập 100%
    set_seed(seed)

    dataset_upper = dataset.upper()
    print(f"\n=======================================================")
    print(f"  Training Deep Sequence Model: {model_name.upper()} [{dataset_upper}]")
    print(f"=======================================================")

    device = torch.device(device_arg if device_arg else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Hardware Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    processed_dir = ensure_processed_data_exists(
        dataset_upper,
        sequence_length=sequence_length,
        use_regime_clustering=use_regime_clustering,
    )

    print("Loading 3D window tensors from cache...")
    X_train_np = np.load(processed_dir / "X_train.npy").astype(np.float32)
    y_train_np = np.load(processed_dir / "y_train.npy").astype(np.float32)
    X_val_np = np.load(processed_dir / "X_val.npy").astype(np.float32)
    y_val_np = np.load(processed_dir / "y_val.npy").astype(np.float32)
    X_test_np = np.load(processed_dir / "X_test_last.npy").astype(np.float32)
    y_test_np = np.load(processed_dir / "y_test_last.npy").astype(np.float32)

    seq_len = X_train_np.shape[1]
    num_features = X_train_np.shape[2]
    print(f"  - X_train: {X_train_np.shape}, y_train: {y_train_np.shape}")
    print(f"  - X_val:   {X_val_np.shape}, y_val:   {y_val_np.shape}")
    print(f"  - X_test:  {X_test_np.shape}, y_test:  {y_test_np.shape}")

    # 5. Preload tensors onto target device for maximum throughput (Dataset ~vài chục MB)
    # Lưu ý: Giữ num_workers=0 (mặc định) vì tensor đã nằm trên GPU, tránh lỗi CUDA context khi multiprocessing.
    train_ds = TensorDataset(torch.from_numpy(X_train_np).to(device), torch.from_numpy(y_train_np).to(device))
    val_ds = TensorDataset(torch.from_numpy(X_val_np).to(device), torch.from_numpy(y_val_np).to(device))
    test_ds = TensorDataset(torch.from_numpy(X_test_np).to(device), torch.from_numpy(y_test_np).to(device))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = get_deep_model(
        model_name,
        sequence_length=seq_len,
        num_features=num_features,
        **model_kwargs,
    )
    model.to(device)
    n_params = count_parameters(model)
    show_nums_of_params(model)

    if loss_type.lower() in ("asym", "asymmetric"):
        criterion = AsymmetricSmoothL1Loss(alpha_late=alpha_late, beta=1.0)
        print(f"Criterion: AsymmetricSmoothL1Loss (alpha_late={alpha_late}, beta=1.0)")
    else:
        criterion = nn.SmoothL1Loss(beta=1.0)
        print("Criterion: Standard SmoothL1Loss (beta=1.0)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6
    )
    early_stopping = EarlyStopping(patience=patience)

    train_losses, val_losses = [], []
    start_time = time.time()

    print(f"\nStarting training loop (Max {epochs} epochs, EarlyStopping patience={patience})...")
    for epoch in range(1, epochs + 1):
        model.train()
        running_train_loss = 0.0
        total_train_samples = 0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            # 3. Phòng ngừa bẫy shape (B, 1) vs (B,) gây lỗi broadcasting sai lệch gradient
            preds = model(batch_x).view(-1)
            batch_y = batch_y.view(-1)
            loss = criterion(preds, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # 2. Tính epoch loss chính xác theo trọng số số mẫu của từng batch
            batch_size_actual = batch_x.size(0)
            running_train_loss += loss.item() * batch_size_actual
            total_train_samples += batch_size_actual

        epoch_train_loss = float(running_train_loss / total_train_samples)
        train_losses.append(epoch_train_loss)

        # Validation
        model.eval()
        running_val_loss = 0.0
        total_val_samples = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                preds = model(batch_x).view(-1)
                batch_y = batch_y.view(-1)
                loss = criterion(preds, batch_y)

                batch_size_actual = batch_x.size(0)
                running_val_loss += loss.item() * batch_size_actual
                total_val_samples += batch_size_actual

        epoch_val_loss = float(running_val_loss / total_val_samples)
        val_losses.append(epoch_val_loss)
        scheduler.step(epoch_val_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        if epoch % 5 == 0 or epoch == 1:
            print(
                f"  Epoch [{epoch:02d}/{epochs:02d}] - "
                f"Train Loss: {epoch_train_loss:.4f} | "
                f"Val Loss: {epoch_val_loss:.4f} | "
                f"LR: {current_lr:.6f}"
            )

        if early_stopping.step(epoch_val_loss, model, epoch):
            print(f"[EarlyStopping] Stopped at epoch {epoch}. Best Val Loss: {early_stopping.best_loss:.4f} at epoch {early_stopping.best_epoch}")
            break

    total_train_time = time.time() - start_time
    print(f"Training completed in {total_train_time:.2f} seconds.")

    # Restore best checkpoint weights
    early_stopping.restore(model)
    model.eval()

    # Save model checkpoint using modularized save_deep_model
    model_save_dir = save_dir / dataset_upper
    best_ckpt_path = model_save_dir / f"{model_name.lower()}_best.pth"
    save_deep_model(
        model=model,
        filepath=best_ckpt_path,
        model_name=model_name,
        metadata={
            "dataset": dataset_upper,
            "best_epoch": early_stopping.best_epoch,
            "best_val_loss": early_stopping.best_loss,
            "train_duration_sec": total_train_time,
            "model_kwargs": model_kwargs,
        },
    )

    # Plot & save learning curve using modularized function
    plot_learning_curve(
        train_losses=train_losses,
        val_losses=val_losses,
        best_epoch=early_stopping.best_epoch,
        model_name=model_name,
        dataset=dataset_upper,
        save_dir=FIGURES_DIR / dataset_upper,
    )

    # Test evaluation with safety margin
    test_preds_list = []
    with torch.no_grad():
        for batch_x, _ in test_loader:
            preds = model(batch_x).view(-1)
            test_preds_list.append(preds.cpu().numpy())

    raw_test_preds = np.concatenate(test_preds_list).ravel()
    safe_test_preds = np.clip(raw_test_preds - safety_bias, 0.0, 125.0)

    # Test evaluation with safety margin
    report = evaluate_and_report(
        y_true=y_test_np,
        y_pred=safe_test_preds,
        model_name=model_name,
        dataset=dataset_upper,
        output_dir=model_save_dir,
        make_plots=True,
    )

    log_to_leaderboard(LEADERBOARD_PATH, model_name=model_name, metrics=report, dataset=dataset_upper)
    report["model"] = model
    return report


# =============================================================================
# MODEL PARAMETERS & CLI DOCUMENTATION DICTIONARY
# =============================================================================
# Đã duyệt
MODEL_PARAMETERS_DOCS: Dict[str, Dict[str, Any]] = {
    "cli": {
        "title": "CÁC THAM SỐ DÒNG LỆNH CHUNG (CLI PIPELINE RUNNER)",
        "category": "CLI Pipeline Options",
        "description": "Các đối số điều khiển quy trình nạp dữ liệu, tiền xử lý, cấu hình huấn luyện và lưu trữ kết quả.",
        "params": [
            ("--dataset", "str", "FD001", "Tập dữ liệu NASA C-MAPSS: FD001, FD002, FD003, FD004, hoặc ALL (Universal Model gộp toàn bộ 4 tập)."),
            ("--model", "str", "cnn_lstm", "Tên mô hình: xgboost, ridge, random_forest, lightgbm, cnn_lstm, lstm, bilstm, cnn1d, transformer."),
            ("--epochs", "int", 40, "Số lượng epoch tối đa khi huấn luyện mạng nơ-ron Deep Learning (PyTorch)."),
            ("--batch_size", "int", 64, "Kích thước mini-batch nạp vào GPU/CPU trong mỗi lượt tối ưu trọng số."),
            ("--lr", "float", 0.001, "Tốc độ học (Learning Rate) ban đầu của thuật toán tối ưu AdamW."),
            ("--patience", "int", 12, "Số epoch chịu đựng cho cơ chế dừng sớm (Early Stopping) khi validation loss không giảm."),
            ("--sequence_length", "int", "None (Tự động)", "Kích thước cửa sổ trượt (W). Nếu không truyền: FD001=30, FD002=20, FD003=30, FD004=15, ALL=15."),
            ("--safety_margin", "float", f"{DEFAULT_SAFETY_MARGIN}", "Biên an toàn trừ lùi vào RUL dự đoán (y_pred - margin) để giảm thiểu điểm phạt NASA do đoán trễ."),
            ("--use_regime_clustering", "flag", "False", "Kích hoạt phân cụm K-Means (k=6) để khử nhiễu chế độ bay trước khi nạp vào mô hình (FD002/004)."),
            ("--seed", "int", 42, "Hạt giống ngẫu nhiên đảm bảo 100% tính tái lập kết quả thực nghiệm."),
            ("--view_args", "str/flag", "None", "Xem chú thích chi tiết các tham số của model (mặc định xem tất cả, hoặc truyền tên model cụ thể)."),
        ],
    },
    "xgboost": {
        "title": "XGBOOST REGRESSOR (XGBoostBaseline - Mô hình Bảng Chủ Lực)",
        "category": "Tabular Baseline Model",
        "description": "Mô hình cây tăng cường gradient (Gradient Boosted Trees) được tinh chỉnh cây nông và điều chuẩn L1/L2 mạnh để chống ghi nhớ nhiễu.",
        "params": [
            ("n_estimators", "int", 200, "Số lượng cây boosting. Giá trị vừa đủ giúp hội tụ tốt mà không gây quá khớp thời gian suy luận."),
            ("learning_rate", "float", 0.05, "Tốc độ học (shrinkage step size). Giá trị nhỏ (0.05) giúp cây học từng bước ổn định, kiểm soát overfitting."),
            ("max_depth", "int", 4, "Độ sâu tối đa của mỗi cây. Cây nông (depth=4) kiểm soát chặt chẽ hiện tượng overfitting trên 98 rolling features."),
            ("subsample", "float", 0.8, "Tỷ lệ lấy mẫu ngẫu nhiên hàng dữ liệu (80%) khi dựng từng cây, tạo tính đa dạng cho ensemble."),
            ("colsample_bytree", "float", 0.8, "Tỷ lệ lấy mẫu ngẫu nhiên cột đặc trưng (80%) cho mỗi cây, tránh phụ thuộc vào một số cảm biến cố định."),
            ("reg_alpha", "float", 1.0, "Hệ số điều chuẩn L1 trên trọng số lá cây, thúc đẩy tính thưa (sparsity) của trọng số."),
            ("reg_lambda", "float", 2.0, "Hệ số điều chuẩn L2 trên trọng số lá cây, phạt nặng các trọng số có biên độ quá lớn."),
            ("tree_method", "str", "hist", "Thuật toán gom nhóm histogram giúp tăng tốc độ huấn luyện vượt trội."),
            ("random_state", "int", 42, "Hạt giống ngẫu nhiên cố định quá trình chia nhánh và lấy mẫu của XGBoost."),
            ("n_jobs", "int", -1, "Số luồng CPU xử lý song song (-1 là tận dụng tất cả các lõi CPU có sẵn)."),
        ],
    },
    "ridge": {
        "title": "RIDGE REGRESSION (RidgeBaseline - Benchmark Tuyến Tính Điều Chuẩn L2)",
        "category": "Tabular Baseline Model",
        "description": "Hồi quy tuyến tính có phạt bình phương trọng số (L2 Penalty) làm mốc chuẩn tối thiểu (Lower-bound Benchmark).",
        "params": [
            ("alpha", "float", 1.0, "Độ mạnh của điều chuẩn L2 (alpha càng lớn thì trọng số càng bị ép về 0, giúp giảm đa cộng tuyến giữa 21 cảm biến)."),
            ("random_state", "int", 42, "Seed ngẫu nhiên cố định thuật toán giải ma trận tối ưu."),
        ],
    },
    "random_forest": {
        "title": "RANDOM FOREST REGRESSOR (RandomForestBaseline - Bagging Ensemble)",
        "category": "Tabular Baseline Model",
        "description": "Mô hình rừng cây quyết định ngẫu nhiên song song, giúp làm mượt dự đoán và giảm phương sai (variance reduction).",
        "params": [
            ("n_estimators", "int", 100, "Số lượng cây quyết định độc lập được xây dựng trong rừng (càng nhiều cây mô hình càng ổn định)."),
            ("max_depth", "int", 12, "Độ sâu tối đa cho phép của mỗi cây nhằm ngăn cây phát triển quá sâu gây overfitting."),
            ("min_samples_split", "int", 4, "Số lượng mẫu tối thiểu cần có tại một nút nội bộ để tiếp tục thực hiện phân tách nhánh."),
            ("min_samples_leaf", "int", 2, "Số lượng mẫu tối thiểu bắt buộc phải có tại một nút lá để đảm bảo lá mang tính tổng quát."),
            ("random_state", "int", 42, "Seed ngẫu nhiên cho việc chọn mẫu bootstrap và tập đặc trưng."),
            ("n_jobs", "int", -1, "Số nhân CPU chạy song song (-1 để dùng toàn bộ lõi CPU)."),
        ],
    },
    "lightgbm": {
        "title": "LIGHTGBM REGRESSOR (LightGBMBaseline - Fast Histogram Boosting)",
        "category": "Tabular Baseline Model",
        "description": "Mô hình tăng cường gradient dựa trên phân chia theo lá (Leaf-wise split) và biểu đồ tần số (Histogram).",
        "params": [
            ("n_estimators", "int", 200, "Số lượng vòng lặp boosting (trees)."),
            ("learning_rate", "float", 0.05, "Tốc độ học của mỗi cây."),
            ("num_leaves", "int", 31, "Số lá tối đa trên mỗi cây, kiểm soát năng lực biểu diễn của cây leaf-wise."),
            ("max_depth", "int", 6, "Giới hạn chiều sâu của cây nhằm bổ trợ cho num_leaves tránh cây phát triển mất cân đối."),
            ("subsample", "float", 0.8, "Tỷ lệ lấy mẫu hàng ngẫu nhiên (bagging fraction)."),
            ("colsample_bytree", "float", 0.8, "Tỷ lệ lấy mẫu cột ngẫu nhiên (feature fraction)."),
            ("random_state", "int", 42, "Seed ngẫu nhiên cố định quá trình huấn luyện."),
            ("n_jobs", "int", -1, "Số luồng CPU song song (-1 tận dụng tối đa)."),
            ("verbose", "int", -1, "Mức độ in log huấn luyện (-1 để tắt bớt log thừa)."),
        ],
    },
    "cnn_lstm": {
        "title": "CNN-LSTM HYBRID (CNNLSTMModel - Kiến Trúc SOTA Học Sâu Chuỗi Thời Gian)",
        "category": "Deep Sequence Architecture",
        "description": "Kiến trúc kết hợp 1D-CNN (trích xuất tương quan không gian chéo giữa 21 cảm biến) và Stacked LSTM (học đà suy thoái lũy tích).",
        "params": [
            ("sequence_length", "int", "15 hoặc 30", "Độ dài chuỗi trượt lịch sử (Window size W). Nhận tensor 3D: (Batch, W, Features)."),
            ("num_features", "int", 21, "Số kênh cảm biến đầu vào (chuẩn hóa 21 cảm biến từ s_1 đến s_21)."),
            ("cnn_filters", "tuple", "(32, 64)", "Số bộ lọc của các tầng Conv1D liên tiếp để trích xuất biểu diễn đặc trưng không gian đa kênh."),
            ("lstm_hidden_dim", "int", 64, "Số chiều của vector trạng thái ẩn (hidden state) trong các tầng LSTM, lưu trữ đà thoái hóa tích lũy."),
            ("lstm_layers", "int", 2, "Số tầng LSTM xếp chồng (Stacked LSTM), tăng khả năng nắm bắt mẫu suy thoái phi tuyến phức tạp."),
            ("dropout", "float", 0.3, "Tỷ lệ ngắt kết nối nơ-ron ngẫu nhiên tại tầng Conv và fully-connected head để chống overfitting."),
        ],
    },
    "lstm": {
        "title": "STACKED LSTM (LSTMModel - Mạng Nơ-ron Tái Diễn 2 Tầng)",
        "category": "Deep Sequence Architecture",
        "description": "Mô hình tuần tự cơ bản với 2 tầng LSTM xếp chồng, chuyên nắm bắt phụ thuộc thời gian dài trong chuỗi cảm biến.",
        "params": [
            ("sequence_length", "int", "15 hoặc 30", "Độ dài cửa sổ trượt thời gian đầu vào."),
            ("num_features", "int", 21, "Số lượng kênh cảm biến đầu vào."),
            ("hidden_dim", "int", 64, "Kích thước không gian trạng thái ẩn (hidden state size h_t và cell state c_t)."),
            ("num_layers", "int", 2, "Số tầng LSTM xếp chồng."),
            ("dropout", "float", 0.2, "Tỷ lệ dropout giữa các tầng LSTM và tầng kết nối đầu ra."),
            ("bidirectional", "bool", False, "Cờ kích hoạt mạng LSTM hai chiều (xuôi và ngược)."),
        ],
    },
    "bilstm": {
        "title": "BIDIRECTIONAL LSTM (BiLSTMModel - LSTM Hai Chiều)",
        "category": "Deep Sequence Architecture",
        "description": "Bi-directional LSTM nắm bắt thông tin cả theo chiều thuận và nghịch của chuỗi cửa sổ trượt cảm biến.",
        "params": [
            ("sequence_length", "int", "15 hoặc 30", "Độ dài chuỗi trượt thời gian."),
            ("num_features", "int", 21, "Số lượng kênh cảm biến đầu vào."),
            ("hidden_dim", "int", 64, "Số chiều ẩn cho mỗi hướng (tổng vector đầu ra nối vào tầng Dense là 128 chiều)."),
            ("num_layers", "int", 2, "Số tầng BiLSTM xếp chồng."),
            ("dropout", "float", 0.2, "Tỷ lệ dropout chống overfitting."),
        ],
    },
    "cnn1d": {
        "title": "TEMPORAL CNN 1D (CNN1DModel - Tích Chập Thời Gian Đa Tầng)",
        "category": "Deep Sequence Architecture",
        "description": "Mạng tích chập 1 chiều qua thời gian kết hợp Dilated Convolutions mở rộng Receptive Field mà không làm tăng số tham số.",
        "params": [
            ("sequence_length", "int", "15 hoặc 30", "Độ dài chuỗi trượt đầu vào."),
            ("num_features", "int", 21, "Số lượng kênh cảm biến đầu vào."),
            ("filters", "tuple", "(32, 64, 128)", "Số kênh ngõ ra của 3 khối tích chập Conv1D liên tiếp."),
            ("kernel_size", "int", 3, "Kích thước bộ lọc trượt trên trục thời gian."),
            ("dilations", "tuple", "(1, 2, 4)", "Hệ số giãn nở tích chập, giúp mạng quan sát được khoảng thời gian dài hơn với ít tham số hơn."),
            ("dropout", "float", 0.2, "Tỷ lệ dropout sau mỗi tầng Conv1D."),
        ],
    },
    "transformer": {
        "title": "TEMPORAL TRANSFORMER (TemporalTransformerModel - Tự Chú Ý Đa Đầu)",
        "category": "Deep Sequence Architecture",
        "description": "Mô hình Self-Attention kết hợp Positional Encoding, cho phép mô hình gán trọng số chú ý trực tiếp giữa mọi chu kỳ trong cửa sổ.",
        "params": [
            ("sequence_length", "int", "15 hoặc 30", "Độ dài chuỗi thời gian đầu vào."),
            ("num_features", "int", 21, "Số lượng kênh cảm biến đầu vào."),
            ("d_model", "int", 64, "Kích thước vector nhúng tiềm ẩn (embedding dimension)."),
            ("nhead", "int", 4, "Số đầu cơ chế chú ý song song (Multi-Head Attention)."),
            ("num_layers", "int", 2, "Số khối Transformer Encoder xếp chồng."),
            ("dim_feedforward", "int", 128, "Kích thước tầng ẩn Feed-Forward Network bên trong mỗi khối Transformer."),
            ("dropout", "float", 0.1, "Tỷ lệ dropout trong các lớp Attention và Feed-Forward."),
        ],
    },
    "loss": {
        "title": "ASYMMETRIC SMOOTH L1 LOSS (Hàm Mất Mát Bất Đối Xứng Chuẩn NASA PHM)",
        "category": "Loss Function",
        "description": "Hàm mất mát tùy chỉnh phạt nặng theo hàm mũ các lỗi dự đoán trễ (Late Prediction) nhằm bảo vệ an toàn hàng không.",
        "params": [
            ("alpha_late", "float", 2.0, "Hệ số nhân phạt lỗi dự đoán trễ (d_i = y_pred - y_true > 0). Bắt buộc >= 2.0 vì đoán trễ gây nguy hiểm tính mạng."),
            ("beta", "float", 1.0, "Ngưỡng sai số chuyển tiếp giữa vùng L2 (bình phương sai số) và vùng L1 (tuyến tính sai số) của Huber Loss."),
        ],
    },
}

# Đã duyệt
def display_model_parameters_guide(target: Optional[str] = "all") -> None:
    """In bảng chú thích chi tiết các tham số của model hoặc toàn bộ hệ thống."""
    target_clean = (target or "all").strip().lower().replace("-", "_")

    alias_map = {
        "all": "all",
        "cli": "cli",
        "args": "cli",
        "pipeline": "cli",
        "xgb": "xgboost",
        "xgboost": "xgboost",
        "ridge": "ridge",
        "linear": "ridge",
        "rf": "random_forest",
        "random_forest": "random_forest",
        "randomforest": "random_forest",
        "lgb": "lightgbm",
        "lightgbm": "lightgbm",
        "cnn_lstm": "cnn_lstm",
        "cnnlstm": "cnn_lstm",
        "lstm": "lstm",
        "stacked_lstm": "lstm",
        "bilstm": "bilstm",
        "bi_lstm": "bilstm",
        "cnn1d": "cnn1d",
        "cnn_1d": "cnn1d",
        "conv1d": "cnn1d",
        "transformer": "transformer",
        "temporal_transformer": "transformer",
        "attention": "transformer",
        "loss": "loss",
        "loss_function": "loss",
        "asymmetric": "loss",
    }

    selected_key = alias_map.get(target_clean, None)

    print("\n" + "=" * 90)
    print(" SỔ TAY HƯỚNG DẪN & CHÚ THÍCH THAM SỐ CÁC MÔ HÌNH (NASA C-MAPSS RUL PREDICTION)")
    print("=" * 90)

    if selected_key is None:
        print(f"\n[!] Không tìm thấy model tương ứng với từ khóa: '{target}'.")
        print("    Các từ khóa hợp lệ: all, cli, xgboost, ridge, random_forest, lightgbm, cnn_lstm, lstm, bilstm, cnn1d, transformer, loss\n")
        selected_key = "all"

    keys_to_show = list(MODEL_PARAMETERS_DOCS.keys()) if selected_key == "all" else [selected_key]

    for key in keys_to_show:
        doc = MODEL_PARAMETERS_DOCS[key]
        print(f"\n[{doc['category'].upper()}] - {doc['title']}")
        print(f"Mô tả: {doc['description']}")
        print("-" * 90)
        print(f"{'Tham số':<22} | {'Kiểu':<10} | {'Mặc định':<14} | {'Chú thích chi tiết & Tác động kỹ thuật'}")
        print("-" * 90)
        for param, ptype, default_val, desc in doc["params"]:
            default_str = str(default_val)
            print(f"{param:<22} | {ptype:<10} | {default_str:<14} | {desc}")
        print("-" * 90)

    print("\n" + "=" * 90)
    print("Mẹo: Để xem riêng 1 model, hãy chạy lệnh:")
    print("  python -m src.train --view_args xgboost")
    print("  python -m src.train --view_args cnn_lstm")
    print("  python -m src.train --view_args cli")
    print("=" * 90 + "\n")
#==============================================================================
# CƠ CHẾ DYNAMIC CLI PARAMETER OVERRIDE (PHƯƠNG ÁN B)
#==============================================================================
# Đã duyệt
def _parse_scalar_value(val_str: str) -> Any:
    """Chuyển đổi chuỗi tham số CLI sang đúng kiểu dữ liệu Python (int, float, bool, tuple, str)."""
    val_str = val_str.strip().strip("'\"")
    # Boolean
    if val_str.lower() in ("true", "yes"):
        return True
    if val_str.lower() in ("false", "no"):
        return False
    # Tuple / List (ngăn cách bởi dấu phẩy, hỗ trợ có ngoặc hoặc không ngoặc)
    if "," in val_str:
        inner = val_str.strip("()[]")
        parts = [_parse_scalar_value(p) for p in inner.split(",") if p.strip()]
        return tuple(parts)
    # Integer
    try:
        return int(val_str)
    except ValueError:
        pass
    # Float
    try:
        return float(val_str)
    except ValueError:
        pass
    return val_str

# Đã duyệt
def parse_dynamic_model_kwargs(unknown_args: List[str]) -> Dict[str, Any]:
    """
    Tự động phân giải các cờ CLI mở rộng chưa được khai báo trước trong argparse
    thành từ điển tham số mô hình (model_kwargs) với kiểu dữ liệu tương ứng.
    """
    kwargs: Dict[str, Any] = {}
    i = 0
    while i < len(unknown_args):
        arg = unknown_args[i]
        if not arg.startswith("-"):
            i += 1
            continue

        clean_arg = arg.lstrip("-").replace("-", "_")

        if "=" in clean_arg:
            key, val_str = clean_arg.split("=", 1)
            kwargs[key] = _parse_scalar_value(val_str)
            i += 1
        else:
            if i + 1 < len(unknown_args) and not unknown_args[i + 1].startswith("-"):
                val_str = unknown_args[i + 1]
                kwargs[clean_arg] = _parse_scalar_value(val_str)
                i += 2
            else:
                if clean_arg.startswith("no_"):
                    kwargs[clean_arg[3:]] = False
                else:
                    kwargs[clean_arg] = True
                i += 1
    return kwargs


def main() -> None:
    parser = argparse.ArgumentParser(description="NASA C-MAPSS Unified Model Training Runner")
    parser.add_argument("--dataset", type=str, default="FD001", choices=["FD001", "FD002", "FD003", "FD004", "ALL"])
    parser.add_argument("--model", type=str, default="cnn_lstm", help="Model: xgboost, ridge, random_forest, cnn_lstm, lstm, cnn1d, transformer")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--sequence_length", type=int, default=None)
    parser.add_argument("--safety_margin", type=float, default=DEFAULT_SAFETY_MARGIN)
    parser.add_argument("--use_regime_clustering", action="store_true")
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu"], help="Hardware device (cuda/cpu)")
    parser.add_argument("--loss_type", type=str, default="asymmetric", choices=["asymmetric", "asym", "smooth_l1", "standard"])
    parser.add_argument("--alpha_late", type=float, default=2.0, help="Late penalty factor for Asymmetric loss")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--view_args",
        nargs="?",
        const="all",
        default=None,
        help="Xem chú thích chi tiết về tham số của tất cả các model (hoặc 1 model cụ thể, vd: --view_args xgboost)",
    )

    # Sử dụng parse_known_args() để thu thập linh hoạt các cờ cấu hình kiến trúc / siêu tham số tùy chỉnh
    args, unknown = parser.parse_known_args()

    # Kiểm tra lệnh xem chú thích tham số
    if args.view_args is not None:
        display_model_parameters_guide(args.view_args)
        return

    # Phân giải các tham số mô hình mở rộng từ dòng lệnh CLI
    model_kwargs = parse_dynamic_model_kwargs(unknown)
    if model_kwargs:
        print("\n" + "=" * 80)
        print(" [Model Architecture & Hyperparameter Override] Đã áp dụng các cấu hình tùy biến:")
        for k, v in model_kwargs.items():
            print(f"   • {k:<20} = {v!r:<18} (Kiểu dữ liệu: {type(v).__name__})")
        print("=" * 80 + "\n")

    set_seed(args.seed)

    tabular_models = {
        "ridge": "Ridge",
        "linear": "Ridge",
        "random_forest": "RandomForest",
        "rf": "RandomForest",
        "randomforest": "RandomForest",
        "xgboost": "XGBoost",
        "xgb": "XGBoost",
        "lightgbm": "LightGBM",
        "lgb": "LightGBM",
    }
    deep_models = {
        "cnn_lstm": "CNN-LSTM",
        "cnnlstm": "CNN-LSTM",
        "cnn": "CNN-LSTM",
        "lstm": "LSTM",
        "stacked_lstm": "LSTM",
        "bilstm": "BiLSTM",
        "bi_lstm": "BiLSTM",
        "cnn1d": "CNN1D",
        "cnn_1d": "CNN1D",
        "conv1d": "CNN1D",
        "transformer": "TemporalTransformer",
        "temporal_transformer": "TemporalTransformer",
        "temporaltransformer": "TemporalTransformer",
        "attention": "TemporalTransformer",
    }

    model_clean = args.model.strip().lower().replace("-", "_").replace(" ", "_")
    if model_clean.endswith("_model"):
        model_clean = model_clean[:-6]
    elif model_clean.endswith("model") and model_clean != "model":
        model_clean = model_clean[:-5]

    if model_clean in tabular_models:
        train_tabular_pipeline(
            dataset=args.dataset,
            model_name=args.model,
            save_dir=MODELS_DIR,
            safety_bias=args.safety_margin,
            seed=args.seed,
            **model_kwargs,
        )
    elif model_clean in deep_models:
        train_deep_pipeline(
            dataset=args.dataset,
            model_name=args.model,
            save_dir=MODELS_DIR,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            seed=args.seed,
            device_arg=args.device,
            loss_type=args.loss_type,
            alpha_late=args.alpha_late,
            safety_bias=args.safety_margin,
            sequence_length=args.sequence_length,
            use_regime_clustering=args.use_regime_clustering,
            **model_kwargs,
        )
    else:
        import difflib
        all_valid_names = list(tabular_models.keys()) + list(deep_models.keys())
        matches = difflib.get_close_matches(model_clean, all_valid_names, n=2, cutoff=0.6)
        suggestion_msg = ""
        if matches:
            suggested_disp = [tabular_models.get(m) or deep_models.get(m) for m in matches]
            suggestion_msg = f"\n  💡 Có thể bạn muốn nhập: {', '.join(set(suggested_disp))}?"

        print("\n" + "=" * 80)
        print(f" [LỖI TÊN MÔ HÌNH] Không tìm thấy mô hình: '{args.model}'{suggestion_msg}")
        print("=" * 80)
        print("  Danh sách các mô hình hợp lệ trong hệ thống:")
        print("    1. Nhóm Dạng Bảng (Tabular): Ridge, RandomForest, XGBoost, LightGBM")
        print("    2. Nhóm Chuỗi Học Sâu (Deep Sequence): CNN-LSTM, LSTM, BiLSTM, CNN1D, TemporalTransformer")
        print("=" * 80 + "\n")
        sys.exit(1)


if __name__ == "__main__":
    main()

