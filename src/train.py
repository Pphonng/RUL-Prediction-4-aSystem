"""
Unified Training Pipeline for Turbofan Engine RUL Prediction.
NASA C-MAPSS FD001 Benchmark.

This script acts as the single entry point for training and evaluating:
  1. Tabular Baseline Models (Ridge, Random Forest, XGBoost, LightGBM)
  2. Deep Learning Sequence Models (1D-CNN, LSTM, BiLSTM, CNN-LSTM, Transformer)

Usage Examples:
  python src/train.py --model xgboost
  python src/train.py --model random_forest
  python src/train.py --model cnn_lstm --epochs 35 --batch_size 64 --lr 0.001
  python src/train.py --model lstm --epochs 40
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import evaluate_and_report, log_to_leaderboard
from src.models.baselines import (
    get_baseline_model,
    prepare_tabular_data,
)
from src.models.deep_models import (
    count_parameters,
    get_deep_model,
)


def set_seed(seed: int = 42) -> None:
    """Set global random seed for exact reproducibility across libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class EarlyStopping:
    """Early stops training when validation loss stops improving after a given patience."""

    def __init__(self, patience: int = 12, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False
        self.best_state: Optional[Dict[str, Any]] = None

    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

    def restore_best_weights(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def plot_training_history(
    train_losses: List[float],
    val_losses: List[float],
    model_name: str,
    save_path: Path
) -> None:
    """Plot and save training and validation loss trajectories."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4.5))
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, label="Train Loss", color="#2B6CB0", lw=2)
    plt.plot(epochs, val_losses, label="Validation Loss", color="#DD6B20", lw=2)
    plt.title(f"Training Convergence — {model_name}", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch", fontsize=10)
    plt.ylabel("Loss (Smooth L1)", fontsize=10)
    plt.legend(frameon=True)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


class AsymmetricSmoothL1Loss(nn.Module):
    """
    Asymmetric Smooth L1 Loss for Aerospace Prognostics & Health Management (PHM).
    Penalizes overestimation (late prediction: pred > target) with an amplified
    weight multiplier (late_weight > 1.0) to aggressively discourage dangerous in-service late predictions.
    """

    def __init__(self, beta: float = 1.0, late_weight: float = 2.0):
        super().__init__()
        self.beta = beta
        self.late_weight = late_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        abs_diff = torch.abs(diff)
        smooth_l1 = torch.where(
            abs_diff < self.beta,
            0.5 * (diff ** 2) / self.beta,
            abs_diff - 0.5 * self.beta,
        )
        weights = torch.where(diff > 0, self.late_weight, 1.0)
        return torch.mean(weights * smooth_l1)


def train_baseline_pipeline(
    model_name: str,
    data_dir: Path,
    save_dir: Path,
    seed: int = 42,
    safety_bias: float = 2.5,
    clip_eval_max: Optional[float] = 125.0
) -> Dict[str, Any]:
    """Train and evaluate tabular machine learning baseline model with tuned hyperparameters."""
    print(f"\n=======================================================")
    print(f"  Training Tabular Baseline Model: {model_name.upper()}")
    print(f"=======================================================")

    train_csv = data_dir / "train" / "train_tabular.csv"
    val_csv = data_dir / "val" / "val_tabular.csv"
    test_csv = data_dir / "test" / "test_tabular_last.csv"

    print(f"Loading tabular features from: {data_dir.resolve()} ...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test), feat_cols = prepare_tabular_data(
        train_path=train_csv,
        val_path=val_csv,
        test_path=test_csv,
    )
    print(f"  - Train shape: X={X_train.shape}, y={y_train.shape}")
    print(f"  - Val shape:   X={X_val.shape}, y={y_val.shape}")
    print(f"  - Test shape:  X={X_test.shape}, y={y_test.shape}")
    print(f"  - Total tabular features: {len(feat_cols)}")

    # Instantiate model
    model = get_baseline_model(model_name, random_state=seed)

    # Train
    start_t = time.time()
    print(f"\nFitting {model.model_name}...")
    model.fit(X_train, y_train)
    train_duration = time.time() - start_t
    print(f"Training completed in {train_duration:.2f} seconds.")

    # Validation evaluation
    val_preds = model.predict(X_val)
    val_rmse = float(np.sqrt(np.mean((val_preds - y_val) ** 2)))
    print(f"  -> Validation RMSE: {val_rmse:.2f} cycles")

    # Test set evaluation
    test_preds = model.predict(X_test)
    if safety_bias > 0.0:
        print(f"Applying operational safety bias: -{safety_bias:.1f} cycles...")
        test_preds = np.clip(test_preds - safety_bias, 0.0, None)

    # Save model weights
    models_dir = save_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_file = models_dir / f"{model_name.lower()}_model.joblib"
    model.save(model_file)
    print(f"[Model Checkpoint Saved] {model_file}")

    # Standardized evaluation report
    report = evaluate_and_report(
        y_true=y_test,
        y_pred=test_preds,
        model_name=model.model_name,
        output_dir=save_dir,
        make_plots=True,
        clip_target_max=clip_eval_max,
    )

    # Log to leaderboard
    leaderboard_csv = save_dir / "leaderboard.csv"
    log_to_leaderboard(leaderboard_csv, model_name=model.model_name, metrics=report)

    return report


def train_deep_pipeline(
    model_name: str,
    data_dir: Path,
    save_dir: Path,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 0.001,
    patience: int = 12,
    seed: int = 42,
    device_arg: Optional[str] = None,
    loss_type: str = "asymmetric",
    late_weight: float = 2.0,
    safety_bias: float = 2.5,
    clip_eval_max: Optional[float] = 125.0
) -> Dict[str, Any]:
    """Train and evaluate PyTorch deep learning sequence model with asymmetric loss and safety margins."""
    print(f"\n=======================================================")
    print(f"  Training Deep Sequence Model: {model_name.upper()}")
    print(f"=======================================================")

    device = torch.device(device_arg if device_arg else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    # Load 3D tensors (N, 30, 14)
    x_train_p = data_dir / "train" / "X_train.npy"
    y_train_p = data_dir / "train" / "y_train.npy"
    x_val_p = data_dir / "val" / "X_val.npy"
    y_val_p = data_dir / "val" / "y_val.npy"
    x_test_p = data_dir / "test" / "X_test_last.npy"
    y_test_p = data_dir / "test" / "y_test_last.npy"

    print("Loading 3D window tensors...")
    X_train_np = np.load(x_train_p).astype(np.float32)
    y_train_np = np.load(y_train_p).astype(np.float32)
    X_val_np = np.load(x_val_p).astype(np.float32)
    y_val_np = np.load(y_val_p).astype(np.float32)
    X_test_np = np.load(x_test_p).astype(np.float32)
    y_test_np = np.load(y_test_p).astype(np.float32)

    seq_len = X_train_np.shape[1]
    num_features = X_train_np.shape[2]
    print(f"  - X_train: {X_train_np.shape}, y_train: {y_train_np.shape}")
    print(f"  - X_val:   {X_val_np.shape}, y_val:   {y_val_np.shape}")
    print(f"  - X_test:  {X_test_np.shape}, y_test:  {y_test_np.shape}")

    # PyTorch DataLoaders (preloaded directly to device VRAM for lightning-fast training)
    train_ds = TensorDataset(torch.from_numpy(X_train_np).to(device), torch.from_numpy(y_train_np).to(device))
    val_ds = TensorDataset(torch.from_numpy(X_val_np).to(device), torch.from_numpy(y_val_np).to(device))
    test_ds = TensorDataset(torch.from_numpy(X_test_np).to(device), torch.from_numpy(y_test_np).to(device))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Instantiate model
    model = get_deep_model(model_name, sequence_length=seq_len, num_features=num_features)
    model.to(device)
    n_params = count_parameters(model)
    print(f"Instantiated {model_name} with {n_params:,d} trainable parameters.")

    if loss_type.lower() in ("asym", "asymmetric"):
        criterion = AsymmetricSmoothL1Loss(beta=1.0, late_weight=late_weight)
        print(f"Criterion: AsymmetricSmoothL1Loss (late_weight={late_weight}, beta=1.0)")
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
        # Training Phase
        model.train()
        batch_losses = []
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(loss.item())

        epoch_train_loss = float(np.mean(batch_losses))
        train_losses.append(epoch_train_loss)

        # Validation Phase
        model.eval()
        val_batch_losses = []
        with torch.no_grad():
            for val_x, val_y in val_loader:
                val_preds = model(val_x)
                val_loss = criterion(val_preds, val_y)
                val_batch_losses.append(val_loss.item())

        epoch_val_loss = float(np.mean(val_batch_losses))
        val_losses.append(epoch_val_loss)

        scheduler.step(epoch_val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        if epoch % 5 == 0 or epoch == 1 or epoch_val_loss == min(val_losses):
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"Train Loss: {epoch_train_loss:.4f} | "
                f"Val Loss: {epoch_val_loss:.4f} | "
                f"LR: {current_lr:.6f}"
            )

        # Check early stopping
        if early_stopping(epoch_val_loss, model):
            print(f"\n[Early Stopping Triggered] Stopping at epoch {epoch}. Best Val Loss: {early_stopping.best_loss:.4f}")
            break

    total_time = time.time() - start_time
    print(f"Training loop finished in {total_time:.2f}s. Restoring best model checkpoint weights...")
    early_stopping.restore_best_weights(model)

    # Save best checkpoint
    models_dir = save_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / f"{model_name.lower()}_best.pth"
    torch.save({
        "model_name": model_name,
        "model_state_dict": model.state_dict(),
        "sequence_length": seq_len,
        "num_features": num_features,
        "best_val_loss": early_stopping.best_loss,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }, ckpt_path)
    print(f"[Best Checkpoint Saved] {ckpt_path.resolve()}")

    # Save training curves
    figures_dir = save_dir / "figures"
    plot_training_history(
        train_losses,
        val_losses,
        model_name=model_name.upper(),
        save_path=figures_dir / f"{model_name.lower()}_training_curve.png"
    )

    # Evaluate on Test Set
    model.eval()
    test_preds_list = []
    with torch.no_grad():
        for test_x, _ in test_loader:
            preds = model(test_x)
            test_preds_list.append(preds.cpu().numpy())

    test_preds = np.concatenate(test_preds_list, axis=0)
    if safety_bias > 0.0:
        print(f"Applying operational safety bias: -{safety_bias:.1f} cycles...")
        test_preds = np.clip(test_preds - safety_bias, 0.0, None)
    else:
        test_preds = np.clip(test_preds, 0.0, None)

    report = evaluate_and_report(
        y_true=y_test_np,
        y_pred=test_preds,
        model_name=model_name.upper(),
        output_dir=save_dir,
        make_plots=True,
        clip_target_max=clip_eval_max,
    )

    leaderboard_csv = save_dir / "leaderboard.csv"
    log_to_leaderboard(leaderboard_csv, model_name=model_name.upper(), metrics=report)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate RUL prediction models on NASA C-MAPSS FD001.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model architecture: 'ridge', 'random_forest', 'xgboost', 'lightgbm', 'cnn1d', 'lstm', 'bilstm', 'cnn_lstm', 'transformer'."
    )
    parser.add_argument("--data_dir", type=str, default="data", help="Directory containing train/val/test data.")
    parser.add_argument("--save_dir", type=str, default="experiments", help="Directory to save models and logs.")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum epochs for deep sequence models.")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for deep sequence models.")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate for AdamW optimizer.")
    parser.add_argument("--patience", type=int, default=12, help="Patience for EarlyStopping.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--device", type=str, default=None, help="Device to train deep models ('cuda' or 'cpu').")
    parser.add_argument("--loss", type=str, default="asymmetric", choices=["asymmetric", "smooth_l1"], help="Loss function for deep sequence models.")
    parser.add_argument("--late_weight", type=float, default=2.0, help="Late penalty multiplier for asymmetric loss.")
    parser.add_argument("--safety_bias", type=float, default=2.5, help="Inference safety margin deducted from predictions.")
    parser.add_argument("--clip_eval_max", type=float, default=125.0, help="Evaluation ground-truth clipping ceiling (125.0 aligns with piecewise training ceiling).")

    args = parser.parse_args()
    set_seed(args.seed)

    data_path = Path(args.data_dir).resolve()
    save_path = Path(args.save_dir).resolve()

    model_key = args.model.strip().lower()
    tabular_models = {"ridge", "linear", "random_forest", "rf", "randomforest", "xgboost", "xgb", "lightgbm", "lgb"}
    deep_models = {"cnn", "1d_cnn", "cnn1d", "lstm", "bilstm", "cnn_lstm", "cnnlstm", "transformer"}

    if model_key in tabular_models:
        train_baseline_pipeline(
            model_name=model_key,
            data_dir=data_path,
            save_dir=save_path,
            seed=args.seed,
            safety_bias=args.safety_bias,
            clip_eval_max=args.clip_eval_max,
        )
    elif model_key in deep_models:
        train_deep_pipeline(
            model_name=model_key,
            data_dir=data_path,
            save_dir=save_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            seed=args.seed,
            device_arg=args.device,
            loss_type=args.loss,
            late_weight=args.late_weight,
            safety_bias=args.safety_bias,
            clip_eval_max=args.clip_eval_max,
        )
    else:
        raise ValueError(
            f"Unknown model identifier '{args.model}'. "
            f"Choose from: Tabular {list(tabular_models)} or Deep {list(deep_models)}"
        )


if __name__ == "__main__":
    main()
