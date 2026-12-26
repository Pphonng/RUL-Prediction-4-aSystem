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
from sklearn.model_selection import KFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    ABLATION_DATA_DIR,
    ABLATION_DIR,
    ABLATION_RESULTS_PATH,
    DEFAULT_ENSEMBLE_SEEDS,
    DEFAULT_SAFETY_MARGIN,
    EXPERIMENTS_DIR,
    FIGURES_DIR,
    LEADERBOARD_PATH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    WINDOW_SIZES,
)
from src.evaluate import compute_nasa_score, compute_regression_metrics, evaluate_and_report, log_to_leaderboard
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
    processed_root: Optional[Path] = None,
    prepare_kwargs: Optional[Dict[str, Any]] = None,
) -> Path:
    """Check if processed arrays exist (and match expected W + lengths) for the dataset, otherwise compute them.

    [ABLATION] processed_root: thư mục cache riêng của biến thể ablation; prepare_kwargs: tham số bổ sung
    (disable_regime, disable_ema, interim_root, scalers_root...) chuyển cho prepare_and_cache_dataset.
    """
    dataset_upper = dataset.upper()
    if dataset_upper == "UNIFIED":
        dataset_upper = "ALL"
    processed_dir = (Path(processed_root) if processed_root is not None else PROCESSED_DATA_DIR) / dataset_upper

    required_files = [
        processed_dir / "X_train.npy",
        processed_dir / "y_train.npy",
        processed_dir / "lengths_train.npy",
        processed_dir / "X_val.npy",
        processed_dir / "y_val.npy",
        processed_dir / "lengths_val.npy",
        processed_dir / "X_test_last.npy",
        processed_dir / "y_test_last.npy",
        processed_dir / "lengths_test_last.npy",
        processed_dir / "train_tabular.parquet",
        processed_dir / "val_tabular.parquet",
        processed_dir / "test_tabular_last.parquet",
    ]

    expected_w = sequence_length or WINDOW_SIZES.get(dataset_upper, 50)
    stale_cache = False
    if (processed_dir / "X_train.npy").exists():
        try:
            cached_w = np.load(processed_dir / "X_train.npy", mmap_mode="r").shape[1]
            if cached_w != expected_w:
                stale_cache = True
                print(f"[Data Check] Cached W={cached_w} != expected W={expected_w}. Re-extracting...")
        except Exception:
            stale_cache = True

    missing = [f for f in required_files if not f.exists()]
    if missing or stale_cache:
        print(f"[Data Check] Processed artifacts missing or outdated for {dataset_upper}. Extracting now...")
        prepare_and_cache_dataset(
            subset=dataset_upper,
            sequence_length=expected_w,
            use_regime_clustering=use_regime_clustering,
            processed_root=processed_root,
            **(prepare_kwargs or {}),
        )

    return processed_dir


# =============================================================================
# [ABLATION] Tiện ích cho ablation study
# =============================================================================
def ablation_data_key(dataset: str, sequence_length: Optional[int], disable_regime: bool, disable_ema: bool) -> str:
    """Khóa cấu hình DỮ LIỆU của một biến thể ablation (các lượt cùng khóa dùng chung một cache).

    Ví dụ: 'FD001__W50__regimeDefault__emaDefault' (dữ liệu giống benchmark, dùng cho -Target Z),
           'FD002__W50__noRegime__emaDefault', 'ALL__W15__regimeDefault__emaDefault'.
    """
    ds = dataset.upper()
    w = sequence_length or WINDOW_SIZES.get(ds, 50)
    return f"{ds}__W{w}__{'noRegime' if disable_regime else 'regimeDefault'}__{'noEMA' if disable_ema else 'emaDefault'}"


def _metrics_row(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Toàn bộ thước đo của một bộ dự đoán (cùng công thức với evaluate_and_report, nhãn Test kẹp 125)."""
    y_true_eval = np.clip(np.asarray(y_true, dtype=np.float64).ravel(), 0.0, 125.0)
    reg = compute_regression_metrics(y_true_eval, y_pred)
    nasa, det = compute_nasa_score(y_true_eval, y_pred)
    return {
        "rmse": reg["rmse"],
        "mae": reg["mae"],
        "r2": reg["r2"],
        "mape": reg["mape"],
        "nasa_score": nasa,
        "early_pct": det["early_ratio_pct"],
        "late_pct": det["late_ratio_pct"],
        "max_late_error": det["max_late_error"],
    }


def _write_ablation_results(
    tag: str,
    dataset: str,
    model_name: str,
    rows: List[Dict[str, Any]],
    results_path: Path = ABLATION_RESULTS_PATH,
) -> None:
    """Ghi các dòng (từng seed + ensemble) vào ablation_results.csv; chạy lại cùng (tag, tập, mô hình) thì thay dòng cũ."""
    results_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)
    if results_path.exists():
        old_df = pd.read_csv(results_path)
        keep = ~((old_df["tag"] == tag) & (old_df["dataset"] == dataset) & (old_df["model"] == model_name))
        new_df = pd.concat([old_df[keep], new_df], ignore_index=True)
    new_df.to_csv(results_path, index=False)
    print(f"[Ablation] Đã ghi {len(rows)} dòng kết quả vào: {results_path.resolve()}")


def _build_pseudo_test_rows(df: pd.DataFrame, seed: int = 17) -> pd.DataFrame:
    """Cắt ngẫu nhiên mỗi động cơ tại t ~ Uniform{1, ..., L-1} để mô phỏng tập Test NASA (P3)."""
    rng = np.random.RandomState(seed)
    cut_rows = []
    for _, grp in df.groupby("unit_number", sort=False):
        L = len(grp)
        cut_idx = int(rng.randint(1, L)) if L > 1 else 0
        cut_rows.append(grp.iloc[cut_idx : cut_idx + 1])
    return pd.concat(cut_rows, ignore_index=True)


# Đã duyệt (P3: Hỗ trợ Early Stopping cho XGBoost + 5-Fold Pseudo-Test CV -> Refit 100% Train)
def train_tabular_pipeline(
    dataset: str,
    model_name: str,
    save_dir: Path,
    safety_bias: float = DEFAULT_SAFETY_MARGIN,
    seed: int = 42,
    cv_refit: bool = False,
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

    is_xgb = model_name.strip().lower().replace("-", "_") in ("xgboost", "xgb")
    start_t = time.time()

    if cv_refit:
        full_df = pd.concat([train_df, val_df], ignore_index=True)
        unique_units = full_df["unit_number"].unique()
        kf = KFold(n_splits=5, shuffle=True, random_state=17)
        pseudo_rmses: List[float] = []
        best_iters: List[int] = []

        print(f"[CV + Refit] Running 5-Fold Engine CV with Pseudo-Test cuts on {len(unique_units)} engines...")
        for fold_idx, (tr_u_idx, va_u_idx) in enumerate(kf.split(unique_units)):
            tr_units = set(unique_units[tr_u_idx])
            va_units = set(unique_units[va_u_idx])

            fold_tr_df = full_df[full_df["unit_number"].isin(tr_units)].reset_index(drop=True)
            fold_va_pseudo = _build_pseudo_test_rows(
                full_df[full_df["unit_number"].isin(va_units)], seed=17 + fold_idx
            )

            fold_kwargs = dict(model_kwargs)
            if is_xgb and "early_stopping_rounds" not in fold_kwargs:
                # Inner 20% holdout from fold fit engines for XGBoost early stopping
                rng_inner = np.random.RandomState(17 + fold_idx)
                tr_arr = np.array(sorted(tr_units))
                perm = rng_inner.permutation(tr_arr)
                in_val_cnt = max(1, int(0.2 * len(tr_arr)))
                in_val_units = set(perm[:in_val_cnt])
                in_fit_df = fold_tr_df[~fold_tr_df["unit_number"].isin(in_val_units)].reset_index(drop=True)
                in_val_df = _build_pseudo_test_rows(
                    fold_tr_df[fold_tr_df["unit_number"].isin(in_val_units)], seed=100 + fold_idx
                )
                fold_kwargs.setdefault("n_estimators", 1500)
                fold_kwargs["early_stopping_rounds"] = 50
                X_f, y_f, X_iv, y_iv, X_ps, y_ps = prepare_tabular_data(in_fit_df, in_val_df, fold_va_pseudo)
                fold_model = get_baseline_model(model_name, **fold_kwargs)
                fold_model.fit(X_f, y_f, eval_set=[(X_iv, y_iv)])
                best_n = getattr(fold_model.model, "best_iteration", fold_kwargs["n_estimators"] - 1) + 1
                best_iters.append(int(best_n))
            else:
                X_f, y_f, _, _, X_ps, y_ps = prepare_tabular_data(fold_tr_df, fold_va_pseudo, fold_va_pseudo)
                fold_model = get_baseline_model(model_name, **fold_kwargs)
                fold_model.fit(X_f, y_f)

            ps_pred = fold_model.predict(X_ps)
            ps_rmse = float(np.sqrt(np.mean((ps_pred - y_ps) ** 2)))
            pseudo_rmses.append(ps_rmse)

        val_rmse = float(np.mean(pseudo_rmses))
        print(f"[CV + Refit] 5-Fold Pseudo-Test RMSE: {val_rmse:.2f} ± {np.std(pseudo_rmses):.2f} cycles")

        refit_kwargs = dict(model_kwargs)
        if best_iters:
            median_trees = int(np.median(best_iters))
            refit_kwargs["n_estimators"] = median_trees
            refit_kwargs.pop("early_stopping_rounds", None)
            print(f"[CV + Refit] Refitting {model_name.upper()} on 100% Train ({len(full_df)} rows) with median n_estimators={median_trees}...")
        else:
            print(f"[CV + Refit] Refitting {model_name.upper()} on 100% Train ({len(full_df)} rows)...")

        X_full, y_full, _, _, X_test, y_test = prepare_tabular_data(full_df, val_df, test_df)
        print(f"Features: {X_full.shape[1]} columns | Full Train: {len(X_full)} | Test: {len(X_test)}")
        model = get_baseline_model(model_name, **refit_kwargs)
        model.fit(X_full, y_full)
        fit_duration = time.time() - start_t
        print(f"Model fitted in {fit_duration:.2f} seconds.")
    else:
        X_train, y_train, X_val, y_val, X_test, y_test = prepare_tabular_data(
            train_df=train_df, val_df=val_df, test_df=test_df
        )

        print(f"Features: {X_train.shape[1]} columns | Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

        # [DEPRECATED/REPLACED - P3: Hỗ trợ early stopping trên val khi chạy XGBoost chuẩn]
        # model = get_baseline_model(model_name, **model_kwargs)
        # start_t = time.time()
        # model.fit(X_train, y_train)
        fit_kwargs = dict(model_kwargs)
        if is_xgb and fit_kwargs.get("early_stopping_rounds") is not None:
            model = get_baseline_model(model_name, **fit_kwargs)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)])
        else:
            model = get_baseline_model(model_name, **fit_kwargs)
            model.fit(X_train, y_train)
        fit_duration = time.time() - start_t
        print(f"Model fitted in {fit_duration:.2f} seconds.")

        # Validation prediction
        y_val_pred = model.predict(X_val)
        val_rmse = float(np.sqrt(np.mean((y_val_pred - y_val) ** 2)))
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


def _build_criterion(loss_type: str, alpha_late: float) -> nn.Module:
    lt = loss_type.lower().strip()
    if lt in ("mse", "l2"):
        return nn.MSELoss()
    if lt in ("asym", "asymmetric"):
        return AsymmetricSmoothL1Loss(alpha_late=alpha_late, beta=1.0)
    return nn.SmoothL1Loss(beta=1.0)


def _train_deep_single_run(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    len_tr: np.ndarray,
    X_va: Optional[np.ndarray],
    y_va: Optional[np.ndarray],
    len_va: Optional[np.ndarray],
    model_name: str,
    seq_len: int,
    num_features: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    seed: int,
    loss_type: str,
    alpha_late: float,
    normalize_target: bool,
    warmup_steps: int,
    weight_decay: float,
    fixed_epochs: Optional[int] = None,
    **model_kwargs,
) -> Tuple[nn.Module, List[float], List[float], int, float, float, float]:
    """Huấn luyện 1 lượt mô hình PyTorch (hỗ trợ Target Z-Score, Warmup LR và Lengths Masking)."""
    set_seed(seed)

    # P2: Target Z-Score Normalization học trên tập Train
    if normalize_target:
        y_mean = float(np.mean(y_tr))
        y_std = float(max(np.std(y_tr), 1e-6))
        y_tr_target = ((y_tr - y_mean) / y_std).astype(np.float32)
        y_va_target = ((y_va - y_mean) / y_std).astype(np.float32) if y_va is not None else None
    else:
        y_mean = 0.0
        y_std = 1.0
        y_tr_target = y_tr.astype(np.float32)
        y_va_target = y_va.astype(np.float32) if y_va is not None else None

    train_ds = TensorDataset(
        torch.from_numpy(X_tr).to(device),
        torch.from_numpy(len_tr).to(device),
        torch.from_numpy(y_tr_target).to(device),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)

    val_loader = None
    if X_va is not None and y_va_target is not None and len_va is not None:
        val_ds = TensorDataset(
            torch.from_numpy(X_va).to(device),
            torch.from_numpy(len_va).to(device),
            torch.from_numpy(y_va_target).to(device),
        )
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = get_deep_model(
        model_name,
        sequence_length=seq_len,
        num_features=num_features,
        **model_kwargs,
    )
    model.to(device)
    show_nums_of_params(model)

    criterion = _build_criterion(loss_type, alpha_late)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # P2: Linear Warmup scheduler theo bước batch + ReduceLROnPlateau theo epoch
    warmup_scheduler = None
    if warmup_steps > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: min(1.0, float(step + 1) / float(warmup_steps)),
        )
    plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6
    )

    early_stopping = EarlyStopping(patience=patience)
    max_ep = fixed_epochs if fixed_epochs is not None else epochs
    train_losses, val_losses = [], []
    global_step = 0

    for epoch in range(1, max_ep + 1):
        model.train()
        running_train_loss = 0.0
        total_train_samples = 0
        for batch_x, batch_len, batch_y in train_loader:
            optimizer.zero_grad()
            preds = model(batch_x, lengths=batch_len).view(-1)
            batch_y = batch_y.view(-1)
            loss = criterion(preds, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            if warmup_scheduler is not None and global_step < warmup_steps:
                warmup_scheduler.step()
            global_step += 1

            bs = batch_x.size(0)
            running_train_loss += loss.item() * bs
            total_train_samples += bs

        epoch_train_loss = float(running_train_loss / max(1, total_train_samples))
        train_losses.append(epoch_train_loss)

        epoch_val_loss = epoch_train_loss
        if val_loader is not None:
            model.eval()
            running_val_loss = 0.0
            total_val_samples = 0
            with torch.no_grad():
                for batch_x, batch_len, batch_y in val_loader:
                    preds = model(batch_x, lengths=batch_len).view(-1)
                    batch_y = batch_y.view(-1)
                    loss = criterion(preds, batch_y)
                    bs = batch_x.size(0)
                    running_val_loss += loss.item() * bs
                    total_val_samples += bs
            epoch_val_loss = float(running_val_loss / max(1, total_val_samples))
            val_losses.append(epoch_val_loss)
            if global_step >= warmup_steps:
                plateau_scheduler.step(epoch_val_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        if epoch % 5 == 0 or epoch == 1 or epoch == max_ep:
            print(
                f"  [Seed {seed}] Epoch [{epoch:02d}/{max_ep:02d}] - "
                f"Train Loss: {epoch_train_loss:.4f} | "
                f"Val Loss: {epoch_val_loss:.4f} | LR: {current_lr:.6f}"
            )

        if fixed_epochs is None and val_loader is not None:
            if early_stopping.step(epoch_val_loss, model, epoch):
                print(
                    f"[EarlyStopping] Seed {seed} stopped at epoch {epoch}. "
                    f"Best Val Loss: {early_stopping.best_loss:.4f} at epoch {early_stopping.best_epoch}"
                )
                break

    if fixed_epochs is None and val_loader is not None:
        early_stopping.restore(model)
        best_ep = early_stopping.best_epoch
        best_vl = early_stopping.best_loss
    else:
        best_ep = max_ep
        best_vl = train_losses[-1]

    model.eval()
    return model, train_losses, val_losses, best_ep, best_vl, y_mean, y_std


# Đã duyệt -> Training -> tự động lưu checkpoint -> tự động vẽ và lưu learning curve ->
def train_deep_pipeline(
    dataset: str,
    model_name: str,
    save_dir: Path,
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 1.2e-4,
    patience: int = 12,
    seed: int = 42,
    seeds: Optional[List[int]] = None,
    device_arg: Optional[str] = None,
    loss_type: str = "mse",
    alpha_late: float = 2.0,
    safety_bias: float = DEFAULT_SAFETY_MARGIN,
    sequence_length: Optional[int] = None,
    use_regime_clustering: bool = False,
    normalize_target: bool = True,
    warmup_steps: int = 200,
    weight_decay: float = 1e-4,
    cv_refit: bool = False,
    ablation_tag: Optional[str] = None,
    disable_regime: bool = False,
    disable_ema: bool = False,
    run_config: Optional[Dict[str, Any]] = None,
    **model_kwargs,
) -> Dict[str, Any]:
    """Train and evaluate PyTorch deep learning sequence model (P1-P3 enhanced).

    [ABLATION] Khi ablation_tag khác None:
      - cache dữ liệu  -> data/ablation/<khóa cấu hình dữ liệu>/...
      - checkpoint, biểu đồ, kết quả -> experiments/ablation/<tag>/<TẬP>/
      - KHÔNG ghi leaderboard.csv; thay vào đó ghi experiments/ablation/ablation_results.csv (từng seed + ensemble).
    Khi ablation_tag = None, hàm chạy y hệt bản đã tạo benchmark.
    """
    seed_list = seeds if (seeds and len(seeds) > 0) else [seed]
    set_seed(seed_list[0])

    dataset_upper = dataset.upper()
    print(f"\n=======================================================")
    print(f"  Training Deep Sequence Model: {model_name.upper()} [{dataset_upper}]")
    if ablation_tag:
        print(f"  [ABLATION] tag={ablation_tag} | disable_regime={disable_regime} | disable_ema={disable_ema} | "
              f"W={sequence_length or WINDOW_SIZES.get(dataset_upper, 50)} | normalize_target={normalize_target}")
    print(f"=======================================================")

    device = torch.device(device_arg if device_arg else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Hardware Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    figures_dir = FIGURES_DIR / dataset_upper
    interim_root: Optional[Path] = None
    if ablation_tag:
        data_key = ablation_data_key(dataset_upper, sequence_length, disable_regime, disable_ema)
        data_root = ABLATION_DATA_DIR / data_key
        processed_root: Optional[Path] = data_root / "processed"
        interim_root = data_root / "interim"
        prepare_kwargs: Optional[Dict[str, Any]] = {
            "disable_regime": disable_regime,
            "disable_ema": disable_ema,
            "interim_root": interim_root,
            "scalers_root": data_root / "scalers",
        }
        save_dir = ABLATION_DIR / ablation_tag
        figures_dir = save_dir / dataset_upper / "figures"
        print(f"[Ablation] Cache dữ liệu: {data_root}")
        print(f"[Ablation] Kết quả/checkpoint: {save_dir / dataset_upper}")
    else:
        data_key = None
        processed_root = None
        prepare_kwargs = None

    processed_dir = ensure_processed_data_exists(
        dataset_upper,
        sequence_length=sequence_length,
        use_regime_clustering=use_regime_clustering,
        processed_root=processed_root,
        prepare_kwargs=prepare_kwargs,
    )

    print("Loading 3D window tensors & lengths from cache...")
    X_train_np = np.load(processed_dir / "X_train.npy").astype(np.float32)
    y_train_np = np.load(processed_dir / "y_train.npy").astype(np.float32)
    len_train_np = np.load(processed_dir / "lengths_train.npy").astype(np.int64)
    X_val_np = np.load(processed_dir / "X_val.npy").astype(np.float32)
    y_val_np = np.load(processed_dir / "y_val.npy").astype(np.float32)
    len_val_np = np.load(processed_dir / "lengths_val.npy").astype(np.int64)
    X_test_np = np.load(processed_dir / "X_test_last.npy").astype(np.float32)
    y_test_np = np.load(processed_dir / "y_test_last.npy").astype(np.float32)
    len_test_np = np.load(processed_dir / "lengths_test_last.npy").astype(np.int64)

    seq_len = X_train_np.shape[1]
    num_features = X_train_np.shape[2]
    print(f"  - X_train: {X_train_np.shape}, y_train: {y_train_np.shape}, lengths: {len_train_np.shape}")
    print(f"  - X_val:   {X_val_np.shape}, y_val:   {y_val_np.shape}, lengths: {len_val_np.shape}")
    print(f"  - X_test:  {X_test_np.shape}, y_test:  {y_test_np.shape}, lengths: {len_test_np.shape}")
    print(f"  - Config: loss={loss_type}, normalize_target={normalize_target}, warmup_steps={warmup_steps}, seeds={seed_list}, cv_refit={cv_refit}")

    # [DEPRECATED/REPLACED - P1/P2/P3: Khối training đơn seed cũ không có lengths/target-zscore/warmup/ensemble]
    # train_ds = TensorDataset(torch.from_numpy(X_train_np).to(device), torch.from_numpy(y_train_np).to(device))
    # val_ds = TensorDataset(torch.from_numpy(X_val_np).to(device), torch.from_numpy(y_val_np).to(device))
    # test_ds = TensorDataset(torch.from_numpy(X_test_np).to(device), torch.from_numpy(y_test_np).to(device))
    # ...
    # optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    test_ds = TensorDataset(
        torch.from_numpy(X_test_np).to(device),
        torch.from_numpy(len_test_np).to(device),
        torch.from_numpy(y_test_np).to(device),
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # P3: Tùy chọn 5-Fold Pseudo-Test CV -> lấy median best_epoch -> Refit 100% Train
    fixed_refit_epochs: Optional[int] = None
    X_fit_np, y_fit_np, len_fit_np = X_train_np, y_train_np, len_train_np
    X_es_np: Optional[np.ndarray] = X_val_np
    y_es_np: Optional[np.ndarray] = y_val_np
    len_es_np: Optional[np.ndarray] = len_val_np

    if cv_refit:
        from src.config import INTERIM_DATA_DIR
        from src.features import create_sliding_windows_3d
        interim_base = interim_root if interim_root is not None else INTERIM_DATA_DIR
        interim_path = interim_base / ("ALL" if dataset_upper == "UNIFIED" else dataset_upper) / "train_clean.parquet"
        if interim_path.exists():
            clean_df = pd.read_parquet(interim_path)
            rz_cols = [c for c in clean_df.columns if c.endswith("_rz")]
            seq_cols = rz_cols if rz_cols else [c for c in clean_df.columns if c.startswith("s_")]
            seq_cols = seq_cols[:num_features]

            unique_units = clean_df["unit_number"].unique()
            kf = KFold(n_splits=5, shuffle=True, random_state=17)
            fold_best_epochs: List[int] = []
            fold_pseudo_rmses: List[float] = []
            print(f"[CV + Refit] Running 5-Fold Pseudo-Test CV on {len(unique_units)} engines...")

            for f_idx, (tr_u_idx, va_u_idx) in enumerate(kf.split(unique_units)):
                tr_units = sorted(unique_units[tr_u_idx])
                va_units = set(unique_units[va_u_idx])

                # Inner 20% holdout cho early stopping trong mỗi fold
                rng_in = np.random.RandomState(17 + f_idx)
                perm = rng_in.permutation(tr_units)
                in_cnt = max(1, int(0.2 * len(perm)))
                in_val_set = set(perm[:in_cnt])
                in_fit_set = set(perm[in_cnt:])

                df_in_fit = clean_df[clean_df["unit_number"].isin(in_fit_set)]
                df_in_val = clean_df[clean_df["unit_number"].isin(in_val_set)]
                df_pseudo = _build_pseudo_test_rows(clean_df[clean_df["unit_number"].isin(va_units)], seed=17 + f_idx)

                X_f, y_f, l_f = create_sliding_windows_3d(df_in_fit, seq_len, seq_cols, return_lengths=True)
                X_iv, y_iv, l_iv = create_sliding_windows_3d(df_in_val, seq_len, seq_cols, return_lengths=True)

                # Pseudo-test tensors tại điểm cắt ngẫu nhiên
                df_va_full = clean_df[clean_df["unit_number"].isin(va_units)]
                rng_ps = np.random.RandomState(17 + f_idx)
                ps_x_list, ps_y_list, ps_l_list = [], [], []
                for _, grp in df_va_full.groupby("unit_number", sort=False):
                    vals = grp[seq_cols].values.astype(np.float32)
                    targs = grp["RUL_piecewise"].values.astype(np.float32)
                    L = len(vals)
                    cut = int(rng_ps.randint(1, L)) if L > 1 else 0
                    hist = vals[max(0, cut + 1 - seq_len) : cut + 1]
                    win = np.zeros((seq_len, len(seq_cols)), dtype=np.float32)
                    win[: len(hist), :] = hist
                    ps_x_list.append(win)
                    ps_l_list.append(len(hist))
                    ps_y_list.append(targs[cut])
                X_ps = np.asarray(ps_x_list, dtype=np.float32)
                y_ps = np.asarray(ps_y_list, dtype=np.float32)
                l_ps = np.asarray(ps_l_list, dtype=np.int64)

                f_model, _, _, f_best_ep, _, f_ym, f_ys = _train_deep_single_run(
                    X_f, y_f, l_f, X_iv, y_iv, l_iv,
                    model_name=model_name, seq_len=seq_len, num_features=num_features,
                    device=device, epochs=epochs, batch_size=batch_size, lr=lr, patience=patience,
                    seed=seed_list[0] + f_idx, loss_type=loss_type, alpha_late=alpha_late,
                    normalize_target=normalize_target, warmup_steps=warmup_steps, weight_decay=weight_decay,
                    **model_kwargs,
                )
                fold_best_epochs.append(f_best_ep)
                with torch.no_grad():
                    ps_pred_norm = f_model(torch.from_numpy(X_ps).to(device), lengths=torch.from_numpy(l_ps).to(device)).view(-1).cpu().numpy()
                ps_pred = ps_pred_norm * f_ys + f_ym
                fold_pseudo_rmses.append(float(np.sqrt(np.mean((ps_pred - y_ps) ** 2))))

            fixed_refit_epochs = int(np.median(fold_best_epochs))
            print(
                f"[CV + Refit] 5-Fold Pseudo-Test RMSE: {np.mean(fold_pseudo_rmses):.2f} ± {np.std(fold_pseudo_rmses):.2f} | "
                f"Median best_epoch={fixed_refit_epochs}"
            )
            X_fit_np = np.concatenate([X_train_np, X_val_np], axis=0)
            y_fit_np = np.concatenate([y_train_np, y_val_np], axis=0)
            len_fit_np = np.concatenate([len_train_np, len_val_np], axis=0)
            X_es_np, y_es_np, len_es_np = None, None, None
        else:
            print(f"[Warning] Interim clean parquet not found at {interim_path}; falling back to standard Train/Val split.")

    model_save_dir = save_dir / dataset_upper
    seed_test_preds: List[np.ndarray] = []
    last_model: Optional[nn.Module] = None
    last_train_losses: List[float] = []
    last_val_losses: List[float] = []
    last_best_ep = 0
    seed_records: List[Dict[str, Any]] = []  # [ABLATION] thước đo từng seed

    start_time = time.time()
    for s_id in seed_list:
        print(f"\n--- Running Training for Seed {s_id} ---")
        seed_start = time.time()
        trained_model, tr_losses, va_losses, best_ep, best_vl, y_mean, y_std = _train_deep_single_run(
            X_fit_np, y_fit_np, len_fit_np, X_es_np, y_es_np, len_es_np,
            model_name=model_name, seq_len=seq_len, num_features=num_features,
            device=device, epochs=epochs, batch_size=batch_size, lr=lr, patience=patience,
            seed=s_id, loss_type=loss_type, alpha_late=alpha_late,
            normalize_target=normalize_target, warmup_steps=warmup_steps, weight_decay=weight_decay,
            fixed_epochs=fixed_refit_epochs, **model_kwargs,
        )

        ckpt_suffix = f"_seed{s_id}_best.pth" if len(seed_list) > 1 else "_best.pth"
        best_ckpt_path = model_save_dir / f"{model_name.lower()}{ckpt_suffix}"
        save_deep_model(
            model=trained_model,
            filepath=best_ckpt_path,
            model_name=model_name,
            metadata={
                "dataset": dataset_upper,
                "seed": s_id,
                "best_epoch": best_ep,
                "best_val_loss": best_vl,
                "y_mean": y_mean,
                "y_std": y_std,
                "normalize_target": normalize_target,
                "model_kwargs": model_kwargs,
            },
        )

        preds_list = []
        with torch.no_grad():
            for batch_x, batch_len, _ in test_loader:
                p_norm = trained_model(batch_x, lengths=batch_len).view(-1)
                p_raw = p_norm * y_std + y_mean
                preds_list.append(p_raw.cpu().numpy())
        seed_test_preds.append(np.concatenate(preds_list).ravel())

        # [ABLATION] Chấm riêng seed này (cùng cách xử lý với ensemble: trừ safety margin rồi kẹp [0, 125])
        seed_pred_safe = np.clip(seed_test_preds[-1] - safety_bias, 0.0, 125.0)
        seed_metrics = _metrics_row(y_test_np, seed_pred_safe)
        seed_records.append({
            "seed": s_id,
            "best_epoch": int(best_ep),
            "best_val_loss": float(best_vl),
            "epochs_ran": len(tr_losses),
            "train_time_sec": round(time.time() - seed_start, 2),
            **seed_metrics,
        })
        print(f"[Seed {s_id}] Test RMSE (1 seed) = {seed_metrics['rmse']:.4f} | best_epoch = {best_ep}")

        last_model = trained_model
        last_train_losses = tr_losses
        last_val_losses = va_losses if va_losses else tr_losses
        last_best_ep = best_ep

    total_train_time = time.time() - start_time
    print(f"\nAll seeds completed in {total_train_time:.2f} seconds.")

    plot_learning_curve(
        train_losses=last_train_losses,
        val_losses=last_val_losses,
        best_epoch=last_best_ep,
        model_name=model_name,
        dataset=dataset_upper,
        save_dir=figures_dir,
    )

    # P3: Ensemble trung bình dự đoán qua tất cả các seed
    raw_test_preds = np.mean(seed_test_preds, axis=0)
    safe_test_preds = np.clip(raw_test_preds - safety_bias, 0.0, 125.0)

    eval_name = f"{model_name}_ens{len(seed_list)}" if len(seed_list) > 1 else model_name
    report = evaluate_and_report(
        y_true=y_test_np,
        y_pred=safe_test_preds,
        model_name=eval_name,
        dataset=dataset_upper,
        output_dir=model_save_dir,
        make_plots=True,
        figures_dir=figures_dir,
    )
    report["seed_metrics"] = seed_records

    if len(seed_records) > 1:
        seed_rmses = [r["rmse"] for r in seed_records]
        print(f"[Seeds] RMSE từng seed: {seed_rmses} | trung bình = {np.mean(seed_rmses):.4f} ± {np.std(seed_rmses, ddof=1):.4f} (σ)")

    if ablation_tag:
        # [ABLATION] Không ghi leaderboard.csv. Ghi kết quả + cấu hình + dự đoán vào thư mục ablation.
        cfg = dict(run_config or {})
        common = {
            "tag": ablation_tag,
            "dataset": dataset_upper,
            "model": model_name,
            "data_key": data_key,
            "W": int(seq_len),
            "num_features": int(num_features),
            "disable_regime": bool(disable_regime),
            "disable_ema": bool(disable_ema),
            "normalize_target": bool(normalize_target),
            "lr": lr,
            "batch_size": batch_size,
            "warmup_steps": warmup_steps,
            "weight_decay": weight_decay,
            "epochs": epochs,
            "patience": patience,
            "loss_type": loss_type,
            "safety_margin": safety_bias,
            "model_kwargs": json.dumps(model_kwargs, default=str),
            "n_params": int(count_parameters(last_model)) if last_model is not None else None,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        ens_metrics = _metrics_row(y_test_np, safe_test_preds)
        rows = [{**common, **r, "seed": str(r["seed"]), "kind": "seed"} for r in seed_records]
        rows.append({
            **common,
            **ens_metrics,
            "seed": f"ens{len(seed_list)}",
            "kind": "ensemble",
            "best_epoch": json.dumps([r["best_epoch"] for r in seed_records]),
            "train_time_sec": round(total_train_time, 2),
        })
        _write_ablation_results(ablation_tag, dataset_upper, model_name, rows)

        pred_df = pd.DataFrame({"unit_index": np.arange(len(y_test_np)), "y_true_clip125": np.clip(y_test_np, 0, 125)})
        for r, p in zip(seed_records, seed_test_preds):
            pred_df[f"pred_seed{r['seed']}"] = np.clip(p - safety_bias, 0.0, 125.0)
        pred_df["pred_ensemble"] = safe_test_preds
        model_save_dir.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(model_save_dir / "test_predictions.csv", index=False)

        summary = {
            **common,
            "seeds": seed_list,
            "ensemble": ens_metrics,
            "seed_metrics": seed_records,
            "total_train_time_sec": round(total_train_time, 2),
            "device": str(device),
            "run_config": cfg,
        }
        # run_summary.json được ghi SAU CÙNG: có file này nghĩa là lượt chạy đã hoàn tất (script dùng để bỏ qua lượt đã xong)
        with open(model_save_dir / "run_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
        print(f"[Ablation] Hoàn tất. RMSE ensemble = {ens_metrics['rmse']:.4f} -> {model_save_dir / 'run_summary.json'}")
    else:
        log_to_leaderboard(LEADERBOARD_PATH, model_name=eval_name, metrics=report, dataset=dataset_upper)
    report["model"] = last_model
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
            ("--ablation_tag", "str", "None", "[Ablation] Tên thí nghiệm. Bắt buộc khi dùng cờ ablation; ghi kết quả vào experiments/ablation/<tag>/, không ghi leaderboard."),
            ("--no_regime_clustering", "flag", "False", "[Ablation] Bỏ K-Means + Regime Z-Score (kể cả FD002/FD004/ALL), dùng StandardScaler chung."),
            ("--no_ema", "flag", "False", "[Ablation] Bỏ bước làm mượt EMA (kể cả FD001/FD003)."),
            ("--no_normalize_target", "flag", "False", "[Ablation] Tắt Target Z-Score (học trực tiếp trên RUL gốc 0..125)."),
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
    # [DEPRECATED/REPLACED - P2: Tăng batch_size mặc định lên 128 và hạ lr mặc định về 1.2e-4 phù hợp Transformer Warmup]
    # parser.add_argument("--batch_size", type=int, default=64)
    # parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--sequence_length", type=int, default=None)
    parser.add_argument("--safety_margin", type=float, default=DEFAULT_SAFETY_MARGIN)
    parser.add_argument("--use_regime_clustering", action="store_true")
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu"], help="Hardware device (cuda/cpu)")
    # [DEPRECATED/REPLACED - P0: Mặc định dùng 'mse' trên nhãn z-score cho benchmark; truyền 'asymmetric' khi tối ưu an toàn]
    # parser.add_argument("--loss_type", type=str, default="asymmetric", choices=["asymmetric", "asym", "smooth_l1", "standard"])
    parser.add_argument("--loss_type", type=str, default="mse", choices=["mse", "asymmetric", "asym", "smooth_l1", "standard"])
    parser.add_argument("--alpha_late", type=float, default=2.0, help="Late penalty factor for Asymmetric loss")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=str, default=None, help="Danh sách seed ensemble phân tách bởi dấu phẩy, vd: 17,42,1337,2024,31337")
    parser.add_argument("--warmup_steps", type=int, default=200, help="Số bước Linear Warmup cho AdamW (P2)")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Hệ số Weight Decay cho AdamW (P2)")
    parser.add_argument("--no_normalize_target", action="store_true", help="Tắt chuẩn hóa z-score cho nhãn RUL khi train DL")
    parser.add_argument("--cv_refit", action="store_true", help="Bật 5-Fold Pseudo-Test CV -> Refit 100%% Train (P3)")
    # [ABLATION] Các cờ ablation study (mặc định tắt -> không truyền thì chạy y hệt benchmark)
    parser.add_argument("--no_regime_clustering", action="store_true",
                        help="[Ablation] Bỏ K-Means + Regime Z-Score (kể cả FD002/FD004/ALL), chuẩn hóa chung StandardScaler")
    parser.add_argument("--no_ema", action="store_true",
                        help="[Ablation] Bỏ bước làm mượt EMA (kể cả FD001/FD003)")
    parser.add_argument("--ablation_tag", type=str, default=None,
                        help="[Ablation] Tên thí nghiệm (vd: no_ema). Bắt buộc khi dùng cờ ablation; "
                             "kết quả ghi vào experiments/ablation/<tag>/, KHÔNG ghi leaderboard.csv")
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

    # [ABLATION] Chốt chặn an toàn: mọi lượt "bỏ bớt" phải có --ablation_tag để không ghi đè
    # checkpoint/cache/leaderboard của benchmark.
    ablation_flags = {
        "--no_regime_clustering": args.no_regime_clustering,
        "--no_ema": args.no_ema,
        "--no_normalize_target": args.no_normalize_target,
        "--sequence_length": args.sequence_length is not None,
    }
    used_flags = [k for k, v in ablation_flags.items() if v]

    def _ablation_error(msg: str) -> None:
        print("\n" + "=" * 80)
        print(f" [LỖI ABLATION] {msg}")
        print("=" * 80 + "\n")
        sys.exit(2)

    if used_flags and not args.ablation_tag:
        _ablation_error(
            f"Đang dùng {', '.join(used_flags)} nhưng thiếu --ablation_tag.\n"
            "  Nếu chạy tiếp, kết quả sẽ GHI ĐÈ checkpoint/cache/leaderboard của benchmark.\n"
            "  Hãy thêm --ablation_tag <tên>, ví dụ: --ablation_tag no_ema"
        )
    if args.ablation_tag:
        import re
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", args.ablation_tag):
            _ablation_error(f"--ablation_tag '{args.ablation_tag}' chỉ được chứa chữ, số, '_' hoặc '-'.")
        if model_clean in tabular_models:
            _ablation_error("Ablation study chỉ hỗ trợ mô hình học sâu (BiLSTM, TemporalTransformer, CNN-LSTM...).")
        if args.cv_refit:
            _ablation_error("Không dùng --cv_refit cho ablation (benchmark học sâu không dùng cv_refit).")
    if args.no_regime_clustering and args.use_regime_clustering:
        _ablation_error("Không thể dùng đồng thời --no_regime_clustering và --use_regime_clustering.")

    parsed_seeds: Optional[List[int]] = None
    if args.seeds:
        parsed_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if model_clean in tabular_models:
        train_tabular_pipeline(
            dataset=args.dataset,
            model_name=args.model,
            save_dir=MODELS_DIR,
            safety_bias=args.safety_margin,
            seed=args.seed,
            cv_refit=args.cv_refit,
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
            seeds=parsed_seeds,
            device_arg=args.device,
            loss_type=args.loss_type,
            alpha_late=args.alpha_late,
            safety_bias=args.safety_margin,
            sequence_length=args.sequence_length,
            use_regime_clustering=args.use_regime_clustering,
            normalize_target=not args.no_normalize_target,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            cv_refit=args.cv_refit,
            ablation_tag=args.ablation_tag,
            disable_regime=args.no_regime_clustering,
            disable_ema=args.no_ema,
            run_config={"argv": sys.argv[1:], **vars(args)},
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

