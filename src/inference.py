"""Real checkpoint inference module for NASA C-MAPSS RUL Dashboard."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from src.config import (
    ALL_SENSORS_21,
    DEFAULT_ENSEMBLE_SEEDS,
    MAX_RUL_CLIP,
    MODELS_DIR,
    PROJECT_ROOT,
    SCALERS_DIR,
    WINDOW_SIZES,
)
from src.models.deep_models import load_deep_model
from src.preprocessing import UnifiedScaler, smooth_sensor_signals
from src.regime_clustering import OperatingRegimeClusterer

_DEMO_ART = PROJECT_ROOT / "demo" / "artifacts"
ARTIFACTS_DIR = _DEMO_ART if _DEMO_ART.exists() else (PROJECT_ROOT / "artifacts")
PRED_ROOT = ARTIFACTS_DIR / "test_predictions"

# Map UI/key model names to checkpoint file prefixes saved in experiments/models/
MODEL_SPECS: Dict[str, Dict[str, str]] = {
    "BiLSTM": {"slug": "bilstm", "label": "BiLSTM"},
    "CNN-LSTM": {"slug": "cnn-lstm", "label": "CNN-LSTM"},
    "TemporalTransformer": {"slug": "temporaltransformer", "label": "TemporalTransformer"},
}
TRAINED_ON_ORDER: Tuple[str, ...] = ("ALL", "FD001", "FD002", "FD003", "FD004")
MODEL_ORDER: Tuple[str, ...] = ("BiLSTM", "CNN-LSTM", "TemporalTransformer")


@dataclass
class Bundle:
    key: str
    trained_on: str
    model_name: str
    window: int
    seeds: List[int]
    models: List[torch.nn.Module]
    scaler: UnifiedScaler
    clusterer: Optional[OperatingRegimeClusterer]
    sensor_cols: List[str]
    regime_mode: str
    target_mean: float
    target_std: float
    max_rul: float
    hidden_dim: Optional[int]
    device: torch.device


def _parse_model_key(model_key: str) -> Tuple[str, str]:
    if "_" not in model_key:
        raise ValueError(f"Invalid model_key '{model_key}'. Expected '<TRAINED_ON>_<MODEL>'.")
    trained_on, model_name = model_key.split("_", 1)
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unsupported model '{model_name}' in '{model_key}'.")
    return trained_on, model_name


def _resolve_checkpoint_paths(trained_on: str, model_name: str) -> Tuple[List[int], List[Path]]:
    slug = MODEL_SPECS[model_name]["slug"]
    model_dir = MODELS_DIR / trained_on
    seeds: List[int] = []
    paths: List[Path] = []
    for seed in DEFAULT_ENSEMBLE_SEEDS:
        ckpt = model_dir / f"{slug}_seed{seed}_best.pth"
        if ckpt.exists():
            seeds.append(int(seed))
            paths.append(ckpt)
    return seeds, paths


def list_model_keys() -> List[str]:
    """Discover all available 5-seed (or multi-seed) deep ensemble models, prioritizing ALL_BiLSTM."""
    keys: List[str] = []
    for trained_on in TRAINED_ON_ORDER:
        scaler_path = SCALERS_DIR / trained_on / f"unified_scaler_{trained_on}.joblib"
        if not scaler_path.exists():
            continue
        for model_name in MODEL_ORDER:
            _, paths = _resolve_checkpoint_paths(trained_on, model_name)
            if len(paths) == len(DEFAULT_ENSEMBLE_SEEDS):
                keys.append(f"{trained_on}_{model_name}")
    return keys


def compatible(model_key: str, data_subset: str) -> bool:
    """ALL-trained models run on any subset; single-subset models only run on their matching subset."""
    trained_on, _ = _parse_model_key(model_key)
    return trained_on == "ALL" or trained_on == data_subset.upper()


def display_name(model_key: str) -> str:
    trained_on, name = _parse_model_key(model_key)
    scope = "huấn luyện đa tập (ALL)" if trained_on == "ALL" else f"huấn luyện riêng {trained_on}"
    return f"{name} ensemble 5 seed – {scope}"


def load_bundle(model_key: str, device: Optional[str] = None) -> Bundle:
    """Load ensemble checkpoints, fitted scaler, and optional K-Means clusterer."""
    trained_on, model_name = _parse_model_key(model_key)
    seeds, ckpt_paths = _resolve_checkpoint_paths(trained_on, model_name)
    if not ckpt_paths:
        raise FileNotFoundError(f"No checkpoints found for {model_key} under {MODELS_DIR / trained_on}")

    torch_device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    models = [load_deep_model(p, device=torch_device) for p in ckpt_paths]

    scaler_path = SCALERS_DIR / trained_on / f"unified_scaler_{trained_on}.joblib"
    scaler = UnifiedScaler.load(scaler_path)

    clusterer_path = SCALERS_DIR / trained_on / f"regime_clusterer_{trained_on}.joblib"
    clusterer = OperatingRegimeClusterer.load(clusterer_path) if clusterer_path.exists() else None

    sensor_cols = list(scaler.sensor_cols) if getattr(scaler, "sensor_cols", None) else list(ALL_SENSORS_21)
    regime_mode = "both" if (clusterer is not None and trained_on in ("ALL", "FD004")) else (
        "replace" if clusterer is not None else "off"
    )

    first_meta = getattr(models[0], "metadata", {})
    window = int(first_meta.get("sequence_length", WINDOW_SIZES.get(trained_on, 50)))
    target_mean = float(first_meta.get("y_mean", 0.0))
    target_std = float(first_meta.get("y_std", 1.0))
    model_kwargs = first_meta.get("model_kwargs", {}) or {}
    hidden_dim = model_kwargs.get("hidden_dim")

    return Bundle(
        key=model_key,
        trained_on=trained_on,
        model_name=model_name,
        window=window,
        seeds=seeds,
        models=models,
        scaler=scaler,
        clusterer=clusterer,
        sensor_cols=sensor_cols,
        regime_mode=regime_mode,
        target_mean=target_mean,
        target_std=target_std,
        max_rul=float(MAX_RUL_CLIP),
        hidden_dim=int(hidden_dim) if hidden_dim is not None else None,
        device=torch_device,
    )


def _featurize_dataframe(bundle: Bundle, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Vectorized causal preprocessing on a multi-unit dataframe (one pass)."""
    df_sorted = df.sort_values(["unit_number", "time_cycles"]).reset_index(drop=True)
    sensor_cols = list(bundle.sensor_cols)

    if bundle.clusterer is not None:
        keep_raw = bundle.regime_mode == "both"
        df_sorted = bundle.clusterer.transform(df_sorted, sensor_cols=sensor_cols, keep_raw=keep_raw)
        feature_cols = [f"{c}_rz" for c in sensor_cols] if keep_raw else sensor_cols
    else:
        df_sorted = smooth_sensor_signals(df_sorted, sensor_cols=sensor_cols, alpha=0.3)
        df_sorted = bundle.scaler.transform(df_sorted, sensor_cols=sensor_cols)
        feature_cols = sensor_cols

    return df_sorted, feature_cols


def featurize(bundle: Bundle, unit_df: pd.DataFrame) -> np.ndarray:
    """Apply exact, strictly causal preprocessing matching training pipeline for one engine."""
    df_proc, feature_cols = _featurize_dataframe(bundle, unit_df)
    return np.ascontiguousarray(df_proc[feature_cols].to_numpy(dtype=np.float32))


def make_windows(feats: np.ndarray, window: int, ends: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Create right-padded sliding windows ending at 1-indexed cycle indices `ends`."""
    X = np.zeros((len(ends), window, feats.shape[1]), dtype=np.float32)
    L = np.zeros(len(ends), dtype=np.int64)
    for idx, t in enumerate(ends):
        seg = feats[max(0, t - window) : t]
        X[idx, : len(seg), :] = seg
        L[idx] = len(seg)
    return X, L


@torch.no_grad()
def predict_windows(bundle: Bundle, X: np.ndarray, L: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Run 5-seed inference and return un-standardized, unclipped predictions of shape (n_models, N)."""
    outs: List[np.ndarray] = []
    for net in bundle.models:
        meta = getattr(net, "metadata", {})
        y_mean = float(meta.get("y_mean", bundle.target_mean))
        y_std = float(meta.get("y_std", bundle.target_std))
        chunks: List[np.ndarray] = []
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).to(bundle.device)
            lb = torch.from_numpy(L[i : i + batch_size]).to(bundle.device)
            z = net(xb, lengths=lb).reshape(-1).float().cpu().numpy()
            chunks.append(z)
        z_all = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        outs.append(z_all * y_std + y_mean)
    return np.stack(outs)


def predict_last(bundle: Bundle, unit_df: pd.DataFrame) -> Tuple[float, np.ndarray]:
    """Predict RUL at the last observed cycle of one engine: (ensemble_mean, per_seed_clipped)."""
    feats = featurize(bundle, unit_df)
    X, L = make_windows(feats, bundle.window, [len(feats)])
    preds = predict_windows(bundle, X, L)
    ens_mean = float(np.clip(preds.mean(axis=0)[0], 0.0, bundle.max_rul))
    per_seed = np.clip(preds[:, 0], 0.0, bundle.max_rul)
    return ens_mean, per_seed


def predict_trajectory(bundle: Bundle, unit_df: pd.DataFrame) -> pd.DataFrame:
    """Predict RUL at every cycle 1..T for one engine (replay mode)."""
    df_sorted = unit_df.sort_values("time_cycles").reset_index(drop=True)
    feats = featurize(bundle, df_sorted)
    ends = list(range(1, len(feats) + 1))
    X, L = make_windows(feats, bundle.window, ends)
    preds_raw = predict_windows(bundle, X, L)
    preds_clipped = np.clip(preds_raw, 0.0, bundle.max_rul)
    ens_mean = np.clip(preds_raw.mean(axis=0), 0.0, bundle.max_rul)
    cycles = df_sorted["time_cycles"].to_numpy(dtype=int)
    clusters = (
        bundle.clusterer.predict_cluster(df_sorted)
        if bundle.clusterer is not None
        else np.zeros(len(df_sorted), dtype=int)
    )
    return pd.DataFrame(
        {
            "cycle": cycles,
            "pred": ens_mean,
            "lo": preds_clipped.min(axis=0),
            "hi": preds_clipped.max(axis=0),
            "std": preds_clipped.std(axis=0),
            "regime_cluster": clusters,
        }
    )


def compute_and_save_test_predictions(data_subset: str, model_key: str, bundle: Optional[Bundle] = None) -> pd.DataFrame:
    """Run batch last-cycle inference on all test units of `data_subset` and save CSV."""
    from src.data_loader import load_cmapss_data

    _, test_df, test_rul_df = load_cmapss_data(subset=data_subset)
    bundle = bundle or load_bundle(model_key)
    truth = dict(zip(test_rul_df["unit_number"].astype(int), test_rul_df["RUL"].astype(float)))

    df_proc, feature_cols = _featurize_dataframe(bundle, test_df)
    X_list: List[np.ndarray] = []
    L_list: List[int] = []
    units_meta: List[Tuple[int, int, float]] = []

    for unit, grp in df_proc.groupby("unit_number", sort=True):
        feats = np.ascontiguousarray(grp[feature_cols].to_numpy(dtype=np.float32))
        X_u, L_u = make_windows(feats, bundle.window, [len(feats)])
        X_list.append(X_u[0])
        L_list.append(int(L_u[0]))
        units_meta.append(
            (
                int(unit),
                int(grp["time_cycles"].max()),
                float(min(truth[int(unit)], bundle.max_rul)),
            )
        )

    X_all = np.stack(X_list)
    L_all = np.asarray(L_list, dtype=np.int64)
    P_raw = predict_windows(bundle, X_all, L_all)
    ens_mean = np.clip(P_raw.mean(axis=0), 0.0, bundle.max_rul)
    P_clipped = np.clip(P_raw, 0.0, bundle.max_rul)

    rows = []
    for idx, (unit, cycles_obs, true_rul) in enumerate(units_meta):
        row = {
            "unit_number": unit,
            "cycles_observed": cycles_obs,
            "true_rul": true_rul,
            "pred_ens": float(ens_mean[idx]),
        }
        for s_idx, seed in enumerate(bundle.seeds):
            row[f"pred_s{seed}"] = float(P_clipped[s_idx, idx])
        rows.append(row)

    out_df = pd.DataFrame(rows)
    PRED_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = PRED_ROOT / f"{data_subset.upper()}__{model_key}.csv"
    out_df.to_csv(out_path, index=False)
    return out_df


def load_test_predictions(data_subset: str, model_key: str) -> pd.DataFrame:
    """Load precomputed Test predictions CSV, computing and caching on first access if missing."""
    path = PRED_ROOT / f"{data_subset.upper()}__{model_key}.csv"
    if path.exists():
        return pd.read_csv(path)
    return compute_and_save_test_predictions(data_subset, model_key)
