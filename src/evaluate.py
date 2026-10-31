"""
Standardized Evaluation Module for Remaining Useful Life (RUL) Prediction.
NASA C-MAPSS FD001 Turbofan Degradation Benchmark.

This module provides:
  1. Standard regression metrics: RMSE, MAE, R2, MAPE (with numerical stability guards).
  2. NASA PHM 2008 Asymmetric Scoring Function penalizing late predictions exponentially.
  3. Diagnostic analysis: Early vs Late error distribution, max over/under estimation.
  4. Publication-grade visualization (True vs Predicted RUL, error distribution, parity plots).
  5. Leaderboard logging and JSON reporting utilities.
"""

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def compute_regression_metrics(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list]
) -> Dict[str, float]:
    """
    Compute standard regression performance metrics between ground truth and predicted RUL.

    Includes safety handling for zero ground truth values to avoid division-by-zero in MAPE.

    Parameters:
        y_true: Array-like ground truth RUL values.
        y_pred: Array-like predicted RUL values.

    Returns:
        Dict[str, float] containing:
            - 'rmse': Root Mean Squared Error (cycles)
            - 'mae':  Mean Absolute Error (cycles)
            - 'r2':   Coefficient of Determination R^2
            - 'mape': Mean Absolute Percentage Error (%)
    """
    y_true_arr = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=np.float64).ravel()

    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError(
            f"Dimension mismatch: y_true has {len(y_true_arr)} samples, "
            f"y_pred has {len(y_pred_arr)} samples."
        )

    # Errors d_i = y_pred - y_true
    diff = y_pred_arr - y_true_arr

    # RMSE
    rmse = float(np.sqrt(np.mean(diff ** 2)))

    # MAE
    mae = float(np.mean(np.abs(diff)))

    # R2 Score
    ss_res = np.sum(diff ** 2)
    ss_tot = np.sum((y_true_arr - np.mean(y_true_arr)) ** 2)
    if ss_tot == 0.0:
        r2 = 1.0 if ss_res == 0.0 else 0.0
    else:
        r2 = float(1.0 - (ss_res / ss_tot))

    # MAPE with epsilon guard to prevent division by 0
    eps = 1e-8
    mape = float(np.mean(np.abs(diff) / np.maximum(np.abs(y_true_arr), eps)) * 100.0)

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "mape": round(mape, 4),
    }


def compute_nasa_score(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list]
) -> Tuple[float, Dict[str, Union[float, int]]]:
    r"""
    Calculate the NASA PHM 2008 Asymmetric Scoring Function for RUL prediction.

    In aerospace predictive maintenance, predicting failure late (d_i > 0, overestimating
    remaining life) is catastrophic because unexpected in-flight failure can occur.
    Predicting failure early (d_i < 0, underestimating RUL) only incurs minor economic
    cost of premature maintenance. Hence, late predictions are penalized exponentially harder.

    Error definition:
        d_i = \hat{y}_i - y_i = RUL_pred - RUL_true
        s_i = exp(-d_i / 13) - 1   if d_i < 0  (Early prediction)
        s_i = exp( d_i / 10) - 1   if d_i >= 0 (Late prediction, severe penalty)
        Total Score S = sum(s_i)

    Parameters:
        y_true: Ground truth RUL values (1D array).
        y_pred: Predicted RUL values (1D array).

    Returns:
        total_score (float): Cumulative NASA PHM score S.
        details (Dict): Breakdown of error metrics:
            - 'early_penalty_sum': Cumulative penalty for early predictions
            - 'late_penalty_sum':  Cumulative penalty for late predictions
            - 'early_count':       Number of test engines predicted early (safe)
            - 'late_count':        Number of test engines predicted late (dangerous)
            - 'early_ratio_pct':   Percentage of early predictions (%)
            - 'late_ratio_pct':    Percentage of late predictions (%)
            - 'max_early_error':   Maximum early error magnitude (cycles, positive float)
            - 'max_late_error':    Maximum late error magnitude (cycles, positive float)
            - 'mean_error':        Mean signed error (cycles)
            - 'std_error':         Standard deviation of signed error (cycles)
    """
    y_true_arr = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=np.float64).ravel()

    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError(
            f"Dimension mismatch: y_true has {len(y_true_arr)} samples, "
            f"y_pred has {len(y_pred_arr)} samples."
        )

    # Error: positive indicates late prediction (overestimation)
    d = y_pred_arr - y_true_arr

    # Compute individual scores
    scores = np.empty_like(d)
    early_mask = d < 0
    late_mask = ~early_mask

    scores[early_mask] = np.exp(-d[early_mask] / 13.0) - 1.0
    scores[late_mask] = np.exp(d[late_mask] / 10.0) - 1.0

    total_score = float(np.sum(scores))
    n_total = len(d)

    early_count = int(np.sum(early_mask))
    late_count = int(np.sum(late_mask))

    early_penalty_sum = float(np.sum(scores[early_mask])) if early_count > 0 else 0.0
    late_penalty_sum = float(np.sum(scores[late_mask])) if late_count > 0 else 0.0

    max_early_error = float(np.max(np.abs(d[early_mask]))) if early_count > 0 else 0.0
    max_late_error = float(np.max(d[late_mask])) if late_count > 0 else 0.0

    details: Dict[str, Union[float, int]] = {
        "early_penalty_sum": round(early_penalty_sum, 2),
        "late_penalty_sum": round(late_penalty_sum, 2),
        "early_count": early_count,
        "late_count": late_count,
        "early_ratio_pct": round((early_count / n_total) * 100.0, 2) if n_total > 0 else 0.0,
        "late_ratio_pct": round((late_count / n_total) * 100.0, 2) if n_total > 0 else 0.0,
        "max_early_error": round(max_early_error, 2),
        "max_late_error": round(max_late_error, 2),
        "mean_error": round(float(np.mean(d)), 2),
        "std_error": round(float(np.std(d)), 2),
    }

    return round(total_score, 2), details


def plot_predictions(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
    model_name: str = "Model",
    save_path: Optional[Union[str, Path]] = None,
    dpi: int = 150
) -> plt.Figure:
    """
    Generate a 3-panel publication-grade evaluation figure.
    - Panel 1: True RUL vs Predicted RUL across test engines (sorted by ground truth).
    - Panel 2: Signed Error distribution with asymmetric safe vs dangerous zones.
    - Panel 3: Parity plot (True vs Predicted) with ideal line and +/- 10-cycle bounds.

    Parameters:
        y_true: Ground truth RUL values.
        y_pred: Predicted RUL values.
        model_name: Identifier for plot title and legends.
        save_path: Optional destination file path (e.g. 'experiments/figures/xgboost.png').
        dpi: Image resolution.

    Returns:
        plt.Figure: The generated matplotlib figure object.
    """
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.asarray(y_pred, dtype=np.float64).ravel()
    diff = y_p - y_t
    n_engines = len(y_t)

    # Sort engines by ground truth RUL for readable degradation curve comparison
    sort_idx = np.argsort(y_t)
    y_t_sorted = y_t[sort_idx]
    y_p_sorted = y_p[sort_idx]

    # Metrics for figure annotations
    metrics = compute_regression_metrics(y_t, y_p)
    nasa_score, nasa_details = compute_nasa_score(y_t, y_p)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), constrained_layout=True)
    fig.suptitle(
        f"RUL Prediction Diagnostic Dashboard — {model_name} (NASA C-MAPSS FD001)\n"
        f"Test RMSE: {metrics['rmse']:.2f} cycles | MAE: {metrics['mae']:.2f} | "
        f"R²: {metrics['r2']:.3f} | NASA Score: {nasa_score:.1f}",
        fontsize=13,
        fontweight="bold",
        y=1.03
    )

    # Color palette
    c_true = "#1A365D"     # Deep Navy
    c_pred = "#DD6B20"     # Warm Amber
    c_safe = "#2B6CB0"     # Calming Slate Blue (Early)
    c_danger = "#E53E3E"   # Crimson (Late)
    c_grid = "#E2E8F0"

    # Panel 1: Trajectory Curve (Engine Units Sorted by Ground Truth)
    ax1 = axes[0]
    ax1.plot(range(1, n_engines + 1), y_t_sorted, label="Ground Truth RUL", color=c_true, lw=2.2)
    ax1.scatter(range(1, n_engines + 1), y_p_sorted, label=f"{model_name} Prediction", color=c_pred, s=26, alpha=0.85, zorder=4)
    ax1.fill_between(
        range(1, n_engines + 1),
        y_t_sorted,
        y_p_sorted,
        color=c_pred,
        alpha=0.15,
        label="Residual Gap"
    )
    ax1.set_title("Test Units (Sorted by True RUL)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Engine Unit Index (Sorted)", fontsize=10)
    ax1.set_ylabel("Remaining Useful Life (Cycles)", fontsize=10)
    ax1.legend(loc="upper left", frameon=True, fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Panel 2: Asymmetric Error Distribution
    ax2 = axes[1]
    sns.histplot(
        diff,
        kde=True,
        bins=20,
        ax=ax2,
        color="#4A5568",
        stat="density",
        edgecolor="white",
        alpha=0.6
    )
    ax2.axvline(0, color="#2D3748", linestyle="--", lw=1.5, label="Zero Error (d = 0)")
    # Mark safe vs danger regions
    ylim = ax2.get_ylim()
    ax2.axvspan(min(diff.min() - 2, -5), 0, color=c_safe, alpha=0.12, label=f"Early (Safe: {nasa_details['early_count']})")
    ax2.axvspan(0, max(diff.max() + 2, 5), color=c_danger, alpha=0.12, label=f"Late (Dangerous: {nasa_details['late_count']})")
    ax2.set_title(r"Prediction Error ($d_i = \hat{y} - y$)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Error in Cycles ($d_i$)", fontsize=10)
    ax2.set_ylabel("Density", fontsize=10)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.5)

    # Panel 3: Parity Plot (True vs Predicted)
    ax3 = axes[2]
    max_val = max(float(y_t.max()), float(y_p.max())) + 10
    ax3.plot([0, max_val], [0, max_val], color="#2D3748", linestyle="--", lw=1.5, label="Ideal Line (y = x)")
    ax3.fill_between(
        [0, max_val],
        [0, max_val - 10],
        [10, max_val + 10],
        color="#718096",
        alpha=0.15,
        label="±10 Cycles Margin"
    )
    # Scatter colored by error sign
    scatter_colors = np.where(diff >= 0, c_danger, c_safe)
    ax3.scatter(y_t, y_p, c=scatter_colors, s=32, alpha=0.75, edgecolors="none")
    ax3.set_xlim(0, max_val)
    ax3.set_ylim(0, max_val)
    ax3.set_title("Parity Plot (Ground Truth vs Prediction)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Ground Truth RUL (Cycles)", fontsize=10)
    ax3.set_ylabel("Predicted RUL (Cycles)", fontsize=10)
    ax3.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax3.grid(True, linestyle="--", alpha=0.5)

    if save_path:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=dpi, bbox_inches="tight")
        print(f"[Plot Saved] Diagnostic figure saved to: {out_p.resolve()}")

    return fig


def evaluate_and_report(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
    model_name: str = "Model",
    output_dir: Optional[Union[str, Path]] = None,
    make_plots: bool = True,
    clip_target_max: Optional[float] = 125.0
) -> Dict[str, Any]:
    """
    Consolidate all evaluation metrics, print an ANSI formatted summary table,
    save JSON metrics and plot evaluation diagnostics.

    Parameters:
        y_true: Ground truth RUL values.
        y_pred: Predicted RUL values.
        model_name: Name of the evaluated model.
        output_dir: Optional directory to store report artifacts (e.g. 'experiments/').
        make_plots: Whether to generate and save evaluation diagnostic plots.
        clip_target_max: Maximum ceiling to clip ground truth (default: 125.0 to align
                         with training piecewise linear ceiling). Set None for raw.

    Returns:
        Dict[str, Any] containing combined metrics, NASA breakdown, and artifact paths.
    """
    y_true_arr = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=np.float64).ravel()

    # Align evaluation ceiling with piecewise training ceiling (default: 125.0)
    if clip_target_max is not None and clip_target_max > 0:
        y_true_eval = np.clip(y_true_arr, 0.0, float(clip_target_max))
    else:
        y_true_eval = y_true_arr

    reg_metrics = compute_regression_metrics(y_true_eval, y_pred_arr)
    nasa_score, nasa_details = compute_nasa_score(y_true_eval, y_pred_arr)

    combined_report: Dict[str, Any] = {
        "model_name": model_name,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_samples": int(len(y_true_arr)),
        "clip_target_max": clip_target_max,
        "metrics": reg_metrics,
        "nasa_score": nasa_score,
        "nasa_details": nasa_details,
    }

    # Pretty ANSI Print Table
    sep = "=" * 68
    sub_sep = "-" * 68
    print(f"\n{sep}")
    print(f"       PREDICTIVE MAINTENANCE RUL EVALUATION REPORT: {model_name}")
    print(sep)
    print(f" Sample Count: {len(y_true_arr)} engines | Evaluated: {combined_report['timestamp']}")
    print(sub_sep)
    print(f"  [Standard Regression Metrics]")
    print(f"    - Root Mean Squared Error (RMSE) : {reg_metrics['rmse']:>8.2f} cycles")
    print(f"    - Mean Absolute Error (MAE)      : {reg_metrics['mae']:>8.2f} cycles")
    print(f"    - Coefficient of Determ. (R²)    : {reg_metrics['r2']:>8.4f}")
    print(f"    - Mean Abs. Percentage Err (MAPE): {reg_metrics['mape']:>8.2f} %")
    print(sub_sep)
    print(f"  [NASA PHM Asymmetric Scoring Function]")
    print(f"    - Total NASA PHM Score (S)       : {nasa_score:>8.2f}")
    print(f"    - Early Predictions (Safe)       : {nasa_details['early_count']:>4d} ({nasa_details['early_ratio_pct']:>5.1f}%) | Penalty: {nasa_details['early_penalty_sum']:>8.1f}")
    print(f"    - Late Predictions  (Dangerous)  : {nasa_details['late_count']:>4d} ({nasa_details['late_ratio_pct']:>5.1f}%) | Penalty: {nasa_details['late_penalty_sum']:>8.1f}")
    print(f"    - Max Early Error (Cycles)       : {nasa_details['max_early_error']:>8.2f}")
    print(f"    - Max Late Error  (Cycles)       : {nasa_details['max_late_error']:>8.2f}")
    print(f"    - Mean Error / Std Error         : {nasa_details['mean_error']:>6.2f} ± {nasa_details['std_error']:<5.2f} cycles")
    print(f"{sep}\n")

    if output_dir:
        out_path = Path(output_dir)
        metrics_dir = out_path / "models" if (out_path / "models").exists() or "experiments" in str(out_path) else out_path
        metrics_dir.mkdir(parents=True, exist_ok=True)

        json_file = metrics_dir / f"{model_name.lower().replace(' ', '_')}_metrics.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(combined_report, f, indent=2)
        combined_report["json_path"] = str(json_file)
        print(f"[Metrics Saved] {json_file}")

        if make_plots:
            figures_dir = out_path / "figures"
            figures_dir.mkdir(parents=True, exist_ok=True)
            plot_file = figures_dir / f"{model_name.lower().replace(' ', '_')}_eval_plot.png"
            fig = plot_predictions(y_true_eval, y_pred_arr, model_name=model_name, save_path=plot_file)
            plt.close(fig)
            combined_report["plot_path"] = str(plot_file)

    return combined_report


def log_to_leaderboard(
    leaderboard_path: Union[str, Path],
    model_name: str,
    metrics: Dict[str, Any]
) -> pd.DataFrame:
    """
    Log or update model performance record in a persistent CSV leaderboard.

    Parameters:
        leaderboard_path: Path to 'experiments/leaderboard.csv'.
        model_name: Name of model to record.
        metrics: Dictionary returned by evaluate_and_report or containing 'metrics' and 'nasa_score'.

    Returns:
        pd.DataFrame: Updated leaderboard table sorted by RMSE ascending.
    """
    lb_p = Path(leaderboard_path)
    lb_p.parent.mkdir(parents=True, exist_ok=True)

    reg = metrics.get("metrics", metrics)
    nasa_score = metrics.get("nasa_score", 0.0)
    details = metrics.get("nasa_details", {})

    record = {
        "Model": model_name,
        "Test_RMSE": float(reg.get("rmse", 0.0)),
        "Test_MAE": float(reg.get("mae", 0.0)),
        "Test_R2": float(reg.get("r2", 0.0)),
        "Test_MAPE": float(reg.get("mape", 0.0)),
        "NASA_Score": float(nasa_score),
        "Early_Ratio(%)": float(details.get("early_ratio_pct", 0.0)),
        "Late_Ratio(%)": float(details.get("late_ratio_pct", 0.0)),
        "Max_Late_Error": float(details.get("max_late_error", 0.0)),
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if lb_p.exists():
        df_lb = pd.read_csv(lb_p)
        # Update existing model row or append new
        if model_name in df_lb["Model"].values:
            df_lb.loc[df_lb["Model"] == model_name, list(record.keys())] = list(record.values())
        else:
            df_lb = pd.concat([df_lb, pd.DataFrame([record])], ignore_index=True)
    else:
        df_lb = pd.DataFrame([record])

    # Sort leaderboard by Test_RMSE ascending
    df_lb = df_lb.sort_values(by="Test_RMSE", ascending=True).reset_index(drop=True)
    df_lb.to_csv(lb_p, index=False)
    print(f"[Leaderboard Updated] {lb_p.resolve()}")
    return df_lb


if __name__ == "__main__":
    print("Executing self-test for src.evaluate...")
    # Synthetic ground truth & simulated predictions
    np.random.seed(42)
    y_test_mock = np.random.uniform(10, 130, size=100)
    # Model predictions with realistic noise
    noise = np.random.normal(loc=-2, scale=12, size=100)
    y_pred_mock = np.clip(y_test_mock + noise, 0, 125)

    report = evaluate_and_report(
        y_true=y_test_mock,
        y_pred=y_pred_mock,
        model_name="SelfTest_Baseline",
        output_dir=Path(__file__).resolve().parent.parent / "experiments",
        make_plots=True
    )

    lb = log_to_leaderboard(
        leaderboard_path=Path(__file__).resolve().parent.parent / "experiments" / "leaderboard.csv",
        model_name="SelfTest_Baseline",
        metrics=report
    )
    print("\nCurrent Leaderboard Preview:")
    print(lb.to_string())
    print("\nSelf-test src.evaluate completed successfully.")
