"""
[ABLATION - Bước 5] Tổng hợp kết quả ablation thành bảng + biểu đồ.

Đọc:
  - experiments/leaderboard.csv                       (mốc chính thức: RMSE ensemble của benchmark)
  - experiments/ablation/baseline_seed_metrics.csv    (bước 2: RMSE từng seed của mốc -> σ, so ghép cặp)
  - experiments/ablation/ablation_results.csv         (bước 3: kết quả từng lượt ablation, từng seed + ensemble)
Ghi vào experiments/ablation/summary/:
  - table_detail.csv      Bảng 1: chi tiết từng tập
  - table_delta.csv       Bảng 2: ΔRMSE tổng hợp
  - ABLATION_RESULTS.md   cả hai bảng dạng Markdown, kèm kết luận theo quy tắc 2σ
  - delta_rmse.png        biểu đồ ΔRMSE kèm dải ±2σ

Quy tắc kết luận (khai báo TRƯỚC khi chạy, mục 5.2 của kế hoạch):
  ΔRMSE = RMSE(thí nghiệm, ensemble 5 seed) − RMSE(mốc, ensemble 5 seed)
  σ     = độ lệch chuẩn (ddof=1) RMSE của 5 seed riêng lẻ của mốc
  Δ > 2σ: có tác dụng rõ | −2σ ≤ Δ ≤ 2σ: chưa đủ bằng chứng | Δ < −2σ: bỏ đi lại tốt hơn

Chạy: python scripts/summarize_ablation.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ABLATION_DIR, ABLATION_RESULTS_PATH, LEADERBOARD_PATH  # noqa: E402

DATASETS = ["FD001", "FD002", "FD003", "FD004", "ALL"]
BASE_MODEL = {"FD001": "TemporalTransformer", "FD002": "TemporalTransformer", "FD003": "TemporalTransformer",
              "FD004": "BiLSTM", "ALL": "BiLSTM"}
SHORT = {"TemporalTransformer": "Tr", "BiLSTM": "Bi"}
# Thứ tự cố định của các thí nghiệm (màu đi theo thí nghiệm, không theo thứ hạng)
EXPS = [
    ("no_regime", "− Regime (K-Means + Regime Z)"),
    ("no_ema", "− EMA"),
    ("w15", "− W (50 → 15)"),
    ("no_target_z", "− Target Z-Score"),
    ("no_ensemble", "− Ensemble (1 seed)"),
]
EXP_LABEL = dict(EXPS)
# Bảng màu tham chiếu (5 ô đầu, đã kiểm định trên nền trắng) - gán theo thứ tự cố định
COLORS = {"no_regime": "#257de0", "no_ema": "#f47230", "w15": "#00b894", "no_target_z": "#f2a600", "no_ensemble": "#ee7fac"}
METRIC_COLS = ["rmse", "mae", "r2", "nasa_score", "late_pct", "max_late_error"]


def verdict(delta: float, sigma: float) -> str:
    if not np.isfinite(sigma):
        return "chưa có σ (chạy bước 2)"
    if delta > 2 * sigma:
        return "có tác dụng rõ"
    if delta < -2 * sigma:
        return "bỏ đi lại tốt hơn"
    return "chưa đủ bằng chứng"


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    if isinstance(x, (int, np.integer)):
        return str(x)
    return f"{x:.{nd}f}".replace(".", ",")


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> int:
    out_dir = ABLATION_DIR / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    lb = pd.read_csv(LEADERBOARD_PATH)
    base_path = ABLATION_DIR / "baseline_seed_metrics.csv"
    base = pd.read_csv(base_path) if base_path.exists() else pd.DataFrame()
    res = pd.read_csv(ABLATION_RESULTS_PATH) if ABLATION_RESULTS_PATH.exists() else pd.DataFrame()
    if base.empty:
        print(f"[Cảnh báo] Chưa có {base_path} (bước 2) -> không tính được σ và so ghép cặp.")
    if res.empty:
        print(f"[Cảnh báo] Chưa có {ABLATION_RESULTS_PATH} (bước 3).")

    detail_rows, delta_rows, chart = [], [], {}
    md_parts = ["# Kết quả Ablation Study\n",
                "Mốc = benchmark chính thức (`experiments/leaderboard.csv`). "
                "ΔRMSE = RMSE(thí nghiệm) − RMSE(mốc), cả hai đều là ensemble 5 seed. "
                "σ = độ lệch chuẩn RMSE của 5 seed riêng lẻ của mốc. "
                "Quy tắc: Δ > 2σ → có tác dụng rõ; |Δ| ≤ 2σ → chưa đủ bằng chứng; Δ < −2σ → bỏ đi lại tốt hơn.\n"]

    for ds in DATASETS:
        model = BASE_MODEL[ds]
        lbr = lb[(lb["Dataset"] == ds) & (lb["Model"] == f"{model}_ens5")]
        if lbr.empty:
            continue
        lbr = lbr.iloc[0]
        base_metrics = {"rmse": float(lbr["Test_RMSE"]), "mae": float(lbr["Test_MAE"]), "r2": float(lbr["Test_R2"]),
                        "nasa_score": float(lbr["NASA_Score"]), "late_pct": float(lbr["Late_Ratio(%)"]),
                        "max_late_error": float(lbr["Max_Late_Error"])}
        b_seed = base[(base["dataset"] == ds) & (base["kind"] == "seed")] if not base.empty else pd.DataFrame()
        b_seed_rmse = dict(zip(b_seed["seed"].astype(str), b_seed["rmse"])) if not b_seed.empty else {}
        sigma = float(np.std(list(b_seed_rmse.values()), ddof=1)) if len(b_seed_rmse) >= 2 else float("nan")
        chart[ds] = {"sigma": sigma, "delta": {}}

        table = [{"Thí nghiệm": "Mốc (benchmark)", "RMSE": fmt(base_metrics["rmse"], 4), "ΔRMSE": "—",
                  "Seed thua / 5": "—", "Kết luận": "—", "MAE": fmt(base_metrics["mae"]),
                  "R²": fmt(base_metrics["r2"], 4), "NASA": fmt(base_metrics["nasa_score"]),
                  "Late %": fmt(base_metrics["late_pct"]), "Max Late": fmt(base_metrics["max_late_error"])}]
        detail_rows.append({"dataset": ds, "model": model, "experiment": "baseline", **base_metrics,
                            "delta_rmse": 0.0, "sigma": sigma})

        # Lượt chạy lại bản đầy đủ (nếu có -IncludeRepro): chỉ để kiểm tra tái lập, không phải thí nghiệm
        tags = ["repro"] + [t for t, _ in EXPS if t != "no_ensemble"]
        for tag in tags:
            sub = res[(res["tag"] == tag) & (res["dataset"] == ds)] if not res.empty else pd.DataFrame()
            if sub.empty:
                continue
            ens = sub[sub["kind"] == "ensemble"].iloc[0]
            seeds = sub[sub["kind"] == "seed"]
            delta = float(ens["rmse"]) - base_metrics["rmse"]
            lost = None
            if b_seed_rmse:
                pairs = [(float(r["rmse"]), b_seed_rmse.get(str(r["seed"]))) for _, r in seeds.iterrows()]
                pairs = [(a, b) for a, b in pairs if b is not None]
                lost = f"{sum(a > b for a, b in pairs)}/{len(pairs)}"
            name = "Chạy lại bản đầy đủ (kiểm tra tái lập)" if tag == "repro" else EXP_LABEL[tag]
            v = "—" if tag == "repro" else verdict(delta, sigma)
            table.append({"Thí nghiệm": name, "RMSE": fmt(float(ens["rmse"]), 4), "ΔRMSE": fmt(delta, 4),
                          "Seed thua / 5": lost or "—", "Kết luận": v, "MAE": fmt(float(ens["mae"])),
                          "R²": fmt(float(ens["r2"]), 4), "NASA": fmt(float(ens["nasa_score"])),
                          "Late %": fmt(float(ens["late_pct"])), "Max Late": fmt(float(ens["max_late_error"]))})
            detail_rows.append({"dataset": ds, "model": model, "experiment": tag,
                                **{c: float(ens[c]) for c in METRIC_COLS}, "delta_rmse": delta, "sigma": sigma,
                                "seeds_lost": lost, "verdict": v, "best_epoch": ens.get("best_epoch")})
            if tag != "repro":
                chart[ds]["delta"][tag] = delta

        # − Ensemble: trung bình RMSE 1 seed của mốc so với RMSE ensemble của mốc
        if b_seed_rmse:
            vals = np.array(list(b_seed_rmse.values()))
            delta = float(vals.mean()) - base_metrics["rmse"]
            lost = f"{int((vals > base_metrics['rmse']).sum())}/{len(vals)}"
            v = verdict(delta, sigma)
            sm = b_seed[["mae", "r2", "nasa_score", "late_pct", "max_late_error"]].mean()
            table.append({"Thí nghiệm": EXP_LABEL["no_ensemble"],
                          "RMSE": f"{fmt(vals.mean(), 4)} ± {fmt(sigma, 4)}", "ΔRMSE": fmt(delta, 4),
                          "Seed thua / 5": lost, "Kết luận": v, "MAE": fmt(sm["mae"]), "R²": fmt(sm["r2"], 4),
                          "NASA": fmt(sm["nasa_score"]), "Late %": fmt(sm["late_pct"]),
                          "Max Late": fmt(sm["max_late_error"])})
            detail_rows.append({"dataset": ds, "model": model, "experiment": "no_ensemble", "rmse": float(vals.mean()),
                                "delta_rmse": delta, "sigma": sigma, "seeds_lost": lost, "verdict": v})
            chart[ds]["delta"]["no_ensemble"] = delta

        md_parts.append(f"\n## {ds} ({model}) — σ = {fmt(sigma, 4)}, 2σ = {fmt(2 * sigma, 4)}\n")
        md_parts.append(md_table(pd.DataFrame(table)))

    # Bảng 2
    for tag, label in EXPS:
        row = {"Thành phần bị tắt": label}
        for ds in DATASETS:
            col = f"{ds} ({SHORT[BASE_MODEL[ds]]})"
            d = chart.get(ds, {}).get("delta", {}).get(tag)
            if d is None:
                row[col] = "—"
            else:
                row[col] = f"{'+' if d >= 0 else ''}{fmt(d)} ({verdict(d, chart[ds]['sigma'])})"
        delta_rows.append(row)
    delta_df = pd.DataFrame(delta_rows)
    md_parts.append("\n## Bảng tổng hợp ΔRMSE (dương = bỏ thành phần làm RMSE tăng, tức thành phần có ích)\n")
    md_parts.append(md_table(delta_df))
    md_parts.append("\n\n![ΔRMSE](delta_rmse.png)\n")

    pd.DataFrame(detail_rows).to_csv(out_dir / "table_detail.csv", index=False)
    delta_df.to_csv(out_dir / "table_delta.csv", index=False)
    (out_dir / "ABLATION_RESULTS.md").write_text("\n".join(md_parts), encoding="utf-8")

    _plot(chart, out_dir / "delta_rmse.png")
    print("\n".join(md_parts))
    print(f"\nĐã ghi: {out_dir}")
    return 0


def _plot(chart: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ds_list = [d for d in DATASETS if d in chart and chart[d]["delta"]]
    if not ds_list:
        print("[Biểu đồ] Chưa có dữ liệu để vẽ.")
        return
    ink, ink2, grid = "#191919", "#666666", "#e5e5e5"
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=160)
    group_w = 0.84
    used = set()
    for gi, ds in enumerate(ds_list):
        sigma = chart[ds]["sigma"]
        present = [t for t, _ in EXPS if t in chart[ds]["delta"]]  # thứ tự cố định, căn giữa trong nhóm
        bar_w = min(group_w / max(len(present), 1), 0.2)
        span = bar_w * len(present)
        x0 = gi - span / 2
        if np.isfinite(sigma):
            ax.fill_between([gi - group_w / 2, gi + group_w / 2], -2 * sigma, 2 * sigma, color="#efefef", zorder=0, lw=0)
        for si, tag in enumerate(present):
            d = chart[ds]["delta"][tag]
            x = x0 + (si + 0.5) * bar_w
            ax.bar(x, d, width=bar_w - 0.02, color=COLORS[tag], edgecolor="white", linewidth=1, zorder=2)
            used.add(tag)
            ax.text(x, d, f"{d:+.2f}".replace(".", ","), ha="center", va="bottom" if d >= 0 else "top",
                    fontsize=7, color=ink2)
    ax.axhline(0, color=ink2, lw=1, zorder=1)
    ax.set_xticks(range(len(ds_list)))
    ax.set_xticklabels([f"{d}\n({BASE_MODEL[d]})" for d in ds_list], color=ink, fontsize=9)
    ax.set_ylabel("ΔRMSE so với mốc (chu kỳ)", color=ink, fontsize=10)
    ax.set_title("Ablation: RMSE tăng bao nhiêu khi bỏ từng thành phần (dải xám = ±2σ giữa các seed)",
                 color=ink, fontsize=11, loc="left")
    ax.grid(axis="y", color=grid, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(grid)
    ax.tick_params(colors=ink2)
    handles = [Patch(facecolor=COLORS[t], label=EXP_LABEL[t]) for t, _ in EXPS if t in used]
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=len(handles), loc="upper center",
              bbox_to_anchor=(0.5, -0.16), labelcolor=ink)
    ax.margins(y=0.12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"[Biểu đồ] {path}")


if __name__ == "__main__":
    sys.exit(main())
