"""
[ABLATION - Bước 2] Chấm lại checkpoint của 5 mốc benchmark, KHÔNG train gì cả.

Việc script làm:
  1. Nạp 5 checkpoint seed (17, 42, 1337, 2024, 31337) của mô hình thắng ở mỗi tập:
       FD001/FD002/FD003 -> TemporalTransformer, FD004/ALL -> BiLSTM
     từ experiments/models/<TẬP>/ và dữ liệu Test đã cache ở data/processed/<TẬP>/.
  2. Chấm RIÊNG từng seed (RMSE, MAE, R², NASA...) -> dùng cho thí nghiệm "- Ensemble" và để tính σ.
  3. Lấy trung bình 5 seed (ensemble) rồi so với experiments/leaderboard.csv:
       lệch ≤ 0,01 RMSE  => checkpoint còn nguyên, đúng là bản đã tạo benchmark  -> ĐẠT
  4. So best_epoch lưu trong checkpoint với Phụ lục 1 của báo cáo.

Chỉ ĐỌC checkpoint/cache/leaderboard; chỉ GHI một file: experiments/ablation/baseline_seed_metrics.csv

Chạy (từ thư mục gốc repo):
    python scripts/eval_seed_checkpoints.py
    python scripts/eval_seed_checkpoints.py --datasets FD001 FD004 --device cpu
"""

import argparse
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ABLATION_DIR, DEFAULT_ENSEMBLE_SEEDS, LEADERBOARD_PATH, MODELS_DIR, PROCESSED_DATA_DIR  # noqa: E402
from src.models import load_deep_model  # noqa: E402
from src.train import _metrics_row  # noqa: E402

# Mốc của từng tập: (mô hình, best_epoch 5 seed theo Phụ lục 1 của báo cáo)
BASELINES = {
    "FD001": ("TemporalTransformer", [6, 9, 8, 9, 9]),
    "FD002": ("TemporalTransformer", [17, 13, 10, 18, 10]),
    "FD003": ("TemporalTransformer", [11, 6, 6, 9, 10]),
    "FD004": ("BiLSTM", [3, 5, 2, 5, 2]),
    "ALL": ("BiLSTM", [6, 5, 5, 6, 5]),
}
TOLERANCE = 0.01


def predict(model: torch.nn.Module, X: np.ndarray, L: np.ndarray, device: torch.device, batch: int = 256) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i : i + batch]).to(device)
            lb = torch.from_numpy(L[i : i + batch]).to(device)
            out.append(model(xb, lengths=lb).view(-1).cpu().numpy())
    return np.concatenate(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Chấm lại checkpoint 5 seed của 5 mốc benchmark (không train).")
    ap.add_argument("--datasets", nargs="+", default=list(BASELINES.keys()), choices=list(BASELINES.keys()))
    ap.add_argument("--device", default=None, choices=["cuda", "cpu"])
    ap.add_argument("--models_dir", default=str(MODELS_DIR))
    ap.add_argument("--processed_dir", default=str(PROCESSED_DATA_DIR))
    ap.add_argument("--leaderboard", default=str(LEADERBOARD_PATH))
    ap.add_argument("--out", default=str(ABLATION_DIR / "baseline_seed_metrics.csv"))
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    lb = pd.read_csv(args.leaderboard)
    seeds = list(DEFAULT_ENSEMBLE_SEEDS)

    rows, verdicts = [], []
    for ds in args.datasets:
        model_name, expected_epochs = BASELINES[ds]
        print("\n" + "=" * 78)
        print(f" {ds} | {model_name} | device={device}")
        print("=" * 78)

        pdir = Path(args.processed_dir) / ds
        try:
            X = np.load(pdir / "X_test_last.npy").astype(np.float32)
            y = np.load(pdir / "y_test_last.npy").astype(np.float32)
            L = np.load(pdir / "lengths_test_last.npy").astype(np.int64)
        except FileNotFoundError as e:
            print(f"  [THIẾU] Không thấy cache Test: {e}")
            verdicts.append((ds, "THIẾU CACHE", None, None))
            continue
        print(f"  Cache Test: {pdir}  X={X.shape}")

        seed_preds, best_epochs, missing = [], [], []
        for s in seeds:
            ck = Path(args.models_dir) / ds / f"{model_name.lower()}_seed{s}_best.pth"
            if not ck.exists():
                missing.append(ck.name)
                continue
            mtime = datetime.fromtimestamp(ck.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            model = load_deep_model(ck, device=device)
            meta = model.metadata
            y_mean, y_std = float(meta.get("y_mean", 0.0)), float(meta.get("y_std", 1.0))
            raw = predict(model, X, L, device) * y_std + y_mean
            seed_preds.append(raw)                      # giữ bản CHƯA kẹp để tính ensemble đúng như train.py
            pred = np.clip(raw, 0.0, 125.0)             # chấm riêng 1 seed: kẹp [0, 125] như train.py
            best_epochs.append(int(meta.get("best_epoch", -1)))
            m = _metrics_row(y, pred)
            rows.append({
                "dataset": ds, "model": model_name, "seed": str(s), "kind": "seed",
                **m,
                "best_epoch": int(meta.get("best_epoch", -1)),
                "n_params": meta.get("n_params"),
                "model_kwargs": str(meta.get("model_kwargs")),
                "saved_at": meta.get("saved_at"),
                "file_mtime": mtime,
            })
            print(f"  seed {s:>5}: RMSE={m['rmse']:.4f}  best_epoch={meta.get('best_epoch')}  "
                  f"saved_at={meta.get('saved_at')}  file={mtime}")

        if missing:
            print(f"  [THIẾU] Không thấy checkpoint: {missing}")
            verdicts.append((ds, "THIẾU CHECKPOINT", None, None))
            continue

        # Giống hệt train.py: trung bình dự đoán thô của các seed rồi mới kẹp [0, 125] (safety_margin = 0)
        ens = np.clip(np.mean(seed_preds, axis=0), 0.0, 125.0)
        m_ens = _metrics_row(y, ens)
        seed_rmse = [r["rmse"] for r in rows if r["dataset"] == ds and r["kind"] == "seed"]
        sigma = float(np.std(seed_rmse, ddof=1))
        rows.append({
            "dataset": ds, "model": model_name, "seed": "ens5", "kind": "ensemble", **m_ens,
            "best_epoch": str(best_epochs), "seed_rmse_mean": float(np.mean(seed_rmse)), "seed_rmse_sigma": sigma,
        })

        lb_row = lb[(lb["Dataset"] == ds) & (lb["Model"] == f"{model_name}_ens5")]
        lb_rmse = float(lb_row["Test_RMSE"].iloc[0]) if len(lb_row) else float("nan")
        diff = abs(m_ens["rmse"] - lb_rmse)
        ok_rmse = diff <= TOLERANCE
        ok_epoch = best_epochs == expected_epochs
        print(f"  Ensemble RMSE = {m_ens['rmse']:.4f} | leaderboard = {lb_rmse:.4f} | lệch = {diff:.4f} -> {'ĐẠT' if ok_rmse else 'KHÔNG ĐẠT'}")
        print(f"  best_epoch = {best_epochs} | Phụ lục 1 = {expected_epochs} -> {'KHỚP' if ok_epoch else 'KHÁC'}")
        print(f"  RMSE 1 seed: trung bình = {np.mean(seed_rmse):.4f}, σ = {sigma:.4f}  (2σ = {2 * sigma:.4f})")
        verdicts.append((ds, "ĐẠT" if (ok_rmse and ok_epoch) else ("ĐẠT RMSE, KHÁC EPOCH" if ok_rmse else "KHÔNG ĐẠT"), m_ens["rmse"], lb_rmse))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        new_df = pd.DataFrame(rows)
        if out.exists():
            old = pd.read_csv(out)
            new_df = pd.concat([old[~old["dataset"].isin(new_df["dataset"].unique())], new_df], ignore_index=True)
        new_df.to_csv(out, index=False)
        print(f"\nĐã ghi: {out}")

    print("\n" + "=" * 78 + "\n TỔNG KẾT\n" + "=" * 78)
    all_ok = True
    for ds, v, got, ref in verdicts:
        extra = f"(chấm lại {got:.4f} / leaderboard {ref:.4f})" if got is not None else ""
        print(f"  {ds:<6} {v:<22} {extra}")
        all_ok &= v == "ĐẠT"
    print("\n => " + ("TẤT CẢ ĐẠT: có thể chạy bước 3 (run_ablation.ps1)." if all_ok
                      else "CÓ LƯỢT KHÔNG ĐẠT: dừng lại, gửi toàn bộ phần in ra này cho Claude trước khi chạy bước 3."))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
