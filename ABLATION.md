# Hướng dẫn chạy Ablation Study trên máy train

> Nhánh `ablation`. Dành cho **máy đã chạy 25 lượt benchmark** (có sẵn môi trường Python, GPU, `data/` và `experiments/models/`).
> Cấu hình huấn luyện lấy **nguyên văn từ Phụ lục 2** của báo cáo. Mỗi lượt chỉ thêm **đúng một cờ "bỏ bớt"**.

---

## 0. Đã thay đổi gì trong code

Mọi thay đổi **mặc định tắt**: chạy lệnh benchmark cũ (không có cờ mới) thì code chạy **y hệt** bản đã tạo benchmark.

| File | Thay đổi |
|---|---|
| `src/train.py` | Thêm cờ `--no_regime_clustering`, `--no_ema`, `--ablation_tag`. Chấm thêm **RMSE từng seed**. Có `--ablation_tag` thì ghi vào `experiments/ablation/<tag>/`, **không ghi `leaderboard.csv`**. Dùng cờ bỏ bớt mà thiếu tag thì **báo lỗi và dừng**. Sửa lỗi `--help` bị hỏng do ký tự `%` |
| `src/features.py`, `src/preprocessing.py` | Nhận các tham số tắt Regime/EMA và thư mục cache riêng |
| `src/evaluate.py` | Cho phép chọn thư mục lưu biểu đồ |
| `src/config.py` | Thêm đường dẫn `data/ablation/`, `experiments/ablation/` |
| `scripts/eval_seed_checkpoints.py` | **Bước 2**: chấm lại checkpoint benchmark, không train |
| `scripts/run_ablation.ps1` | **Bước 3**: chạy 15 lượt ablation |
| `scripts/summarize_ablation.py` | Tổng hợp bảng và biểu đồ |

---

## 1. Chuẩn bị (khoảng 5 phút)

Giả sử thư mục benchmark cũ trên máy train là `D:\RUL-Prediction-4-aSystem` (đổi theo đường dẫn thật). **Không sửa gì trong thư mục này.**

```powershell
# 1. Sao lưu phòng hờ (chỉ cần làm 1 lần)
Copy-Item -Recurse D:\RUL-Prediction-4-aSystem\experiments D:\backup_benchmark_experiments

# 2. Lấy code ablation vào THƯ MỤC MỚI, tách hẳn khỏi thư mục benchmark
git clone -b ablation https://github.com/Pphonng/RUL-Prediction-4-aSystem.git D:\RUL-ablation
cd D:\RUL-ablation

# 3. Chép dữ liệu gốc C-MAPSS (12 file .txt) sang thư mục mới
New-Item -ItemType Directory -Force data\raw | Out-Null
Copy-Item D:\RUL-Prediction-4-aSystem\data\raw\*.txt data\raw\

# 4. Kích hoạt môi trường Python cũ (đường dẫn venv/conda đã dùng khi chạy benchmark), ví dụ:
D:\RUL-Prediction-4-aSystem\.venv\Scripts\Activate.ps1

# 5. Kiểm tra cờ mới đã có
python -m src.train --view_args cli
```

Vì chạy ở **thư mục mới**, mọi cache/checkpoint/kết quả ablation đều nằm trong `D:\RUL-ablation`. Thư mục benchmark chỉ được **đọc** ở bước 2.

---

## 2. Chấm lại checkpoint benchmark (vài phút, không train)

```powershell
python scripts\eval_seed_checkpoints.py `
    --models_dir    D:\RUL-Prediction-4-aSystem\experiments\models `
    --processed_dir D:\RUL-Prediction-4-aSystem\data\processed
```

Script nạp 5 checkpoint seed của mô hình thắng ở mỗi tập, chấm **từng seed** rồi lấy trung bình, so với leaderboard:

| Tập | Mô hình | RMSE leaderboard phải khớp | best_epoch phải khớp (Phụ lục 1) |
|---|---|---|---|
| FD001 | TemporalTransformer | 13,2774 | [6, 9, 8, 9, 9] |
| FD002 | TemporalTransformer | 12,5461 | [17, 13, 10, 18, 10] |
| FD003 | TemporalTransformer | 12,2235 | [11, 6, 6, 9, 10] |
| FD004 | BiLSTM | 13,0513 | [3, 5, 2, 5, 2] |
| ALL | BiLSTM | 12,4624 | [6, 5, 5, 6, 5] |

- Dòng cuối in **"TẤT CẢ ĐẠT"** → sang bước 3.
- Có tập **không đạt** hoặc **thiếu** → **dừng**, chụp/chép toàn bộ phần in ra gửi Claude.

Kết quả ghi vào `experiments\ablation\baseline_seed_metrics.csv` (RMSE từng seed của mốc, dùng để tính σ).

---

## 3. Chạy 15 lượt ablation (khoảng 2 giờ, GPU)

### Cách A: chạy tự động cả 15 lượt (khuyên dùng)

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass   # nếu PowerShell chặn script
.\scripts\run_ablation.ps1 -DryRun     # xem trước 15 lệnh sẽ chạy
.\scripts\run_ablation.ps1             # chạy thật
```

- Script **giữ máy không ngủ** khi đang chạy. Vẫn nên cắm sạc.
- Bị ngắt giữa chừng: chạy lại đúng lệnh trên, các lượt **đã xong sẽ tự bỏ qua**.
- Chạy riêng một lượt: `.\scripts\run_ablation.ps1 -Only FD001:no_ema`
- Log từng lượt: `experiments\ablation\logs\`
- Chạy xong, script tự gọi `summarize_ablation.py` để tổng hợp.

Tùy chọn `-IncludeRepro`: chạy thêm 5 lượt **bản đầy đủ** để kiểm tra tái lập trên cùng máy (thêm khoảng 54 phút). Không bắt buộc.

### Cách B: tự gõ từng lệnh CLI

Mỗi lệnh dưới đây = **lệnh benchmark trong Phụ lục 2** + **đúng 1 cờ bỏ bớt** (in đậm trong bảng) + `--ablation_tag`.

| # | Tập | Thí nghiệm | Cờ thêm vào |
|---|---|---|---|
| 1–3 | FD001 | −EMA, −W, −Target Z | **`--no_ema`** / **`--sequence_length 15`** / **`--no_normalize_target`** |
| 4–6 | FD003 | −EMA, −W, −Target Z | như trên |
| 7–9 | FD002 | −Regime, −W, −Target Z | **`--no_regime_clustering`** / **`--sequence_length 15`** / **`--no_normalize_target`** |
| 10–12 | FD004 | −Regime, −W, −Target Z | như trên |
| 13–15 | ALL | −Regime, −W, −Target Z | như trên |

```powershell
# ---------- FD001: TemporalTransformer ----------
python -m src.train --dataset FD001 --model TemporalTransformer --d_model 64 --nhead 8 --num_layers 1 --dim_feedforward 64 --dropout 0.0 --batch_size 128 --lr 0.00012 --warmup_steps 200 --weight_decay 0.0001 --epochs 60 --patience 12 --seeds 17,42,1337,2024,31337 --no_ema --ablation_tag no_ema
python -m src.train --dataset FD001 --model TemporalTransformer --d_model 64 --nhead 8 --num_layers 1 --dim_feedforward 64 --dropout 0.0 --batch_size 128 --lr 0.00012 --warmup_steps 200 --weight_decay 0.0001 --epochs 60 --patience 12 --seeds 17,42,1337,2024,31337 --sequence_length 15 --ablation_tag w15
python -m src.train --dataset FD001 --model TemporalTransformer --d_model 64 --nhead 8 --num_layers 1 --dim_feedforward 64 --dropout 0.0 --batch_size 128 --lr 0.00012 --warmup_steps 200 --weight_decay 0.0001 --epochs 60 --patience 12 --seeds 17,42,1337,2024,31337 --no_normalize_target --ablation_tag no_target_z

# ---------- FD003: TemporalTransformer ----------
python -m src.train --dataset FD003 --model TemporalTransformer --d_model 64 --nhead 8 --num_layers 1 --dim_feedforward 64 --dropout 0.0 --batch_size 128 --lr 0.00012 --warmup_steps 200 --weight_decay 0.0001 --epochs 60 --patience 12 --seeds 17,42,1337,2024,31337 --no_ema --ablation_tag no_ema
python -m src.train --dataset FD003 --model TemporalTransformer --d_model 64 --nhead 8 --num_layers 1 --dim_feedforward 64 --dropout 0.0 --batch_size 128 --lr 0.00012 --warmup_steps 200 --weight_decay 0.0001 --epochs 60 --patience 12 --seeds 17,42,1337,2024,31337 --sequence_length 15 --ablation_tag w15
python -m src.train --dataset FD003 --model TemporalTransformer --d_model 64 --nhead 8 --num_layers 1 --dim_feedforward 64 --dropout 0.0 --batch_size 128 --lr 0.00012 --warmup_steps 200 --weight_decay 0.0001 --epochs 60 --patience 12 --seeds 17,42,1337,2024,31337 --no_normalize_target --ablation_tag no_target_z

# ---------- FD002: TemporalTransformer ----------
python -m src.train --dataset FD002 --model TemporalTransformer --d_model 32 --nhead 8 --num_layers 2 --dim_feedforward 128 --dropout 0.2 --batch_size 128 --lr 0.00012 --warmup_steps 200 --weight_decay 0.0001 --epochs 60 --patience 12 --seeds 17,42,1337,2024,31337 --no_regime_clustering --ablation_tag no_regime
python -m src.train --dataset FD002 --model TemporalTransformer --d_model 32 --nhead 8 --num_layers 2 --dim_feedforward 128 --dropout 0.2 --batch_size 128 --lr 0.00012 --warmup_steps 200 --weight_decay 0.0001 --epochs 60 --patience 12 --seeds 17,42,1337,2024,31337 --sequence_length 15 --ablation_tag w15
python -m src.train --dataset FD002 --model TemporalTransformer --d_model 32 --nhead 8 --num_layers 2 --dim_feedforward 128 --dropout 0.2 --batch_size 128 --lr 0.00012 --warmup_steps 200 --weight_decay 0.0001 --epochs 60 --patience 12 --seeds 17,42,1337,2024,31337 --no_normalize_target --ablation_tag no_target_z

# ---------- FD004: BiLSTM ----------
python -m src.train --dataset FD004 --model BiLSTM --hidden_dim 96 --num_layers 2 --dropout 0.0 --batch_size 256 --lr 0.0005 --warmup_steps 0 --weight_decay 0.0001 --epochs 60 --patience 12 --seeds 17,42,1337,2024,31337 --no_regime_clustering --ablation_tag no_regime
python -m src.train --dataset FD004 --model BiLSTM --hidden_dim 96 --num_layers 2 --dropout 0.0 --batch_size 256 --lr 0.0005 --warmup_steps 0 --weight_decay 0.0001 --epochs 60 --patience 12 --seeds 17,42,1337,2024,31337 --sequence_length 15 --ablation_tag w15
python -m src.train --dataset FD004 --model BiLSTM --hidden_dim 96 --num_layers 2 --dropout 0.0 --batch_size 256 --lr 0.0005 --warmup_steps 0 --weight_decay 0.0001 --epochs 60 --patience 12 --seeds 17,42,1337,2024,31337 --no_normalize_target --ablation_tag no_target_z

# ---------- ALL: BiLSTM ----------
python -m src.train --dataset ALL --model BiLSTM --hidden_dim 96 --num_layers 2 --dropout 0.2 --batch_size 256 --lr 0.0005 --warmup_steps 0 --weight_decay 0.0001 --epochs 60 --patience 12 --seeds 17,42,1337,2024,31337 --no_regime_clustering --ablation_tag no_regime
python -m src.train --dataset ALL --model BiLSTM --hidden_dim 96 --num_layers 2 --dropout 0.2 --batch_size 256 --lr 0.0005 --warmup_steps 0 --weight_decay 0.0001 --epochs 60 --patience 12 --seeds 17,42,1337,2024,31337 --sequence_length 15 --ablation_tag w15
python -m src.train --dataset ALL --model BiLSTM --hidden_dim 96 --num_layers 2 --dropout 0.2 --batch_size 256 --lr 0.0005 --warmup_steps 0 --weight_decay 0.0001 --epochs 60 --patience 12 --seeds 17,42,1337,2024,31337 --no_normalize_target --ablation_tag no_target_z

# ---------- Tổng hợp ----------
python scripts\summarize_ablation.py
```

> ⚠️ Nếu gõ tay: giữ **nguyên** các thông số huấn luyện, chỉ thêm đúng 1 cờ. Đổi thông số khác thì so sánh với mốc **mất giá trị**.

---

## 4. Gửi kết quả cho Claude

Cần gửi thư mục **`experiments\ablation\`**, trừ checkpoint `.pth` (nặng, không cần). Cụ thể:

- `ablation_results.csv` và `baseline_seed_metrics.csv`
- thư mục `summary\` (bảng + biểu đồ)
- các file `run_summary.json`, `test_predictions.csv` trong từng thư mục con
- thư mục `logs\`

Cách gửi: `git add experiments/ablation` → commit → push lên nhánh `ablation` (`.gitignore` đã tự loại `.pth`; riêng `logs\` bị bỏ qua nên nén gửi riêng nếu cần), **hoặc** nén cả thư mục `experiments\ablation` rồi gửi qua Drive.

---

## 5. Thời gian ước tính (theo Phụ lục 1, RTX 4050)

| Hạng mục | Thời gian |
|---|---|
| Bước 2: chấm checkpoint | vài phút |
| −Regime / −EMA (5 tập) | khoảng 50–55 phút |
| −Target Z (5 tập) | khoảng 50–55 phút |
| −W = 15 (5 tập, nhẹ hơn) | khoảng 20–25 phút |
| **Tổng** | **khoảng 2–2,5 giờ** |

Lần đầu mỗi biến thể còn mất thêm vài phút để **tạo cache dữ liệu** riêng (ALL lâu nhất). Ổ đĩa cần trống khoảng **3 GB** cho cache ablation.
