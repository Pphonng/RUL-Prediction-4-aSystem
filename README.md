# Dự đoán Thời gian Hoạt động Còn lại của Hệ thống Động cơ Phản lực (NASA C-MAPSS)

Dự án xây dựng quy trình dự đoán Thời gian Hữu dụng Còn lại (**Remaining Useful Life – RUL**) cho động cơ tuabin phản lực cánh quạt trên bộ dữ liệu mô phỏng **NASA C-MAPSS** (`FD001`–`FD004` và tập gộp `ALL`), đối sánh giữa các mô hình học máy dạng bảng (`Ridge`, `XGBoost`) và mô hình chuỗi học sâu (`BiLSTM`, `CNN-LSTM`, `TemporalTransformer`).

![Python](https://img.shields.io/badge/Python-3.12.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0%2Bcu124-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-%5Bc%E1%BA%A7n%20%C4%91i%E1%BB%81n%5D-lightgrey)

> **Thông tin học thuật:** Đồ án môn Dự án Công nghệ Thông tin – Trường Đại học Tôn Đức Thắng (Khoa Công nghệ Thông tin), GVHD: **TS. Trịnh Hùng Cường**.

---

## 1. Demo

Dashboard trực quan hóa bằng Streamlit tại [`demo/src/app.py`](demo/src/app.py) hoạt động ở **chế độ replay tập Test của NASA**: RUL tại từng chu kỳ được suy luận trực tiếp từ 5 checkpoint ensemble (`src/inference.py`), nhãn thật chỉ dùng để đối chiếu offline.

---

## 2. Kết quả nổi bật

Bảng đối sánh trên tập hợp nhất **`ALL`** (707 động cơ Test, `RUL_max = 125`):

| Mô hình                             | Test RMSE | Test MAE |  Test R²   | NASA Score  |
| :---------------------------------- | :-------: | :------: | :--------: | :---------: |
| **`BiLSTM_ens5`** (5-seed)          | **12,46** | **8,96** | **0,9123** | **1992,08** |
| `CNN-LSTM_ens5` (5-seed)            |   12,69   |   9,16   |   0,9090   |   2165,69   |
| `TemporalTransformer_ens5` (5-seed) |   13,26   |   8,99   |   0,9007   |   2390,27   |
| `XGBoost` (5-Fold CV → Refit)       |   14,71   |  10,72   |   0,8778   |   2895,84   |
| `Ridge` (5-Fold CV → Refit)         |   17,16   |  13,62   |   0,8337   |   4192,79   |

> **Lưu ý:** Dữ liệu C-MAPSS là dữ liệu mô phỏng, nhãn RUL được cắt trần tại `125` chu kỳ và chỉ số chính thức được đánh giá tại chu kỳ quan sát cuối cùng (xem chi tiết hạn chế ở [Mục 10](#10-k%E1%BA%BFt-qu%E1%BA%A3-chi-ti%E1%BA%BFt-v%C3%A0-h%E1%BA%A1n-ch%E1%BA%BF)). Xem bảng xếp hạng đầy đủ 25 lượt chạy tại [`experiments/leaderboard.csv`](experiments/leaderboard.csv).

---

## 3. Bài toán và dữ liệu

Bộ dữ liệu **NASA C-MAPSS** gồm 26 cột cho mỗi chu kỳ bay (`unit_number`, `time_cycles`, 3 thiết lập vận hành `op_setting_1..3` và 21 cảm biến `s_1..s_21`):

|  Tập con  | Chế độ vận hành | Chế độ lỗi cơ học  | Động cơ Train | Động cơ Test | Độ dài Test ngắn nhất ($T_{\min}$) |
| :-------: | :-------------: | :----------------- | :-----------: | :----------: | :--------------------------------: |
|  `FD001`  |  1 (Mặt biển)   | 1 (Suy thoái HPC)  |      100      |     100      |                 31                 |
|  `FD002`  |  6 chế độ bay   | 1 (Suy thoái HPC)  |      260      |     259      |                 21                 |
|  `FD003`  |  1 (Mặt biển)   | 2 (HPC, Fan)       |      100      |     100      |                 38                 |
|  `FD004`  |  6 chế độ bay   | 2 (HPC, Fan)       |      249      |     248      |                 19                 |
| **`ALL`** |  6 chế độ bay   | 2 (Hợp nhất 4 tập) |    **709**    |   **707**    |               **19**               |

- **Nguồn tải & điều khoản dữ liệu:** `https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data`.
- Dữ liệu thô (`*.txt`) được loại trừ khỏi Git theo [`.gitignore`](.gitignore); người dùng cần tự tải về trước khi chạy.

---

## 4. Phương pháp

```text
Dữ liệu thô (26 kênh) ──▶ Lọc cảm biến var < 1e-6 ──▶ K-Means (k=6) chuẩn hóa theo chế độ bay
                                                               │
      ┌────────────────────────────────────────────────────────┴────────────────────────────────────────────────────────┐
      ▼ (Nhánh Bảng: Tabular)                                                                                           ▼ (Nhánh Chuỗi: Deep Learning)
Đặc trưng đa khung (10, 20, 30) + Diff-1                                                                         Cửa sổ W = 50 (đệm phải + lengths mask)
      │                                                                                                                 │
      ▼                                                                                                                 ▼
5-Fold Pseudo-Test CV ─▶ Refit 100% (Ridge, XGBoost)                                                             Target Z-Score + 5-Seed Ensemble (BiLSTM / CNN-LSTM / Transformer) ─▶ RUL [0, 125]
```

- **Các thiết kế cốt lõi:** kẹp trần nhãn suy thoái `RUL_max = 125`; chia Train/Validation theo `unit_number` (không rò rỉ dữ liệu); `regime_mode="both"` giữ cả tín hiệu gốc và `*_rz` cho `FD004`/`ALL`; chuẩn hóa Target Z-Score kết hợp AdamW + Linear Warmup; trung bình ensemble 5 seed (`17, 42, 1337, 2024, 31337`).
- Chi tiết cơ sở toán học, EDA pháp y tín hiệu (hiện tượng đảo cực `FD003` và biomarker `s_10`) và phân tích lỗi được trình bày đầy đủ trong thư mục [`reports/`](reports/).

---

## 5. Cấu trúc thư mục

```text
RUL-Prediction-4-aSystem/
├── src/                  # Mã nguồn lõi dùng chung (config, data_loader, preprocessing, features, train, inference, models/)
├── notebooks/            # 5 notebook EDA nền tảng, phân tích đa lỗi/đa chế độ, pipeline và đối sánh (01..05)
├── experiments/          # Bảng xếp hạng leaderboard.csv, trọng số (.pth, .joblib), scalers và biểu đồ đánh giá
├── demo/                 # Ứng dụng Streamlit (demo/src/app.py), script tính sẵn & dự đoán Test (demo/artifacts/)
├── reports/              # Báo cáo giữa kỳ, cuối kỳ (.docx, .pdf) và hình minh họa
├── data/                 # Thư mục dữ liệu phân tầng (raw/, interim/, processed/)
└── requirements.txt      # Danh sách thư viện phụ thuộc
```

---

## 6. Cài đặt

- **Yêu cầu:** Python `3.12.14` (các thư viện cốt lõi: `torch`, `numpy`, `pandas`, `scikit-learn`, `xgboost`, `plotly`, `streamlit`).
- **Phần cứng đã kiểm thử:** NVIDIA GeForce RTX 4050 Laptop GPU (`PyTorch 2.6.0+cu124`, `CUDA 12.4`). Hỗ trợ chạy hoàn toàn trên CPU nhưng thời gian huấn luyện và suy luận theo chu kỳ sẽ chậm hơn.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:     source .venv/bin/activate
pip install -r requirements.txt
```

> Lưu ý: [`requirements.txt`](requirements.txt) hiện liệt kê tên gói chưa ghim số phiên bản cứng; xem [Mục 11](#11-t%C3%A1i-l%E1%BA%ADp-k%E1%BA%BFt-qu%E1%BA%A3) để đối chiếu bộ phiên bản đã kiểm thử thực tế.

---

## 7. Chuẩn bị dữ liệu

Đặt 12 tệp văn bản gốc của NASA C-MAPSS vào thư mục `data/raw/` (được cấu hình bởi `RAW_DATA_DIR` trong [`src/config.py`](src/config.py)):

- `train_FD001.txt` ... `train_FD004.txt`
- `test_FD001.txt` ... `test_FD004.txt`
- `RUL_FD001.txt` ... `RUL_FD004.txt`

Kiểm tra dữ liệu đã nạp đủ và đúng định dạng:

```bash
python -m src.data_loader --subset ALL
```

Nếu thiếu tệp hoặc sai đường dẫn, lệnh sẽ báo `FileNotFoundError: Không thể tìm thấy thư mục dữ liệu gốc` hoặc tên tệp bị thiếu; khi đủ dữ liệu, màn hình sẽ in bảng thống kê `Train: 709` động cơ và `Test: 707` động cơ.

---

## 8. Cách sử dụng

**1. Chạy các notebook EDA và phân tích theo thứ tự:**

- [`notebooks/01_eda_fd001_foundation.ipynb`](notebooks/01_eda_fd001_foundation.ipynb) → [`02_eda_fd003_fan_fault.ipynb`](notebooks/02_eda_fd003_fan_fault.ipynb) → [`03_eda_multiregime_clustering.ipynb`](notebooks/03_eda_multiregime_clustering.ipynb) → [`04_pipeline_and_inference.ipynb`](notebooks/04_pipeline_and_inference.ipynb) → [`05_benchmark_and_insights.ipynb`](notebooks/05_benchmark_and_insights.ipynb).

**2. Chuẩn bị đặc trưng và tensor đầu vào (tùy chọn, `src.train` sẽ tự tạo nếu chưa có):**

```bash
python -m src.features --dataset ALL
```

**3. Huấn luyện một mô hình cụ thể (ví dụ `BiLSTM` 5-seed trên `FD004` và `ALL`, hoặc `XGBoost` với 5-Fold CV Refit):**

```bash
# Xem toàn bộ tham số CLI và siêu tham số hỗ trợ
python -m src.train --view_args all

# Huấn luyện BiLSTM 5-seed trên ALL (hidden_dim=96, num_layers=2, dropout=0.2)
python -m src.train --dataset ALL --model bilstm --seeds 17,42,1337,2024,31337 --epochs 40 --batch_size 128 --lr 0.001 --patience 12 --hidden_dim 96 --num_layers 2 --dropout 0.2

# Huấn luyện XGBoost với 5-Fold Pseudo-Test CV -> Refit 100%
python -m src.train --dataset ALL --model xgboost --cv_refit
```

**4. Chạy lại toàn bộ 25 thực nghiệm benchmark và cập nhật `experiments/leaderboard.csv`:**
Lặp `python -m src.train` cho 5 tập (`FD001`, `FD002`, `FD003`, `FD004`, `ALL`) × 5 mô hình (`ridge --cv_refit`, `xgboost --cv_refit`, `bilstm`, `cnn_lstm`, `transformer` với `--seeds 17,42,1337,2024,31337`).

**5. Đánh giá checkpoint có sẵn qua mô-đun suy luận:**

```bash
python -c "from src import inference as inf; df = inf.compute_and_save_test_predictions('ALL', 'ALL_BiLSTM'); print('RMSE:', ((df.pred_ens - df.true_rul)**2).mean()**0.5)"
```

**6. Tính sẵn dự đoán Test và khởi chạy Streamlit Dashboard:**

```bash
python demo/src/scripts/precompute_predictions.py
streamlit run demo/src/app.py
```

---

## 9. Cấu hình và siêu tham số

| Thành phần                                | Giá trị chuẩn                                                                 | Nơi cấu hình                     |
| :---------------------------------------- | :---------------------------------------------------------------------------- | :------------------------------- |
| Cắt trần nhãn (`MAX_RUL_CLIP`)            | `125` chu kỳ                                                                  | [`src/config.py`](src/config.py) |
| Cửa sổ trượt chuẩn (`WINDOW_SIZES`)       | `W = 50` (đệm phải + `lengths`)                                               | [`src/config.py`](src/config.py) |
| Cụm chế độ vận hành K-Means               | `k = 6`, `random_state = 42`                                                  | [`src/config.py`](src/config.py) |
| Ensemble seeds (`DEFAULT_ENSEMBLE_SEEDS`) | `17, 42, 1337, 2024, 31337`                                                   | [`src/config.py`](src/config.py) |
| `BiLSTM` (trên `ALL`)                     | `hidden_dim=96`, `num_layers=2`, `dropout=0.2`                                | Checkpoint / CLI `src/train.py`  |
| `CNN-LSTM` (trên `ALL`)                   | `cnn_filters=(64,128)`, `lstm_hidden_dim=96`, `lstm_layers=2`, `dropout=0.25` | Checkpoint / CLI `src/train.py`  |
| `TemporalTransformer` (trên `ALL`)        | `d_model=64`, `nhead=8`, `num_layers=2`, `dim_feedforward=128`, `dropout=0.1` | Checkpoint / CLI `src/train.py`  |

Bảng siêu tham số đầy đủ của toàn bộ 25 mô hình được trình bày tại **Phụ lục siêu tham số** trong báo cáo thuộc thư mục [`reports/`](reports/).

---

## 10. Kết quả chi tiết và hạn chế

Bảng kết quả tốt nhất trên từng tập Test và đối chiếu mô hình đa tập **`ALL_BiLSTM`** (từ [`experiments/leaderboard.csv`](experiments/leaderboard.csv) và [`demo/artifacts/test_predictions/`](demo/artifacts/test_predictions)):

| Tập Test | Mô hình cục bộ tốt nhất (RMSE / NASA Score)     | `ALL_BiLSTM_ens5` đánh giá trên từng tập (RMSE / NASA Score) |
| :------: | :---------------------------------------------- | :----------------------------------------------------------: |
| `FD001`  | `TemporalTransformer_ens5` (**13,28** / 270,38) |                      **12,46** / 250,3                       |
| `FD002`  | `TemporalTransformer_ens5` (**12,55** / 701,25) |                        12,56 / 709,9                         |
| `FD003`  | `TemporalTransformer_ens5` (**12,22** / 271,45) |                        12,24 / 267,0                         |
| `FD004`  | `BiLSTM_ens5` (13,05 / 978,36)                  |                      **12,45** / 764,9                       |
|  `ALL`   | —                                               |                     **12,46** / 1992,08                      |

**Hạn chế của nghiên cứu hiện tại:**

- Dữ liệu C-MAPSS là **dữ liệu mô phỏng**; chưa kiểm chứng trên dữ liệu cảm biến vận hành thực tế.
- Nhãn RUL được **cắt trần ở 125 chu kỳ**; chỉ số RMSE không so sánh trực tiếp được với các nghiên cứu dùng nhãn không cắt trần.
- Đánh giá chính thức chỉ xét **chu kỳ quan sát cuối cùng** của mỗi động cơ Test.
- Mô hình `ALL` được **huấn luyện đa tập** (dữ liệu Train của cả 4 tập con đều nằm trong tập huấn luyện), không phải học chuyển giao (transfer learning) sang miền mới chưa từng thấy.
- Ở cấu hình mặc định tối ưu `MSE`, tỷ lệ dự đoán trễ vẫn ở mức **48,66%** (`48,1%` sau bước gộp chuẩn hóa dự đoán) trên `ALL`; dải phân tán 5 seed trên đồ thị chưa phải khoảng tin cậy thống kê được hiệu chuẩn.

---

## 11. Tái lập kết quả

- **Seeds cố định:** `17, 42, 1337, 2024, 31337` (deep learning) và `random_state = 42` / `17` (clustering & CV).
- **Phiên bản môi trường đã kiểm thử:** Python `3.12.14`, PyTorch `2.6.0+cu124` (CUDA `12.4`), Scikit-learn `1.9.1`, XGBoost `3.4.1`, Pandas `3.0.5`, NumPy `2.5.2`, Streamlit `1.68.0`.
- **Phần cứng:** NVIDIA GeForce RTX 4050 Laptop GPU.
- **Lưu ý sai khác số học:** Kết quả có thể dao động nhỏ giữa thực thi trên CPU và GPU (chữ số thập phân thứ 2–3).

---

## 12. Hướng phát triển

- Huấn luyện hệ thống bằng hàm mất mát bất đối xứng (`AsymmetricSmoothL1Loss`) tối ưu trực tiếp cho chỉ số an toàn **NASA PHM Score**.
- Tích hợp **ước lượng bất định có hiệu chuẩn** (ví dụ Conformal Prediction / Deep Ensembles calibration) thay cho khoảng min–max giữa 5 seed.
- Thực hiện kịch bản đánh giá **leave-one-subset-out** để kiểm chứng khả năng tổng quát hóa sang tập dữ liệu chưa từng thấy.
- Tích hợp **luồng dữ liệu thời gian thực** (streaming telemetry) và kiểm thử theo tiêu chuẩn an toàn hàng không.

---

## 13. Trích dẫn và tài liệu

Nếu sử dụng bộ dữ liệu hoặc tham khảo tài liệu nghiên cứu gốc:

```bibtex
@inproceedings{saxena2008damage,
  title     = {Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation},
  author    = {Saxena, Abhinav and Goebel, Kai and Simon, Donald and Eklund, Neil},
  booktitle = {Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08)},
  year      = {2008},
  address   = {Denver, CO}
}
```

- Tài liệu chi tiết dự án: [`reports/Endterm/TrinhHungCuong_52300143_52300125.docx`](reports/Endterm/TrinhHungCuong_52300143_52300125.docx).

---

## 14. Tác giả, giấy phép, liên hệ

- **Nhóm thực hiện:** Nguyễn Lại Vũ Phong (`52300143`), Trần Đình Lâm (`52300125`).
- **Giảng viên hướng dẫn:** TS. Trịnh Hùng Cường — Khoa Công nghệ Thông tin, Trường Đại học Tôn Đức Thắng.
- **Giấy phép (License):** --
- **Liên hệ:** Vui lòng mở **GitHub Issue** trực tiếp trên repository nếu cần trao đổi kỹ thuật hoặc báo lỗi.
