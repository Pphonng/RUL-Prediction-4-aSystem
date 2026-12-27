# Kết quả Ablation Study

Mốc = benchmark chính thức (`experiments/leaderboard.csv`). ΔRMSE = RMSE(thí nghiệm) − RMSE(mốc), cả hai đều là ensemble 5 seed. σ = độ lệch chuẩn RMSE của 5 seed riêng lẻ của mốc. Quy tắc: Δ > 2σ → có tác dụng rõ; |Δ| ≤ 2σ → chưa đủ bằng chứng; Δ < −2σ → bỏ đi lại tốt hơn.


## FD001 (TemporalTransformer) — σ = 0,3975, 2σ = 0,7949

| Thí nghiệm | RMSE | ΔRMSE | Seed thua / 5 | Kết luận | MAE | R² | NASA | Late % | Max Late |
|---|---|---|---|---|---|---|---|---|---|
| Mốc (benchmark) | 13,2774 | — | — | — | 9,56 | 0,8902 | 270,38 | 48,00 | 38,45 |
| − EMA | 13,8163 | 0,5389 | 5/5 | chưa đủ bằng chứng | 9,84 | 0,8811 | 306,42 | 53,00 | 37,60 |
| − W (50 → 15) | 14,7331 | 1,4557 | 5/5 | có tác dụng rõ | 10,19 | 0,8648 | 565,85 | 56,00 | 53,68 |
| − Target Z-Score | 13,1317 | -0,1457 | 2/5 | chưa đủ bằng chứng | 9,10 | 0,8926 | 267,81 | 49,00 | 35,06 |
| − Ensemble (1 seed) | 13,8429 ± 0,3975 | 0,5655 | 4/5 | chưa đủ bằng chứng | 9,96 | 0,8806 | 309,24 | 49,00 | 39,18 |

## FD002 (TemporalTransformer) — σ = 0,5429, 2σ = 1,0858

| Thí nghiệm | RMSE | ΔRMSE | Seed thua / 5 | Kết luận | MAE | R² | NASA | Late % | Max Late |
|---|---|---|---|---|---|---|---|---|---|
| Mốc (benchmark) | 12,5461 | — | — | — | 8,95 | 0,9146 | 701,25 | 45,95 | 42,08 |
| − Regime (K-Means + Regime Z) | 13,3635 | 0,8174 | 4/5 | chưa đủ bằng chứng | 9,76 | 0,9031 | 863,76 | 40,93 | 49,69 |
| − W (50 → 15) | 16,6553 | 4,1092 | 5/5 | có tác dụng rõ | 12,31 | 0,8495 | 1874,61 | 44,79 | 56,56 |
| − Target Z-Score | 12,2952 | -0,2509 | 1/5 | chưa đủ bằng chứng | 8,83 | 0,9180 | 677,50 | 42,47 | 43,13 |
| − Ensemble (1 seed) | 13,2821 ± 0,5429 | 0,7360 | 4/5 | chưa đủ bằng chứng | 9,42 | 0,9042 | 816,09 | 45,79 | 43,68 |

## FD003 (TemporalTransformer) — σ = 0,2554, 2σ = 0,5108

| Thí nghiệm | RMSE | ΔRMSE | Seed thua / 5 | Kết luận | MAE | R² | NASA | Late % | Max Late |
|---|---|---|---|---|---|---|---|---|---|
| Mốc (benchmark) | 12,2235 | — | — | — | 8,66 | 0,9026 | 271,45 | 51,00 | 37,66 |
| − EMA | 13,4677 | 1,2442 | 5/5 | có tác dụng rõ | 9,63 | 0,8818 | 402,58 | 54,00 | 44,05 |
| − W (50 → 15) | 14,8760 | 2,6525 | 5/5 | có tác dụng rõ | 10,78 | 0,8557 | 591,50 | 56,00 | 50,07 |
| − Target Z-Score | 11,3163 | -0,9072 | 0/5 | bỏ đi lại tốt hơn | 7,97 | 0,9165 | 239,79 | 50,00 | 37,45 |
| − Ensemble (1 seed) | 12,8724 ± 0,2554 | 0,6489 | 5/5 | có tác dụng rõ | 9,28 | 0,8919 | 311,00 | 53,20 | 39,07 |

## FD004 (BiLSTM) — σ = 0,0921, 2σ = 0,1843

| Thí nghiệm | RMSE | ΔRMSE | Seed thua / 5 | Kết luận | MAE | R² | NASA | Late % | Max Late |
|---|---|---|---|---|---|---|---|---|---|
| Mốc (benchmark) | 13,0513 | — | — | — | 8,90 | 0,9078 | 978,36 | 52,82 | 52,22 |
| − Regime (K-Means + Regime Z) | 15,4466 | 2,3953 | 5/5 | có tác dụng rõ | 10,73 | 0,8708 | 1293,48 | 54,03 | 55,00 |
| − W (50 → 15) | 17,8408 | 4,7895 | 5/5 | có tác dụng rõ | 12,92 | 0,8277 | 3192,65 | 52,02 | 64,83 |
| − Target Z-Score | 13,0965 | 0,0452 | 3/5 | chưa đủ bằng chứng | 8,84 | 0,9072 | 971,81 | 52,82 | 48,29 |
| − Ensemble (1 seed) | 13,4948 ± 0,0921 | 0,4435 | 5/5 | có tác dụng rõ | 9,33 | 0,9014 | 1048,11 | 53,07 | 52,22 |

## ALL (BiLSTM) — σ = 0,1937, 2σ = 0,3874

| Thí nghiệm | RMSE | ΔRMSE | Seed thua / 5 | Kết luận | MAE | R² | NASA | Late % | Max Late |
|---|---|---|---|---|---|---|---|---|---|
| Mốc (benchmark) | 12,4624 | — | — | — | 8,96 | 0,9123 | 1992,08 | 48,66 | 47,36 |
| − Regime (K-Means + Regime Z) | 13,2332 | 0,7708 | 5/5 | có tác dụng rõ | 9,44 | 0,9011 | 2267,93 | 50,07 | 45,82 |
| − W (50 → 15) | 16,6945 | 4,2321 | 5/5 | có tác dụng rõ | 11,90 | 0,8427 | 6213,13 | 54,03 | 65,29 |
| − Target Z-Score | 12,5201 | 0,0577 | 3/5 | chưa đủ bằng chứng | 8,96 | 0,9115 | 1956,66 | 48,09 | 42,57 |
| − Ensemble (1 seed) | 12,8016 ± 0,1937 | 0,3392 | 5/5 | chưa đủ bằng chứng | 9,22 | 0,9075 | 2111,06 | 50,33 | 47,57 |

## Bảng tổng hợp ΔRMSE (dương = bỏ thành phần làm RMSE tăng, tức thành phần có ích)

| Thành phần bị tắt | FD001 (Tr) | FD002 (Tr) | FD003 (Tr) | FD004 (Bi) | ALL (Bi) |
|---|---|---|---|---|---|
| − Regime (K-Means + Regime Z) | — | +0,82 (chưa đủ bằng chứng) | — | +2,40 (có tác dụng rõ) | +0,77 (có tác dụng rõ) |
| − EMA | +0,54 (chưa đủ bằng chứng) | — | +1,24 (có tác dụng rõ) | — | — |
| − W (50 → 15) | +1,46 (có tác dụng rõ) | +4,11 (có tác dụng rõ) | +2,65 (có tác dụng rõ) | +4,79 (có tác dụng rõ) | +4,23 (có tác dụng rõ) |
| − Target Z-Score | -0,15 (chưa đủ bằng chứng) | -0,25 (chưa đủ bằng chứng) | -0,91 (bỏ đi lại tốt hơn) | +0,05 (chưa đủ bằng chứng) | +0,06 (chưa đủ bằng chứng) |
| − Ensemble (1 seed) | +0,57 (chưa đủ bằng chứng) | +0,74 (chưa đủ bằng chứng) | +0,65 (có tác dụng rõ) | +0,44 (có tác dụng rõ) | +0,34 (chưa đủ bằng chứng) |


![ΔRMSE](delta_rmse.png)
