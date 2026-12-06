# Thống Kê Nhánh `feat/fair-team-benchmark-long`

## 1. Mục tiêu
So sánh công bằng 4 kiến trúc (`ResNet-18`, `EfficientNet-B0`, `ConvNeXt-Tiny`, `YOLOv8n-Cls`; không gồm `ResNet-50`) trên 5 kịch bản kiểm thử không rò rỉ dữ liệu: `dataset_v2` (2,806 ảnh), `dataset_v2_mobile_stress` (2,806 ảnh, giảm sáng + nhiễu Gaussian), `plantdoc` (236), `plantwild_test` (799), `internet` (1,352). Số liệu bên dưới lấy từ 4 file JSON `notebooks/eda_reports/fair_stage*.json`. Mọi kết quả là một lần chạy với `SEED=42`.

## 2. Giai đoạn 1: kiểm toán 7 mô hình gốc (Top-1 sau YOLO, %)

| Mô hình | Lab | Mobile Stress | PlantDoc | PlantWild | Internet |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 Lab (run_02) | 99.14 | 48.72 | 37.71 | 27.16 | 25.37 |
| ResNet-18 Champion | 97.93 | 55.70 | 64.41 | 43.68 | 44.60 |
| EfficientNet-B0 Lab (Trí) | 99.50 | 30.72 | 29.66 | 24.03 | 21.82 |
| EfficientNet-B0 MobileRobust (Trí) | 99.22 | 96.58 | 35.59 | 25.41 | 23.52 |
| ConvNeXt-Tiny Lab INT8 (Khôi) | 99.89 | 78.15 | 36.02 | 27.03 | 28.03 |
| ConvNeXt-Tiny Field v2 INT8 (Khôi) | 99.82 | 66.61 | 68.22 | 48.94 | 46.75 |
| YOLOv8n-Cls PlantWild | 74.06 | 18.89 | 47.03 | 37.80 | 36.32 |

Lưu ý: ảnh Mobile Stress làm tỉ lệ YOLOv8n phát hiện lá giảm từ 99.6% xuống 0.5%, nên bước cắt lá hầu như không có tác dụng ở kịch bản này.

## 3. Giai đoạn 2: huấn luyện đồng chuẩn (cùng dữ liệu, cùng lịch học)

| Mô hình | Val Macro-F1 | TB 5 kịch bản (Before) | TB 5 kịch bản (After YOLO + TTA) | Tham số | CPU ms/ảnh |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 | 62.77 | 67.48 | 68.81 | 11.2M | 20.28 |
| EfficientNet-B0 | 64.72 | 67.38 | 68.54 | 4.06M | 22.56 |
| ConvNeXt-Tiny | 72.54 | 75.62 | 73.90 | 27.8M | 62.08 |
| YOLOv8n-Cls | 36.46 | 39.45 | 42.37 | 1.28M | 9.65 |

## 4. Giai đoạn 3: ML cổ điển (TB 5 kịch bản sau YOLO, %)
- Chỉ 36 đặc trưng thủ công (HSV, ExG, kết cấu): 12.30 đến 17.66, kém xa mạng sâu.
- Đặc trưng sâu + `LogReg`: ResNet-18 66.77, EfficientNet-B0 67.28, ConvNeXt-Tiny 73.35, YOLOv8n 44.26.
- Ghép thêm 36 đặc trưng thủ công làm kết quả giảm hoặc không đổi đáng kể; `k-NN` giảm mạnh khi ghép (ví dụ ResNet-18: 63.74 xuống 30.99).
- Ghép cả 4 mạng + 36 đặc trưng: `LinearSVC` 72.43, `LogReg` 71.53, thấp hơn `ConvNeXt-Tiny` đặc trưng sâu đơn lẻ.

## 5. Giai đoạn 4: ensemble (TB 5 kịch bản, chế độ tốt nhất mỗi phương pháp)
- Tốt nhất: Hybrid 4 mạng + LogReg đa-backbone, chế độ 50/50 Raw và YOLO: **77.96%**.
- `ConvNeXt-Tiny` đơn lẻ, cùng chế độ 50/50: 77.38%. Chênh khoảng 0.6 điểm, trọng số validation dồn gần như toàn bộ cho `ConvNeXt-Tiny`.
- LogReg stacking: 68.57% (chế độ Adaptive), kém hơn mô hình đơn.

## 6. Tệp chính
- **Báo cáo tổng hợp đầy đủ 10 thí nghiệm (`Exp 1` → `Exp 10`):** `notebooks/eda_reports/THONG_KE_10_THI_NGHIEM.md`
- `scripts/fair_eval_engine.py`, `scripts/run_fair_stage{1_original,2_same_data,3_classical_ml,4_ensemble}.py`, `scripts/mobile_preprocessing_tri.py`, `scripts/prepare_plantwild.py`
- `notebooks/fair_bench/` (4 notebook), `notebooks/eda_reports/fair_stage*.json`, `notebooks/eda_reports/exp{1..10}*.json`

## 7. Thí nghiệm bổ sung (tối ưu thêm)

**TN7: làm rõ ảnh (MobileLeafPreprocessor của Trí) trước khi dò lá và phân loại.** Giả thuyết: ảnh rõ hơn thì điểm tăng. Kết quả (TB 5 kịch bản, sau YOLO + TTA): ConvNeXt-Tiny 73.91 xuống 68.06, ResNet-18 68.81 xuống 61.77, EfficientNet-B0 68.54 xuống 60.80, YOLOv8n-Cls 42.36 xuống 36.29. Tỉ lệ dò được lá trên ảnh điện thoại tăng từ 0.53% lên 12.15%. Kết luận: không dùng, vì 4 mô hình này chưa được huấn luyện cùng bộ làm rõ ảnh (giả thuyết, chưa kiểm chứng).

**TN8: hạ ngưỡng tự tin của bộ dò lá (0.30, 0.10, 0.05) trên ảnh điện thoại.** Tỉ lệ dò được lá tăng 0.53%, 3.53%, 12.97%, nhưng điểm sau YOLO giảm (ConvNeXt-Tiny: 83.46%, 82.54%, 76.62%). Kết luận: giữ ngưỡng 0.30. Nút thắt ở ảnh điện thoại không nằm ở bộ dò lá, vì mô hình phân loại nhìn cả ảnh đã đạt 76% đến 84% (trừ YOLOv8n-Cls 43%).

File: `scripts/run_exp7_preprocessing.py`, `scripts/run_exp8_yolo_threshold.py`, `notebooks/eda_reports/exp7_preprocessing_results.json`, `notebooks/eda_reports/exp8_yolo_threshold_results.json`.

**TN9: huấn luyện lại ConvNeXt-Tiny với tăng cường dữ liệu mạnh hơn** (TrivialAugmentWide, cắt nhỏ hơn, che ô nhiều hơn; mọi thứ khác giữ nguyên). Kết quả TB 5 kịch bản (TTA): trước YOLO 75.89 lên 75.96, sau YOLO 73.91 lên 75.44. Val Macro-F1 72.54 lên 72.98. Khoảng cách train-val thu hẹp (train 75.68, val 70.92, trước đó 80.86 và 70.51). Cải thiện nhỏ (khoảng 1.5 điểm ở chế độ sau YOLO, gần như không đổi ở chế độ trước YOLO), chỉ một lần chạy `SEED=42` nên chưa chắc chắn. File: `scripts/run_exp9_strong_aug.py`, `notebooks/eda_reports/exp9_strong_aug_results.json`.

**TN10: sửa cách dạy bộ trích xuất đặc trưng bằng Giáo trình 2 bước (Curriculum Learning) và thay kho ảnh cắt vụn 64px bằng ảnh thực địa gốc 614px trên CẢ 4 MÔ HÌNH.**
- Phát hiện nguyên nhân gốc: kho `data_plantdoc_leaves/train_split` có trung vị cạnh ngắn chỉ 64px (61.8% < 80px), còn `data_plantdoc/train` gốc đạt 614px (0% < 80px). Quét MD5 loại bỏ 58 ảnh trùng với các tập kiểm thử (0% rò rỉ).
- Cách dạy mới (công bằng cho cả 4 mạng): Bước A học triệu chứng chuẩn 4 epochs trên ảnh Lab sạch; Bước B thích nghi 9 epochs trên `data_plantdoc/train` gốc + `PlantWild` + giữ lại ~37% ảnh Lab (nửa sạch, nửa BgSwap) + nhiễu điện thoại.
- Kết quả TB 5 kịch bản (Before YOLO + TTA / After YOLO + TTA):
  - `ConvNeXt-Tiny`: **79.34% / 75.56%** (tăng từ 75.88% / 73.90% ở Giai đoạn 2; mô hình đơn vượt cả Ensemble Giai đoạn 4 là 77.96%; Lab sạch 98.18%, Mobile Stress 92.37%, PlantDoc 74.15%, PlantWild 71.71%, Internet 60.36%).
  - `ResNet-18`: **70.18% / 69.10%** (tăng từ 68.45% / 68.81%; Lab sạch 95.69%, Mobile Stress 86.85%).
  - `EfficientNet-B0`: **69.40% / 69.10%** (tăng từ 67.99% / 68.54%; Lab sạch 95.94%, Mobile Stress 83.71%).
  - `YOLOv8n-Cls`: **55.75% / 56.91%** (tăng vọt +14.84 / +14.54 điểm từ 40.91% / 42.37%; Lab sạch 87.28%, Mobile Stress 70.74%, Internet 37.87%).
- File: `scripts/run_exp10_curriculum_clean_features.py`, `notebooks/eda_reports/exp10_curriculum_clean_features.json`.
