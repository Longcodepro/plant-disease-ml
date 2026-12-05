# Thống Kê Nhánh `feat/internet-eval-long`

## 1. Mục tiêu nhánh
Xây dựng lại quy trình thử nghiệm khoa học từ đầu (không đụng nhánh `feat/resnet18-long`), chuẩn hóa 3 bộ dữ liệu (`dataset_v2`, `plantdoc`, `internet` — 1,352 ảnh sạch đủ 38 lớp từ 460 tên miền) và kiểm chứng từng bước trước khi chốt mô hình ResNet-18.

## 2. Kết quả tiến hóa qua các giai đoạn (Sau YOLOv8n)

| Giai đoạn | `dataset_v2` | `plantdoc` | `internet` (38 lớp) | Internet 10 lớp thiếu PlantDoc |
| :--- | :---: | :---: | :---: | :---: |
| **Mốc cũ (`Model 2` nhánh cũ)** | 97.47% | 65.68% | 41.94% | 7.69% |
| **TN1: Gốc ImageNet (Linear Probe)** | 89.52% | 24.15% | 16.64% | - |
| **Retrain Lab (`run_02`)** | **99.14%** | 35.17% | 23.45% | **28.70%** |
| **TN2: Nhánh C (Mở 18 tầng chậm + cân bằng 38 lớp)** | 98.61% | 61.86% | 41.72% | 13.31% |
| **TN3: Ghép nền tự nhiên + TTA** | 98.08% | 62.29% | 43.86% | 16.27% |
| **Champion 14 Ep + 3-View TTA + Area-Weighted** | **98.29%** | **68.22%** | **46.08%** | **19.23%** |

## 3. Tệp & Thư mục chính
- `notebooks/exp01_frozen_backbone/` (4 notebooks kiểm chứng 17 tầng gốc ImageNet)
- `notebooks/exp02_finetuning_ablation/01_exp2_finetuning_ablation.ipynb`
- `notebooks/exp03_background_swap_and_tta/01_exp3_background_swap_and_tta.ipynb`
- `notebooks/exp04_final_champion/01_final_champion_summary.ipynb`
- `Present/resnet18_layer_stats.png` (Sơ đồ thông số 18 tầng ResNet-18)
- `notebooks/eda_reports/internet_dataset_sources.csv` (Nguồn gốc 1,352 ảnh Internet)
