# Thống Kê Nhánh `feat/plantwild-convnext-long`

## 1. Mục tiêu nhánh
Kiểm chứng tác động của việc thay `plantdoc` (28 lớp) bằng `PlantWild` (34/38 lớp thực địa, 6,127 ảnh train) và nâng cấp kiến trúc từ `ResNet-18` lên `ConvNeXt-Tiny`, đánh giá chéo trên 3 bộ dữ liệu (`dataset_v2`, `plantdoc`, `internet`).

## 2. Kết quả đối chứng (`YOLOv8n + Area-Weighted + 3-View TTA`)

| Mô hình & Dữ liệu Train | `dataset_v2` (Sau YOLO) | `plantdoc` (Trước $\to$ Sau YOLO) | `internet` (Trước $\to$ Sau YOLO) | Internet 10 lớp thiếu PlantDoc |
| :--- | :---: | :---: | :---: | :---: |
| **ResNet-18 (`PlantDoc + BgSwap`)** | **98.29%** | 54.24% $\to$ **68.22%** | 29.36% $\to$ 46.08% | 19.23% |
| **ResNet-18 (`PlantWild + BgSwap`)** | 98.11% | 58.05% $\to$ 56.78% | 47.71% $\to$ **49.78%** | **43.49%** |
| **ConvNeXt-Tiny (`PlantWild + BgSwap`)** | 95.97% | **67.37%** $\to$ 63.98% | **58.80%** $\to$ **56.73%** | **48.82%** |

## 3. Tệp liên quan
- Notebook tổng hợp: `notebooks/exp05_plantwild_convnext/01_plantwild_and_convnext_benchmark.ipynb`
- Script huấn luyện: `scripts/train_plantwild_models.py`
- Số liệu JSON: `notebooks/eda_reports/exp5_plantwild_convnext_results.json`
