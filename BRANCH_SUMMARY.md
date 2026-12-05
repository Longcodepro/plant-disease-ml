# Thống Kê Nhánh `feat/yolo-backbone-long`

## 1. Mục tiêu nhánh
Đánh giá trực tiếp 10 tầng backbone trích xuất đặc trưng của mô hình dò lá `yolov8n_leaf.pt` (`YoloLeafClassifier`, 1,282,422 tham số, vector 256 chiều) khi đóng băng và khi fine-tune trên cùng tập dữ liệu đa miền (`PlantDoc + PlantWild + BgSwap Lab`), đối chiếu công bằng với `ResNet-18` và `ConvNeXt-Tiny`.

## 2. Kết quả đóng băng Backbone YOLOv8n (Frozen Probes)

| Bộ dữ liệu | Trước YOLO (k-NN / Linear) | Sau YOLO Crop (k-NN / Linear) |
| :--- | :---: | :---: |
| **`dataset_v2` (Lab)** | 40.84% / 48.61% | 38.24% / 47.36% |
| **`plantdoc` (Field)** | 5.08% / 7.20% | 11.02% / 11.44% |
| **`internet` (38 lớp)** | 5.62% / 4.96% | 5.92% / 7.32% |

## 3. So sánh sau Fine-tuning trên 3 bộ kiểm thử chuẩn hóa

| Kiến trúc | Tham số | Chế độ | `dataset_v2` | `plantdoc` | `internet` (38 lớp) | Internet 10L thiếu |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`YOLOv8n-Cls`** | 1.28M | Before / After YOLO Area+TTA | 75.55% / 76.09% | 49.58% / 45.34% | 36.09% / 36.32% | 34.32% / 40.53% |
| **`ResNet-18` (PlantWild)** | 11.20M | Before / After YOLO Area+TTA | 98.15% / 98.11% | 58.05% / 56.78% | 47.71% / 49.78% | 40.24% / 43.49% |
| **`ConvNeXt-Tiny` (PlantWild)** | 27.85M | Before / After YOLO Area+TTA | 95.65% / 95.97% | **67.37%** / 63.98% | **58.80%** / 56.73% | **49.11%** / 48.82% |

## 4. Tệp & Thư mục chính
- `notebooks/exp06_yolo_backbone/01_yolo_backbone_benchmark.ipynb` (Notebook thực nghiệm & biểu đồ so sánh)
- `scripts/run_yolo_backbone_exp.py` & `scripts/train_plantwild_models.py`
- `notebooks/eda_reports/exp6_yolo_backbone_results.json` & `notebooks/eda_reports/exp5_plantwild_convnext_results.json`
