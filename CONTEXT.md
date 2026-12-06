# CONTEXT.md — Hồ sơ Ngữ cảnh Đầy đủ Nhánh `feat/crop-disease-curriculum-long`

> **Mục đích file này:** Lưu trữ toàn bộ ngữ cảnh kỹ thuật, quyết định thiết kế, kết quả thí nghiệm, sự cố đã xử lý, môi trường phần cứng/phần mềm và lộ trình cải thiện tiếp theo của nhánh `feat/crop-disease-curriculum-long`, giúp tái lập thí nghiệm hoặc tiếp tục phát triển ngay lập tức mà không mất ngữ cảnh.

---

## 1. Tổng quan Nhánh & Mục tiêu

- **Repository:** `git@github.com:Longcodepro/plant-disease-ml.git`
- **Branch hiện tại:** `feat/crop-disease-curriculum-long` (tách mới sạch sẽ từ `main`; nhánh nghiên cứu cũ `feat/fair-team-benchmark-long` đã được lưu trữ và push riêng lên `origin`).
- **Mục tiêu cốt lõi:** Xây dựng một hệ thống chẩn đoán bệnh lá cây **100% ngoài trời (*in-the-wild*)** trên **36 lớp bệnh/khỏe mạnh (14 loài cây)** theo chuẩn khoa học từ đầu đến cuối:
  1. Dữ liệu ngoài trời sạch, kiểm định chặt **0% rò rỉ dữ liệu** (*Zero Data Leakage*).
  2. Thực hiện đúng **6 thí nghiệm có đối chứng (`TN1` → `TN6`)** qua **5 Notebook tuần tự (`01` → `05`)**, ghi log đầy đủ lên Weights & Biases (`plant-disease-outdoor-36c`) và xuất **15 biểu đồ 300 DPI**.
  3. Ứng dụng trực tiếp các nguyên lý từ 2 cuốn sách nền tảng:
     - *Designing Machine Learning Systems* (Chip Huyen): Data-Centric AI, chống rò rỉ theo nhóm nguồn (*Group Split*), đánh giá đa tiêu chí (ML Metrics + System Metrics + XAI), phân tích biên Pareto khi triển khai.
     - *Hands-On Machine Learning* (Aurélien Géron): Kiểm chứng tuần tự từng giả thuyết (Ablation Study), Transfer Learning với Differential Learning Rate, Regularization & Curriculum Learning.
  4. Đóng gói mô hình Production tối ưu nhất (`ONNX FP32`) kèm **Web Demo nền trắng tối giản** trực quan hóa đầy đủ 4 bước suy luận.

---

## 2. Môi trường Phần cứng & Phần mềm

- **Hệ điều hành:** Linux Mint
- **GPU:** NVIDIA RTX 3050 6GB Laptop GPU
- **RAM:** 23 GiB RAM + 2 GiB Swap
- **Môi trường Python (Bắt buộc dùng):** Conda environment `MachineLearning` (`/home/long/miniconda3/envs/MachineLearning/bin/python`, Jupyter kernel `machinelearning`).
  - Thư viện chính: `torch` (CUDA), `torchvision`, `ultralytics`, `onnxruntime`, `fastapi`, `uvicorn`, `wandb`, `opencv-python`, `matplotlib`, `scikit-learn`, `gdown`.
  - *Lưu ý:* `python3` mặc định của hệ thống **không có** `ultralytics`; mọi lệnh chạy script/notebook phải gọi qua conda env `MachineLearning`.
- **Quy tắc vệ sinh bộ nhớ (RAM/VRAM Hygiene):**
  - Với máy 23 GB RAM + 6 GB VRAM, khi chạy YOLO inference hàng loạt phải dùng `BATCH=16`, `stream=True`, và giải phóng tường minh (`del ...; gc.collect(); torch.cuda.empty_cache()`).

---

## 3. Nguồn Dữ liệu & Quy ước Đặt tên

| Tên chuẩn | Mô tả & Đường dẫn cục bộ | Số lượng | Trạng thái Git / Drive |
|---|---|---|---|
| `PlantWild` → `PlantWild_35` + `PlantWild_54` | Bộ ảnh lá ngoài trời 89 lớp (18.542 ảnh) tách thành 35 lớp khớp chuẩn (`8.088` ảnh) và 54 lớp ngoài (`10.454` ảnh). Bổ sung `Squash___healthy` (410 ảnh từ `PlantWild_55/squash leaf`) | 35 lớp | `data/plantwild_v1/` (gitignored, có script tải) |
| `AgML Orange Leaf` | Bổ sung 1 lớp thiếu `Orange___healthy` từ `Project-AgML/orange_leaf_disease_classification` | 547 ảnh | Đã gộp vào `data/plantwild_v1/` qua `scripts/add_missing_healthy_classes.py` |
| `PlantSeg` | Mặt nạ phân đoạn vùng bệnh (`LFTTim/plantseg_disease_segmentation`, 11.458 ảnh gốc → 22 lớp bệnh khớp chuẩn) | 2.715 ảnh khớp (2.680 duy nhất) | `data/plantseg_raw/` (gitignored, tải qua `scripts/download_plantseg.py`) |
| `clean_outdoor` | Dữ liệu lá sạch sau YOLO: lọc ảnh quả, loại crop `<128px`, cắt đồng bộ ảnh lá + mask nhị phân, chia Train/Valid 80/20 gom nhóm theo ảnh nguồn (`manifest.csv`, `class_mapping_36.json`) | **13.855 lá** (`Train: 11.076` [2.549 masked], `Valid: 2.779` [700 masked]) | Lưu trên Google Drive (`Dataset/clean_outdoor.zip`) |
| `internet_test` | Tập kiểm thử thực địa độc lập (34 lớp gốc), kiểm tra trùng **MD5 = 0%** với `PlantWild` và `PlantSeg` | **1.221 ảnh** | Lưu trên Google Drive (`Dataset/internet_test.zip`) |

---

## 4. Chuỗi 5 Notebook & 6 Thí nghiệm (`TN1` → `TN6`)

Toàn bộ logic huấn luyện & đánh giá được chuẩn hóa tập trung tại [`scripts/outdoor_engine.py`](scripts/outdoor_engine.py) để đảm bảo công bằng tuyệt đối giữa các thí nghiệm.

### Notebook 01 — [`notebooks/01_eda_outdoor_data.ipynb`](notebooks/01_eda_outdoor_data.ipynb)
- Thống kê phân phối 36 lớp / 14 loài cây, kiểm tra ma trận bao phủ loài cây (`fig2`), phân tích 22 lớp bệnh có mặt nạ từ `PlantSeg` (`fig4a`, `fig4b`), kiểm tra trùng lặp MD5 = 0 với `internet_test`, kiểm định hành vi YOLO phân biệt lá và quả (`fig5`).

### Notebook 02 — [`notebooks/02_preprocessing_outdoor_data.ipynb`](notebooks/02_preprocessing_outdoor_data.ipynb)
- Dùng `models/yolo/yolov8n_leaf.pt` (`BATCH=16`, `stream=True`) để phát hiện và cắt từng lá đơn lẻ; loại bỏ ảnh chỉ chứa quả và các mảnh cắt `<128px`; cắt đồng bộ mặt nạ bệnh nhị phân từ `PlantSeg`.
- Chia Train/Valid 80/20 theo **nhóm ảnh nguồn (*Source-Image Group Split*)** đảm bảo 2 chiếc lá từ cùng 1 ảnh gốc không bao giờ nằm ở 2 tập khác nhau (`0% leakage`).
- Xuất `data/clean_outdoor/manifest.csv` và `data/clean_outdoor/class_mapping_36.json`.

### Notebook 03 — [`notebooks/03_ablation_studies_tn1_tn2_tn3.ipynb`](notebooks/03_ablation_studies_tn1_tn2_tn3.ipynb) (Trên `ResNet-18`)
- **TN1 (Freezing Strategy):**
  - `fc_only`: `50.30%` Macro-F1
  - `last_block`: `68.86%` Macro-F1
  - **`full_difflr` (Mở khóa toàn mạng + Differential LR): `70.52%` Macro-F1 → CHỌN.**
- **TN2 (Curriculum Learning & Multi-Task):**
  - Flat 36 classes: `70.52%` Macro-F1
  - 2-Stage (Stage 1: 14 Crops → Stage 2: 36 Classes): `70.69%` Macro-F1
  - **2-Stage + Multi-Task (`crop_loss_weight = 0.25`): `70.88%` Macro-F1 (`84.71%` Crop Acc) → CHỌN.**
- **TN3 (Mask-Guided XAI Supervision từ `PlantSeg`):**
  - Không dùng Mask Loss: `XAI Pointing Game = 83.98%`
  - **Có Mask XAI Loss (`mask_loss_weight = 0.20`): `XAI Pointing Game = 90.40%` (+6.42%) → CHỌN.**

### Notebook 04 — [`notebooks/04_four_models_benchmark_tn4.ipynb`](notebooks/04_four_models_benchmark_tn4.ipynb) (TN4 — 4 Kiến trúc)
- Áp dụng đồng nhất công thức thắng cuộc từ TN1–TN3 cho cả 4 kiến trúc (**Stage 1:** 5 epoch 14 crops → **Stage 2:** 10 epoch 36 classes + Multi-Task `0.25` + Mask XAI `0.20`):
  1. **`ConvNeXt-Tiny`:** Val Acc `77.37%` | Macro-F1 `75.74%` | XAI Pointing `91.57%`
  2. **`ResNet-50`:** Val Acc `74.74%` | Macro-F1 `73.32%` | XAI Pointing `87.70%`
  3. **`EfficientNet-B0`:** Val Acc `73.98%` | Macro-F1 `72.27%` | XAI Pointing `90.71%`
  4. **`ResNet-18`:** Val Acc `72.47%` | Macro-F1 `70.72%` | XAI Pointing `88.83%`

### Notebook 05 — [`notebooks/05_eval_internet_and_onnx_pareto_tn5_tn6.ipynb`](notebooks/05_eval_internet_and_onnx_pareto_tn5_tn6.ipynb) (TN5 & TN6)
- **TN5 (`internet_test` — 1.221 ảnh ngoài trời):** Mức cải thiện đơn điệu trên cả 4 model (`Before YOLO < Hard Voting < Equal Soft < Area × log(1 + Sharpness)`):
  - `ConvNeXt-Tiny`: `56.76%` → **`64.95%`** (+8.19%) | Known-Crop: `77.48%`
  - `ResNet-50`: `51.76%` → **`64.21%`** (+12.45%) | Known-Crop: **`77.72%`**
  - `EfficientNet-B0`: `47.75%` → **`63.14%`** (+15.39%) | Known-Crop: **`77.07%`**
  - `ResNet-18`: `42.10%` → **`60.69%`** (+18.59%) | Known-Crop: `75.92%`
- **TN6 (ONNX & Pareto Optimization):**
  - Xuất ONNX bằng `dynamo=False, opset_version=17` (tránh lỗi `ShapeInferenceError` của PyTorch 2.x dynamo exporter).
  - Phát hiện thực nghiệm: `onnxruntime.quantization.quantize_dynamic` (`QUInt8` không hiệu chuẩn trên `Conv2d`) làm sụp đổ độ chính xác CNN (`1.6%–10.4%` agreement).
  - **Lựa chọn Production Pareto tối ưu:** **`EfficientNet-B0` FP32 ONNX** (`15.53 MB`, `6.59 ms` CPU — nhanh hơn ConvNeXt-Tiny 5.2×, nhẹ hơn 6.8×, 100% lossless) → đóng gói thành:
    - `models/production_best.onnx`
    - `models/production_cam_weights.npy`
    - `models/production_meta.json`

---

## 5. Web Demo Nền Trắng Tối Giản

- **Backend:** [`backend/web_demo.py`](backend/web_demo.py) (FastAPI + Uvicorn, cổng `8000`).
  - Endpoint `POST /api/diagnose` nhận payload JSON base64 (`DiagnoseRequest`) để không phụ thuộc `python-multipart`.
  - Chạy trọn pipeline: YOLO detect lá → lọc crop nhỏ → tính diện tích & độ sắc nét Laplacian → chạy ONNX Runtime `production_best.onnx` → tạo bản đồ nhiệt XAI CAM từ `production_cam_weights.npy` → tính bảng Weighted Soft Voting (`w_i = Area_i × log(1 + Sharpness_i)`) → trả về kết luận cuối (có hỗ trợ `crop_filter` cho chế độ Known-Crop).
- **Frontend:** [`backend/static/index.html`](backend/static/index.html) (HTML/CSS/JS thuần, nền trắng tối giản, hiển thị đủ 4 bước chẩn đoán + Top-3 + cảnh báo độ tin cậy thấp `< 55%` theo chuẩn *Abstention* — Chip Huyen Ch. 7).
- **Khởi chạy:** `./run_web_demo.sh` → truy cập `http://127.0.0.1:8000`.

---

## 5B. Vòng Kiểm chứng chéo (`PlantDoc`) & Nâng cấp `Champion v2 (300px)`

1. **Cross-Domain Zero-Shot trên `PlantDoc` ([`scripts/eval_plantdoc_cross_domain.py`](scripts/eval_plantdoc_cross_domain.py)):**
   - Nguồn: `Project-AgML/plant_doc_classification` (2.569 ảnh → lọc bỏ `106` ảnh trùng MD5 với `PlantWild`/`PlantSeg` + `8` trùng nội bộ + `2` ngoài 36 lớp → **2.453 ảnh hoàn toàn sạch**, 27 lớp, 7.440 lá cắt `>=128px`).
   - Kết quả 4 model TN4 (YOLO + Weighted Voting): `EfficientNet-B0 59.03%` (+19.85%), `ResNet-18 59.32%` (+16.76%), `ResNet-50 61.31%` (+13.61%), `ConvNeXt-Tiny 65.80%` (+12.03%, Top-3 `86.83%`, Known-Crop `76.84%`); Ensemble 4 model: **`66.04%`** (Top-3 **`87.65%`**, Known-Crop **`77.29%`**).
2. **Tận dụng nhánh `head_crop` (Hierarchical) + TTA lật ngang ([`scripts/eval_hierarchical_tta.py`](scripts/eval_hierarchical_tta.py)):**
   - Cả 4 model đều tăng miễn phí không cần train lại (`EfficientNet-B0 59.03% → 60.01%`, `ConvNeXt-Tiny 65.80% → 66.04%`, Top-3 đạt **`87.93%`**).
3. **Champion v2 (`ConvNeXt-Tiny @ 300×300`, 12 ep, MixUp + Label Smoothing `0.10`, [`scripts/train_champion_v2_300px.py`](scripts/train_champion_v2_300px.py)):**
   - Valid (`clean_outdoor`): **`78.63%` Acc / `77.00%` Macro-F1 / `91.86%` XAI** (+1.26% so với v1 `224px`).
   - `PlantDoc` (2.453 ảnh): Before YOLO nhảy **+4.69%** (`53.77% → 58.46%`), YOLO+WVote+TTA đạt **`66.49%`** (vượt cả Ensemble 4 model v1!), Known-Crop **`77.13%`**.
   - Biểu đồ tổng hợp 300 DPI: [`notebooks/eda_reports/figures/fig14_plantdoc_cross_domain.png`](notebooks/eda_reports/figures/fig14_plantdoc_cross_domain.png).

---

## 6. Danh mục Tài sản trên Google Drive & Đồng bộ

Thư mục gốc trên Google Drive (`Cuối kì`): `https://drive.google.com/drive/folders/1UAuZMr2ln0eybieXYFSYAIe0I_Td7hQk`
- Thư mục `Wed demo`: `production_best.onnx`, `production_cam_weights.npy`, `production_meta.json`, `yolov8n_leaf.pt`
- Thư mục `Models`: 4 checkpoint `.pth` tốt nhất của TN4 (`ConvNeXt-Tiny`, `ResNet-50`, `EfficientNet-B0`, `ResNet-18`)
- Thư mục `Dataset`: `internet_test.zip`, `clean_outdoor.zip`
- Script tải/cập nhật tự động: [`scripts/download_assets.py`](scripts/download_assets.py) (xem chi tiết File ID bên trong script).

---

## 7. Các Lỗi Đã Gặp & Cách Khắc phục (Bài học Vận hành)

1. **`ModuleNotFoundError: No module named 'ultralytics'`** khi chạy `python3` mặc định → Luôn chạy bằng `/home/long/miniconda3/envs/MachineLearning/bin/python` và `--ExecutePreprocessor.kernel_name=machinelearning`.
2. **Tràn RAM (OOM) ở Notebook 02 khi `BATCH=64`:** `yolo.predict(paths)` giữ cùng lúc 64 ảnh phân giải cao trong RAM → Khắc phục bằng `BATCH=16`, `stream=True`, `del` + `gc.collect()` + `torch.cuda.empty_cache()` (RAM ổn định ở 9–13 GB / 23 GB).
3. **`ShapeInferenceError` khi xuất ONNX & quantize ở Notebook 05:** Trình xuất `dynamo=True` mặc định của PyTorch 2.x xung đột với ONNX Runtime → Khắc phục bằng `dynamo=False, opset_version=17` và `extra_options={"DisableShapeInference": True}`.
4. **`RuntimeError: Form data requires "python-multipart"` ở FastAPI Web Demo:** Chuyển `/api/diagnose` sang JSON base64 (`DiagnoseRequest`), gọn nhẹ và tương thích hoàn toàn không cần cài thêm gói phụ.

---

## 8. Lộ trình Cải thiện Tiếp theo (Next Phase)

1. **Error Analysis (Ưu tiên số 1):** Xuất Top-10 cặp lớp nhầm lẫn nhiều nhất trên `internet_test` để kiểm chứng giả thuyết nhầm loài họ hàng gần (Cà chua ↔ Khoai tây, Táo ↔ Đào ↔ Anh đào).
2. **Giải quyết nút thắt nhầm loài cây (~13% chênh lệch 64% vs 77.5%):** Áp dụng *Hierarchical Softmax* (`P(bệnh) = P(cây) × P(bệnh | cây)`) và kiến trúc 2 luồng (*Global Context + Local Leaf Crops*).
3. **Làm sạch nhiễu nhãn & tăng độ phân giải (Data-Centric):** Dùng *Confident Learning (Cleanlab)* lọc bỏ các mảnh lá khỏe bị cắt từ ảnh mang nhãn bệnh; nâng đầu vào lên `300×300` / `384×384`; huấn luyện dài hơn (25–30 epoch) kèm `Label Smoothing` + `MixUp/CutMix`.
4. **Nâng cấp Backbone & Suy luận:** Thử **DINOv2** / **ConvNeXt-Small** + **Test-Time Augmentation (TTA)** + **Ensemble (`ConvNeXt-Tiny` + `EfficientNet-B0`)**.
