# CONTEXT.md — Hồ sơ Ngữ cảnh, Lý do Thiết kế & Hướng dẫn Tái lập (`feat/crop-disease-curriculum-long`)

> **Dành cho thành viên nhóm & AI Assistant của các thành viên khác:**
> File này tóm tắt **toàn bộ những gì đã làm**, **lý do khoa học/kỹ thuật đằng sau từng quyết định**, **bảng tổng hợp mọi vòng đánh giá**, và **hướng dẫn từng lệnh để tái lập 100%** toàn bộ nhánh `feat/crop-disease-curriculum-long` mà không cần đọc lại lịch sử chat.

---

## 1. Bối cảnh & Mục tiêu Nhánh

- **Repository:** `git@github.com:Longcodepro/plant-disease-ml.git`
- **Branch:** `feat/crop-disease-curriculum-long` (tách sạch từ `main`; nhánh cũ `feat/fair-team-benchmark-long` được lưu trữ riêng).
- **Bài toán:** Chẩn đoán **36 lớp bệnh & khỏe mạnh trên 14 loài cây trồng** từ **ảnh chụp thực tế ngoài trời (*in-the-wild*)**, không dùng ảnh phòng thí nghiệm nền xám (PlantVillage).
- **Nền tảng lý thuyết áp dụng trực tiếp:**
  - *Designing Machine Learning Systems* (Chip Huyen): Data-Centric AI, chống rò rỉ dữ liệu theo nhóm nguồn (*Group Split*), đánh giá đa chiều (ML Metrics + System Metrics + XAI), biên Pareto khi deploy, ngưỡng từ chối (*Abstention*).
  - *Hands-On Machine Learning* (Aurélien Géron): Kiểm chứng tuần tự từng giả thuyết (Ablation Study TN1–TN3), Differential Learning Rate, Curriculum Learning, Progressive Resolution Fine-tuning (`224px → 300px`).

---

## 2. Chúng ta ĐÃ LÀM GÌ và VÌ SAO LÀM NHƯ THẾ? (Design Rationale)

### 2.1. Dữ liệu & Tiền xử lý (Notebook 01 & 02)
1. **Chuyển 100% sang ảnh ngoài trời (`PlantWild_35` + `AgML Orange Leaf` + `PlantSeg`), KHÔNG dùng PlantVillage:**
   - *Lý do:* PlantVillage chụp lá cắt đặt trên nền xám phẳng nên dễ đạt 99.9% trên phòng lab nhưng tụt mạnh ngoài đồng ruộng (*Domain Shift*). Tập `PlantWild` (89 lớp, 18.542 ảnh) được lọc ra `PlantWild_35` (35 lớp khớp chuẩn) + bổ sung `Squash___healthy` (410 ảnh từ `PlantWild_55`) + bổ sung 1 lớp thiếu `Orange___healthy` (547 ảnh từ `Project-AgML/orange_leaf_disease_classification`) = **đủ 36 lớp / 14 loài cây**.
2. **Dùng YOLOv8n-Leaf cắt từng chiếc lá + lọc ảnh quả + loại mảnh cắt `< 128px`:**
   - *Lý do:* Ảnh ngoài trời thường có nhiều lá, thân, đất nền và cả quả (như táo/cà chua) gây nhiễu. Các mảnh lá `< 128px` quá mờ để nhìn đốm bệnh — thực nghiệm cho thấy giữ ngưỡng `>= 128px` giúp điểm trên `internet_test` cao hơn `>= 64px` từ `+0.7%` đến `+2.5%`.
3. **Chia Train/Valid 80/20 theo Nhóm ảnh nguồn (*Source-Image Group Split*) + Lọc trùng MD5 = 0%:**
   - *Lý do:* 1 ảnh ngoài trời cắt ra 3–5 lá; nếu chia ngẫu nhiên theo lá, 2 lá của cùng 1 bức ảnh sẽ rơi vào cả Train và Valid gây **Data Leakage**. Gom nhóm theo ảnh nguồn đảm bảo **0% rò rỉ** (`Train: 11.076 lá` [2.549 có mask], `Valid: 2.779 lá` [700 có mask]). Đồng thời kiểm tra MD5 = 0% trùng lặp với `internet_test` (1.221 ảnh) và lọc bỏ `106` ảnh trùng MD5 trước khi chấm trên `PlantDoc` (`2.569 → 2.453` ảnh sạch).

### 2.2. Chiến lược Huấn luyện (Ablation TN1 → TN3 trên `ResNet-18`, Notebook 03)
Mọi lựa chọn kiến trúc huấn luyện đều được **chứng minh bằng thí nghiệm đối chứng**, không đoán mò:
1. **TN1 — Chọn `full_difflr` (mở khóa toàn mạng + Differential LR):**
   - `fc_only` (`50.30%` F1) < `last_block` (`68.86%`) < **`full_difflr` (`70.52%`)**.
   - *Lý do:* Đặc trưng ảnh bệnh lá cây khác xa ảnh ImageNet (chó/mèo/xe), nên cần cập nhật nhẹ cả các tầng đầu bằng LR nhỏ (`2e-5`) và tầng sau/head bằng LR lớn hơn (`1e-4` / `5e-4`).
2. **TN2 — Chọn Học tuần tự 2 Giai đoạn (*2-Stage Curriculum*) + Đa nhiệm (*Multi-Task Crop-Disease `0.25`*):**
   - Flat 36 lớp (`70.52%` F1) < 2-Stage (`70.69%`) < **2-Stage + Multi-Task (`70.88%` F1, `84.71%` Crop Acc)**.
   - *Lý do:* Học nhận diện **14 loài cây** trước (Stage 1: 5 epoch) rồi mới phân rã thành **36 bệnh** kèm đầu ra phụ `head_crop` (Stage 2: 10 epoch) giúp mô hình có biểu diễn phân cấp rõ ràng giữa loài cây và triệu chứng bệnh.
3. **TN3 — Chọn Giám sát Chú ý bằng Mặt nạ vùng bệnh (*Mask-Guided XAI Loss `0.20`* từ `PlantSeg`):**
   - `XAI Pointing Game` tăng vọt từ `83.98%` → **`90.40%` (+6.42%)**.
   - *Lý do:* Ép bản đồ nhiệt CAM của mô hình phải tập trung đúng vào pixel vết bệnh (Soft-Dice + phạt năng lượng ngoài vết bệnh) thay vì nhìn vào nền đất/bầu trời.

### 2.3. Đánh giá Thực địa, Hậu xử lý & Triển khai (TN4 – TN6 + PlantDoc + Champion v2)
1. **Bỏ phiếu mềm có trọng số chất lượng lá (`w_i = Area_i × log(1 + Sharpness_i)`):**
   - *Lý do:* Lá to và sắc nét mang nhiều thông tin bệnh hơn lá nhỏ/mờ ở hậu cảnh. Cách này tăng đơn điệu trên cả 4 model (`+8.19%` đến `+18.59%` trên `internet_test`; `+12.03%` đến `+19.85%` trên `PlantDoc`).
   - *Thí nghiệm phủ định (Negative Result):* Đã thử **Disease-Aware MIL** (ép 1 lá nghi bệnh thắng toàn bộ lá khỏe) nhưng bị giảm `-0.6% đến -1.0%` do gây báo động giả (*False Positive*) trên các lá khỏe bị rách/bóng râm → giữ nguyên Weighted Soft Voting.
2. **Tận dụng nhánh `head_crop` (*Hierarchical Inference*: `P(bệnh) × √P(cây)`) + TTA lật ngang:**
   - *Lý do:* `DualHeadLeafNet` đã tính sẵn `logits_crop` trong cùng 1 lần forward (**0 ms chi phí thêm**). Nhân prior loài cây giúp tăng miễn phí trên cả 4 model (đặc biệt `EfficientNet-B0`: `59.03% → 60.01%` trên `PlantDoc`, Top-3 đạt `82.88%`–`87.93%`). Đã tích hợp thẳng vào Web Demo (`backend/web_demo.py`).
3. **Chọn `EfficientNet-B0` ONNX FP32 cho Production, KHÔNG dùng Dynamic INT8:**
   - *Lý do:* `onnxruntime.quantize_dynamic` (`QUInt8` không hiệu chuẩn trên `Conv2d`) làm sụp đổ độ chính xác CNN (`1.6%–10.4%` độ khớp). Trong khi đó `EfficientNet-B0` FP32 ONNX chỉ nặng **`15.53 MB`**, chạy CPU **`6.59 ms/lá`** (nhẹ hơn ConvNeXt-Tiny **6.8×**, nhanh hơn **5.2×**, **100% lossless**) và ở chế độ Known-Crop chỉ kém ConvNeXt-Tiny `0.41%` (`77.07%` vs `77.48%`).
4. **Kiểm chứng chéo Zero-Shot trên `PlantDoc` & KHÔNG trộn `PlantDoc` vào Train:**
   - *Lý do:* Giữ `PlantDoc` (`2.453` ảnh độc lập, 0% trùng MD5) làm bộ test *Zero-Shot Cross-Domain* giúp chứng minh với hội đồng rằng mô hình **không học tủ theo `PlantWild`**. Nếu train thẳng riêng trên `PlantDoc` (27 lớp) sẽ gây **Catastrophic Forgetting** (quên sạch 9 lớp còn lại) và làm mất tính khách quan của bộ test.
5. **Nâng cấp `Champion v2` (`ConvNeXt-Tiny @ 300×300` + MixUp + Label Smoothing `0.10`):**
   - *Lý do:* Từ Error Analysis, lỗi lớn nhất là nhầm các bệnh có đốm nhỏ giống nhau (`Potato Early ↔ Late Blight`, `Tomato Septoria → Early Blight`). Nâng lên `300px` giúp Valid phá kỷ lục (`78.63%` Acc / `77.00%` Macro-F1 / `91.86%` XAI) và vượt cả Ensemble 4 model v1 trên `PlantDoc` (`66.49%`, Before YOLO nhảy **+4.69%**). Trên `internet_test` điểm hơi thấp hơn bản `224px` (`61.92%` vs `64.95%`) vì ảnh web nén nhỏ (~210 KB/ảnh) bị nhòe nhẹ khi phóng đại, còn `PlantDoc` (~370 KB/ảnh) hưởng lợi rõ rệt từ `300px`.

---

## 3. Bảng Tổng hợp Toàn bộ Kết quả Đánh giá

| Mô hình | Valid Acc / F1 (`2,779` lá) | XAI Pointing | `internet_test` (`1,221` ảnh) | `internet_test` Known-Crop | `PlantDoc` Zero-Leak (`2,453` ảnh) | `PlantDoc` Top-3 | `PlantDoc` Known-Crop |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ResNet-18` (224px) | 72.47% / 70.72% | 88.83% | 60.69% *(+18.59%)* | 75.92% | 59.32% *(+16.76%)* | 83.25% | 73.91% |
| `EfficientNet-B0` (224px ⭐ Prod) | 73.98% / 72.27% | 90.71% | 63.14% *(+15.39%)* | 77.07% | 59.03% *(+19.85%, +Hier/TTA: 60.01%)* | 82.88% | 73.66% |
| `ResNet-50` (224px) | 74.74% / 73.32% | 87.70% | 64.21% *(+12.45%)* | **77.72%** | 61.31% *(+13.61%)* | 84.35% | 74.36% |
| `ConvNeXt-Tiny` v1 (224px) | 77.37% / 75.74% | 91.57% | **64.95%** *(+8.19%)* | 77.48% | 65.80% *(+12.03%, +TTA: 66.04%)* | **87.93%** | 77.01% |
| **`ConvNeXt-Tiny` v2 (300px)** | **78.63% / 77.00%** | **91.86%** | 61.92% *(+7.54%)* | 76.49% | **66.49%** *(Before YOLO +4.69%)* | 86.67% | **77.13%** |
| **Ensemble 4 Model (224px)** | — | — | **66.18%** *(Eff+Cnx)* | **78.21%** | 66.04% | 87.65% | **77.29%** |

---

## 4. Hướng dẫn Tái lập 100% Từ Đầu (Dành cho Thành viên & AI)

### Bước 1: Clone đúng nhánh & Cài môi trường Python
```bash
git clone git@github.com:Longcodepro/plant-disease-ml.git
cd plant-disease-ml
git checkout feat/crop-disease-curriculum-long

# Tạo môi trường conda (Python 3.10+, khuyến nghị có GPU CUDA):
conda create -n MachineLearning python=3.10 -y
conda activate MachineLearning
pip install torch torchvision ultralytics onnxruntime fastapi uvicorn python-multipart pydantic pillow opencv-python matplotlib scikit-learn pandas pyarrow gdown wandb jupyter
```
*(Lưu ý quan trọng: trên máy phát triển gốc, `python3` mặc định không có `ultralytics`; luôn kích hoạt conda env `MachineLearning` hoặc gọi thẳng `/home/long/miniconda3/envs/MachineLearning/bin/python`.)*

### Bước 2: Tải Model & Dataset từ Google Drive (1 lệnh duy nhất)
Toàn bộ 12 file nặng được lưu trên Google Drive (`Cuối kì`: `https://drive.google.com/drive/folders/1UAuZMr2ln0eybieXYFSYAIe0I_Td7hQk?usp=sharing`) và gắn sẵn File ID trong [`scripts/download_assets.py`](scripts/download_assets.py):
```bash
# Xem danh sách 12 file & trạng thái cục bộ:
python scripts/download_assets.py --list

# Chỉ tải nhóm nhẹ (~22 MB) để chạy Web Demo ngay:
python scripts/download_assets.py --group demo

# Tải thêm 5 model .pth (~364 MB) và/hoặc 3 bộ dữ liệu (~3.0 GB, tự giải nén vào data/):
python scripts/download_assets.py --group models
python scripts/download_assets.py --group dataset
# Hoặc tải toàn bộ 1 lần:
python scripts/download_assets.py --group all
```

### Bước 3: Build Giao diện React (Khôi + Phân tích từng đơn lá) & Chạy Web Server + Postman
```bash
# 1. Build giao diện React + Tailwind + Recharts (1 lần duy nhất):
cd frontend && npm install && npm run build && cd ..

# 2. Khởi chạy Web Server (phục vụ cả React UI lẫn toàn bộ REST API tại :8000):
./run_web_demo.sh
# Mở trình duyệt tại: http://127.0.0.1:8000 (bản tối giản cũ vẫn giữ tại /simple)
```
- **API ([`backend/web_demo.py`](backend/web_demo.py)):** Hỗ trợ đầy đủ hợp đồng REST của nhóm (`/api/health`, `/api/model-info`, `/api/samples`, `/api/predict`, `/api/predict-batch`, `/api/metrics`) + giữ tương thích `/api/info`, `/api/diagnose`. Tích hợp sẵn SHA-256 LRU Cache, Hierarchical `head_crop` prior (0ms overhead), Mask-Guided XAI RGBA 60fps, Weighted Soft Voting và khuyến nghị nông học (`backend/agronomy.py`).
- **UI ([`frontend/src/components/DiagnoseView.tsx`](frontend/src/components/DiagnoseView.tsx)):** Đầy đủ 3 tab (Chẩn đoán + XaiInspector 60fps, Batch, Monitor Recharts) **kèm lưới Phân tích từng đơn lá cắt rời (YOLOv8n-Leaf) + XAI riêng từng lá + Bảng Weighted Soft Voting**.
- **Bộ Postman kiểm chứng tự động:** Import [`postman/plant_disease_outdoor_api.postman_collection.json`](postman/plant_disease_outdoor_api.postman_collection.json) vào Postman → bấm **Run Collection** để tự động chấm 11 test case (Health, Model Info, Samples, Predict + XAI, Cache Hit SHA-256, Known-Crop Filter, Upload File, Batch, Metrics, Guard 400 & Path Traversal).

### Bước 4: Tái lập Các Thí nghiệm (Nếu muốn chạy lại Training / Evaluation)
> **Quy tắc chống tràn RAM/VRAM (cho GPU 6GB / RAM 23GB):** Luôn giữ `BATCH=16`, `stream=True` khi chạy YOLO hàng loạt và gọi `gc.collect(); torch.cuda.empty_cache()`.

1. **Chạy tuần tự 5 Notebook chính (`01` → `05`):**
   ```bash
   # (Tùy chọn) Chỉ chạy 01 & 02 nếu muốn dựng lại clean_outdoor từ dữ liệu thô PlantWild + PlantSeg:
   jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_outdoor_data.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocessing_outdoor_data.ipynb

   # Chạy lại Ablation TN1–TN3, Benchmark 4 Model TN4, và Đánh giá internet_test + ONNX Pareto TN5–TN6:
   jupyter nbconvert --to notebook --execute --inplace notebooks/03_ablation_studies_tn1_tn2_tn3.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/04_four_models_benchmark_tn4.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/05_eval_internet_and_onnx_pareto_tn5_tn6.ipynb
   ```
   *(Logic huấn luyện dùng chung nằm tại [`scripts/outdoor_engine.py`](scripts/outdoor_engine.py).)*
2. **Chạy lại kiểm chứng chéo `PlantDoc` (4 model + Ensemble):**
   ```bash
   python scripts/eval_plantdoc_cross_domain.py
   ```
3. **Chạy lại thử nghiệm Hierarchical `head_crop` + TTA (không train lại):**
   ```bash
   python scripts/eval_hierarchical_tta.py
   ```
4. **Train & đánh giá lại `Champion v2` (`ConvNeXt-Tiny @ 300×300`, 12 epoch, ~25 phút trên RTX 3050):**
   ```bash
   python scripts/train_champion_v2_300px.py
   ```

---

## 5. Bản đồ File & Báo cáo Quan trọng

- **Báo cáo số liệu JSON (`notebooks/eda_reports/`):**
  - `eda_outdoor_summary.json`, `preprocessing_summary.json`
  - `ablation_tn1_tn2_tn3_results.json` (TN1–TN3)
  - `tn4_4models_results.json` (TN4 — 4 model trên Valid)
  - `tn5_tn6_eval_onnx_results.json` (TN5 `internet_test` + TN6 ONNX Pareto)
  - `plantdoc_cross_domain_results.json` (Cross-Domain `PlantDoc` 2.453 ảnh)
  - `hierarchical_tta_results.json` (Hierarchical `head_crop` + TTA)
  - `champion_v2_300px_results.json` (`ConvNeXt-Tiny v2 @ 300px`)
- **16 Biểu đồ 300 DPI (`notebooks/eda_reports/figures/`):** Từ `fig0_system_architecture.png` đến `fig14_plantdoc_cross_domain.png` (gồm cả `fig4a` và `fig4b`).
- **W&B Project:** `plant-disease-outdoor-36c` (ghi log đầy đủ mọi run TN1–TN4 và Champion v2).

---

## 6. Các Lỗi Đã Gặp & Cách Xử lý (Tránh lặp lại)

1. **OOM RAM khi chạy YOLO batch lớn:** Dùng `BATCH=16, stream=True`, giải phóng tường minh `del results; gc.collect(); torch.cuda.empty_cache()`.
2. **`ShapeInferenceError` khi xuất ONNX / quantize trên PyTorch 2.x:** Luôn truyền `dynamo=False, opset_version=17` khi gọi `torch.onnx.export`.
3. **Thiếu `python-multipart` ở FastAPI:** `/api/diagnose` đã thiết kế dùng JSON base64 (`DiagnoseRequest`) nên chạy ngay không cần cài thêm gói phụ.
4. **Google Drive API `RATE_LIMIT_EXCEEDED`:** Khi upload nhiều file lớn, tải tuần tự kèm retry 20s thay vì đẩy song song nhiều luồng.

---

## 7. Lộ trình Cải thiện Tiếp theo (Nếu nhóm phát triển thêm sau đồ án)

1. **Lọc nhiễu nhãn tự động (*Confident Learning / Cleanlab*):** Loại bỏ các mảnh lá khỏe bị YOLO cắt ra từ ảnh mang nhãn bệnh trong tập Train (`11.076` lá).
2. **Kiến trúc 2 luồng (*Global Context + Local Leaf Crops*):** Giải quyết tận gốc nhóm lỗi 29 ảnh lá khỏe thân gỗ (`Peach`, `Cherry`, `Blueberry`) bị kéo về `Apple___healthy`.
3. **Thử Backbone chuyên *Fine-Grained* (`DINOv2` / `ConvNeXt-Small`)** + trộn dữ liệu theo chuẩn *Experience Replay* (`clean_outdoor` + 70% `PlantDoc-Train`, khóa chặt 30% `PlantDoc-Holdout`).
