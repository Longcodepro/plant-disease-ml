# 🌿 Plant Disease Diagnosis in the Wild — Chẩn Đoán Bệnh Lá Cây Ngoài Trời (36 Lớp / 14 Loài Cây)

Hệ thống chẩn đoán bệnh lá cây **100% ngoài trời (*in-the-wild*)** trên **36 lớp bệnh & khỏe mạnh thuộc 14 loài cây trồng**, được thiết kế theo tư duy **Data-Centric AI & ML Systems** (*Designing Machine Learning Systems* — Chip Huyen; *Hands-On Machine Learning* — Aurélien Géron).

Thay vì huấn luyện trên ảnh phòng thí nghiệm nền xám (PlantVillage) dễ tụt mạnh khi ra đồng ruộng (*Domain Shift*), nhánh `feat/crop-disease-curriculum-long` xây dựng trọn vẹn chuỗi **5 Notebook + 6 Thí nghiệm có đối chứng (`TN1` → `TN6`)**:
- **Tách lá tự động (YOLOv8n-Leaf)** + lọc bỏ ảnh quả/nhiễu nền và mảnh lá quá nhỏ (`<128px`).
- **Học tuần tự 2 giai đoạn (*2-Stage Curriculum*) + Đa nhiệm (*Multi-Task Crop-Disease*)** giúp mô hình hiểu loài cây trước rồi mới chẩn đoán bệnh.
- **Giám sát chú ý bằng Mặt nạ vùng bệnh (*Mask-Guided XAI Loss* từ PlantSeg)** ép mô hình nhìn đúng vào đốm nấm/vết bệnh trên lá thay vì nền đất.
- **Bỏ phiếu mềm có trọng số chất lượng lá (*Weighted Soft Voting*: `w_i = Area_i × log(1 + Sharpness_i)`)** khi suy luận trên ảnh nhiều lá ngoài trời (`internet_test`).
- **Tối ưu triển khai Pareto (ONNX FP32)** & **Web Demo nền trắng tối giản** hiển thị trực quan đủ 4 bước chẩn đoán kèm bản đồ nhiệt XAI.

![Kiến trúc tổng thể hệ thống](notebooks/eda_reports/figures/fig0_system_architecture.png)

---

## 1. Dữ liệu & Chống Rò Rỉ (Zero Data Leakage)

Toàn bộ dữ liệu được kiểm toán và làm sạch qua [`notebooks/01_eda_outdoor_data.ipynb`](notebooks/01_eda_outdoor_data.ipynb) và [`notebooks/02_preprocessing_outdoor_data.ipynb`](notebooks/02_preprocessing_outdoor_data.ipynb):

| Thành phần | Nguồn & Cách tổ chức | Quy mô thực tế |
|---|---|---|
| **Tập ảnh lá gốc** | `PlantWild` (89 lớp, 18.542 ảnh) tách thành `PlantWild_35` (35 lớp khớp chuẩn) + `PlantWild_54` (54 lớp ngoài) + bổ sung 1 lớp thiếu `Orange___healthy` từ `AgML Orange Leaf` (547 ảnh) | **36 lớp / 14 loài cây** |
| **Mặt nạ vùng bệnh (Mask XAI)** | `PlantSeg` (`LFTTim/plantseg_disease_segmentation`, 22 lớp bệnh có pixel mask khớp nhãn) | **2.715 ảnh khớp** (2.680 ảnh duy nhất) |
| **Tập lá sạch sau YOLO (`data/clean_outdoor/`)** | Lọc bỏ ảnh chỉ có quả, loại crop `<128px`, cắt đồng bộ lá + mask nhị phân, chia 80/20 **gom nhóm theo ảnh nguồn (*Group Split*)** | **13.855 lá sạch** (`Train: 11.076` [2.549 có mask], `Valid: 2.779` [700 có mask]) |
| **Tập kiểm thử ngoài trời độc lập (`data/internet_test/`)** | 1.221 ảnh chụp thực tế tải từ Internet (34 lớp gốc), kiểm tra trùng lặp **MD5 = 0%** với cả `PlantWild` và `PlantSeg` | **1.221 ảnh** (tuyệt đối không chạm khi train) |

![Phân phối dữ liệu 36 lớp](notebooks/eda_reports/figures/fig3_36class_distribution.png)

---

## 2. Kết quả 6 Thí nghiệm Đối chứng (`TN1` → `TN6`)

Tất cả thí nghiệm đều chạy trên cùng phần cứng (**NVIDIA RTX 3050 6GB**), cùng seed, cùng `manifest.csv` và ghi log đầy đủ lên Weights & Biases (`plant-disease-outdoor-36c`).

### 2.1. Thí nghiệm bóc tách trên `ResNet-18` ([`notebooks/03_ablation_studies_tn1_tn2_tn3.ipynb`](notebooks/03_ablation_studies_tn1_tn2_tn3.ipynb))

| Thí nghiệm | Mục tiêu kiểm chứng | Cấu hình đối chứng | Kết quả nổi bật | Kết luận chọn |
|---|---|---|---|---|
| **TN1** | Chiến lược đóng băng trọng số | `fc_only` (50.30% F1) vs `last_block` (68.86% F1) vs **`full_difflr` (70.52% F1)** | Mở khóa toàn mạng với Differential LR vượt xa 2 phương án còn lại | **Chọn `full_difflr`** |
| **TN2** | Học phẳng vs Học tuần tự 2 giai đoạn | Flat 36c (70.52% F1) vs 2-Stage (70.69% F1) vs **2-Stage + Multi-Task (70.88% F1, 84.71% Crop Acc)** | Học nhận diện 14 loài cây trước rồi mở rộng 36 lớp kèm nhánh phụ loại cây giúp hội tụ tốt hơn | **Chọn 2-Stage + Multi-Task (`0.25`)** |
| **TN3** | Giám sát chú ý bằng Mask vùng bệnh (`PlantSeg`) | Không Mask (`XAI Pointing = 83.98%`) vs **Có Mask Loss `0.20` (`XAI Pointing = 90.40%`)** | Tăng **+6.42%** độ chính xác nhìn đúng vùng bệnh trên lá | **Chọn Mask XAI Loss (`0.20`)** |

![So sánh bản đồ nhiệt XAI trước và sau Mask Loss](notebooks/eda_reports/figures/fig10_tn3_mask_xai_comparison.png)

### 2.2. Benchmark công bằng 4 Kiến trúc ([`notebooks/04_four_models_benchmark_tn4.ipynb`](notebooks/04_four_models_benchmark_tn4.ipynb))

Cả 4 kiến trúc đều huấn luyện cùng 1 công thức thắng cuộc từ TN1–TN3 (**Stage 1:** 5 epoch 14 loài cây → **Stage 2:** 10 epoch 36 lớp + Multi-Task `0.25` + Mask XAI `0.20`, Differential LR):

| Kiến trúc | Val Acc (Single Leaf) | **Val Macro-F1** | XAI Pointing Game |
|---|---:|---:|---:|
| **ConvNeXt-Tiny** | **77.37%** | **75.74%** | **91.57%** |
| **ResNet-50** | 74.74% | 73.32% | 87.70% |
| **EfficientNet-B0** | 73.98% | 72.27% | 90.71% |
| **ResNet-18** | 72.47% | 70.72% | 88.83% |

### 2.3. Kiểm thử thực địa `internet_test` & Tối ưu Pareto ONNX ([`notebooks/05_eval_internet_and_onnx_pareto_tn5_tn6.ipynb`](notebooks/05_eval_internet_and_onnx_pareto_tn5_tn6.ipynb))

**TN5 — Hiệu quả của YOLO + Weighted Soft Voting (`Area × log(1 + Sharpness)`) trên 1.221 ảnh ngoài trời:**

| Kiến trúc | Trước YOLO (Ảnh gốc) | Hard Voting | Equal Soft Voting | **Weighted Soft Voting** | Cải thiện | **Known-Crop (Biết loại cây)** |
|---|---:|---:|---:|---:|---:|---:|
| **ConvNeXt-Tiny** | 56.76% | 62.90% | 64.62% | **64.95%** | +8.19% | 77.48% |
| **ResNet-50** | 51.76% | 62.65% | 63.88% | **64.21%** | +12.45% | **77.72%** |
| **EfficientNet-B0 ⭐** | 47.75% | 61.10% | 62.49% | **63.14%** | +15.39% | **77.07%** |
| **ResNet-18** | 42.10% | 58.64% | 60.20% | **60.69%** | +18.59% | 75.92% |

> **Phát hiện thực nghiệm TN6 (ONNX & Lượng tử hóa):**
> - Lượng tử hóa **Dynamic INT8 (`QUInt8` không hiệu chuẩn)** trên các lớp `Conv2d` làm sụp đổ độ chính xác của CNN (`1.6% – 10.4%` độ khớp).
> - Trong khi đó, **`EfficientNet-B0` bản ONNX FP32** đạt điểm cân bằng **Pareto tối ưu nhất**: chỉ **`15.53 MB`** (nhẹ hơn ConvNeXt-Tiny **6.8×**), suy luận CPU chỉ **`6.59 ms/lá`** (nhanh hơn ConvNeXt-Tiny **5.2×**), **100% không mất độ chính xác** và chỉ kém ConvNeXt-Tiny `0.41%` ở chế độ Known-Crop (`77.07%` vs `77.48%`). Do đó `EfficientNet-B0` FP32 được đóng gói thành model Production (`models/production_best.onnx`).

![Biểu đồ Pareto Chi phí vs Độ chính xác](notebooks/eda_reports/figures/fig13_tn6_pareto_cost_vs_acc.png)

### 2.4. Kiểm chứng chéo Zero-Shot trên `PlantDoc` (2.453 ảnh thực địa) & Nâng cấp `Champion v2 (300px)`

Để kiểm chứng khả năng tổng quát hóa chéo (*Cross-Domain*), toàn bộ 4 kiến trúc TN4 + bản nâng cấp **Champion v2 (`ConvNeXt-Tiny @ 300×300`, 12 epoch, MixUp + Label Smoothing `0.10`)** được chấm độc lập trên [`Project-AgML/plant_doc_classification`](https://huggingface.co/datasets/Project-AgML/plant_doc_classification) sau khi **lọc sạch 100% ảnh trùng MD5** với tập Train (`2.569` ảnh gốc → loại `106` ảnh trùng MD5 + `8` trùng nội bộ + `2` ngoài 36 lớp → còn **2.453 ảnh hoàn toàn mới**, 27 lớp khớp 1-1):

| Kiến trúc | Trước YOLO | **YOLO + W-Vote** | Cải thiện | `+TTA + Hier` | **Top-3 (36 lớp)** | **Known-Crop** |
|---|---:|---:|---:|---:|---:|---:|
| **`EfficientNet-B0` (224px)** | 39.18% | 59.03% | **+19.85%** | 60.01% | 82.88% | 73.66% |
| **`ResNet-18` (224px)** | 42.56% | 59.32% | +16.76% | 59.56% | 83.25% | 73.50% |
| **`ResNet-50` (224px)** | 47.70% | 61.31% | +13.61% | 61.56% | 84.35% | 74.32% |
| **`ConvNeXt-Tiny` (224px)** | 53.77% | 65.80% | +12.03% | 66.04% | **87.93%** | 77.01% |
| **🏆 `ConvNeXt-Tiny v2` (300px + MixUp)** | **58.46%** | **66.45%** | +7.99% | **66.49%** | 86.67% | **77.13%** |
| **🏆 Ensemble 4 Model (224px)** | — | 66.04% | — | — | **87.65%** | **77.29%** |

- **Trên tập Valid (`clean_outdoor`, 2.779 lá):** `Champion v2 (300px)` phá kỷ lục mới với **`Val Acc = 78.63%`** (+1.26% so với v1), **`Val Macro-F1 = 77.00%`** (+1.26%) và **`XAI Pointing Game = 91.86%`** (đỉnh `92.43%` ở Ep 11).
- **Error Analysis (`internet_test`):** 2 nhóm lỗi lớn nhất là (1) lá khỏe các cây thân gỗ (`Peach`, `Cherry`, `Blueberry`) dễ bị kéo về `Apple___healthy` (29 ảnh), và (2) các cặp bệnh anh em trên cùng 1 loài (`Potato Early ↔ Late Blight` 14 ảnh, `Tomato Septoria → Early Blight` 11 ảnh, `Apple Black Rot → Cedar Rust` 8 ảnh).

![Kiểm chứng chéo trên 3 bộ dữ liệu và PlantDoc Zero-Leak](notebooks/eda_reports/figures/fig14_plantdoc_cross_domain.png)

---

## 3. Hướng dẫn Chạy nhanh & Tải Model/Dataset từ Google Drive

> Các file nặng (model `.pth`/`.onnx` và bộ ảnh dataset) **không lưu trên Git** mà được lưu trữ tập trung trên Google Drive (thư mục `Cuối kì` gồm 3 thư mục con: `Wed demo`, `Models`, `Dataset`).

### Bước 1: Tải tài nguyên từ Google Drive
```bash
# Tải nhanh nhóm bắt buộc để chạy Web Demo (~22 MB):
python scripts/download_assets.py --group demo

# Hoặc tải thêm 4 model tốt nhất TN4 (~257 MB) / bộ dữ liệu sạch (~2.15 GB):
python scripts/download_assets.py --group models
python scripts/download_assets.py --group dataset
# Hoặc tải toàn bộ:
python scripts/download_assets.py --group all
```

### Bước 2: Khởi chạy Web Demo nền trắng tối giản
```bash
./run_web_demo.sh
```
Mở trình duyệt tại **http://127.0.0.1:8000**, tải lên bất kỳ ảnh lá cây ngoài trời nào để quan sát trọn vẹn 4 bước:
1. **Ảnh gốc + Khung YOLO** phát hiện từng chiếc lá.
2. **Từng chiếc lá cắt rời + Bản đồ nhiệt XAI** chỉ rõ vùng bệnh + nhãn dự đoán từng lá.
3. **Bảng Weighted Soft Voting** (diện tích, độ nét, trọng số `w_i`, điểm đóng góp).
4. **Kết luận cuối cùng** (hỗ trợ tùy chọn lọc theo loại cây Known-Crop).

---

## 4. Phân tích Điểm nghẽn & Phương án Đề xuất Cải thiện (Roadmap Tiếp theo)

Từ kết quả thực nghiệm (`~63–65%` tự do 36 lớp vs `~77.5%` khi biết loại cây trên `internet_test`), có **3 nút thắt cốt lõi** và lộ trình cải thiện cụ thể theo tư duy *Error Analysis* & *Data-Centric AI*:

### 4.1. Nút thắt #1 — Nhầm loài cây khi chỉ nhìn cận cảnh 1 chiếc lá (mất ~13%)
- **Nguyên nhân:** Khi YOLO cắt sát từng chiếc lá đơn lẻ, mô hình mất bối cảnh thân/cành/tán nên dễ nhầm các loài họ hàng gần (ví dụ: Cà chua ↔ Khoai tây cùng họ Cà; Táo ↔ Đào ↔ Anh đào). Bằng chứng là khi chỉ biết trước loại cây (`Known-Crop`), điểm vọt ngay từ **~64% → ~77.5%**.
- **Phương án đề xuất:**
  1. **Phân loại phân cấp (*Hierarchical Softmax*):** Thay vì để 36 lớp cạnh tranh phẳng, tính xác suất có điều kiện `P(bệnh) = P(loài cây) × P(bệnh | loài cây)` kết hợp trực tiếp nhánh Crop ở Stage 1.
  2. **Kiến trúc 2 luồng (*Global Context + Local Leaf Crops*):** Cho mô hình kết hợp thêm đặc trưng từ ảnh toàn cảnh gốc (thấy tán lá, cuống, quả) cùng với các lá cắt rời từ YOLO.

### 4.2. Nút thắt #2 — Nhiễu nhãn "lá khỏe nằm trong ảnh bệnh" & Độ phân giải đầu vào
- **Nguyên nhân:** Ảnh thu thập ngoài trời thường có 4–6 lá trong 1 khung hình; khi ảnh mang nhãn bệnh, YOLO cắt ra cả những chiếc **lá khỏe** bên cạnh và vô tình gán nhãn bệnh cho chúng. Bên cạnh đó, `224×224` làm mờ các đốm nấm/nhện đỏ kích thước nhỏ, và Stage 2 hiện mới huấn luyện **10 epoch** để benchmark nhanh.
- **Phương án đề xuất (tác động mạnh nhất):**
  1. **Lọc nhiễu nhãn tự động (*Confident Learning / Cleanlab*):** Dùng chính mô hình hiện tại quét lại tập Train (`11.076` lá) để phát hiện và loại bỏ/sửa các mảnh cắt bị "lá khỏe mang nhãn bệnh".
  2. **Tăng độ phân giải lên `300×300` hoặc `384×384`** để giữ sắc nét triệu chứng đốm bệnh nhỏ.
  3. **Huấn luyện dài hơn (25–30 epoch) + Chống nhiễu nhãn:** Kết hợp **Label Smoothing**, **MixUp / CutMix** và **Cosine Annealing** để mô hình không học thuộc nhãn nhiễu.

### 4.3. Nút thắt #3 — Nâng cấp Backbone & Suy luận Server
- **Phương án đề xuất:**
  1. **Backbone chuyên ảnh chi tiết (*Fine-Grained Vision*):** Thử nghiệm **DINOv2** hoặc **ConvNeXt-Small / EVA-02** (đặc biệt mạnh về phân biệt vân lá và cấu trúc đốm bệnh).
  2. **Test-Time Augmentation (TTA) & Ensemble:** Kết hợp lật ngang/xoay nhẹ lúc dự đoán và ghép xác suất 2 kiến trúc khác họ (**ConvNeXt-Tiny + EfficientNet-B0**) để tăng thêm `+2% – 3%` miễn phí mà không cần thêm dữ liệu.
  3. **Error Analysis chi tiết:** Chạy bảng ma trận nhầm lẫn Top-10 cặp lớp sai nhiều nhất trên `internet_test` trước khi triển khai vòng cải tiến mới.

---

## 5. Cấu trúc Thư mục Chính trên Branch

```text
plant-disease-ml/
├── notebooks/
│   ├── 01_eda_outdoor_data.ipynb                  # EDA PlantWild + AgML + PlantSeg + YOLO audit
│   ├── 02_preprocessing_outdoor_data.ipynb        # Lọc quả, cắt lá + mask đồng bộ, chia 80/20 chống rò rỉ
│   ├── 03_ablation_studies_tn1_tn2_tn3.ipynb      # Đối chứng TN1 (Freezing), TN2 (Curriculum), TN3 (Mask XAI)
│   ├── 04_four_models_benchmark_tn4.ipynb         # Benchmark công bằng 4 kiến trúc (TN4)
│   ├── 05_eval_internet_and_onnx_pareto_tn5_tn6.ipynb # Đánh giá internet_test (TN5) + ONNX Pareto (TN6)
│   └── eda_reports/figures/                       # 15 biểu đồ 300 DPI chuẩn báo cáo khoa học
├── scripts/
│   ├── outdoor_engine.py                          # Engine dùng chung cho train/eval 2-Stage + Multi-Task + Mask XAI
│   ├── download_assets.py                         # Tự động tải model & dataset từ Google Drive
│   ├── download_plantseg.py                       # Tải dữ liệu PlantSeg từ HuggingFace
│   └── add_missing_healthy_classes.py             # Bổ sung Squash___healthy & Orange___healthy
├── backend/
│   ├── web_demo.py                                # FastAPI phục vụ Web Demo (YOLO + ONNX + XAI + Soft Voting)
│   └── static/index.html                          # Giao diện Web Demo nền trắng tối giản
├── run_web_demo.sh                                # Script khởi chạy nhanh Web Demo tại :8000
├── CONTEXT.md                                     # Hồ sơ ngữ cảnh đầy đủ toàn bộ quá trình thực hiện branch này
└── README.md                                      # Tài liệu tổng quan dự án
```
