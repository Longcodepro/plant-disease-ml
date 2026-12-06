# Báo Cáo Thống Kê Chi Tiết 10 Thí Nghiệm (`feat/fair-team-benchmark-long`)

Tài liệu này tổng hợp đầy đủ số liệu gốc từ 10 thí nghiệm (`Exp 1` → `Exp 10`) cùng mốc đối sánh công bằng (`Fair Stage 2`) đã thực hiện trong thư mục `notebooks/eda_reports/`.

```mermaid
flowchart TD
    G1["Giai đoạn I (Exp 1 - 4): Mổ xẻ ResNet-18 + PlantDoc (28/38 lớp)"] --> G2["Giai đoạn II (Exp 5 - 6): Bổ sung PlantWild (34/38 lớp) + Đổi sang ConvNeXt & YOLO Backbone"]
    G2 --> FB["Mốc chuẩn Fair Stage 2: Đánh giá đồng nhất 4 kiến trúc trên 5 kịch bản"]
    FB --> G3["Giai đoạn III (Exp 7 - 10): Tiền xử lý, Ngưỡng YOLO, Strong Aug & Giáo trình 2 Giai đoạn"]
```

> **Quy ước đọc bảng số liệu:**
> - **Giai đoạn I & II (`Exp 1` – `Exp 6`):** Đánh giá trên **3 tập kiểm thử**: `Lab Clean` (`dataset_v2`, 2,806 ảnh), `PlantDoc` (236 ảnh thực địa, phủ 28 lớp), và `Internet` (1,352 ảnh thực tế đủ 38 lớp — tách riêng nhóm **28 lớp có PlantDoc** và **10 lớp thiếu PlantDoc**).
> - **Giai đoạn III (`Exp 7` – `Exp 10`):** Đánh giá mở rộng trên **5 kịch bản**: `Lab Clean` (2,806), `Mobile Stress` (2,806 ảnh nhiễu/tối giả lập điện thoại), `PlantDoc` (236), `PlantWild Test` (799 ảnh thực địa, phủ 34 lớp), và `Internet` (1,352 ảnh — theo dõi sát **3 lớp chỉ có ảnh Lab** `missing3_labonly`).

---

## Giai Đoạn I: Khám Phá Đặc Trưng & Tinh Chỉnh ResNet-18 (`Exp 1` → `Exp 4`)

### Thí nghiệm 1: Kiểm chứng thân mạng ResNet-18 đóng băng (Chưa học bệnh lá cây)
- **Nguồn dữ liệu:** `exp1_results.json` | Script: `scripts/exp1_utils.py`
- **Thiết lập:** Đóng băng cứng 17 tầng tích chập đầu của ResNet-18, so sánh trọng số **Ngẫu nhiên (`weights=None`)** với trọng số **Gốc ImageNet (`IMAGENET1K_V1`)** thông qua bản đồ nhiệt (Heatmap), độ tách cụm Cosine và bộ dò tuyến tính (`Linear Probe` / `k-NN`).

| Tiêu chí đo đạc | Chế độ | Lab Clean (`dataset_v2`) | Thực địa (`plantdoc`) | Thực tế (`internet`) |
| :--- | :---: | :---: | :---: | :---: |
| **Tỷ lệ năng lượng rơi đúng vào lá (ImageNet)** | Trước YOLO | 94.55% (Đỉnh: 100%) | 83.09% (Đỉnh: 93.33%) | 74.27% (Đỉnh: 85.00%) |
| **Khoảng cách tách cụm Cosine (`separation_gap`)** | Ngẫu nhiên (Trước / Sau YOLO) | 0.0022 / 0.0023 | 0.0023 / 0.0011 | 0.0005 / 0.0005 |
| **Khoảng cách tách cụm Cosine (`separation_gap`)** | ImageNet (Trước / Sau YOLO) | **0.1031 / 0.1016** | **0.0688 / 0.0635** | **0.0475 / 0.0423** |
| **k-NN Probe Top-1 (%)** | Ngẫu nhiên (Trước / Sau YOLO) | 48.15% / 44.90% | 7.63% / 4.66% | 5.10% / 4.88% |
| **k-NN Probe Top-1 (%)** | ImageNet (Trước / Sau YOLO) | 84.85% / 83.71% | 17.37% / 21.61% | 12.20% / 14.28% |
| **Linear Probe Top-1 (%)** | Ngẫu nhiên (Trước / Sau YOLO) | 31.33% / 29.97% | 4.24% / 5.51% | 3.92% / 4.22% |
| **Linear Probe Top-1 (%)** | ImageNet (Trước / Sau YOLO) | **89.74% / 89.52%** | **19.92% / 24.15%** | **14.79% / 16.64%** |

- **Kết luận Exp 1:** Trọng số có sẵn từ ImageNet vượt xa mạng khởi tạo từ đầu (`89.74%` vs `31.33%` ở Lab), nhưng vì ImageNet chưa từng học triệu chứng bệnh lá cây và bị nhiễu nền ngoài vườn (25.7% năng lượng rơi ra ngoài lá trên Internet), nếu đóng băng thân mạng thì ra thực tế chỉ đạt `16% – 24%`.

---

### Thí nghiệm 2: Đối chứng 3 chiến lược mở khóa tầng (Fine-Tuning Ablation)
- **Nguồn dữ liệu:** `exp2_results.json` | Script: `scripts/run_exp2_ablation.py`
- **Thiết lập:** Xuất phát từ ResNet-18 đã học chuẩn phòng Lab (`run_02_lab`), huấn luyện thích nghi trên tập trộn cân bằng 38 lớp (PlantDoc 28 lớp + Lab). So sánh 3 mức mở khóa tham số:
  - **Nhánh A (`fc_only`):** Đóng băng 17 tầng Conv, chỉ mở tầng `fc` cuối (`19,494` tham số).
  - **Nhánh B (`layer4_fc`):** Đóng băng 13 tầng đầu, mở `layer4 + fc` (`8,413,222` tham số).
  - **Nhánh C (`full_slow`):** Mở toàn bộ 18 tầng với tốc độ học chậm (`11,196,006` tham số).

| Mô hình / Nhánh | Best Val F1 | Lab Clean (Trước / Sau YOLO) | PlantDoc (Trước / Sau YOLO) | Internet Toàn bộ (Trước / Sau YOLO) | Internet: 28 Lớp có Thực địa (Sau YOLO) | Internet: 10 Lớp thiếu Thực địa (Sau YOLO) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mốc neo `run_02_lab` (Thuần Lab)** | — | **99.07% / 99.14%** | 27.97% / 35.17% | 17.46% / 23.45% | 21.70% | **28.70%** |
| **Nhánh A (`fc_only`)** | 65.03% (Ep 7) | 98.40% / 98.11% | 37.29% / 48.31% | 22.41% / 33.36% | 39.05% | 16.27% |
| **Nhánh B (`layer4_fc`)** | 71.91% (Ep 8) | 98.29% / 98.36% | 45.76% / 59.75% | 25.37% / 40.31% | 49.70% | 12.13% |
| **Nhánh C (`full_slow`)** | **72.12% (Ep 7)** | 98.50% / 98.61% | **46.19% / 61.86%** | **25.37% / 41.72%** | **51.18%** | 13.31% |

- **Kết luận Exp 2:** Mở toàn bộ 18 tầng học chậm (**Nhánh C**) giúp đặc trưng thích nghi tốt nhất (`PlantDoc` tăng từ `35.17%` lên `61.86%`). Tuy nhiên phát hiện ra **"bẫy học vẹt nền"**: vì 10 lớp thiếu chỉ có ảnh nền xám Lab, mô hình học mẹo *"hễ thấy nền ngoài trời là loại trừ 10 lớp này"*, làm độ chính xác 10 lớp đó trên Internet tụt ngược từ `28.70%` xuống `13.31%`!

---

### Thí nghiệm 3: Khử học vẹt nền bằng Ghép nền ngoài trời (`Background Swap`) + TTA
- **Nguồn dữ liệu:** `exp3_results.json` | Script: `scripts/run_exp3_domain_mix.py`
- **Thiết lập:** Kế thừa cấu hình Nhánh C (`full_slow`), tách lá nền xám của tập Lab và dán lên **95 mảng nền tự nhiên** cắt từ rìa ảnh ngoại cảnh, kết hợp lật ảnh lúc kiểm thử (`TTA`).

| Chế độ đánh giá (`exp3_bgswap_best.pth`, Val F1: 72.17%) | Lab Clean (Trước / Sau YOLO) | PlantDoc (Trước / Sau YOLO) | Internet Toàn bộ (Trước / Sau YOLO) | Internet: 28 Lớp có Thực địa (Sau YOLO) | Internet: 10 Lớp thiếu Thực địa (Sau YOLO) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Không TTA (`eval_no_tta`)** | 97.68% / 97.79% | 50.42% / 60.17% | 28.11% / 43.64% | 52.47% | **17.16%** *(+3.85% so với Exp 2)* |
| **Có TTA (`eval_with_tta`)** | **97.97% / 98.08%** | 49.15% / **62.29%** | **28.33% / 43.86%** | **53.06%** | 16.27% |

- **Kết luận Exp 3:** Ghép nền tự nhiên giảm bớt hiện tượng kỳ thị các lớp phòng Lab và đẩy điểm Internet sau YOLO lên `43.86%`, nhưng nền cắt ghép nhân tạo vẫn chưa thể thay thế hoàn toàn ánh sáng nắng/bóng thật trên bề mặt phiến lá.

---

### Thí nghiệm 4: ResNet-18 Champion (14 Epochs + 3-View TTA) & Chiến lược gom lá YOLO
- **Nguồn dữ liệu:** `exp4_champion_results.json` & `exp4_yolo_filtering_ablation.json` | Script: `scripts/train_final_champion.py`
- **Thiết lập:** Hội tụ tinh hoa Exp 1–3 huấn luyện 14 epochs (`Val F1 = 73.37%`), dùng TTA 3 góc nhìn (Gốc + Lật ngang + Cắt tâm 88%), xuất ONNX INT8 và thử 4 cách tổng hợp khi YOLO cắt ra nhiều lá trong 1 bức ảnh.

| Phương pháp đánh giá / Gom lá sau YOLO | Lab Clean | PlantDoc | Internet Toàn bộ | Internet (28 Lớp / 10 Lớp thiếu) |
| :--- | :---: | :---: | :---: | :---: |
| **Chuẩn 1 góc nhìn (Trước / Sau YOLO `mean_all`)** | 97.90% / 97.90% | 51.69% / 63.98% | 27.44% / 43.12% | 52.17% / 15.98% |
| **3-View TTA + Trung bình mọi lá (`mean_all`)** | 98.18% / 98.29% | 54.24% / 66.10% | 29.36% / 44.97% | 54.14% / 17.46% |
| **3-View TTA + Chỉ lấy 3 lá to nhất (`top3_largest`)** | 98.29% | 66.95% | 44.97% | 53.25% / 20.12% |
| **3-View TTA + Chỉ lấy 1 lá to nhất (`top1_largest`)** | 98.25% | 67.37% | 42.60% | 49.90% / **20.71%** |
| **3-View TTA + Trọng số theo diện tích (`area_weighted`)** | **98.29%** | **68.22%** | **46.08%** | **55.03%** / 19.23% |

- **Kết luận Exp 4:** Gom dự đoán theo diện tích lá (`area_weighted`) thắng rõ rệt vì ưu tiên chiếc lá chính chụp gần ống kính và giảm tiếng nói của các mẩu lá nhỏ mờ ở hậu cảnh (`PlantDoc` đạt `68.22%`, `Internet` đạt `46.08%`).

---

## Giai Đoạn II: Mở Rộng Dữ Liệu Thực Địa `PlantWild` & Đổi Kiến Trúc (`Exp 5` → `Exp 6`)

### Thí nghiệm 5: Bổ sung bộ ảnh ngoại cảnh `PlantWild` (34 lớp) & Nâng cấp lên `ConvNeXt-Tiny`
- **Nguồn dữ liệu:** `exp5_plantwild_convnext_results.json` | Script: `scripts/train_plantwild_models.py`
- **Thiết lập:** Đưa thêm dữ liệu ngoại cảnh `PlantWild` (lấp thêm các lớp mà `PlantDoc` bị khuyết, nâng độ phủ thực địa lên 34/38 lớp) và so sánh `ResNet-18` với kiến trúc hiện đại `ConvNeXt-Tiny` (28M tham số, kernel tích chập rộng `7x7`).

| Mô hình | Best Val F1 | Lab Clean (Trước / Sau YOLO+TTA) | PlantDoc (Trước / Sau YOLO+TTA) | Internet Toàn bộ (Trước / Sau YOLO+TTA) | Internet: 28 Lớp cũ (Trước / Sau) | Internet: 10 Lớp thiếu cũ (Trước / Sau) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 + PlantWild** | 80.44% (Ep 9) | **98.15% / 98.11%** | 58.05% / 56.78% | 47.71% / 49.78% | 50.20% / 51.87% | 40.24% / **43.49%** |
| **ConvNeXt-Tiny + PlantWild** | **83.22% (Ep 7)** | 95.65% / 95.97% | **67.37% / 63.98%** | **58.80% / 56.73%** | **62.03% / 59.37%** | **49.11% / 48.82%** |

- **Kết luận Exp 5:** Hai bước nhảy vọt lớn nhất từ đầu dự án:
  1. Nhờ có ảnh thực địa thật từ `PlantWild`, nhóm 10 lớp từng bị liệt ở Exp 4 (`19.23%`) tăng vọt gấp hơn 2 lần lên **`43.49% – 49.11%`**.
  2. `ConvNeXt-Tiny` kéo điểm toàn cục `Internet` từ `49.78%` vọt lên **`58.80%`** nhờ vùng nhìn rộng `7x7` bắt được hình dáng tổng thể của lá cây tốt hơn ResNet-18.

---

### Thí nghiệm 6: Thử dùng thân mạng phát hiện lá `YOLOv8n` làm bộ phân loại 38 bệnh
- **Nguồn dữ liệu:** `exp6_yolo_backbone_results.json` | Script: `scripts/run_yolo_backbone_exp.py`
- **Thiết lập:** Kiểm tra giả thuyết *"Liệu bộ khung YOLOv8n (`1.28M` tham số) vốn đã nhận diện lá rất giỏi có thể kiêm luôn việc phân loại 38 bệnh cho nhẹ máy không?"* trên cùng tập dữ liệu của Exp 5.

| Giai đoạn của YOLOv8n Backbone (`1.28M` params) | Lab Clean (Trước / Sau YOLO) | PlantDoc (Trước / Sau YOLO) | Internet Toàn bộ (Trước / Sau YOLO) |
| :--- | :---: | :---: | :---: |
| **Đóng băng thân YOLO (`Linear Probe`, 0 epoch bệnh)** | 48.61% / 47.36% | 7.20% / 11.44% | 4.96% / 7.32% |
| **Mở khóa Fine-tune 10 epochs (`Val F1 = 58.39%`)** | **75.55% / 76.09%** | **49.58% / 45.34%** | **36.09% / 36.32%** |

- **Kết luận Exp 6:** Thân YOLO Detector ban đầu được dạy gom tất cả các loại lá về chung 1 nhãn `"leaf"`, nên nó chủ động xóa bỏ sự khác biệt giữa các loài cây (`Linear Probe` ở Lab chỉ đạt `48.61%` so với `89.74%` của ImageNet). Kể cả khi mở khóa học lại, quy mô 1.28M tham số quá chật chội để phân biệt 38 bệnh lý tinh vi (`Internet` chỉ đạt `36.32%`).

---

## Giai Đoạn III: Đối Sánh Công Bằng 4 Kiến Trúc Trên 5 Kịch Bản (`Exp 7` → `Exp 10`)

> **Mốc chuẩn đối chiếu (`Fair Stage 2` — `fair_stage2_same_data.json`):**
> Trước khi chạy `Exp 7` → `Exp 10`, cả 4 kiến trúc (`ResNet-18`, `EfficientNet-B0`, `ConvNeXt-Tiny`, `YOLOv8n-Cls`) được huấn luyện mới hoàn toàn từ ImageNet trên cùng một tập dữ liệu, cùng lịch học 11 epochs (220 mẫu/lớp/epoch) để làm thước đo gốc trên 5 kịch bản:
> - **ConvNeXt-Tiny:** TB 5 kịch bản (Trước+TTA / Sau YOLO+TTA) = **`75.88% / 73.90%`** *(Lab `92.59%`, Mobile `83.57%`, PlantDoc `72.03%`, PlantWild `71.59%`, Internet `59.62%`)*.
> - **ResNet-18:** TB 5 kịch bản = **`68.45% / 68.81%`** *(Internet: `49.85% / 52.81%`)*.
> - **EfficientNet-B0:** TB 5 kịch bản = **`67.99% / 68.54%`** *(Internet: `51.11% / 52.88%`)*.
> - **YOLOv8n-Cls:** TB 5 kịch bản = **`40.91% / 42.37%`** *(Internet: `29.22% / 34.62%`)*.

---

### Thí nghiệm 7: Tiền xử lý ảnh di động (`LAB Bilateral + CLAHE + Unsharp Mask`)
- **Nguồn dữ liệu:** `exp7_preprocessing_results.json` | Script: `scripts/run_exp7_preprocessing.py`
- **Thiết lập:** Áp bộ lọc khử nhiễu + cân bằng sáng cục bộ `CLAHE` + làm sắc nét vào ảnh đầu vào trước khi đưa qua YOLO và 4 mô hình `Fair Stage 2`.

| Kiến trúc (Chế độ `Before YOLO + TTA`) | Lab Clean | Mobile Stress | PlantDoc | PlantWild | Internet | TB 5 Kịch bản (So với Stage 2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** | 82.07% | 60.98% | 60.59% | 57.45% | 48.74% | **61.97%** *(-6.48%)* |
| **EfficientNet-B0** | 79.44% | 58.30% | 61.44% | 58.32% | 47.12% | **60.92%** *(-7.07%)* |
| **ConvNeXt-Tiny** | 89.09% | 69.28% | 70.76% | 69.59% | 59.10% | **71.56%** *(-4.32%)* |
| **YOLOv8n-Cls** | 47.47% | 28.47% | 37.29% | 36.05% | 28.62% | **35.58%** *(-5.33%)* |

- **Kết luận Exp 7:** Dù bộ lọc giúp YOLO bắt được nhiều lá hơn trên ảnh tối `Mobile Stress` (`0.53%` → `12.15%`), thuật toán `CLAHE` + `Unsharp` làm biến đổi màu sắc tự nhiên của vết vàng lá và phóng đại hạt nhiễu thành các đốm giả, kéo tụt độ chính xác từ **4.3% đến 7.1%** trên mọi mô hình.

---

### Thí nghiệm 8: Hạ ngưỡng tự tin của YOLO (`0.30` → `0.10` → `0.05`) trên ảnh `Mobile Stress`
- **Nguồn dữ liệu:** `exp8_yolo_threshold_results.json` | Script: `scripts/run_exp8_yolo_threshold.py`
- **Thiết lập:** Khi ảnh bị tối/nhiễu (`Mobile Stress`), YOLO ở ngưỡng mặc định `0.30` gần như bỏ qua không cắt (`0.53%`, trả về ảnh gốc). Thí nghiệm hạ ngưỡng xuống `0.10` và `0.05` xem ép YOLO cắt nhiều hơn có tốt hơn không (`After YOLO Area + TTA`).

| Ngưỡng tự tin YOLO | Tỷ lệ ảnh được cắt | ResNet-18 | EfficientNet-B0 | ConvNeXt-Tiny | YOLOv8n-Cls |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Không cắt (`Before YOLO + TTA`)** | 0.00% | **78.08%** | **76.55%** | **83.57%** | **43.23%** |
| **Ngưỡng `0.30` (Mặc định)** | 0.53% | 77.90% | 76.41% | 83.46% | 43.23% |
| **Ngưỡng `0.10`** | 3.53% | 76.87% | 75.73% | 82.54% | 42.66% |
| **Ngưỡng `0.05`** | 12.97% | 70.85% *(-7.05%)* | 69.85% *(-6.56%)* | 76.62% *(-6.84%)* | 38.49% *(-4.74%)* |

- **Kết luận Exp 8:** Hạ ngưỡng tự tin là phản tác dụng — khi YOLO không chắc chắn, các khung hình nó cố cắt ra toàn là mảnh nền nhiễu hoặc góc lá méo mó, làm mô hình phân loại phía sau đoán sai hàng loạt.

---

### Thí nghiệm 9: Tăng cường biến đổi ảnh hạng nặng (`Strong Augmentation`) cho `ConvNeXt-Tiny`
- **Nguồn dữ liệu:** `exp9_strong_aug_results.json` | Script: `scripts/run_exp9_strong_aug.py`
- **Thiết lập:** Giữ nguyên tập dữ liệu và lịch học của `Fair Stage 2`, chỉ thay bộ biến đổi ảnh bằng `TrivialAugmentWide` + cắt ngẫu nhiên sâu hơn + xóa che khuất `RandomErasing` mạnh hơn trên `ConvNeXt-Tiny` (`Val F1 = 72.98%`).

| Phiên bản ConvNeXt-Tiny | Chế độ | Lab Clean | Mobile Stress | PlantDoc | PlantWild | Internet (Toàn bộ / 3 Lớp chỉ Lab) | TB 5 Kịch bản |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fair Stage 2 (Chuẩn)** | Trước YOLO + TTA | 92.59% | **83.57%** | **72.03%** | 71.59% | 59.62% / 13.48% | 75.88% |
| **Exp 9 (Strong Aug)** | Trước YOLO + TTA | **92.84%** | 83.00% | 71.61% | **72.22%** | **60.13%** / 13.48% *(Không TTA: 60.65%)* | **75.96%** *(+0.08%)* |
| **Fair Stage 2 (Chuẩn)** | Sau YOLO + TTA | 92.59% | **83.46%** | 69.49% | 65.46% | 58.51% / 15.73% | 73.90% |
| **Exp 9 (Strong Aug)** | Sau YOLO + TTA | **93.34%** | 82.97% | **73.31%** | **67.08%** | **60.50%** / **17.98%** | **75.44%** *(+1.54%)* |

- **Kết luận Exp 9:** Cải thiện nhẹ khả năng chịu đựng khi lá bị YOLO cắt lệch (`After YOLO + TTA` tăng `+1.54%`), nhưng tổng thể toàn cục (`Before YOLO + TTA`) chạm trần ở `~75.96%`, và 3 lớp chỉ có ảnh Lab trên Internet vẫn giậm chân ở mức `13.48% – 17.98%`.

---

### Thí nghiệm 10: Giáo trình 2 giai đoạn (`Curriculum Learning`) & Làm sạch ảnh thực địa độ phân giải cao
- **Nguồn dữ liệu:** `exp10_curriculum_clean_features.json` | Script: `scripts/run_exp10_curriculum_clean_features.py`
- **Phát hiện trước khi chạy:** Ở `Fair Stage 2`, tập cắt sẵn `data_plantdoc_leaves/train_split` có tới **61.8% mảnh ảnh nhỏ dưới 80px** (trung vị chỉ `64px` mờ nhòe) khiến thân mạng học đặc trưng bị hỏng ngay từ đầu.
- **Thiết lập sửa lỗi cho cả 4 mô hình:**
  1. Khử trùng lặp MD5 tuyệt đối với toàn bộ 5 tập test (loại 58 mẫu trùng).
  2. **Giai đoạn A (4 epochs):** Học thật vững đặc trưng 38 bệnh sắc nét trên `data_v2/train`.
  3. **Giai đoạn B (9 epochs):** Tinh chỉnh tốc độ chậm trên ảnh gốc độ phân giải cao `data_plantdoc/train` (trung vị `614px`) + `PlantWild` (`480px`) + `37.5%` ảnh Lab (một nửa giữ gốc, một nửa ghép nền ngoài trời).

| Kiến trúc (`Before YOLO + TTA`) | Lab Clean | Mobile Stress | PlantDoc | PlantWild | Internet (Toàn bộ / 3 Lớp chỉ Lab) | TB 5 Kịch bản (`Stage 2` → `Exp 10`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConvNeXt-Tiny** (`Val F1: 80.23%`) | **98.11%** *(+5.52%)* | **92.37%** *(+8.80%)* | **74.15%** *(+2.12%)* | **71.71%** *(+0.12%)* | **60.36%** *(+0.74%)* / 13.48% | **75.88% → 79.34%** *(+3.46%)* |
| **ResNet-18** (`Val F1: 72.00%`) | 95.69% *(+7.63%)* | 86.85% *(+8.77%)* | 62.29% *(-2.54%)* | 57.70% *(-3.75%)* | 48.37% *(-1.48%)* / 12.36% | **68.45% → 70.18%** *(+1.73%)* |
| **EfficientNet-B0** (`Val F1: 71.54%`) | 95.76% *(+8.52%)* | 83.71% *(+7.16%)* | 61.02% *(-1.69%)* | 58.07% *(-4.26%)* | 48.45% *(-2.66%)* / 12.36% | **67.99% → 69.40%** *(+1.41%)* |
| **YOLOv8n-Cls** (`Val F1: 56.35%`) | 85.92% *(+32.18%)* | 70.74% *(+27.51%)* | 47.03% *(+6.35%)* | 41.05% *(+3.38%)* | 34.02% *(+4.80%)* / 10.11% | **40.91% → 55.75%** *(+14.84%)* |

*(Ở chế độ `After YOLO + TTA`, `YOLOv8n-Cls` đạt TB `56.91%` vs `42.37%` ở Stage 2; `ConvNeXt-Tiny` đạt `75.56%` vs `73.90%`, với 3 lớp chỉ Lab trên Internet đạt `19.10%`.)*

---

## Đúc Kết Xuyên Suốt 10 Thí Nghiệm

1. **Thứ thực sự tạo ra đột phá lớn:**
   - **Mở khóa toàn bộ thân mạng với tốc độ học chậm (`Exp 2`)** thay vì đóng băng (`Exp 1`).
   - **Bổ sung ảnh thực địa thật cùng độ phân giải cao (`Exp 5` & `Exp 10`)** + nâng cấp vùng nhìn lên **`ConvNeXt-Tiny`** (đưa TB 5 kịch bản lên đỉnh cao nhất **`79.34%`**, `PlantDoc` đạt **`74.15%`**, `Lab` giữ **`98.11%`**).
2. **Thứ gây hại hoặc đã chạm trần:**
   - Tiền xử lý biến đổi màu/nét nhân tạo `CLAHE + Unsharp` (`Exp 7`) và ép hạ ngưỡng cắt `YOLO` (`Exp 8`) đều làm giảm mạnh độ chính xác.
   - Biến đổi ảnh mạnh `Strong Augmentation` (`Exp 9`) chỉ nhích nhẹ không đáng kể.
3. **Điểm nghẽn cuối cùng chưa được giải quyết triệt để:**
   - Trên tập **`Internet`**, ngay cả mô hình mạnh nhất ở `Exp 10` vẫn dừng ở **`60.36%`** (và 3 lớp thiếu ảnh thực địa chỉ đạt **`13.48% – 19.10%`**), do mô hình vẫn gộp chung việc nhận diện **14 loài cây** và **38 bệnh lý** vào một tầng phẳng duy nhất, dẫn đến nhầm lẫn chéo giữa các loài cây ngoài tự nhiên.
