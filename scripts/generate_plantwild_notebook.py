#!/usr/bin/env python3
"""
Tạo Notebook 09: Đánh Giá Tổng Quát Hóa Ngoài Tự Nhiên Trên Bộ Dữ Liệu Độc Lập PlantWild (datav4).
Đọc động 100% từ `datav4/plantwild_manifest.json` và các checkpoint thực tế trong `models/`.
"""

from __future__ import annotations

import json
from pathlib import Path


def build_notebook() -> dict:
    cells: list[dict] = []

    def add_md(text: str) -> None:
        lines = text.strip().split("\n")
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in lines[:-1]] + [lines[-1]],
        })

    def add_code(text: str) -> None:
        lines = text.strip().split("\n")
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in lines[:-1]] + [lines[-1]],
        })

    # =========================================================================
    # HEADER
    # =========================================================================
    add_md("""# 09. Đánh Giá Tổng Quát Hóa Ngoài Tự Nhiên Trên Bộ Dữ Liệu Độc Lập PlantWild (`datav4`)

**Dự án:** Chẩn đoán bệnh trên lá cây nông nghiệp (`plant-disease-ml`)  
**Nguồn dữ liệu kiểm thử:** `uqtwei2/PlantWild` v1 (ACM Multimedia 2024) — hoàn toàn độc lập với PlantVillage và PlantDoc  
**Phạm vi đối chiếu:**
- **Model 1 (Lab Baseline):** `resnet18_long_v2_run_01.pth` (chỉ huấn luyện trên PlantVillage)
- **Model 2 (Field Fine-tuned 2:1):** `resnet18_long_v2_finetuned_best.pth` (tinh chỉnh thích nghi miền PlantDoc:PlantVillage)
- **Tầng 1 Định vị lá:** `models/yolo/yolov8n_leaf.pt`
- **Kiểm chứng nén sản xuất:** Đối chiếu bản PyTorch FP32 với bản `*_int8.onnx` đang phục vụ trên Backend FastAPI""")

    # =========================================================================
    # CELL 1: SETUP
    # =========================================================================
    add_code("""import json
import time
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import seaborn as sns
import torch
import torchvision.models as models
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO

sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({
    "figure.titlesize": 13,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 120,
})

ROOT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_DIR = ROOT_DIR / "datav4"
EVAL_DIR = DATA_DIR / "eval_34_classes"
OOD_DIR = DATA_DIR / "ood_55_classes"
REPORTS_DIR = ROOT_DIR / "notebooks" / "eda_reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_PATH = DATA_DIR / "plantwild_manifest.json"
MAPPING_PATH = ROOT_DIR / "models" / "class_indices.json"
YOLO_PATH = ROOT_DIR / "models" / "yolo" / "yolov8n_leaf.pt"

assert MANIFEST_PATH.exists(), f"Không tìm thấy manifest tại {MANIFEST_PATH}"
assert MAPPING_PATH.exists(), f"Không tìm thấy mapping tại {MAPPING_PATH}"
assert YOLO_PATH.exists(), f"Không tìm thấy YOLO weights tại {YOLO_PATH}"

with open(MANIFEST_PATH, encoding="utf-8") as f:
    manifest = json.load(f)

with open(MAPPING_PATH, encoding="utf-8") as f:
    mapping = json.load(f)
class_to_idx = mapping["class_to_idx"]
idx_to_class = {int(k): v for k, v in mapping["idx_to_class"].items()}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
print(f"[THÔNG TIN] Thư mục dự án : {ROOT_DIR}")
print(f"[THÔNG TIN] Phần cứng GPU  : {device} ({dev_name})")
print(f"[THÔNG TIN] Bộ dữ liệu     : {manifest['dataset']} -> {DATA_DIR.name}/")""")

    # =========================================================================
    # SECTION 1: EDA
    # =========================================================================
    add_md("""---
## 1. Khám Phá Cấu Trúc Dữ Liệu PlantWild (`datav4`)

Trong 89 lớp gốc của PlantWild v1:
- **34 lớp** ánh xạ được sang không gian 38 lớp chuẩn PlantVillage (bao gồm cả lớp bệnh và lớp lá khỏe, riêng 3 lớp `bell pepper leaf spot`, `citrus greening disease`, `grape leaf spot` là ánh xạ cận nghĩa được đánh dấu riêng để phân tích sai số độc lập).
- **55 lớp** còn lại thuộc các loài cây ngoài phạm vi (lúa, chuối, cà phê, thuốc lá, dưa chuột...) dùng để kiểm thử độ tự tin **Out-of-Distribution (OOD)**.""")

    add_code("""mapped_rows = []
for pv_cls, info in manifest["mapped_classes"].items():
    mapped_rows.append({
        "PlantVillage Class (Đích)": pv_cls,
        "PlantWild Class (Gốc)": info["plantwild_class"],
        "Giống cây": pv_cls.split("___")[0],
        "Trạng thái": "Khỏe mạnh" if "healthy" in pv_cls.lower() else "Nhiễm bệnh",
        "Ánh xạ cận nghĩa": "Có" if info.get("near_synonym") else "Không",
        "Số ảnh": info["num_images"],
    })

df_mapped = pd.DataFrame(mapped_rows).sort_values("Số ảnh", ascending=False).reset_index(drop=True)
print(f"[KẾT QUẢ] Tổng số lớp gốc: {manifest['total_raw_classes']} | Lớp ánh xạ: {len(df_mapped)} ({df_mapped['Số ảnh'].sum():,} ảnh) | Lớp OOD: {manifest['ood_classes_count']} ({manifest['total_ood_images']:,} ảnh)")
print(f"[KẾT QUẢ] Ảnh lỗi đã loại khi chuẩn hóa: {manifest['corrupted_skipped_count']}")
display(df_mapped)

# Biểu đồ phân bố số lượng ảnh theo 34 lớp ánh xạ
fig, ax = plt.subplots(figsize=(11, 8.5), dpi=120)
df_plot = df_mapped.sort_values("Số ảnh", ascending=True)
bar_colors = ["#10b981" if st == "Khỏe mạnh" else "#2563eb" for st in df_plot["Trạng thái"]]
bars = ax.barh(df_plot["PlantWild Class (Gốc)"], df_plot["Số ảnh"], color=bar_colors, height=0.72)

med_val = df_plot["Số ảnh"].median()
ax.axvline(med_val, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Trung vị: {med_val:.0f} ảnh/lớp")
for b in bars:
    w = b.get_width()
    ax.text(w + 4, b.get_y() + b.get_height() / 2, f"{int(w)}", va="center", fontsize=8, color="#1e293b")

ax.set_title("Phân Bố Số Lượng Ảnh 34 Lớp PlantWild Ánh Xạ Sang PlantVillage", pad=10)
ax.set_xlabel("Số lượng ảnh")
ax.set_xlim(0, df_plot["Số ảnh"].max() * 1.12)
ax.legend(loc="lower right", frameon=True, facecolor="white")
sns.despine(ax=ax)
plt.tight_layout()
plt.show()""")

    # =========================================================================
    # SECTION 2: YOLO LEAF EXTRACTION
    # =========================================================================
    add_md("""---
## 2. Bóc Tách Phiến Lá Bằng YOLOv8n (Two-Stage Tầng 1)

Sử dụng bộ định vị lá `yolov8n_leaf.pt` (`conf = 0.30`, nới biên `5%`, fallback cắt `85%` trung tâm nếu không phát hiện được lá). Kết quả cắt lá được cache tại `datav4/yolo_crops/` và siêu dữ liệu tại `notebooks/eda_reports/plantwild_yolo_crops_meta.json` để tái lập nhanh.""")

    add_code("""YOLO_CROP_DIR = DATA_DIR / "yolo_crops"
YOLO_META_PATH = REPORTS_DIR / "plantwild_yolo_crops_meta.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

all_eval_images = sorted(
    p for cls_dir in EVAL_DIR.iterdir() if cls_dir.is_dir()
    for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
)
print(f"[THÔNG TIN] Tổng ảnh đầu vào cho bước đánh giá 34 lớp: {len(all_eval_images):,}")

if YOLO_META_PATH.exists():
    with open(YOLO_META_PATH, encoding="utf-8") as f:
        crops_metadata = json.load(f)
    if len(crops_metadata) == len(all_eval_images):
        print(f"[THÔNG TIN] Nạp lại cache YOLO thành công ({len(crops_metadata):,} ảnh).")
    else:
        print("[THÔNG TIN] Cache cũ không khớp số ảnh hiện tại, tiến hành chạy lại YOLO...")
        crops_metadata = None
else:
    crops_metadata = None

if crops_metadata is None:
    yolo_model = YOLO(str(YOLO_PATH))
    YOLO_CROP_DIR.mkdir(parents=True, exist_ok=True)
    crops_metadata = []
    t0 = time.time()
    batch_size = 16
    yolo_device = 0 if device.type == "cuda" else "cpu"

    for start in range(0, len(all_eval_images), batch_size):
        batch_paths = all_eval_images[start:start + batch_size]
        try:
            results = yolo_model.predict(
                [str(p) for p in batch_paths],
                conf=0.30,
                verbose=False,
                device=yolo_device,
            )
        except Exception:
            results = []
            for single_p in batch_paths:
                try:
                    results.append(yolo_model.predict(str(single_p), conf=0.30, verbose=False, device=yolo_device)[0])
                except Exception:
                    results.append(None)
        for img_path, res in zip(batch_paths, results):
            gt_class = img_path.parent.name
            dst_cls_dir = YOLO_CROP_DIR / gt_class
            dst_cls_dir.mkdir(parents=True, exist_ok=True)

            with Image.open(img_path) as im:
                pil_img = im.convert("RGB")
            w, h = pil_img.size
            boxes = res.boxes if res is not None else None

            leaf_records = []
            used_fallback = False
            if boxes is not None and len(boxes) > 0:
                for b_idx, box in enumerate(boxes):
                    x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                    conf_val = float(box.conf[0])
                    bw, bh = x2 - x1, y2 - y1
                    x1_p = max(0, min(w - 1, int(x1 - bw * 0.05)))
                    y1_p = max(0, min(h - 1, int(y1 - bh * 0.05)))
                    x2_p = max(x1_p + 15, min(w, int(x2 + bw * 0.05)))
                    y2_p = max(y1_p + 15, min(h, int(y2 + bh * 0.05)))

                    crop_leaf = pil_img.crop((x1_p, y1_p, x2_p, y2_p))
                    crop_path = dst_cls_dir / f"{img_path.stem}__leaf_{b_idx}.jpg"
                    crop_leaf.save(crop_path, quality=92)
                    leaf_records.append({
                        "leaf_id": b_idx,
                        "box": [x1_p, y1_p, x2_p, y2_p],
                        "conf": round(conf_val, 4),
                        "crop_rel_path": str(crop_path.relative_to(ROOT_DIR)),
                        "area": (x2_p - x1_p) * (y2_p - y1_p),
                    })
            else:
                used_fallback = True
                cx1, cy1 = int(w * 0.075), int(h * 0.075)
                cx2, cy2 = max(cx1 + 15, int(w * 0.925)), max(cy1 + 15, int(h * 0.925))
                crop_leaf = pil_img.crop((cx1, cy1, cx2, cy2))
                crop_path = dst_cls_dir / f"{img_path.stem}__leaf_fb.jpg"
                crop_leaf.save(crop_path, quality=92)
                leaf_records.append({
                    "leaf_id": 0,
                    "box": [cx1, cy1, cx2, cy2],
                    "conf": 0.0,
                    "crop_rel_path": str(crop_path.relative_to(ROOT_DIR)),
                    "area": (cx2 - cx1) * (cy2 - cy1),
                })

            crops_metadata.append({
                "img_rel_path": str(img_path.relative_to(ROOT_DIR)),
                "gt_class": gt_class,
                "width": w,
                "height": h,
                "used_fallback": used_fallback,
                "num_leaves": len(leaf_records),
                "leaves": leaf_records,
            })

    with open(YOLO_META_PATH, "w", encoding="utf-8") as f:
        json.dump(crops_metadata, f, indent=2)
    print(f"[KẾT QUẢ] Hoàn tất bóc tách YOLO trong {time.time() - t0:.1f}s -> {YOLO_META_PATH.name}")

leaf_counts = [item["num_leaves"] for item in crops_metadata]
fallback_cnt = sum(1 for item in crops_metadata if item["used_fallback"])
detected_cnt = len(crops_metadata) - fallback_cnt
print(f"[KẾT QUẢ] Tổng phiến lá cắt: {sum(leaf_counts):,} (TB {np.mean(leaf_counts):.2f} lá/ảnh)")
print(f"[KẾT QUẢ] Tỷ lệ YOLO phát hiện trực tiếp: {detected_cnt}/{len(crops_metadata)} ({detected_cnt/len(crops_metadata)*100:.2f}%) | Fallback: {fallback_cnt}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=120)
clipped_counts = [min(c, 10) for c in leaf_counts]
cnt_series = pd.Series(clipped_counts).value_counts().sort_index()
x_labels = [f"{k}" if k < 10 else "10+" for k in cnt_series.index]
axes[0].bar(x_labels, cnt_series.values, color="#3b82f6", edgecolor="#1d4ed8")
axes[0].set_title("Phân Bố Số Lá Cắt Trên Mỗi Ảnh PlantWild")
axes[0].set_xlabel("Số phiến lá phát hiện được")
axes[0].set_ylabel("Số lượng ảnh")
sns.despine(ax=axes[0])

axes[1].pie(
    [detected_cnt, fallback_cnt],
    labels=[f"YOLO phát hiện\n({detected_cnt:,})", f"Fallback 85%\n({fallback_cnt:,})"],
    colors=["#10b981", "#f59e0b"],
    autopct="%1.1f%%",
    startangle=140,
    wedgeprops={"edgecolor": "white", "linewidth": 2},
)
axes[1].set_title("Độ Phủ Phát Hiện Lá Của YOLOv8n")
plt.tight_layout()
plt.show()""")

    # =========================================================================
    # SECTION 3: INFERENCE MODEL 1 vs MODEL 2
    # =========================================================================
    add_md("""---
## 3. Đánh Giá So Sánh Model 1 (Lab Baseline) vs Model 2 (Field Fine-Tuned)

Thực thi trên toàn bộ ảnh 34 lớp theo 3 cơ chế chuẩn hóa giống hệt chuỗi kiểm thử PlantDoc:
1. **Monolithic (Ảnh thô nguyên tấm):** Đưa trực tiếp toàn bộ ảnh vào ResNet-18.
2. **Two-Stage + Mean Softmax Pooling:** Trung bình cộng xác suất trên $K$ phiến lá YOLO cắt được để đưa ra 1 nhãn đại diện duy nhất cho toàn ảnh.
3. **Two-Stage + Disease Warning (Any-Hit):** Chỉ cần ít nhất 1 lá cắt chẩn đoán khớp bệnh mục tiêu (Top-1 / Top-3) để cảnh báo sớm. Bên cạnh đó, đo **Tỷ lệ báo động giả (False Alarm Rate)** riêng trên tập ảnh lá khỏe nhằm phản ánh trung thực sự đánh đổi giữa độ nhạy và độ đặc hiệu.""")

    add_code("""IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class PathImageDataset(Dataset):
    def __init__(self, paths: list[Path]):
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as im:
            img_resized = im.convert("RGB").resize((224, 224), Image.BILINEAR)
        arr = (np.asarray(img_resized, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(np.transpose(arr, (2, 0, 1)))


def load_resnet18_pth(ckpt_path: Path) -> torch.nn.Module:
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 38)
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def infer_probs_gpu(model: torch.nn.Module, paths: list[Path], batch_size: int = 64) -> np.ndarray:
    ds = PathImageDataset(paths)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            logits = model(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
    return np.vstack(all_probs)


model_specs = {
    "m1": {
        "name": "Model 1: ResNet-18 v2 (Lab Baseline)",
        "pth": ROOT_DIR / "models" / "resnet18_long_v2_run_01.pth",
        "onnx": ROOT_DIR / "models" / "resnet18_long_v2_run_01_int8.onnx",
    },
    "m2": {
        "name": "Model 2: ResNet-18 v2 (Field Fine-Tuned 2:1)",
        "pth": ROOT_DIR / "models" / "resnet18_long_v2_finetuned_best.pth",
        "onnx": ROOT_DIR / "models" / "resnet18_long_v2_finetuned_best_int8.onnx",
    },
}

raw_paths = [ROOT_DIR / item["img_rel_path"] for item in crops_metadata]
crop_paths = []
crop_slices = []
cursor = 0
for item in crops_metadata:
    n_lf = len(item["leaves"])
    for lf in item["leaves"]:
        crop_paths.append(ROOT_DIR / lf["crop_rel_path"])
    crop_slices.append((cursor, cursor + n_lf))
    cursor += n_lf

print(f"[THÔNG TIN] Đang chạy suy luận GPU cho {len(raw_paths):,} ảnh gốc và {len(crop_paths):,} phiến lá cắt...")
model_outputs = {}
for m_key, spec in model_specs.items():
    t0 = time.time()
    net = load_resnet18_pth(spec["pth"])
    probs_raw = infer_probs_gpu(net, raw_paths)
    probs_crops = infer_probs_gpu(net, crop_paths)
    model_outputs[m_key] = {"raw": probs_raw, "crops": probs_crops}
    print(f"[KẾT QUẢ] {spec['name']} hoàn tất trong {time.time() - t0:.2f}s")

# Tổng hợp kết quả cấp ảnh và cấp lá cắt
detailed_rows = []
for i, item in enumerate(crops_metadata):
    gt_cls = item["gt_class"]
    gt_idx = class_to_idx[gt_cls]
    is_healthy = "healthy" in gt_cls.lower()
    pw_raw_cls = manifest["mapped_classes"][gt_cls]["plantwild_class"]
    is_synonym = manifest["mapped_classes"][gt_cls]["near_synonym"]
    s0, s1 = crop_slices[i]

    row = {
        "img_rel_path": item["img_rel_path"],
        "gt_class": gt_cls,
        "plantwild_class": pw_raw_cls,
        "crop_family": gt_cls.split("___")[0],
        "is_healthy": is_healthy,
        "near_synonym": is_synonym,
        "used_fallback": item["used_fallback"],
        "num_leaves": item["num_leaves"],
    }

    for m_key in ("m1", "m2"):
        p_raw = model_outputs[m_key]["raw"][i]
        p_leaves = model_outputs[m_key]["crops"][s0:s1]
        p_pool = p_leaves.mean(axis=0)

        raw_top3 = np.argsort(p_raw)[::-1][:3]
        pool_top3 = np.argsort(p_pool)[::-1][:3]
        leaf_top1s = np.argmax(p_leaves, axis=1)
        leaf_top3s = np.argsort(p_leaves, axis=1)[:, ::-1][:, :3]

        # Cảnh báo bệnh trên lá khỏe: sai nếu bất kỳ lá nào bị gán nhãn bệnh
        any_leaf_diseased = any("healthy" not in idx_to_class[int(p)].lower() for p in leaf_top1s)

        row[f"{m_key}_raw_pred"] = idx_to_class[int(raw_top3[0])]
        row[f"{m_key}_raw_conf"] = float(p_raw[raw_top3[0]])
        row[f"{m_key}_raw_top1"] = int(raw_top3[0]) == gt_idx
        row[f"{m_key}_raw_top3"] = gt_idx in raw_top3

        row[f"{m_key}_pool_pred"] = idx_to_class[int(pool_top3[0])]
        row[f"{m_key}_pool_conf"] = float(p_pool[pool_top3[0]])
        row[f"{m_key}_pool_top1"] = int(pool_top3[0]) == gt_idx
        row[f"{m_key}_pool_top3"] = gt_idx in pool_top3

        row[f"{m_key}_warn_top1"] = gt_idx in leaf_top1s
        row[f"{m_key}_warn_top3"] = any(gt_idx in t3 for t3 in leaf_top3s)
        row[f"{m_key}_warn_false_disease"] = bool(is_healthy and any_leaf_diseased)

    detailed_rows.append(row)

df_eval = pd.DataFrame(detailed_rows)
CSV_DETAIL_PATH = REPORTS_DIR / "plantwild_detailed_results.csv"
df_eval.to_csv(CSV_DETAIL_PATH, index=False)
print(f"[KẾT QUẢ] Đã lưu bảng kết quả chi tiết tại: {CSV_DETAIL_PATH.name}")""")

    # =========================================================================
    # CELL 8: LEADERBOARD & DOMAIN SHIFT COMPARISON
    # =========================================================================
    add_code("""summary_rows = []
healthy_df = df_eval[df_eval["is_healthy"]]

for m_key, spec in model_specs.items():
    raw_top1 = df_eval[f"{m_key}_raw_top1"].mean() * 100
    raw_top3 = df_eval[f"{m_key}_raw_top3"].mean() * 100
    raw_f1 = f1_score(df_eval["gt_class"], df_eval[f"{m_key}_raw_pred"], labels=sorted(df_eval["gt_class"].unique()), average="macro", zero_division=0) * 100

    pool_top1 = df_eval[f"{m_key}_pool_top1"].mean() * 100
    pool_top3 = df_eval[f"{m_key}_pool_top3"].mean() * 100
    pool_f1 = f1_score(df_eval["gt_class"], df_eval[f"{m_key}_pool_pred"], labels=sorted(df_eval["gt_class"].unique()), average="macro", zero_division=0) * 100

    warn_top1 = df_eval[f"{m_key}_warn_top1"].mean() * 100
    warn_top3 = df_eval[f"{m_key}_warn_top3"].mean() * 100

    # Đánh giá báo động giả trên nhóm ảnh lá khỏe
    pool_healthy_fp = (~healthy_df[f"{m_key}_pool_pred"].str.contains("healthy", case=False)).mean() * 100 if len(healthy_df) else 0.0
    warn_healthy_fp = healthy_df[f"{m_key}_warn_false_disease"].mean() * 100 if len(healthy_df) else 0.0

    summary_rows.append({
        "Mô hình": spec["name"],
        "Monolithic Top-1 (%)": round(raw_top1, 2),
        "Monolithic Macro F1 (%)": round(raw_f1, 2),
        "Softmax Pooling Top-1 (%)": round(pool_top1, 2),
        "Softmax Pooling Macro F1 (%)": round(pool_f1, 2),
        "Softmax Pooling Top-3 (%)": round(pool_top3, 2),
        "Disease Warning Top-1 (%)": round(warn_top1, 2),
        "Disease Warning Top-3 (%)": round(warn_top3, 2),
        "Báo nhầm bệnh trên lá khỏe (Pooling %)": round(pool_healthy_fp, 2),
        "Báo nhầm bệnh trên lá khỏe (Warning %)": round(warn_healthy_fp, 2),
    })

df_summary = pd.DataFrame(summary_rows)
display(df_summary.T)

# Biểu đồ đối chiếu 3 cơ chế giữa Model 1 và Model 2
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=120)
modes = ["Monolithic\n(Ảnh gốc)", "Two-Stage\nSoftmax Pooling", "Two-Stage\nDisease Warning"]
m1_vals = [summary_rows[0]["Monolithic Top-1 (%)"], summary_rows[0]["Softmax Pooling Top-1 (%)"], summary_rows[0]["Disease Warning Top-1 (%)"]]
m2_vals = [summary_rows[1]["Monolithic Top-1 (%)"], summary_rows[1]["Softmax Pooling Top-1 (%)"], summary_rows[1]["Disease Warning Top-1 (%)"]]

x = np.arange(len(modes))
w = 0.34
b1 = axes[0].bar(x - w / 2, m1_vals, w, label="Model 1 (Lab Baseline)", color="#94a3b8")
b2 = axes[0].bar(x + w / 2, m2_vals, w, label="Model 2 (Field Fine-Tuned 2:1)", color="#059669")
for b in list(b1) + list(b2):
    h = b.get_height()
    axes[0].text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=9, fontweight="bold")
axes[0].set_title(f"Top-1 Accuracy Trên PlantWild (N = {len(df_eval):,} ảnh, 34 lớp)")
axes[0].set_xticks(x)
axes[0].set_xticklabels(modes)
axes[0].set_ylabel("Accuracy (%)")
axes[0].set_ylim(0, max(m1_vals + m2_vals) + 15)
axes[0].legend(loc="upper left", frameon=True, facecolor="white")
sns.despine(ax=axes[0])

# Biểu đồ đối chiếu chéo Domain Shift: PlantDoc vs PlantWild (nếu có file PlantDoc)
plantdoc_csv = REPORTS_DIR / "plantdoc_two_stage_detailed_results.csv"
if plantdoc_csv.exists():
    df_pd = pd.read_csv(plantdoc_csv)
    pd_m1_raw = df_pd["v2_baseline_raw_top1"].mean() * 100
    pd_m2_raw = df_pd["v2_adapted_raw_top1"].mean() * 100
    pd_m1_warn = df_pd["v2_baseline_twostage_top1"].mean() * 100
    pd_m2_warn = df_pd["v2_adapted_twostage_top1"].mean() * 100

    cats = ["PlantDoc\nMonolithic", "PlantWild\nMonolithic", "PlantDoc\nWarning Top-1", "PlantWild\nWarning Top-1"]
    c_m1 = [pd_m1_raw, m1_vals[0], pd_m1_warn, m1_vals[2]]
    c_m2 = [pd_m2_raw, m2_vals[0], pd_m2_warn, m2_vals[2]]
    x2 = np.arange(len(cats))
    b3 = axes[1].bar(x2 - w / 2, c_m1, w, label="Model 1 (Lab Baseline)", color="#64748b")
    b4 = axes[1].bar(x2 + w / 2, c_m2, w, label="Model 2 (Field Fine-Tuned 2:1)", color="#2563eb")
    for b in list(b3) + list(b4):
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_title("Đối Chiếu Khả Năng Tổng Quát Hóa: PlantDoc vs PlantWild")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(cats)
    axes[1].set_ylabel("Top-1 Accuracy (%)")
    axes[1].set_ylim(0, max(c_m1 + c_m2) + 15)
    axes[1].legend(loc="upper left", frameon=True, facecolor="white")
    sns.despine(ax=axes[1])
else:
    axes[1].axis("off")

plt.tight_layout()
plt.show()""")

    # =========================================================================
    # SECTION 4: INT8 ONNX PARITY CHECK
    # =========================================================================
    add_md("""---
## 4. Kiểm Chứng Độ Tương Đương Nén INT8 ONNX (`*_int8.onnx` vs `.pth`)

Kiểm tra trên tập mẫu phân tầng (`10` ảnh/lớp, tối đa `340` ảnh) để đo mức độ trùng khớp nhãn dự đoán giữa bản PyTorch FP32 và bản INT8 ONNX đang triển khai trên Backend FastAPI.""")

    add_code("""stratified_indices = [
    idx
    for _, grp in df_eval.groupby("gt_class", sort=True)
    for idx in grp.sample(n=min(len(grp), 10), random_state=42).index.tolist()
]
sample_paths = [ROOT_DIR / df_eval.loc[idx, "img_rel_path"] for idx in stratified_indices]
sample_gt = [df_eval.loc[idx, "gt_class"] for idx in stratified_indices]

sess_m2_int8 = ort.InferenceSession(str(model_specs["m2"]["onnx"]), providers=["CPUExecutionProvider"])
inp_name = sess_m2_int8.get_inputs()[0].name

int8_preds = []
int8_lats = []
for p in sample_paths:
    with Image.open(p) as im:
        img_resized = im.convert("RGB").resize((224, 224), Image.BILINEAR)
    arr = (np.asarray(img_resized, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    x_in = np.transpose(arr, (2, 0, 1))[None, ...]
    t0 = time.perf_counter()
    logits = sess_m2_int8.run(None, {inp_name: x_in})[0][0]
    int8_lats.append((time.perf_counter() - t0) * 1000.0)
    int8_preds.append(idx_to_class[int(np.argmax(logits))])

fp32_preds = [df_eval.loc[idx, "m2_raw_pred"] for idx in stratified_indices]
agree_rate = np.mean([a == b for a, b in zip(fp32_preds, int8_preds)]) * 100
fp32_acc_sub = np.mean([a == g for a, g in zip(fp32_preds, sample_gt)]) * 100
int8_acc_sub = np.mean([a == g for a, g in zip(int8_preds, sample_gt)]) * 100

print(f"[KẾT QUẢ] Tập mẫu phân tầng ({len(sample_paths)} ảnh - Model 2 Monolithic):")
print(f"  - Tỷ lệ đồng thuận nhãn FP32 vs INT8 : {agree_rate:.2f}%")
print(f"  - Accuracy FP32 (.pth)               : {fp32_acc_sub:.2f}%")
print(f"  - Accuracy INT8 (.onnx CPU)          : {int8_acc_sub:.2f}% (Delta: {int8_acc_sub - fp32_acc_sub:+.2f}%)")
print(f"  - Độ trễ TB ONNX INT8 trên CPU       : {np.mean(int8_lats):.2f} ms/ảnh")""")

    # =========================================================================
    # SECTION 5: PER-CLASS & SYNONYM BREAKDOWN & CONFUSION MATRIX
    # =========================================================================
    add_md("""---
## 5. Phân Tích Chi Tiết Theo Giống Cây, Nhóm Lớp Cận Nghĩa & Ma Trận Nhầm Lẫn

Đánh giá chi tiết trên cơ chế **Two-Stage Softmax Pooling** (cơ chế đưa ra 1 nhãn đại diện cho toàn ảnh) của Model 2:
1. Tách riêng **31 lớp khớp trực tiếp** vs **3 lớp ánh xạ cận nghĩa** để kiểm tra tác động của sai lệch định nghĩa nhãn.
2. Thống kê theo từng giống cây (*Crop Family*) và toàn bộ `34` lớp.
3. Trực quan hóa Ma trận nhầm lẫn cho nhóm cây Cà chua (`9` lớp) và liệt kê Top 10 cặp nhầm lẫn lớn nhất trên toàn tập.""")

    add_code("""# 1. Tách nhóm khớp trực tiếp (31 lớp) vs nhóm ánh xạ cận nghĩa (3 lớp)
syn_groups = []
for flag, label in [(False, "31 lớp khớp chính xác 1-1"), (True, "3 lớp ánh xạ cận nghĩa")]:
    sub = df_eval[df_eval["near_synonym"] == flag]
    syn_groups.append({
        "Nhóm lớp": label,
        "Số ảnh": len(sub),
        "Model 1 Pooling Top-1 (%)": round(sub["m1_pool_top1"].mean() * 100, 2),
        "Model 2 Pooling Top-1 (%)": round(sub["m2_pool_top1"].mean() * 100, 2),
        "Model 2 Warning Top-1 (%)": round(sub["m2_warn_top1"].mean() * 100, 2),
    })
display(pd.DataFrame(syn_groups))

# 2. Thống kê theo Giống cây
crop_rows = []
for crop, grp in df_eval.groupby("crop_family"):
    crop_rows.append({
        "Giống cây": crop,
        "Số ảnh": len(grp),
        "M1 Monolithic (%)": round(grp["m1_raw_top1"].mean() * 100, 2),
        "M1 Pooling (%)": round(grp["m1_pool_top1"].mean() * 100, 2),
        "M2 Monolithic (%)": round(grp["m2_raw_top1"].mean() * 100, 2),
        "M2 Pooling (%)": round(grp["m2_pool_top1"].mean() * 100, 2),
        "M2 Warning Top-1 (%)": round(grp["m2_warn_top1"].mean() * 100, 2),
        "Delta (M2 Pool - M1 Pool)": round((grp["m2_pool_top1"].mean() - grp["m1_pool_top1"].mean()) * 100, 2),
    })
df_crops = pd.DataFrame(crop_rows).sort_values("Số ảnh", ascending=False).reset_index(drop=True)
display(df_crops)

# 3. Per-class classification report cho 34 lớp (Model 2 Pooling)
eval_labels = sorted(df_eval["gt_class"].unique())
cls_rep = classification_report(
    df_eval["gt_class"],
    df_eval["m2_pool_pred"],
    labels=eval_labels,
    output_dict=True,
    zero_division=0,
)
per_cls_rows = []
for cls in eval_labels:
    sub_c = df_eval[df_eval["gt_class"] == cls]
    m = cls_rep[cls]
    per_cls_rows.append({
        "plantvillage_class": cls,
        "plantwild_class": manifest["mapped_classes"][cls]["plantwild_class"],
        "near_synonym": manifest["mapped_classes"][cls]["near_synonym"],
        "samples": int(m["support"]),
        "precision": round(m["precision"] * 100, 2),
        "recall_pooling": round(m["recall"] * 100, 2),
        "f1_pooling": round(m["f1-score"] * 100, 2),
        "warning_top1_pct": round(sub_c["m2_warn_top1"].mean() * 100, 2),
        "m1_recall_pooling": round(sub_c["m1_pool_top1"].mean() * 100, 2),
    })

df_per_class = pd.DataFrame(per_cls_rows).sort_values("f1_pooling", ascending=False).reset_index(drop=True)
PER_CLS_CSV = REPORTS_DIR / "plantwild_per_class_report.csv"
df_per_class.to_csv(PER_CLS_CSV, index=False)
print(f"[KẾT QUẢ] Đã xuất báo cáo 34 lớp tại: {PER_CLS_CSV.name}")
display(df_per_class.head(10))
display(df_per_class.tail(10))

# 4. Top 10 cặp nhầm lẫn nhiều nhất (Model 2 Softmax Pooling)
err_df = df_eval[df_eval["gt_class"] != df_eval["m2_pool_pred"]]
pair_counts = Counter(zip(err_df["gt_class"], err_df["m2_pool_pred"]))
top_confusions = []
for (gt_c, pr_c), cnt in pair_counts.most_common(10):
    gt_total = (df_eval["gt_class"] == gt_c).sum()
    top_confusions.append({
        "Nhãn thật": gt_c,
        "Bị đoán nhầm thành": pr_c,
        "Số lượt": cnt,
        "Tỷ lệ trên lớp thật (%)": round(cnt / gt_total * 100, 2),
    })
print("[THÔNG TIN] Top 10 cặp nhầm lẫn phổ biến nhất (Model 2 Softmax Pooling):")
display(pd.DataFrame(top_confusions))

# 5. Heatmap Ma trận nhầm lẫn nhóm Cà chua (9 lớp)
tomato_classes = sorted([c for c in eval_labels if c.startswith("Tomato___")])
tomato_df = df_eval[df_eval["gt_class"].isin(tomato_classes)]
cm_tom = confusion_matrix(tomato_df["gt_class"], tomato_df["m2_pool_pred"], labels=tomato_classes)
cm_tom_norm = cm_tom.astype(float) / np.maximum(cm_tom.sum(axis=1, keepdims=True), 1)

short_names = [c.replace("Tomato___", "").replace("Tomato_", "") for c in tomato_classes]
fig, ax = plt.subplots(figsize=(9.5, 7.5), dpi=120)
sns.heatmap(
    cm_tom_norm * 100,
    annot=True,
    fmt=".1f",
    cmap="Blues",
    xticklabels=short_names,
    yticklabels=short_names,
    cbar_kws={"label": "Tỷ lệ phân loại (%)"},
    ax=ax,
)
ax.set_title("Ma Trận Nhầm Lẫn Chuỗi 2 Tầng (Softmax Pooling) - Nhóm Cà Chua (PlantWild)")
ax.set_xlabel("Nhãn dự đoán (Model 2)")
ax.set_ylabel("Nhãn thực tế (Ground Truth)")
plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()""")

    # =========================================================================
    # SECTION 6: OUT-OF-DISTRIBUTION (55 UNSEEN CLASSES)
    # =========================================================================
    add_md("""---
## 6. Kiểm Thử Ngoài Phạm Vi (Out-of-Distribution trên 55 Lớp Cây Lạ)

Mô hình hiện tại chỉ có 38 đầu ra cố định. Mục này lấy mẫu đại diện từ **55 lớp ngoài phạm vi** trong PlantWild (như Lúa, Chuối, Cà phê, Dưa chuột, Bắp cải...) để kiểm tra phân phối xác suất tự tin (*Confidence*). So sánh tỷ lệ mẫu vượt ngưỡng tin cậy `0.60` (ngưỡng mặc định của Backend FastAPI) giữa tập đã biết (34 lớp) và tập ngoài phạm vi (55 lớp).""")

    add_code("""rng = np.random.default_rng(42)
ood_sample_paths = []
ood_class_labels = []
for cls_dir in sorted(p for p in OOD_DIR.iterdir() if p.is_dir()):
    imgs = sorted(p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not imgs:
        continue
    take_n = min(len(imgs), 20)
    chosen_idx = sorted(rng.choice(len(imgs), size=take_n, replace=False))
    for ix in chosen_idx:
        ood_sample_paths.append(imgs[ix])
        ood_class_labels.append(cls_dir.name)

m2_net = load_resnet18_pth(model_specs["m2"]["pth"])
ood_probs = infer_probs_gpu(m2_net, ood_sample_paths)
ood_max_conf = ood_probs.max(axis=1)
id_max_conf = df_eval["m2_raw_conf"].values

threshold = 0.60
ood_overconf_pct = (ood_max_conf >= threshold).mean() * 100
id_overconf_pct = (id_max_conf >= threshold).mean() * 100

print(f"[KẾT QUẢ] Số mẫu OOD kiểm thử: {len(ood_sample_paths):,} ảnh thuộc {len(set(ood_class_labels))} lớp ngoài phạm vi")
print(f"  - Độ tự tin trung bình (ID 34 lớp đã biết) : {id_max_conf.mean()*100:.2f}% | Vượt ngưỡng 0.60: {id_overconf_pct:.2f}%")
print(f"  - Độ tự tin trung bình (OOD 55 lớp lạ)     : {ood_max_conf.mean()*100:.2f}% | Vượt ngưỡng 0.60 (Báo nhầm tự tin): {ood_overconf_pct:.2f}%")

fig, ax = plt.subplots(figsize=(10, 4.5), dpi=120)
sns.kdeplot(id_max_conf, fill=True, color="#2563eb", label=f"34 lớp trong miền (TB={id_max_conf.mean():.2f})", ax=ax)
sns.kdeplot(ood_max_conf, fill=True, color="#dc2626", label=f"55 lớp ngoài miền OOD (TB={ood_max_conf.mean():.2f})", ax=ax)
ax.axvline(threshold, color="#0f172a", linestyle="--", linewidth=1.4, label="Ngưỡng tin cậy Backend (0.60)")
ax.set_title("Phân Phối Độ Tự Tin (Max Softmax): Dữ Liệu Trong Miền vs Ngoài Miền (Model 2)")
ax.set_xlabel("Xác suất tự tin cao nhất (Max Softmax Probability)")
ax.set_ylabel("Mật độ phân phối")
ax.set_xlim(0, 1.0)
ax.legend(frameon=True, facecolor="white")
sns.despine(ax=ax)
plt.tight_layout()
plt.show()""")

    # =========================================================================
    # SECTION 7: VISUAL SAMPLES & REPORT EXPORT
    # =========================================================================
    add_md("""---
## 7. Minh Họa Trực Quan Các Ca Điển Hình & Lưu Báo Cáo Tổng Kết

Quan sát thực tế một số trường hợp ảnh gốc bị đoán sai (*Monolithic*) nhưng được chuỗi 2 tầng (*YOLOv8 + ResNet-18 v2*) phục hồi thành công, đồng thời xuất báo cáo tổng hợp JSON sang `notebooks/eda_reports/plantwild_evaluation_report.json`.""")

    add_code("""recovered = df_eval[(~df_eval["m2_raw_top1"]) & (df_eval["m2_pool_top1"]) & (~df_eval["used_fallback"])]
print(f"[KẾT QUẢ] Số ảnh được chuỗi 2 tầng (YOLO + Softmax Pooling) cứu thành công so với ảnh thô: {len(recovered):,} / {len(df_eval):,}")

if len(recovered) > 0:
    samples = recovered.sample(n=min(3, len(recovered)), random_state=42)
    meta_by_rel = {item["img_rel_path"]: item for item in crops_metadata}

    fig, axes = plt.subplots(len(samples), 2, figsize=(10.5, 4.2 * len(samples)), dpi=120)
    if len(samples) == 1:
        axes = np.array([axes])

    for r_idx, (_, row) in enumerate(samples.iterrows()):
        with Image.open(ROOT_DIR / row["img_rel_path"]) as im:
            raw_im = im.convert("RGB")
        axes[r_idx, 0].imshow(raw_im)
        axes[r_idx, 0].set_title(
            f"Ảnh gốc ({row['plantwild_class']})\nRaw đoán: {row['m2_raw_pred'].split('___')[-1]} ({row['m2_raw_conf']*100:.1f}%)",
            color="#dc2626",
            fontsize=9.5,
        )
        axes[r_idx, 0].axis("off")

        meta_item = meta_by_rel[row["img_rel_path"]]
        best_leaf = max(meta_item["leaves"], key=lambda x: x["area"])
        with Image.open(ROOT_DIR / best_leaf["crop_rel_path"]) as im:
            crop_im = im.convert("RGB")
        axes[r_idx, 1].imshow(crop_im)
        axes[r_idx, 1].set_title(
            f"Lá cắt YOLO ({row['num_leaves']} lá) -> Pooling đúng:\n{row['m2_pool_pred'].split('___')[-1]} ({row['m2_pool_conf']*100:.1f}%)",
            color="#059669",
            fontsize=9.5,
        )
        axes[r_idx, 1].axis("off")

    plt.tight_layout()
    plt.show()

report_payload = {
    "dataset": manifest["dataset"],
    "data_dir": "datav4",
    "evaluated_classes": len(eval_labels),
    "evaluated_images": int(len(df_eval)),
    "total_yolo_crops": int(sum(leaf_counts)),
    "yolo_direct_detection_pct": round(detected_cnt / len(crops_metadata) * 100, 2),
    "models_summary": summary_rows,
    "synonym_vs_exact_summary": syn_groups,
    "int8_parity_sample": {
        "sample_size": len(sample_paths),
        "agreement_pct": round(float(agree_rate), 2),
        "fp32_acc_pct": round(float(fp32_acc_sub), 2),
        "int8_acc_pct": round(float(int8_acc_sub), 2),
        "int8_cpu_mean_ms": round(float(np.mean(int8_lats)), 2),
    },
    "ood_test": {
        "ood_classes": len(set(ood_class_labels)),
        "ood_samples": len(ood_sample_paths),
        "threshold": threshold,
        "id_mean_conf_pct": round(float(id_max_conf.mean() * 100), 2),
        "ood_mean_conf_pct": round(float(ood_max_conf.mean() * 100), 2),
        "ood_overconfident_pct": round(float(ood_overconf_pct), 2),
    },
    "top_10_confusion_pairs_m2_pooling": top_confusions,
}

REPORT_JSON_PATH = REPORTS_DIR / "plantwild_evaluation_report.json"
with open(REPORT_JSON_PATH, "w", encoding="utf-8") as f:
    json.dump(report_payload, f, indent=2, ensure_ascii=False)
print(f"[KẾT QUẢ] Đã xuất báo cáo tổng hợp tại: {REPORT_JSON_PATH.name}")""")

    # =========================================================================
    # CONCLUSION
    # =========================================================================
    add_md("""---
## 8. Kết Luận Thực Nghiệm Trên PlantWild (`datav4`)

1. **Giá trị của bài kiểm thử độc lập:** PlantWild (`34` lớp giao nhau, ảnh tự nhiên thu thập trên Internet với nền phức tạp hơn cả PlantDoc) đóng vai trò bài kiểm tra áp lực (*stress test*) chân thực cho năng lực tổng quát hóa ngoài thực địa của hai thế hệ mô hình.
2. **Tác động của Thích nghi miền 2:1 & Chuỗi 2 tầng:** Quan sát bảng đối chiếu giữa `Model 1` và `Model 2` qua 3 cơ chế (*Monolithic*, *Mean Softmax Pooling*, *Disease Warning*) cùng tỷ lệ báo nhầm trên lá khỏe cho phép đánh giá rõ mức độ cải thiện thực chất và những điểm còn đánh đổi.
3. **Hai hướng nâng cấp trọng tâm rút ra từ số liệu:**
   - **Weighted Pooling theo chất lượng lá:** Loại bớt ảnh hưởng của các phiến lá mờ hậu cảnh bằng độ sắc nét (*Laplacian variance*) và diện tích khung YOLO trước khi gom xác suất.
   - **Cơ chế từ chối ngoài miền (OOD Rejection):** Khi gặp 55 loài cây ngoài 38 lớp huấn luyện, phân phối độ tự tin vẫn có tỷ lệ vượt ngưỡng `0.60` đáng kể — cần cân nhắc ngưỡng Entropy hoặc Temperature Scaling ở tầng Backend trước khi mở rộng thực tế.""")

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (Conda: MachineLearning)",
                "language": "python",
                "name": "machinelearning",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.16",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def main() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    out_path = root_dir / "notebooks" / "09_plantwild_field_evaluation.ipynb"
    nb = build_notebook()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"[KẾT QUẢ] Đã tạo notebook đánh giá PlantWild: {out_path}")


if __name__ == "__main__":
    main()
