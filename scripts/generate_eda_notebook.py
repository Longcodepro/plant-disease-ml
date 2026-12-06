#!/usr/bin/env python3
"""Tạo và thực thi Notebook 01: EDA & Kiểm toán dữ liệu ngoài trời (PlantSeg + PlantWild v1 + Internet Test)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
NB_PATH = ROOT_DIR / "notebooks" / "01_eda_outdoor_data.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().splitlines()],
    }


def build_notebook() -> dict:
    cells = [
        md_cell(
            """# Notebook 01: Khám Phá & Kiểm Toán Dữ Liệu Ngoài Trời (36 Lớp)

**Mục tiêu:** Kiểm toán toàn diện 3 nguồn dữ liệu ngoài trời trong `data/` trước khi bước vào Tiền xử lý & Chia tập:
1. `data/plantseg_raw/` — 11,458 ảnh bệnh ngoài trời kèm bản đồ tô vùng bệnh (`masks/`).
2. `data/plantwild_v1/` — Nguồn bổ sung 14 lớp lá khỏe mạnh (`healthy`, đã bổ sung đủ `Orange___healthy` và `Squash___healthy`) cùng ảnh bệnh ngoài trời.
3. `data/internet_test/` — Tập ảnh thực tế độc lập dùng để chấm thi cuối cùng (34 lớp gốc)."""
        ),
        code_cell(
            """import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from ultralytics import YOLO

plt.rcParams["figure.dpi"] = 115
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

cwd = Path.cwd().resolve()
ROOT_DIR = next((p for p in [cwd, *cwd.parents] if (p / "data" / "plantseg_raw").exists()), cwd)
DATA_DIR = ROOT_DIR / "data"
PLANTSEG_DIR = DATA_DIR / "plantseg_raw"
PLANTWILD_DIR = DATA_DIR / "plantwild_v1"
INTERNET_DIR = DATA_DIR / "internet_test"
YOLO_PATH = ROOT_DIR / "models" / "yolo" / "yolov8n_leaf.pt"
REPORTS_DIR = ROOT_DIR / "notebooks" / "eda_reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

print("ROOT_DIR:", ROOT_DIR)
print("CUDA available:", torch.cuda.is_available())"""
        ),
        md_cell(
            """## Bước 1: Minh chứng Nguồn gốc, Tách/Gộp dữ liệu & Khớp nhãn 36 lớp (14 loài cây)

Trước khi đi vào phân bố chi tiết, cell dưới đây ghi lại **toàn bộ dấu vết (Data Lineage)** làm minh chứng cho báo cáo:
1. **Tách bộ `PlantWild` gốc (89 lớp):** Đối chiếu với bộ chuẩn 38 lớp của dự án, `PlantWild` tách thành **`PlantWild_34`** (34 lớp khớp mục tiêu) và **`PlantWild_55`** (55 lớp ngoài phạm vi).
2. **Phát hiện lỗ hổng 2 lớp khỏe mạnh:** Trong 14 loài cây của `PlantWild_34`, có 12 cây có lớp khỏe (`healthy`), riêng **`Orange` (Cam)** và **`Squash` (Bí)** bị khuyết lớp khỏe.
3. **Minh chứng gộp lên 36 lớp:** Lấy `Squash___healthy` từ `PlantWild_55` (`squash leaf`) và `Orange___healthy` từ `Project-AgML/orange_leaf_disease_classification` (`healthy_leaf`), giúp **14/14 loài cây** đều có đủ trạng thái Khỏe & Bệnh."""
        ),
        code_cell(
            """with open(ROOT_DIR / "models" / "class_indices.json", encoding="utf-8") as f:
    STD_38_CLASSES = sorted(json.load(f)["class_to_idx"].keys())

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def scan_image_folder(root: Path, allowed_classes: set[str] | None = None) -> list[dict]:
    items = []
    if not root.exists():
        return items
    for cls_dir in sorted(root.iterdir()):
        if not cls_dir.is_dir():
            continue
        if allowed_classes is not None and cls_dir.name not in allowed_classes:
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                items.append({"path": p, "class_34": cls_dir.name, "crop": cls_dir.name.split("___")[0]})
    return items

# Thống kê minh chứng tách PlantWild gốc (89 lớp) -> PlantWild_34 + PlantWild_55
pw55_dir = ROOT_DIR / "_legacy_backup" / "datav4" / "ood_55_classes"
pw55_items = scan_image_folder(pw55_dir)
pw55_classes = len({x["class_34"] for x in pw55_items})

TARGET_34_SET = set(STD_38_CLASSES) & {d.name for d in PLANTWILD_DIR.iterdir() if d.is_dir()}
pw34_items = scan_image_folder(PLANTWILD_DIR, TARGET_34_SET)
squash_added = scan_image_folder(PLANTWILD_DIR, {"Squash___healthy"})
orange_added = scan_image_folder(PLANTWILD_DIR, {"Orange___healthy"})

lineage_rows = [
    {"Giai đoạn": "1. PlantWild gốc (89 lớp)", "Số lớp": len(TARGET_34_SET) + pw55_classes, "Số ảnh": len(pw34_items) + len(pw55_items), "Ghi chú minh chứng": "Bộ gốc Hugging Face uqtwei2/PlantWild (v1)"},
    {"Giai đoạn": "1a. Tách -> PlantWild_34", "Số lớp": len(TARGET_34_SET), "Số ảnh": len(pw34_items), "Ghi chú minh chứng": "34 lớp khớp chuẩn 38 lớp dự án (22 bệnh + 12 khỏe; thiếu 4 bệnh & 2 khỏe)"},
    {"Giai đoạn": "1b. Tách -> PlantWild_55", "Số lớp": pw55_classes, "Số ảnh": len(pw55_items), "Ghi chú minh chứng": "55 lớp ngoài phạm vi (gồm lớp 'squash leaf' dùng bổ sung ở bước sau)"},
    {"Giai đoạn": "2a. Gộp + Squash___healthy", "Số lớp": 1, "Số ảnh": len(squash_added), "Ghi chú minh chứng": "Trích xuất từ PlantWild_55/squash leaf (lấp lỗ hổng cây Bí)"},
    {"Giai đoạn": "2b. Gộp + Orange___healthy", "Số lớp": 1, "Số ảnh": len(orange_added), "Ghi chú minh chứng": "Bổ sung từ Project-AgML/orange_leaf_disease_classification (lấp lỗ hổng cây Cam)"},
    {"Giai đoạn": "3. Tập PlantWild sau gộp", "Số lớp": len(TARGET_34_SET) + 2, "Số ảnh": len(pw34_items) + len(squash_added) + len(orange_added), "Ghi chú minh chứng": "Đủ 36 lớp: 14/14 loài cây đều có cả lớp Khỏe mạnh & Bệnh"},
]
df_lineage = pd.DataFrame(lineage_rows)
display(df_lineage)

# Kiểm chứng 14/14 loài cây sau gộp đều có đủ lớp Healthy & Bệnh
ALL_36 = sorted(TARGET_34_SET | {"Squash___healthy", "Orange___healthy"})
crop_audit = []
for cr in sorted(set(c.split("___")[0] for c in ALL_36)):
    c_classes = [c for c in ALL_36 if c.startswith(cr + "___")]
    has_healthy_before = any(c in TARGET_34_SET and c.endswith("healthy") for c in c_classes)
    has_healthy_after = any(c.endswith("healthy") for c in c_classes)
    crop_audit.append({
        "Loài cây (14)": cr,
        "Số lớp bệnh": sum(1 for c in c_classes if not c.endswith("healthy")),
        "Khỏe trước gộp (34L)": "Có" if has_healthy_before else "THIẾU",
        "Khỏe sau gộp (36L)": "Có" if has_healthy_after else "THIẾU",
    })
display(pd.DataFrame(crop_audit))"""
        ),
        code_cell(
            """PLANTSEG_TO_34 = {
    "apple scab": "Apple___Apple_scab",
    "apple black rot": "Apple___Black_rot",
    "apple rust": "Apple___Cedar_apple_rust",
    "cherry powdery mildew": "Cherry_(including_sour)___Powdery_mildew",
    "corn gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn rust": "Corn_(maize)___Common_rust_",
    "corn northern leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "grape black rot": "Grape___Black_rot",
    "grape leaf spot": "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "citrus greening disease": "Orange___Haunglongbing_(Citrus_greening)",
    "bell pepper bacterial spot": "Pepper,_bell___Bacterial_spot",
    "potato early blight": "Potato___Early_blight",
    "potato late blight": "Potato___Late_blight",
    "squash powdery mildew": "Squash___Powdery_mildew",
    "strawberry leaf scorch": "Strawberry___Leaf_scorch",
    "tomato bacterial leaf spot": "Tomato___Bacterial_spot",
    "tomato early blight": "Tomato___Early_blight",
    "tomato late blight": "Tomato___Late_blight",
    "tomato leaf mold": "Tomato___Leaf_Mold",
    "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato yellow leaf curl virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "tomato mosaic virus": "Tomato___Tomato_mosaic_virus",
}

TARGET_34_CLASSES = sorted(d.name for d in PLANTWILD_DIR.iterdir() if d.is_dir())
TARGET_SET = set(TARGET_34_CLASSES)
CROPS_14 = sorted(set(c.split("___")[0] for c in TARGET_34_CLASSES))

with open(PLANTSEG_DIR / "metadata.csv", newline="", encoding="utf-8") as f:
    ps_all_rows = list(csv.DictReader(f))

ps_matched = []
for r in ps_all_rows:
    cls34 = PLANTSEG_TO_34.get(r["disease"].strip().lower())
    if cls34 in TARGET_SET:
        ps_matched.append({**r, "class_34": cls34, "crop": cls34.split("___")[0]})

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def scan_image_folder(root: Path, allowed_classes: set[str]) -> list[dict]:
    items = []
    for cls_dir in sorted(root.iterdir()):
        if not cls_dir.is_dir() or cls_dir.name not in allowed_classes:
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                items.append({"path": p, "class_34": cls_dir.name, "crop": cls_dir.name.split("___")[0]})
    return items

pw_items = scan_image_folder(PLANTWILD_DIR, TARGET_SET)
inet_items = scan_image_folder(INTERNET_DIR, TARGET_SET)

print(f"Tổng số lớp mục tiêu: {len(TARGET_34_CLASSES)} lớp ({len(CROPS_14)} loài cây)")
print(f"PlantSeg khớp 22 lớp bệnh: {len(ps_matched):,} / {len(ps_all_rows):,} ảnh")
print(f"PlantWild v1 ({len(TARGET_34_CLASSES)} lớp):     {len(pw_items):,} ảnh (trong đó {sum(1 for x in pw_items if x['class_34'].endswith('healthy')):,} ảnh healthy)")
print(f"Internet Test (34 lớp gốc): {len(inet_items):,} ảnh")"""
        ),
        code_cell(
            """ps_cnt = Counter(r["class_34"] for r in ps_matched)
pw_cnt = Counter(r["class_34"] for r in pw_items)
inet_cnt = Counter(r["class_34"] for r in inet_items)

df_cls = pd.DataFrame([
    {
        "class_34": c,
        "crop": c.split("___")[0],
        "is_healthy": c.endswith("healthy"),
        "plantseg_disease": ps_cnt[c],
        "plantwild_v1": pw_cnt[c],
        "internet_test": inet_cnt[c],
    }
    for c in TARGET_34_CLASSES
])

fig, axes = plt.subplots(1, 2, figsize=(14, 8.5))

df_sorted = df_cls.sort_values("plantseg_disease", ascending=True)
y_pos = np.arange(len(df_sorted))
axes[0].barh(y_pos, df_sorted["plantseg_disease"], color="#2563eb", label="PlantSeg (có Mask)")
axes[0].barh(y_pos, df_sorted["plantwild_v1"], left=df_sorted["plantseg_disease"], color="#16a34a", alpha=0.75, label="PlantWild v1")
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(df_sorted["class_34"], fontsize=7.5)
axes[0].set_xlabel("Số lượng ảnh thô")
axes[0].set_title(f"Phân bố {len(TARGET_34_CLASSES)} lớp theo nguồn dữ liệu")
axes[0].legend(loc="lower right", fontsize=8.5)

df_crop = df_cls.groupby("crop")[["plantseg_disease", "plantwild_v1", "internet_test"]].sum().sort_values("plantwild_v1", ascending=True)
y_c = np.arange(len(df_crop))
axes[1].barh(y_c, df_crop["plantseg_disease"], color="#2563eb", label="PlantSeg")
axes[1].barh(y_c, df_crop["plantwild_v1"], left=df_crop["plantseg_disease"], color="#16a34a", alpha=0.75, label="PlantWild v1")
axes[1].set_yticks(y_c)
axes[1].set_yticklabels(df_crop.index, fontsize=9)
axes[1].set_xlabel("Số lượng ảnh thô")
axes[1].set_title("Tổng hợp theo 14 loài cây")
axes[1].legend(loc="lower right", fontsize=8.5)

plt.tight_layout()
plt.show()"""
        ),
        md_cell(
            """## Bước 2: Quét trùng lặp MD5 & Chống rò rỉ dữ liệu với `internet_test`

Tính mã băm MD5 cho toàn bộ ảnh ở 3 nguồn để đo:
- Tỷ lệ trùng giữa `PlantSeg` và `PlantWild v1` (cùng tác giả nên sẽ có ảnh lặp).
- Tỷ lệ trùng với tập thi `internet_test` (bắt buộc loại khỏi tập train/valid)."""
        ),
        code_cell(
            """def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

inet_md5 = {}
for it in inet_items:
    inet_md5[file_md5(it["path"])] = it["class_34"]

ps_md5_seen = set()
ps_internal_dups = 0
ps_inet_leaks = 0
for r in ps_matched:
    p = PLANTSEG_DIR / r["image_path"]
    m = file_md5(p)
    r["md5"] = m
    if m in inet_md5:
        ps_inet_leaks += 1
        r["leak_inet"] = True
    else:
        r["leak_inet"] = False
    if m in ps_md5_seen:
        ps_internal_dups += 1
        r["dup_ps"] = True
    else:
        ps_md5_seen.add(m)
        r["dup_ps"] = False

pw_md5_seen = set()
pw_overlap_ps = 0
pw_internal_dups = 0
pw_inet_leaks = 0
for it in pw_items:
    m = file_md5(it["path"])
    it["md5"] = m
    it["leak_inet"] = m in inet_md5
    it["overlap_ps"] = m in ps_md5_seen
    it["dup_pw"] = m in pw_md5_seen
    pw_md5_seen.add(m)
    if it["leak_inet"]:
        pw_inet_leaks += 1
    if it["overlap_ps"]:
        pw_overlap_ps += 1
    elif it["dup_pw"]:
        pw_internal_dups += 1

print(f"PlantSeg: {len(ps_matched):,} ảnh | Trùng nội bộ: {ps_internal_dups} | Trùng internet_test: {ps_inet_leaks}")
print(f"PlantWild v1: {len(pw_items):,} ảnh | Trùng với PlantSeg: {pw_overlap_ps:,} | Trùng nội bộ: {pw_internal_dups} | Trùng internet_test: {pw_inet_leaks}")"""
        ),
        md_cell(
            """## Bước 3: Kiểm tra độ phân giải ảnh & Soi trực quan lớp phủ Mask (`PlantSeg`)

Đo kích thước ảnh và diện tích vùng bệnh được tô trên mask (`mask > 0`), đồng thời hiển thị ảnh gốc bên cạnh lớp phủ màu đỏ để kiểm tra trực quan."""
        ),
        code_cell(
            """widths, heights, mask_ratios = [], [], []
corrupt_count = 0

for r in ps_matched:
    if r["dup_ps"] or r["leak_inet"]:
        continue
    w, h = int(r["width"]), int(r["height"])
    widths.append(w)
    heights.append(h)
    mp = PLANTSEG_DIR / r["mask_path"]
    if mp.exists():
        m_arr = np.array(Image.open(mp))
        ratio = float((m_arr > 0).mean() * 100.0)
        mask_ratios.append(ratio)
        r["mask_pct"] = ratio
    else:
        corrupt_count += 1
        r["mask_pct"] = 0.0

min_sides = np.minimum(widths, heights)
print(f"Ảnh PlantSeg duy nhất & sạch rò rỉ: {len(widths):,}")
print(f"Cạnh ngắn: Min={min_sides.min()}px | Median={np.median(min_sides):.0f}px | Max={min_sides.max()}px | <100px: {(min_sides < 100).sum()}")
print(f"Diện tích mask bệnh (% ảnh): Median={np.median(mask_ratios):.2f}% | Mask rỗng (0%): {sum(1 for x in mask_ratios if x == 0.0)}")

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
axes[0].hist(min_sides, bins=35, color="#0284c7", edgecolor="white")
axes[0].set_title("Phân bố độ phân giải cạnh ngắn (PlantSeg)")
axes[0].set_xlabel("Pixel")
axes[0].set_ylabel("Số ảnh")

axes[1].hist(mask_ratios, bins=35, color="#dc2626", edgecolor="white")
axes[1].set_title("Tỷ lệ diện tích vùng bệnh trên ảnh (%)")
axes[1].set_xlabel("% diện tích mask > 0")
axes[1].set_ylabel("Số ảnh")
plt.tight_layout()
plt.show()"""
        ),
        code_cell(
            """sample_classes = [
    "Apple___Black_rot",
    "Apple___Apple_scab",
    "Tomato___Early_blight",
    "Corn_(maize)___Northern_Leaf_Blight",
]
samples = []
for sc in sample_classes:
    for r in ps_matched:
        if r["class_34"] == sc and not r["dup_ps"] and not r["leak_inet"] and r.get("mask_pct", 0) > 1.0:
            samples.append(r)
            break

fig, axes = plt.subplots(len(samples), 2, figsize=(9.5, 3.2 * len(samples)))
for i, r in enumerate(samples):
    img = np.array(Image.open(PLANTSEG_DIR / r["image_path"]).convert("RGB"))
    msk = np.array(Image.open(PLANTSEG_DIR / r["mask_path"])) > 0
    overlay = img.copy()
    overlay[msk] = (overlay[msk] * 0.45 + np.array([239, 68, 68]) * 0.55).astype(np.uint8)

    axes[i, 0].imshow(img)
    axes[i, 0].set_title(f"Gốc: {r['class_34']}", fontsize=9)
    axes[i, 0].axis("off")

    axes[i, 1].imshow(overlay)
    axes[i, 1].set_title(f"Phủ Mask ({r['mask_pct']:.1f}% vùng bệnh)", fontsize=9)
    axes[i, 1].axis("off")

plt.tight_layout()
plt.show()"""
        ),
        md_cell(
            """## Bước 4: Dùng YOLO kiểm toán tỷ lệ "Ảnh Quả vs Ảnh Lá" trên `PlantSeg`

Chạy `yolov8n_leaf.pt` trên toàn bộ ảnh `PlantSeg` sạch để kiểm tra:
- Bao nhiêu % ảnh **YOLO không tìm thấy chiếc lá nào** (thường là ảnh chụp quả hoặc thân cây).
- Trong các ảnh tìm thấy lá, **bao nhiêu % diện tích vùng bệnh (mask) nằm gọn bên trong khung lá YOLO cắt ra**."""
        ),
        code_cell(
            """yolo = YOLO(str(YOLO_PATH))
clean_ps = [r for r in ps_matched if not r["dup_ps"] and not r["leak_inet"]]
img_paths = [str(PLANTSEG_DIR / r["image_path"]) for r in clean_ps]

yolo_no_leaf = 0
mask_in_leaf_ratios = []
box_counts = []

BATCH = 64
for start in range(0, len(img_paths), BATCH):
    batch_paths = img_paths[start : start + BATCH]
    batch_rows = clean_ps[start : start + BATCH]
    results = yolo.predict(batch_paths, conf=0.30, imgsz=640, verbose=False)
    for r, res in zip(batch_rows, results):
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        n_boxes = len(boxes)
        box_counts.append(n_boxes)
        r["yolo_boxes"] = n_boxes
        if n_boxes == 0:
            yolo_no_leaf += 1
            r["mask_in_leaf_ratio"] = 0.0
            continue
        msk = np.array(Image.open(PLANTSEG_DIR / r["mask_path"])) > 0
        total_msk = int(msk.sum())
        if total_msk == 0:
            r["mask_in_leaf_ratio"] = 0.0
            continue
        leaf_union = np.zeros_like(msk, dtype=bool)
        h_img, w_img = msk.shape
        for x1, y1, x2, y2 in boxes:
            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
            ix2, iy2 = min(w_img, int(x2)), min(h_img, int(y2))
            leaf_union[iy1:iy2, ix1:ix2] = True
        inside = float((msk & leaf_union).sum() / total_msk * 100.0)
        r["mask_in_leaf_ratio"] = inside
        mask_in_leaf_ratios.append(inside)

print(f"Tổng ảnh kiểm toán YOLO: {len(clean_ps):,}")
print(f"Ảnh không phát hiện lá (0 box): {yolo_no_leaf:,} ({yolo_no_leaf / len(clean_ps) * 100:.2f}%)")
print(f"Ảnh có lá với >=50% mask bệnh nằm trong khung lá: {sum(1 for x in mask_in_leaf_ratios if x >= 50):,} ({sum(1 for x in mask_in_leaf_ratios if x >= 50) / len(clean_ps) * 100:.2f}%)")
print(f"Ảnh có lá nhưng <20% mask nằm trong khung lá (nghi dính quả): {sum(1 for x in mask_in_leaf_ratios if x < 20):,}")"""
        ),
        code_cell(
            """df_yolo = pd.DataFrame([
    {
        "class_34": r["class_34"],
        "yolo_boxes": r["yolo_boxes"],
        "mask_in_leaf_ratio": r.get("mask_in_leaf_ratio", 0.0),
    }
    for r in clean_ps
])
df_yolo["is_clean_leaf"] = (df_yolo["yolo_boxes"] > 0) & (df_yolo["mask_in_leaf_ratio"] >= 50.0)
cls_yolo_stat = df_yolo.groupby("class_34").agg(
    total=("yolo_boxes", "count"),
    no_leaf=("yolo_boxes", lambda s: int((s == 0).sum())),
    clean_leaf=("is_clean_leaf", "sum"),
).reset_index()
cls_yolo_stat["clean_pct"] = (cls_yolo_stat["clean_leaf"] / cls_yolo_stat["total"] * 100).round(1)
display(cls_yolo_stat.sort_values("clean_pct"))

fig, ax = plt.subplots(figsize=(10, 5.5))
s_plot = cls_yolo_stat.sort_values("clean_pct", ascending=True)
ax.barh(np.arange(len(s_plot)), s_plot["clean_pct"], color="#16a34a")
ax.set_yticks(np.arange(len(s_plot)))
ax.set_yticklabels(s_plot["class_34"], fontsize=8)
ax.set_xlabel("% ảnh đạt chuẩn Lá + Mask khớp khung YOLO (>=50%)")
ax.set_title("Tỷ lệ ảnh lá sạch theo từng lớp bệnh trong PlantSeg")
ax.set_xlim(0, 105)
plt.tight_layout()
plt.show()"""
        ),
        md_cell(
            """## Bước 5: Lưu báo cáo tổng hợp EDA

Xuất số liệu ra `notebooks/eda_reports/eda_outdoor_summary.json` làm cơ sở cho Notebook 02 (Tiền xử lý & Tạo bộ dữ liệu chuẩn)."""
        ),
        code_cell(
            """summary = {
    "target_classes": len(TARGET_34_CLASSES),
    "target_crops": len(CROPS_14),
    "plantseg_total_matched": len(ps_matched),
    "plantseg_unique_clean": len(clean_ps),
    "plantseg_internal_dups": ps_internal_dups,
    "plantseg_internet_leaks": ps_inet_leaks,
    "plantwild_v1_total": len(pw_items),
    "plantwild_v1_overlap_plantseg": pw_overlap_ps,
    "plantwild_v1_internet_leaks": pw_inet_leaks,
    "internet_test_34c": len(inet_items),
    "yolo_no_leaf_count": yolo_no_leaf,
    "yolo_clean_leaf_mask50_count": int(cls_yolo_stat["clean_leaf"].sum()),
    "per_class_yolo_audit": cls_yolo_stat.to_dict(orient="records"),
}

out_json = REPORTS_DIR / "eda_outdoor_summary.json"
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print("Đã lưu báo cáo EDA tại:", out_json)"""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python (MachineLearning)",
                "language": "python",
                "name": "machinelearning",
            },
            "language_info": {
                "name": "python",
                "version": "3.10",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    nb = build_notebook()
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NB_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)
    print(f"Đã tạo {NB_PATH}")


if __name__ == "__main__":
    main()
