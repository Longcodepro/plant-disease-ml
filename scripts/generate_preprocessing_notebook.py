#!/usr/bin/env python3
"""Tạo Notebook 02: Tiền xử lý, Lọc ảnh quả, Cắt đơn lá bằng YOLO đồng bộ với Mask PlantSeg & Chia tập Train/Valid chống rò rỉ."""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
NB_PATH = ROOT_DIR / "notebooks" / "02_preprocessing_outdoor_data.ipynb"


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
            """# Notebook 02: Tiền Xử Lý, Cắt Đơn Lá Đồng Bộ Mask & Chia Tập Train/Valid (36 Lớp)

**Mục tiêu:** Biến dữ liệu thô từ Notebook 01 thành **1 kho dữ liệu đơn lá sạch duy nhất** tại `data/clean_outdoor/` phục vụ huấn luyện 2 giai đoạn (14 loài cây → 36 lớp + XAI Mask Attention) cho cả 4 mô hình (`ResNet-18`, `EfficientNet-B0`, `ResNet-50`, `ConvNeXt-Tiny`):
1. Khử trùng lặp MD5 nội bộ và cam kết **0% rò rỉ** với tập thi `data/internet_test/`.
2. Dùng `yolov8n_leaf.pt` lọc ảnh quả & cắt từng ảnh **đơn lá** (nới viền 10%, tối thiểu `128px` để loại mảnh vụn mờ), đồng thời **cắt đồng bộ tấm Mask** cho ảnh `PlantSeg`.
3. Chia tập **`Train` (80%) / `Valid` (20%)** theo nhóm **ảnh gốc (`source_image_id`)** để các lá cắt từ cùng 1 ảnh không bao giờ bị tách sang cả 2 tập.
4. Xuất `manifest.csv`, `class_mapping_36.json` và biểu đồ kiểm định 300 DPI."""
        ),
        code_cell(
            """import csv
import gc
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from ultralytics import YOLO

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#cbd5e1",
    "grid.linestyle": "--",
    "grid.alpha": 0.45,
    "axes.axisbelow": True,
})

C_BLUE = "#0072B2"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_RED = "#D55E00"

cwd = Path.cwd().resolve()
ROOT_DIR = next((p for p in [cwd, *cwd.parents] if (p / "data" / "plantseg_raw").exists()), cwd)
DATA_DIR = ROOT_DIR / "data"
PLANTSEG_DIR = DATA_DIR / "plantseg_raw"
PLANTWILD_DIR = DATA_DIR / "plantwild_v1"
INTERNET_DIR = DATA_DIR / "internet_test"
YOLO_PATH = ROOT_DIR / "models" / "yolo" / "yolov8n_leaf.pt"
OUT_DIR = DATA_DIR / "clean_outdoor"
REPORTS_DIR = ROOT_DIR / "notebooks" / "eda_reports"
FIG_DIR = REPORTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MIN_CROP_SIDE = 128
MARGIN_RATIO = 0.10
MAX_LEAVES_PER_IMAGE_PS = 3
MAX_LEAVES_PER_IMAGE_PW = 2

print("ROOT_DIR:", ROOT_DIR)
print("OUT_DIR:", OUT_DIR)
print("CUDA available:", torch.cuda.is_available())"""
        ),
        md_cell(
            """## Bước 1: Quét MD5, loại trùng lặp & chuẩn bị danh sách ảnh đầu vào 36 lớp"""
        ),
        code_cell(
            """PLANTSEG_TO_STD = {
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

TARGET_36_CLASSES = sorted(d.name for d in PLANTWILD_DIR.iterdir() if d.is_dir())
CROPS_14 = sorted(set(c.split("___")[0] for c in TARGET_36_CLASSES))
assert len(TARGET_36_CLASSES) == 36 and len(CROPS_14) == 14

def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

# 1. Tập MD5 cấm (toàn bộ internet_test)
inet_md5_set = set()
for cls_dir in sorted(INTERNET_DIR.iterdir()):
    if cls_dir.is_dir():
        for p in cls_dir.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                inet_md5_set.add(file_md5(p))

# 2. Thu thập nguồn PlantSeg (ưu tiên hàng đầu vì có mask)
seen_md5 = set()
ps_sources = []
with open(PLANTSEG_DIR / "metadata.csv", newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        cls36 = PLANTSEG_TO_STD.get(r["disease"].strip().lower())
        if not cls36:
            continue
        img_p = PLANTSEG_DIR / r["image_path"]
        msk_p = PLANTSEG_DIR / r["mask_path"]
        if not img_p.exists() or not msk_p.exists():
            continue
        if min(int(r["width"]), int(r["height"])) < 100:
            continue
        m = file_md5(img_p)
        if m in inet_md5_set or m in seen_md5:
            continue
        seen_md5.add(m)
        ps_sources.append({
            "source_id": f"ps_{r['id']}",
            "source_type": "plantseg",
            "class_36": cls36,
            "crop_14": cls36.split("___")[0],
            "image_path": img_p,
            "mask_path": msk_p,
            "md5": m,
        })

# 3. Thu thập nguồn PlantWild_35 + AgML Orange Leaf
pw_sources = []
idx_pw = 0
for cls36 in TARGET_36_CLASSES:
    cls_dir = PLANTWILD_DIR / cls36
    for p in sorted(cls_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        m = file_md5(p)
        if m in inet_md5_set or m in seen_md5:
            continue
        try:
            with Image.open(p) as im:
                w, h = im.size
        except Exception:
            continue
        if min(w, h) < 100:
            continue
        seen_md5.add(m)
        src_type = "agml_orange" if cls36 == "Orange___healthy" else "plantwild_35"
        pw_sources.append({
            "source_id": f"pw_{idx_pw:05d}",
            "source_type": src_type,
            "class_36": cls36,
            "crop_14": cls36.split("___")[0],
            "image_path": p,
            "mask_path": None,
            "md5": m,
        })
        idx_pw += 1

print(f"Internet Test MD5 ban list: {len(inet_md5_set):,}")
print(f"PlantSeg hợp lệ (>=100px, sạch trùng): {len(ps_sources):,}")
print(f"PlantWild_35 + AgML hợp lệ:            {len(pw_sources):,}")"""
        ),
        md_cell(
            """## Bước 2: Dùng YOLO cắt đơn lá (≥ 128px) & Cắt đồng bộ Mask `PlantSeg`

- **Ảnh `PlantSeg`:** Chỉ giữ ảnh có `>= 50%` diện tích mask nằm trong khung lá YOLO (loại bỏ ảnh chụp quả). Với mỗi khung lá cắt ra (nới viền 10%, lấy tối đa 3 lá lớn nhất), kiểm tra mảnh lá đó thực sự chứa vết bệnh (`>= 1%` diện tích crop) rồi lưu cặp **(Đơn lá RGB + Mask nhị phân 0/255)**.
- **Ảnh `PlantWild_35 + AgML`:** Dùng YOLO cắt tối đa 2 lá lớn nhất `>= 128px` cho mỗi ảnh (với lớp `healthy` chụp cận cảnh 1 chiếc lá tràn khung mà YOLO không bắt được viền ngoài, giữ lại ảnh gốc sắc nét).
- Đo thêm chỉ số **Độ nét (`Laplacian variance`)** của từng đơn lá để lưu vào `manifest.csv`."""
        ),
        code_cell(
            """def expand_box(box, w_img: int, h_img: int, margin: float = MARGIN_RATIO):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    nx1 = max(0, int(round(x1 - bw * margin)))
    ny1 = max(0, int(round(y1 - bh * margin)))
    nx2 = min(w_img, int(round(x2 + bw * margin)))
    ny2 = min(h_img, int(round(y2 + bh * margin)))
    return nx1, ny1, nx2, ny2

def compute_sharpness(rgb_arr: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

# Làm sạch thư mục đích để build mới hoàn toàn
if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)
TMP_IMG_DIR = OUT_DIR / "_staging_images"
TMP_MSK_DIR = OUT_DIR / "_staging_masks"
TMP_IMG_DIR.mkdir(parents=True, exist_ok=True)
TMP_MSK_DIR.mkdir(parents=True, exist_ok=True)

yolo = YOLO(str(YOLO_PATH))
crop_records = []
viz_examples = []  # Lưu 4 ví dụ đẹp cho biểu đồ Fig 7
viz_classes_want = {
    "Apple___Apple_scab",
    "Tomato___Early_blight",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Potato___Late_blight",
}

# --- 2A. Xử lý PlantSeg (có Mask, tiết kiệm RAM với BATCH=16 + stream=True + gc.collect) ---
ps_kept_sources = 0
ps_dropped_fruit = 0
BATCH = 16

for start in range(0, len(ps_sources), BATCH):
    batch = ps_sources[start : start + BATCH]
    paths = [str(x["image_path"]) for x in batch]
    for item, res in zip(batch, yolo.predict(paths, conf=0.30, imgsz=640, stream=True, verbose=False)):
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.zeros((0,))
        if len(boxes) == 0:
            ps_dropped_fruit += 1
            continue
        with Image.open(item["image_path"]) as im_tmp:
            img_rgb = np.array(im_tmp.convert("RGB"))
        with Image.open(item["mask_path"]) as mk_tmp:
            msk_bin = (np.array(mk_tmp) > 0)
        h_img, w_img = msk_bin.shape
        total_msk = int(msk_bin.sum())
        if total_msk == 0:
            ps_dropped_fruit += 1
            del img_rgb, msk_bin
            continue

        # Kiểm tra tổng mask nằm trong khung YOLO >= 50% (lọc ảnh quả)
        leaf_union = np.zeros_like(msk_bin, dtype=bool)
        for bx in boxes:
            ix1, iy1, ix2, iy2 = expand_box(bx, w_img, h_img, margin=0.05)
            leaf_union[iy1:iy2, ix1:ix2] = True
        if (msk_bin & leaf_union).sum() / total_msk < 0.50:
            ps_dropped_fruit += 1
            del img_rgb, msk_bin, leaf_union
            continue

        # Sắp xếp khung lá theo diện tích giảm dần
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        order = np.argsort(-areas)[:MAX_LEAVES_PER_IMAGE_PS]
        saved_any = False

        for k, idx_b in enumerate(order):
            x1, y1, x2, y2 = expand_box(boxes[idx_b], w_img, h_img, margin=MARGIN_RATIO)
            cw, ch = x2 - x1, y2 - y1
            if min(cw, ch) < MIN_CROP_SIDE:
                continue
            c_img = img_rgb[y1:y2, x1:x2]
            c_msk = msk_bin[y1:y2, x1:x2]
            c_msk_pct = float(c_msk.mean() * 100.0)
            if c_msk_pct < 1.0:
                continue

            crop_id = f"{item['source_id']}_leaf{k}"
            img_out = TMP_IMG_DIR / f"{crop_id}.jpg"
            msk_out = TMP_MSK_DIR / f"{crop_id}.png"
            Image.fromarray(c_img).save(img_out, format="JPEG", quality=95)
            Image.fromarray((c_msk.astype(np.uint8) * 255)).save(msk_out, format="PNG")

            sharp = compute_sharpness(c_img)
            crop_records.append({
                "crop_id": crop_id,
                "source_id": item["source_id"],
                "source_type": item["source_type"],
                "class_36": item["class_36"],
                "crop_14": item["crop_14"],
                "is_healthy": False,
                "has_mask": True,
                "mask_pct": round(c_msk_pct, 2),
                "width": cw,
                "height": ch,
                "sharpness": round(sharp, 2),
                "yolo_conf": round(float(confs[idx_b]), 4),
                "orig_md5": item["md5"],
            })
            saved_any = True

            if item["class_36"] in viz_classes_want and c_msk_pct >= 5.0:
                viz_examples.append((item["class_36"], img_rgb.copy(), (x1, y1, x2, y2), c_img.copy(), c_msk.copy()))
                viz_classes_want.remove(item["class_36"])

        if saved_any:
            ps_kept_sources += 1
        del img_rgb, msk_bin, leaf_union

    if (start // BATCH) % 10 == 0:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

print(f"PlantSeg: Giữ {ps_kept_sources:,} ảnh gốc ({sum(1 for r in crop_records if r['source_type']=='plantseg'):,} đơn lá có mask) | Loại {ps_dropped_fruit:,} ảnh quả/lệch")

# --- 2B. Xử lý PlantWild_35 + AgML (không có Mask, tiết kiệm RAM) ---
pw_kept_sources = 0
pw_dropped = 0

for start in range(0, len(pw_sources), BATCH):
    batch = pw_sources[start : start + BATCH]
    paths = [str(x["image_path"]) for x in batch]
    for item, res in zip(batch, yolo.predict(paths, conf=0.30, imgsz=640, stream=True, verbose=False)):
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.zeros((0,))
        is_h = item["class_36"].endswith("healthy")

        try:
            with Image.open(item["image_path"]) as im_tmp:
                img_rgb = np.array(im_tmp.convert("RGB"))
        except Exception:
            pw_dropped += 1
            continue
        h_img, w_img = img_rgb.shape[:2]

        saved_any = False
        if len(boxes) > 0:
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            order = np.argsort(-areas)[:MAX_LEAVES_PER_IMAGE_PW]
            for k, idx_b in enumerate(order):
                x1, y1, x2, y2 = expand_box(boxes[idx_b], w_img, h_img, margin=MARGIN_RATIO)
                cw, ch = x2 - x1, y2 - y1
                if min(cw, ch) < MIN_CROP_SIDE:
                    continue
                c_img = img_rgb[y1:y2, x1:x2]
                crop_id = f"{item['source_id']}_leaf{k}"
                Image.fromarray(c_img).save(TMP_IMG_DIR / f"{crop_id}.jpg", format="JPEG", quality=95)
                sharp = compute_sharpness(c_img)
                crop_records.append({
                    "crop_id": crop_id,
                    "source_id": item["source_id"],
                    "source_type": item["source_type"],
                    "class_36": item["class_36"],
                    "crop_14": item["crop_14"],
                    "is_healthy": is_h,
                    "has_mask": False,
                    "mask_pct": 0.0,
                    "width": cw,
                    "height": ch,
                    "sharpness": round(sharp, 2),
                    "yolo_conf": round(float(confs[idx_b]), 4),
                    "orig_md5": item["md5"],
                })
                saved_any = True
        elif is_h and min(w_img, h_img) >= MIN_CROP_SIDE:
            crop_id = f"{item['source_id']}_full"
            Image.fromarray(img_rgb).save(TMP_IMG_DIR / f"{crop_id}.jpg", format="JPEG", quality=95)
            sharp = compute_sharpness(img_rgb)
            crop_records.append({
                "crop_id": crop_id,
                "source_id": item["source_id"],
                "source_type": item["source_type"],
                "class_36": item["class_36"],
                "crop_14": item["crop_14"],
                "is_healthy": True,
                "has_mask": False,
                "mask_pct": 0.0,
                "width": w_img,
                "height": h_img,
                "sharpness": round(sharp, 2),
                "yolo_conf": 0.0,
                "orig_md5": item["md5"],
            })
            saved_any = True

        del img_rgb
        if saved_any:
            pw_kept_sources += 1
        else:
            pw_dropped += 1

    if (start // BATCH) % 15 == 0:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

del yolo
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print(f"PlantWild_35 + AgML: Giữ {pw_kept_sources:,} ảnh gốc ({sum(1 for r in crop_records if r['source_type']!='plantseg'):,} đơn lá) | Loại {pw_dropped:,} ảnh quá bé/không có lá")
print(f"TỔNG CỘNG ĐƠN LÁ SẠCH: {len(crop_records):,} ảnh")"""
        ),
        md_cell(
            """## Bước 3: Chia tập `Train (80%)` / `Valid (20%)` chống rò rỉ theo ảnh gốc (`source_id`)

Mọi đơn lá được cắt từ cùng 1 `source_id` bắt buộc nằm chung một tập (`train` hoặc `valid`), đồng thời cân bằng tỷ lệ 80/20 trên từng lớp trong 36 lớp."""
        ),
        code_cell(
            """by_class_sources = defaultdict(list)
seen_src = set()
for r in crop_records:
    key = (r["class_36"], r["source_id"])
    if key not in seen_src:
        seen_src.add(key)
        by_class_sources[r["class_36"]].append(r["source_id"])

rng = random.Random(SEED)
val_source_ids = set()
for cls36 in TARGET_36_CLASSES:
    srcs = list(by_class_sources[cls36])
    rng.shuffle(srcs)
    n_val = max(1, int(round(len(srcs) * 0.20)))
    val_source_ids.update(srcs[:n_val])

# Di chuyển file sang cấu trúc thư mục chuẩn data/clean_outdoor/{train,valid,masks_train,masks_valid}/<class_36>/
for split in ["train", "valid"]:
    for cls36 in TARGET_36_CLASSES:
        (OUT_DIR / split / cls36).mkdir(parents=True, exist_ok=True)
(OUT_DIR / "masks_train").mkdir(parents=True, exist_ok=True)
(OUT_DIR / "masks_valid").mkdir(parents=True, exist_ok=True)

train_src_check, valid_src_check = set(), set()
for r in crop_records:
    split = "valid" if r["source_id"] in val_source_ids else "train"
    r["split"] = split
    if split == "train":
        train_src_check.add(r["source_id"])
    else:
        valid_src_check.add(r["source_id"])

    src_img = TMP_IMG_DIR / f"{r['crop_id']}.jpg"
    dst_img_rel = f"{split}/{r['class_36']}/{r['crop_id']}.jpg"
    shutil.move(str(src_img), str(OUT_DIR / dst_img_rel))
    r["image_rel"] = dst_img_rel

    if r["has_mask"]:
        src_msk = TMP_MSK_DIR / f"{r['crop_id']}.png"
        dst_msk_rel = f"masks_{split}/{r['crop_id']}.png"
        shutil.move(str(src_msk), str(OUT_DIR / dst_msk_rel))
        r["mask_rel"] = dst_msk_rel
    else:
        r["mask_rel"] = ""

shutil.rmtree(TMP_IMG_DIR, ignore_errors=True)
shutil.rmtree(TMP_MSK_DIR, ignore_errors=True)

# Kiểm chứng 0% rò rỉ giữa Train và Valid theo ảnh gốc
overlap_sources = train_src_check & valid_src_check
assert len(overlap_sources) == 0, f"PHÁT HIỆN RÒ RỈ: {len(overlap_sources)} source_id!"

# Lưu manifest.csv & class_mapping_36.json
df_manifest = pd.DataFrame(crop_records)
df_manifest.to_csv(OUT_DIR / "manifest.csv", index=False)

mapping_36 = {
    "num_classes": len(TARGET_36_CLASSES),
    "num_crops": len(CROPS_14),
    "class_to_idx": {c: i for i, c in enumerate(TARGET_36_CLASSES)},
    "idx_to_class": {str(i): c for i, c in enumerate(TARGET_36_CLASSES)},
    "crop_to_idx": {cr: i for i, cr in enumerate(CROPS_14)},
    "idx_to_crop": {str(i): cr for i, cr in enumerate(CROPS_14)},
    "class_idx_to_crop_idx": {str(i): CROPS_14.index(c.split("___")[0]) for i, c in enumerate(TARGET_36_CLASSES)},
}
with open(OUT_DIR / "class_mapping_36.json", "w", encoding="utf-8") as f:
    json.dump(mapping_36, f, indent=2, ensure_ascii=False)

n_tr = (df_manifest["split"] == "train").sum()
n_va = (df_manifest["split"] == "valid").sum()
n_msk_tr = ((df_manifest["split"] == "train") & df_manifest["has_mask"]).sum()
n_msk_va = ((df_manifest["split"] == "valid") & df_manifest["has_mask"]).sum()

print(f"HOÀN TẤT CHIA TẬP (0% rò rỉ theo ảnh gốc, 0% rò rỉ với internet_test):")
print(f"  ├── Train: {n_tr:,} đơn lá (trong đó {n_msk_tr:,} ảnh có Mask bệnh)")
print(f"  └── Valid: {n_va:,} đơn lá (trong đó {n_msk_va:,} ảnh có Mask bệnh)")"""
        ),
        md_cell(
            """## Bước 4: Biểu đồ hậu kiểm (300 DPI) & Soi trực quan cặp Đơn lá + Mask"""
        ),
        code_cell(
            """stat = df_manifest.groupby(["class_36", "split"]).size().unstack(fill_value=0)
stat["has_mask"] = df_manifest.groupby("class_36")["has_mask"].sum()
stat["total"] = stat["train"] + stat["valid"]
stat = stat.sort_values("total", ascending=True)
display(stat.tail(10))
print("5 lớp ít ảnh nhất sau tiền xử lý:")
display(stat.head(5))

fig, axes = plt.subplots(1, 2, figsize=(14, 9.2))
y = np.arange(len(stat))
axes[0].barh(y, stat["train"], color=C_BLUE, label="Train (80%)")
axes[0].barh(y, stat["valid"], left=stat["train"], color=C_ORANGE, label="Valid (20%)")
axes[0].set_yticks(y)
axes[0].set_yticklabels(stat.index, fontsize=7.8)
axes[0].set_xlabel("Số lượng đơn lá sạch (>=128px)", fontsize=10)
axes[0].set_title("(a) Phân bố Train / Valid trên 36 lớp sau tiền xử lý", fontsize=11, fontweight="bold", pad=10)
axes[0].legend(loc="lower right", frameon=False, fontsize=9)

df_mask_cls = stat[stat["has_mask"] > 0].sort_values("has_mask", ascending=True)
ym = np.arange(len(df_mask_cls))
axes[1].barh(ym, df_mask_cls["has_mask"], color=C_GREEN)
axes[1].set_yticks(ym)
axes[1].set_yticklabels(df_mask_cls.index, fontsize=8.2)
axes[1].set_xlabel("Số đơn lá có bản đồ Mask bệnh (PlantSeg)", fontsize=10)
axes[1].set_title("(b) Số lượng đơn lá có Mask chỉ điểm trên 22 lớp bệnh", fontsize=11, fontweight="bold", pad=10)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig6_clean_dataset_train_val.png", bbox_inches="tight")
plt.show()

# Vẽ lưới 3 cột: Ảnh gốc + khung YOLO | Đơn lá cắt sạch | Phủ Mask đỏ
if viz_examples:
    fig, axes = plt.subplots(len(viz_examples), 3, figsize=(11.5, 3.1 * len(viz_examples)))
    if len(viz_examples) == 1:
        axes = np.expand_dims(axes, 0)
    for i, (cls_name, orig_rgb, (x1, y1, x2, y2), c_img, c_msk) in enumerate(viz_examples):
        orig_box = orig_rgb.copy()
        cv2.rectangle(orig_box, (x1, y1), (x2, y2), (0, 220, 110), max(2, orig_box.shape[1] // 180))
        overlay = c_img.copy()
        overlay[c_msk] = (overlay[c_msk] * 0.45 + np.array([239, 68, 68]) * 0.55).astype(np.uint8)

        axes[i, 0].imshow(orig_box)
        axes[i, 0].set_title(f"Ảnh gốc + YOLO: {cls_name}", fontsize=8.8, fontweight="bold")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(c_img)
        axes[i, 1].set_title(f"Đơn lá cắt ({c_img.shape[1]}x{c_img.shape[0]})", fontsize=8.8, fontweight="bold")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title("Đơn lá + Mask đồng bộ", fontsize=8.8, fontweight="bold")
        axes[i, 2].axis("off")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig7_cropped_leaf_mask_pairs.png", bbox_inches="tight")
    plt.show()

prep_summary = {
    "total_clean_crops": int(len(df_manifest)),
    "train_crops": int(n_tr),
    "valid_crops": int(n_va),
    "train_with_mask": int(n_msk_tr),
    "valid_with_mask": int(n_msk_va),
    "plantseg_kept_sources": int(ps_kept_sources),
    "plantseg_dropped_fruit_or_bad": int(ps_dropped_fruit),
    "plantwild_kept_sources": int(pw_kept_sources),
    "plantwild_dropped": int(pw_dropped),
    "min_crop_side_px": MIN_CROP_SIDE,
    "source_leakage_count": 0,
    "internet_test_leakage_count": 0,
}
with open(REPORTS_DIR / "preprocessing_summary.json", "w", encoding="utf-8") as f:
    json.dump(prep_summary, f, indent=2, ensure_ascii=False)
print("Đã lưu báo cáo tiền xử lý tại:", REPORTS_DIR / "preprocessing_summary.json")"""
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
