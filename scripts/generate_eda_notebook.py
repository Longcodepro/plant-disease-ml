#!/usr/bin/env python3
"""Tạo Notebook 01: EDA theo mạch PlantWild (89 lớp) -> PlantWild_35 + PlantWild_54 -> +1 lớp ngoài (Orange___healthy) = 36 lớp -> Đối chiếu PlantSeg (22 bệnh + mask) & YOLO Audit."""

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
            """# Notebook 01: Khám Phá & Minh Chứng Dữ Liệu Ngoài Trời (EDA)

**Mục tiêu bài toán:** Phân loại **36 lớp** ngoài thực địa trên **14 loài cây** (gồm **22 lớp bệnh** và **14 lớp lá khỏe mạnh** để cả 14 loài cây đều có trạng thái Khỏe vs Bệnh).

**Trình tự chứng minh cho báo cáo khoa học:**
1. **EDA `PlantWild` gốc (89 lớp):** Đối chiếu với mục tiêu 36 lớp → tách được **`PlantWild_35`** (35 lớp khớp mục tiêu: 22 bệnh + 13 khỏe) và **`PlantWild_54`** (54 lớp ngoài phạm vi). Do thiếu đúng **1 lớp (`Orange___healthy`)**, ta bổ sung thêm từ **`AgML Orange Leaf`** để đủ **36 lớp**.
2. **Đối chiếu `PlantSeg` (115 lớp):** Rút ra toàn bộ **22/22 lớp bệnh** có kèm bản đồ tô vùng bệnh (`masks/`), kết hợp cùng **14 lớp khỏe** (`13` từ `PlantWild_35` + `1` từ `AgML Orange Leaf`).
3. **Thống kê phân bố 36 lớp & Quét trùng lặp MD5** với tập thi `internet_test`.
4. **Kiểm tra độ phân giải & Soi trực quan Mask (`PlantSeg`).**
5. **Dùng YOLO kiểm toán "Ảnh Quả vs Ảnh Lá"** để chốt quy tắc lọc cho bước Tiền xử lý (Notebook 02).

*(Tất cả biểu đồ được xuất tự động ở độ phân giải **300 DPI** tại `notebooks/eda_reports/figures/` để chèn thẳng vào báo cáo).*"""
        ),
        code_cell(
            """import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import torch
from PIL import Image
from ultralytics import YOLO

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
C_SLATE = "#64748B"

cwd = Path.cwd().resolve()
ROOT_DIR = next((p for p in [cwd, *cwd.parents] if (p / "data" / "plantseg_raw").exists()), cwd)
DATA_DIR = ROOT_DIR / "data"
PLANTSEG_DIR = DATA_DIR / "plantseg_raw"
PLANTWILD_DIR = DATA_DIR / "plantwild_v1"
PW54_DIR = ROOT_DIR / "_legacy_backup" / "datav4" / "ood_55_classes"
INTERNET_DIR = DATA_DIR / "internet_test"
YOLO_PATH = ROOT_DIR / "models" / "yolo" / "yolov8n_leaf.pt"
REPORTS_DIR = ROOT_DIR / "notebooks" / "eda_reports"
FIG_DIR = REPORTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def scan_folder(root: Path, allowed: set[str] | None = None, exclude: set[str] | None = None) -> list[dict]:
    items = []
    if not root.exists():
        return items
    for cls_dir in sorted(root.iterdir()):
        if not cls_dir.is_dir():
            continue
        if allowed is not None and cls_dir.name not in allowed:
            continue
        if exclude is not None and cls_dir.name in exclude:
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                items.append({"path": p, "label": cls_dir.name, "crop": cls_dir.name.split("___")[0]})
    return items

print("ROOT_DIR:", ROOT_DIR)
print("Figures output:", FIG_DIR)
print("CUDA available:", torch.cuda.is_available())"""
        ),
        md_cell(
            """## Bước 1: EDA `PlantWild` gốc (89 lớp) → Tách `PlantWild_35` & `PlantWild_54` + Bù 1 lớp ngoài

Đối chiếu bộ **`PlantWild` gốc (89 lớp)** với mục tiêu **36 lớp** của bài toán:
- **`PlantWild_35` (35 lớp khớp mục tiêu):** Gồm **22 lớp bệnh** và **13 lớp lá khỏe mạnh** (bao gồm `Squash___healthy`).
- **`PlantWild_54` (54 lớp còn lại):** Các loài cây/bệnh ngoài phạm vi bài toán (không sử dụng).
- **Lỗ hổng 1 lớp:** `PlantWild` không có lớp lá Cam khỏe (`Orange___healthy`) → lấy bù từ bộ **`Project-AgML/orange_leaf_disease_classification`** để đủ **36 lớp**."""
        ),
        code_cell(
            """EXTERNAL_CLASS = {"Orange___healthy"}
pw35_items = scan_folder(PLANTWILD_DIR, exclude=EXTERNAL_CLASS)
# Trong _legacy_backup/datav4/ood_55_classes vẫn còn bản sao 'squash leaf' đã trích sang Squash___healthy -> loại khỏi đếm 54 lớp còn lại
pw54_items = scan_folder(PW54_DIR, exclude={"squash leaf"})
orange_ext_items = scan_folder(PLANTWILD_DIR, allowed=EXTERNAL_CLASS)

pw35_classes = sorted({x["label"] for x in pw35_items})
pw54_classes = sorted({x["label"] for x in pw54_items})
TARGET_36_CLASSES = sorted(set(pw35_classes) | EXTERNAL_CLASS)
CROPS_14 = sorted(set(c.split("___")[0] for c in TARGET_36_CLASSES))

pw_total_classes = len(pw35_classes) + len(pw54_classes)
pw_total_images = len(pw35_items) + len(pw54_items)

print(f"PlantWild gốc: {pw_total_classes} lớp | {pw_total_images:,} ảnh")
print(f"  ├── PlantWild_35 (khớp mục tiêu): {len(pw35_classes)} lớp | {len(pw35_items):,} ảnh ({sum(1 for c in pw35_classes if not c.endswith('healthy'))} bệnh + {sum(1 for c in pw35_classes if c.endswith('healthy'))} khỏe)")
print(f"  └── PlantWild_54 (không dùng):    {len(pw54_classes)} lớp | {len(pw54_items):,} ảnh")
print(f"Bổ sung bên ngoài (thiếu từ PlantWild): Orange___healthy = {len(orange_ext_items)} ảnh (AgML Orange Leaf)")
print(f"-> Tổng mục tiêu sau gộp: {len(TARGET_36_CLASSES)} lớp ({len(CROPS_14)} loài cây)")

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
axes[0].bar(
    ["PlantWild_35\\n(35 lớp dùng)", "PlantWild_54\\n(54 lớp bỏ)", "Ngoài PlantWild\\n(1 lớp bù)"],
    [len(pw35_items), len(pw54_items), len(orange_ext_items)],
    color=[C_GREEN, C_SLATE, C_ORANGE],
    width=0.52,
    edgecolor="#1e293b",
    linewidth=0.7,
)
axes[0].set_ylabel("Số lượng ảnh", fontsize=10)
axes[0].set_title("(a) Tách PlantWild (89 lớp) & Bù 1 lớp thiếu", fontsize=11, fontweight="bold", pad=10)

pw35_cnt = Counter(x["label"] for x in pw35_items)
s_pw35 = pd.Series(pw35_cnt).sort_values()
axes[1].hist(s_pw35.values, bins=14, color=C_BLUE, edgecolor="white", linewidth=0.8)
axes[1].axvline(s_pw35.median(), color=C_RED, linestyle="--", linewidth=1.6, label=f"Trung vị: {s_pw35.median():.0f} ảnh")
axes[1].set_xlabel("Số ảnh mỗi lớp trong PlantWild_35", fontsize=10)
axes[1].set_ylabel("Số lượng lớp", fontsize=10)
axes[1].set_title("(b) Phân bố độ dày ảnh của 35 lớp PlantWild_35", fontsize=11, fontweight="bold", pad=10)
axes[1].legend(frameon=False, fontsize=9.5)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_plantwild_split_audit.png", bbox_inches="tight")
plt.show()"""
        ),
        md_cell(
            """## Bước 2: Đối chiếu `PlantSeg` (22 lớp bệnh có Mask) & Ma trận 14 loài cây (36 lớp)

Kiểm chứng trên **`PlantSeg`** (11,458 ảnh):
- Khớp trọn vẹn **22/22 lớp bệnh** của `PlantWild_35` và có sẵn bản đồ tô vùng bệnh (`masks/`).
- Ghép cùng **13 lớp khỏe** từ `PlantWild_35` và **1 lớp khỏe** (`Orange___healthy`) từ nguồn ngoài → **14/14 loài cây** đều có đủ cả Khỏe lẫn Bệnh."""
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

with open(PLANTSEG_DIR / "metadata.csv", newline="", encoding="utf-8") as f:
    ps_all_rows = list(csv.DictReader(f))

ps_all_diseases = sorted({r["disease"].strip().lower() for r in ps_all_rows})
ps_matched = []
for r in ps_all_rows:
    cls_std = PLANTSEG_TO_STD.get(r["disease"].strip().lower())
    if cls_std:
        ps_matched.append({**r, "class_36": cls_std, "crop": cls_std.split("___")[0]})

ps_matched_classes = sorted({r["class_36"] for r in ps_matched})
pw35_diseases = sorted(c for c in pw35_classes if not c.endswith("healthy"))

print(f"PlantSeg tổng thể: {len(ps_all_diseases)} lớp bệnh | {len(ps_all_rows):,} ảnh")
print(f"PlantSeg khớp với bệnh của PlantWild_35: {len(ps_matched_classes)}/{len(pw35_diseases)} lớp bệnh ({len(ps_matched):,} ảnh có mask)")

crop_evidence = []
for cr in CROPS_14:
    c_35 = [c for c in pw35_classes if c.startswith(cr + "___")]
    c_36 = [c for c in TARGET_36_CLASSES if c.startswith(cr + "___")]
    has_h_pw = any(c.endswith("healthy") for c in c_35)
    has_h_36 = any(c.endswith("healthy") for c in c_36)
    crop_evidence.append({
        "Loài cây": cr,
        "Số lớp bệnh (PlantSeg & PW_35)": sum(1 for c in c_36 if not c.endswith("healthy")),
        "Khỏe trong PlantWild_35": has_h_pw,
        "Khỏe sau bổ sung (36L)": has_h_36,
        "Nguồn lớp Khỏe": "PlantWild_35" if has_h_pw else "AgML Orange Leaf (ngoài)",
    })

df_ev = pd.DataFrame(crop_evidence)
display(df_ev)

fig, ax = plt.subplots(figsize=(9.5, 5.2))
y_idx = np.arange(len(df_ev))[::-1]
for i, row in df_ev.iterrows():
    y = y_idx[i]
    ax.scatter(0, y, s=280, color=C_BLUE, marker="s", edgecolors="#1e293b", linewidth=0.6)
    c_pw = C_GREEN if row["Khỏe trong PlantWild_35"] else C_RED
    m_pw = "o" if row["Khỏe trong PlantWild_35"] else "X"
    ax.scatter(1, y, s=260, color=c_pw, marker=m_pw, edgecolors="#1e293b", linewidth=0.6)
    c_36 = C_GREEN if row["Khỏe trong PlantWild_35"] else C_ORANGE
    ax.scatter(2, y, s=260, color=c_36, marker="o", edgecolors="#1e293b", linewidth=0.6)

ax.set_yticks(y_idx)
ax.set_yticklabels(df_ev["Loài cây"], fontsize=9.5)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["22 Lớp Bệnh\\n(PlantSeg + PW_35)", "Lớp Khỏe từ PlantWild_35\\n(13/14 cây)", "Đủ 14 Lớp Khỏe\\n(Mục tiêu 36 lớp)"], fontsize=9.8, fontweight="bold")
ax.set_xlim(-0.5, 2.5)
ax.set_ylim(-0.7, len(df_ev) - 0.3)
ax.grid(axis="y", alpha=0.25)
ax.grid(axis="x", visible=False)
ax.set_title("Minh chứng độ phủ Khỏe/Bệnh trên 14 loài cây (PlantWild_35 vs Đủ 36 lớp)", fontsize=11.5, fontweight="bold", pad=12)

legend_handles = [
    mpatches.Patch(color=C_BLUE, label="Có lớp bệnh (PlantSeg & PlantWild_35)"),
    mpatches.Patch(color=C_GREEN, label="Có lớp khỏe (PlantWild_35)"),
    mpatches.Patch(color=C_RED, label="Thiếu trong PlantWild (Orange___healthy)"),
    mpatches.Patch(color=C_ORANGE, label="Bù từ bộ ngoài (AgML Orange Leaf)"),
]
ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=9)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_crop_coverage_matrix.png", bbox_inches="tight")
plt.show()"""
        ),
        md_cell(
            """## Bước 3: Phân bố đầy đủ 36 lớp & Quét trùng lặp MD5 (Chống rò rỉ `internet_test`)

Thống kê quân số cuối cùng trên 36 lớp và quét mã băm MD5 để loại trừ ảnh trùng nội bộ hoặc trùng với tập thi `internet_test`."""
        ),
        code_cell(
            """pw_all_36_items = scan_folder(PLANTWILD_DIR, allowed=set(TARGET_36_CLASSES))
inet_items = scan_folder(INTERNET_DIR, allowed=set(TARGET_36_CLASSES))

ps_cnt = Counter(r["class_36"] for r in ps_matched)
pw_cnt = Counter(x["label"] for x in pw_all_36_items)
inet_cnt = Counter(x["label"] for x in inet_items)

df_cls = pd.DataFrame([
    {
        "class_36": c,
        "crop": c.split("___")[0],
        "plantseg_disease": ps_cnt[c],
        "plantwild_and_added": pw_cnt[c],
        "internet_test": inet_cnt[c],
    }
    for c in TARGET_36_CLASSES
])

fig, axes = plt.subplots(1, 2, figsize=(14, 9.2))
df_sorted = df_cls.assign(tot=df_cls["plantseg_disease"] + df_cls["plantwild_and_added"]).sort_values("tot", ascending=True)
y_pos = np.arange(len(df_sorted))
axes[0].barh(y_pos, df_sorted["plantseg_disease"], color=C_BLUE, label="PlantSeg (có Mask)")
axes[0].barh(y_pos, df_sorted["plantwild_and_added"], left=df_sorted["plantseg_disease"], color=C_GREEN, alpha=0.85, label="PlantWild_35 (+AgML Orange)")
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(df_sorted["class_36"], fontsize=7.8)
axes[0].set_xlabel("Số lượng ảnh thô", fontsize=10)
axes[0].set_title("(a) Phân bố 36 lớp theo nguồn dữ liệu", fontsize=11, fontweight="bold", pad=10)
axes[0].legend(loc="lower right", frameon=False, fontsize=9)

df_crop = df_cls.groupby("crop")[["plantseg_disease", "plantwild_and_added"]].sum()
df_crop = df_crop.assign(tot=df_crop["plantseg_disease"] + df_crop["plantwild_and_added"]).sort_values("tot", ascending=True)
y_c = np.arange(len(df_crop))
axes[1].barh(y_c, df_crop["plantseg_disease"], color=C_BLUE, label="PlantSeg")
axes[1].barh(y_c, df_crop["plantwild_and_added"], left=df_crop["plantseg_disease"], color=C_GREEN, alpha=0.85, label="PlantWild_35 (+AgML)")
axes[1].set_yticks(y_c)
axes[1].set_yticklabels(df_crop.index, fontsize=9.5)
axes[1].set_xlabel("Số lượng ảnh thô", fontsize=10)
axes[1].set_title("(b) Tổng hợp theo 14 loài cây", fontsize=11, fontweight="bold", pad=10)
axes[1].legend(loc="lower right", frameon=False, fontsize=9)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_36class_distribution.png", bbox_inches="tight")
plt.show()"""
        ),
        code_cell(
            """def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

inet_md5 = {file_md5(it["path"]): it["label"] for it in inet_items}

ps_md5_seen = set()
ps_internal_dups = 0
ps_inet_leaks = 0
for r in ps_matched:
    m = file_md5(PLANTSEG_DIR / r["image_path"])
    r["md5"] = m
    r["leak_inet"] = m in inet_md5
    if r["leak_inet"]:
        ps_inet_leaks += 1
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
for it in pw_all_36_items:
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

print(f"PlantSeg (22 bệnh): {len(ps_matched):,} ảnh | Trùng nội bộ: {ps_internal_dups} | Trùng internet_test: {ps_inet_leaks}")
print(f"PlantWild_35 + AgML (36 lớp): {len(pw_all_36_items):,} ảnh | Trùng PlantSeg: {pw_overlap_ps} | Trùng nội bộ: {pw_internal_dups} | Trùng internet_test: {pw_inet_leaks}")
print(f"Internet Test (34 lớp gốc): {len(inet_items):,} ảnh")"""
        ),
        md_cell(
            """## Bước 4: Kiểm tra độ phân giải ảnh & Soi trực quan lớp phủ Mask (`PlantSeg`)

Kiểm tra chất lượng ảnh (tìm ảnh mờ quá bé `< 100px`) và phủ màu đỏ lên vùng mask để mắt thường kiểm chứng độ chuẩn của chuyên gia."""
        ),
        code_cell(
            """widths, heights, mask_ratios = [], [], []
clean_ps = [r for r in ps_matched if not r["dup_ps"] and not r["leak_inet"]]

for r in clean_ps:
    widths.append(int(r["width"]))
    heights.append(int(r["height"]))
    mp = PLANTSEG_DIR / r["mask_path"]
    if mp.exists():
        m_arr = np.array(Image.open(mp))
        ratio = float((m_arr > 0).mean() * 100.0)
        mask_ratios.append(ratio)
        r["mask_pct"] = ratio
    else:
        r["mask_pct"] = 0.0

min_sides = np.minimum(widths, heights)
print(f"Ảnh PlantSeg duy nhất & sạch rò rỉ: {len(clean_ps):,}")
print(f"Cạnh ngắn: Min={min_sides.min()}px | Median={np.median(min_sides):.0f}px | Max={min_sides.max()}px | <100px: {(min_sides < 100).sum()}")
print(f"Diện tích mask bệnh (% ảnh): Median={np.median(mask_ratios):.2f}% | Mask rỗng (0%): {sum(1 for x in mask_ratios if x == 0.0)}")

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
axes[0].hist(np.clip(min_sides, 0, 1500), bins=32, color=C_BLUE, edgecolor="white", linewidth=0.7)
axes[0].axvline(np.median(min_sides), color=C_RED, linestyle="--", linewidth=1.6, label=f"Trung vị: {np.median(min_sides):.0f} px")
axes[0].set_title("(a) Độ phân giải cạnh ngắn (PlantSeg)", fontsize=11, fontweight="bold", pad=10)
axes[0].set_xlabel("Kích thước cạnh ngắn (px, cắt ngưỡng 1500)", fontsize=10)
axes[0].set_ylabel("Số lượng ảnh", fontsize=10)
axes[0].legend(frameon=False, fontsize=9.5)

axes[1].hist(mask_ratios, bins=32, color=C_RED, edgecolor="white", linewidth=0.7)
axes[1].axvline(np.median(mask_ratios), color=C_BLUE, linestyle="--", linewidth=1.6, label=f"Trung vị: {np.median(mask_ratios):.1f}%")
axes[1].set_title("(b) Tỷ lệ diện tích vùng bệnh trên ảnh (%)", fontsize=11, fontweight="bold", pad=10)
axes[1].set_xlabel("% diện tích mask > 0", fontsize=10)
axes[1].set_ylabel("Số lượng ảnh", fontsize=10)
axes[1].legend(frameon=False, fontsize=9.5)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig4a_plantseg_resolution_mask.png", bbox_inches="tight")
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
    for r in clean_ps:
        if r["class_36"] == sc and r.get("mask_pct", 0) > 1.0:
            samples.append(r)
            break

fig, axes = plt.subplots(len(samples), 2, figsize=(9.5, 3.2 * len(samples)))
for i, r in enumerate(samples):
    img = np.array(Image.open(PLANTSEG_DIR / r["image_path"]).convert("RGB"))
    msk = np.array(Image.open(PLANTSEG_DIR / r["mask_path"])) > 0
    overlay = img.copy()
    overlay[msk] = (overlay[msk] * 0.45 + np.array([239, 68, 68]) * 0.55).astype(np.uint8)

    axes[i, 0].imshow(img)
    axes[i, 0].set_title(f"Ảnh gốc: {r['class_36']}", fontsize=9.5, fontweight="bold")
    axes[i, 0].axis("off")

    axes[i, 1].imshow(overlay)
    axes[i, 1].set_title(f"Vùng bệnh chuyên gia tô ({r['mask_pct']:.1f}%)", fontsize=9.5, fontweight="bold")
    axes[i, 1].axis("off")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig4b_plantseg_mask_samples.png", bbox_inches="tight")
plt.show()"""
        ),
        md_cell(
            """## Bước 5: Dùng YOLO kiểm toán "Ảnh Quả vs Ảnh Lá" trên `PlantSeg` & Chốt quy tắc Tiền xử lý

Chạy `yolov8n_leaf.pt` trên 2,680 ảnh `PlantSeg` sạch để tách bạch ảnh lá thật sự với ảnh chụp quả (ví dụ `Apple___Black_rot`, `Grape___Black_rot`)."""
        ),
        code_cell(
            """yolo = YOLO(str(YOLO_PATH))
img_paths = [str(PLANTSEG_DIR / r["image_path"]) for r in clean_ps]

yolo_no_leaf = 0
mask_in_leaf_ratios = []

BATCH = 64
for start in range(0, len(img_paths), BATCH):
    batch_paths = img_paths[start : start + BATCH]
    batch_rows = clean_ps[start : start + BATCH]
    results = yolo.predict(batch_paths, conf=0.30, imgsz=640, verbose=False)
    for r, res in zip(batch_rows, results):
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        n_boxes = len(boxes)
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

clean_leaf_cnt = sum(1 for r in clean_ps if r["yolo_boxes"] > 0 and r.get("mask_in_leaf_ratio", 0.0) >= 50.0)
partial_cnt = len(clean_ps) - yolo_no_leaf - clean_leaf_cnt
print(f"Tổng ảnh kiểm toán YOLO: {len(clean_ps):,}")
print(f"  ├── Ảnh lá chuẩn (>=50% mask trong khung lá): {clean_leaf_cnt:,} ({clean_leaf_cnt / len(clean_ps) * 100:.2f}%)")
print(f"  ├── Ảnh dính quả / lệch khung (<50% mask):    {partial_cnt:,} ({partial_cnt / len(clean_ps) * 100:.2f}%)")
print(f"  └── Ảnh không thấy lá (0 box YOLO):            {yolo_no_leaf:,} ({yolo_no_leaf / len(clean_ps) * 100:.2f}%)")"""
        ),
        code_cell(
            """df_yolo = pd.DataFrame([
    {
        "class_36": r["class_36"],
        "yolo_boxes": r["yolo_boxes"],
        "mask_in_leaf_ratio": r.get("mask_in_leaf_ratio", 0.0),
    }
    for r in clean_ps
])
df_yolo["is_clean_leaf"] = (df_yolo["yolo_boxes"] > 0) & (df_yolo["mask_in_leaf_ratio"] >= 50.0)
cls_yolo_stat = df_yolo.groupby("class_36").agg(
    total=("yolo_boxes", "count"),
    no_leaf=("yolo_boxes", lambda s: int((s == 0).sum())),
    clean_leaf=("is_clean_leaf", "sum"),
).reset_index()
cls_yolo_stat["clean_pct"] = (cls_yolo_stat["clean_leaf"] / cls_yolo_stat["total"] * 100).round(1)
display(cls_yolo_stat.sort_values("clean_pct"))

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), gridspec_kw={"width_ratios": [1.0, 2.2]})
axes[0].bar(
    ["Đạt chuẩn lá\\n(>=50% mask)", "Dính quả / Lệch\\n(<50% mask)", "Không có lá\\n(0 box)"],
    [clean_leaf_cnt, partial_cnt, yolo_no_leaf],
    color=[C_GREEN, C_ORANGE, C_RED],
    width=0.55,
    edgecolor="#1e293b",
    linewidth=0.7,
)
axes[0].set_ylabel("Số lượng ảnh PlantSeg", fontsize=10)
axes[0].set_title("(a) Phân loại chất lượng lá toàn tập", fontsize=11, fontweight="bold", pad=10)

s_plot = cls_yolo_stat.sort_values("clean_pct", ascending=True)
bar_colors = [C_RED if v < 50 else (C_ORANGE if v < 80 else C_GREEN) for v in s_plot["clean_pct"]]
axes[1].barh(np.arange(len(s_plot)), s_plot["clean_pct"], color=bar_colors, edgecolor="#1e293b", linewidth=0.4)
axes[1].axvline(50, color="#475569", linestyle="--", linewidth=1.1)
axes[1].set_yticks(np.arange(len(s_plot)))
axes[1].set_yticklabels(s_plot["class_36"], fontsize=8.2)
axes[1].set_xlabel("% ảnh đạt chuẩn Lá + Mask khớp khung YOLO (>=50%)", fontsize=10)
axes[1].set_title("(b) Tỷ lệ ảnh lá sạch theo từng lớp bệnh", fontsize=11, fontweight="bold", pad=10)
axes[1].set_xlim(0, 105)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig5_yolo_leaf_vs_fruit_audit.png", bbox_inches="tight")
plt.show()

summary = {
    "plantwild_original_classes": pw_total_classes,
    "plantwild_original_images": pw_total_images,
    "plantwild_35_classes": len(pw35_classes),
    "plantwild_35_images": len(pw35_items),
    "plantwild_54_classes": len(pw54_classes),
    "plantwild_54_images": len(pw54_items),
    "added_orange_healthy": len(orange_ext_items),
    "target_classes": len(TARGET_36_CLASSES),
    "target_crops": len(CROPS_14),
    "plantseg_total_matched": len(ps_matched),
    "plantseg_unique_clean": len(clean_ps),
    "plantseg_internal_dups": ps_internal_dups,
    "plantseg_internet_leaks": ps_inet_leaks,
    "plantwild_36_total": len(pw_all_36_items),
    "plantwild_internal_dups": pw_internal_dups,
    "plantwild_internet_leaks": pw_inet_leaks,
    "internet_test_34c": len(inet_items),
    "yolo_no_leaf_count": yolo_no_leaf,
    "yolo_clean_leaf_mask50_count": int(clean_leaf_cnt),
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
