#!/usr/bin/env python3
"""
Tạo Notebook 04 (TN4): Đối Sánh Công Bằng 4 Kiến Trúc (ResNet-18, EfficientNet-B0, ResNet-50, ConvNeXt-Tiny)
áp dụng công thức thắng cuộc từ TN1–TN3 (2-Stage Curriculum: 14 Loài cây -> 36 Lớp Đa nhiệm + PlantSeg Mask Attention).
Log toàn bộ lên W&B (`group="TN4_4models"`) và xuất biểu đồ 300 DPI (`fig11_tn4_4models_curves_and_cm.png`).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
NB_PATH = ROOT_DIR / "notebooks" / "04_four_models_benchmark_tn4.ipynb"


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
            """# Notebook 04 (TN4): Đối Sánh Công Bằng 4 Kiến Trúc CNN Trên Bộ Đơn Lá Ngoài Trời (36 Lớp)

**Mục tiêu:** Áp dụng đồng nhất công thức tốt nhất đã chứng minh ở **Notebook 03 (TN1–TN3)** lên cả **4 kiến trúc** để đánh giá công bằng:
1. **`EfficientNet-B0`** (4.1M tham số — siêu nhẹ cho Mobile/Web)
2. **`ResNet-18`** (11.2M tham số — nhẹ, cân bằng tốc độ/độ chính xác)
3. **`ResNet-50`** (23.6M tham số — CNN cổ điển sâu)
4. **`ConvNeXt-Tiny`** (27.8M tham số — CNN hiện đại của Khôi, vùng nhìn rộng `7x7`)

**Quy trình đồng nhất (`SEED=42`, `FP16`, quản lý chặt RAM/VRAM, log live W&B `group="TN4_4models"`):**
- **Chặng 1 (5 epochs):** Học nhận diện **14 loài cây** ngoài tự nhiên (`full_difflr`).
- **Chặng 2 (10 epochs):** Kế thừa trọng số Chặng 1 → Học **36 lớp** (Đa nhiệm giữ nhánh loài cây `0.25` + Hàm phạt bám sát Mask `PlantSeg` `0.35`)."""
        ),
        code_cell(
            """import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

cwd = Path.cwd().resolve()
ROOT_DIR = next((p for p in [cwd, *cwd.parents] if (p / "scripts" / "outdoor_engine.py").exists()), cwd)
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.outdoor_engine import (
    CLEAN_DATA_DIR,
    FIG_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    DualHeadLeafNet,
    OutdoorLeafDataset,
    cleanup_memory,
    load_mapping_36,
    train_experiment,
)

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

C_BLUE, C_GREEN, C_ORANGE, C_RED = "#0072B2", "#009E73", "#E69F00", "#D55E00"

mapping = load_mapping_36()
df_all = pd.read_csv(CLEAN_DATA_DIR / "manifest.csv")
df_train = df_all[df_all["split"] == "train"].reset_index(drop=True)
df_valid = df_all[df_all["split"] == "valid"].reset_index(drop=True)

ARCH_CONFIGS = [
    {"arch": "efficientnet_b0", "display": "EfficientNet-B0", "batch_size": 32, "grad_accum": 1},
    {"arch": "resnet18",        "display": "ResNet-18",       "batch_size": 32, "grad_accum": 1},
    {"arch": "resnet50",        "display": "ResNet-50",       "batch_size": 24, "grad_accum": 2},
    {"arch": "convnext_tiny",   "display": "ConvNeXt-Tiny",   "batch_size": 24, "grad_accum": 2},
]
print("Sẵn sàng huấn luyện 4 kiến trúc trên:", "CUDA" if torch.cuda.is_available() else "CPU")"""
        ),
        code_cell(
            """tn4_stage1 = {}
tn4_stage2 = {}

for cfg in ARCH_CONFIGS:
    arch = cfg["arch"]
    bs = cfg["batch_size"]
    ga = cfg["grad_accum"]
    s1_ckpt = MODELS_DIR / f"tn4_{arch}_stage1_crop14_best.pth"
    s2_ckpt = MODELS_DIR / f"tn4_{arch}_stage2_36c_best.pth"

    print(f"\\n================ [{cfg['display']}] CHẶNG 1: 14 LOÀI CÂY (5 epochs) ================")
    tn4_stage1[arch] = train_experiment(
        arch=arch,
        df_train=df_train,
        df_valid=df_valid,
        mapping=mapping,
        run_name=f"TN4_S1_{arch}_crop14",
        wandb_group="TN4_4models_stage1",
        save_ckpt_path=s1_ckpt,
        task="crop",
        freeze_mode="full_difflr",
        warmup_epochs=1,
        total_epochs=5,
        batch_size=bs,
        grad_accum=ga,
        use_wandb=True,
    )

    print(f"\\n================ [{cfg['display']}] CHẶNG 2: 36 LỚP + MASK XAI (10 epochs) ================")
    tn4_stage2[arch] = train_experiment(
        arch=arch,
        df_train=df_train,
        df_valid=df_valid,
        mapping=mapping,
        run_name=f"TN4_S2_{arch}_36c_mask",
        wandb_group="TN4_4models_stage2",
        save_ckpt_path=s2_ckpt,
        task="disease",
        freeze_mode="full_difflr",
        warmup_epochs=1,
        total_epochs=10,
        batch_size=bs,
        grad_accum=ga,
        use_multitask_crop=True,
        crop_loss_weight=0.25,
        mask_loss_weight=0.35,
        init_backbone_from=s1_ckpt,
        use_wandb=True,
    )

rows = []
for cfg in ARCH_CONFIGS:
    a = cfg["arch"]
    s1 = tn4_stage1[a]
    s2 = tn4_stage2[a]
    rows.append({
        "Kiến trúc": cfg["display"],
        "S1 Crop F1 (%)": s1["best_metrics"]["val_crop_macro_f1"],
        "S2 Val Acc (%)": s2["best_metrics"]["val_acc"],
        "S2 Val Macro-F1 (%)": s2["best_metrics"]["val_macro_f1"],
        "S2 Crop Acc (%)": s2["best_metrics"]["val_crop_acc"],
        "XAI Energy-in-Mask (%)": s2["best_metrics"]["xai_energy_in_mask_pct"],
        "XAI Pointing (%)": s2["best_metrics"]["xai_pointing_acc_pct"],
        "Tổng thời gian (s)": round(s1["total_time_s"] + s2["total_time_s"], 1),
    })

df_tn4 = pd.DataFrame(rows)
display(df_tn4)"""
        ),
        code_cell(
            """# Vẽ Fig 11: Đường cong hội tụ 4 mô hình + Ma trận nhầm lẫn 14 loài cây của mô hình tốt nhất
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
palette = {
    "efficientnet_b0": C_GREEN,
    "resnet18": C_BLUE,
    "resnet50": C_ORANGE,
    "convnext_tiny": C_RED,
}

for cfg in ARCH_CONFIGS:
    a = cfg["arch"]
    hist = tn4_stage2[a]["history"]
    eps = [h["epoch"] for h in hist]
    f1s = [h["val_macro_f1"] for h in hist]
    axes[0].plot(eps, f1s, marker="o", linewidth=2.0, color=palette[a], label=f"{cfg['display']} (Max: {max(f1s):.2f}%)")

axes[0].set_xlabel("Epoch (Chặng 2 — 36 lớp + Mask XAI)", fontsize=10)
axes[0].set_ylabel("Validation Macro-F1 (%)", fontsize=10)
axes[0].set_title("(a) Đường cong hội tụ Macro-F1 của 4 kiến trúc (TN4)", fontsize=11, fontweight="bold", pad=10)
axes[0].legend(frameon=False, fontsize=9)

# Tính Ma trận nhầm lẫn 14 loài cây cho mô hình đứng đầu trên Valid
best_arch = max(ARCH_CONFIGS, key=lambda c: tn4_stage2[c["arch"]]["best_metrics"]["val_macro_f1"])["arch"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
best_model = DualHeadLeafNet(best_arch, mapping["num_classes"], mapping["num_crops"], pretrained=False).to(device)
best_model.load_state_dict(torch.load(MODELS_DIR / f"tn4_{best_arch}_stage2_36c_best.pth", map_location=device, weights_only=False)["model_state_dict"])
best_model.eval()

val_loader = DataLoader(OutdoorLeafDataset(df_valid, mapping, is_train=False), batch_size=32, shuffle=False, num_workers=2)
cls_to_crop = {int(k): int(v) for k, v in mapping["class_idx_to_crop_idx"].items()}
y_true_c, y_pred_c = [], []
with torch.no_grad():
    for imgs, y_cls, y_crop, _, _ in val_loader:
        logits_dis, _, _ = best_model(imgs.to(device))
        preds = logits_dis.argmax(dim=1).cpu().numpy()
        y_true_c.extend(y_crop.numpy().tolist())
        y_pred_c.extend([cls_to_crop[int(p)] for p in preds])

cm = confusion_matrix(y_true_c, y_pred_c, normalize="true") * 100.0
crop_names = [mapping["idx_to_crop"][str(i)].split("_")[0] for i in range(mapping["num_crops"])]
im = axes[1].imshow(cm, cmap="Blues", vmin=0, vmax=100)
axes[1].set_xticks(np.arange(len(crop_names)))
axes[1].set_yticks(np.arange(len(crop_names)))
axes[1].set_xticklabels(crop_names, rotation=45, ha="right", fontsize=8)
axes[1].set_yticklabels(crop_names, fontsize=8)
axes[1].set_title(f"(b) Ma trận nhầm lẫn 14 loài cây ({best_arch})", fontsize=11, fontweight="bold", pad=10)
axes[1].grid(False)
plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="Tỷ lệ (%)")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig11_tn4_4models_curves_and_cm.png", bbox_inches="tight")
plt.show()

del best_model, val_loader
cleanup_memory()

out_json = REPORTS_DIR / "tn4_4models_results.json"
with open(out_json, "w", encoding="utf-8") as f:
    json.dump({"stage1_crop14": tn4_stage1, "stage2_36c_mask": tn4_stage2, "summary_table": rows}, f, indent=2, ensure_ascii=False)
print("Đã lưu kết quả TN4 tại:", out_json)"""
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
