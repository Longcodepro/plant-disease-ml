#!/usr/bin/env python3
"""
Tạo Notebook 03: Các Thí Nghiệm Đối Chứng Có Kiểm Soát (Ablation Studies: TN1, TN2, TN3)
trên mô hình đại diện ResNet-18, có log trực tiếp lên W&B (`plant-disease-outdoor-36c`)
và xuất các biểu đồ chuẩn tạp chí 300 DPI (`fig8`, `fig9`, `fig10`).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
NB_PATH = ROOT_DIR / "notebooks" / "03_ablation_studies_tn1_tn2_tn3.ipynb"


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
            """# Notebook 03: Thí Nghiệm Đối Chứng Có Kiểm Soát (TN1, TN2, TN3)

**Cơ sở lý thuyết áp dụng từ 2 giáo trình:**
- *Designing Machine Learning Systems (Chip Huyen — Chương 4 & 6):* Dùng mô hình đại diện gọn nhẹ (`ResNet-18`) làm thí nghiệm đối chứng (Ablation Study) trước khi nhân rộng sang 4 kiến trúc; dùng **`Macro-F1`** kết hợp **Class-Weighted Loss** để tránh *Accuracy Paradox*.
- *Hands-On Machine Learning (Aurélien Géron — Chương 11 & 14):* Kiểm chứng chiến lược đóng băng/mở khóa tầng, tốc độ học phân tầng (*Differential LR*), `AdamW` + `CosineAnnealingLR`.

**3 Thí nghiệm có kiểm soát (mỗi thí nghiệm chỉ thay đổi đúng 1 biến số, `SEED=42`, log live lên W&B):**
1. **TN1 (Layer Freezing Ablation):** `fc_only` (đóng băng 100% Conv) vs `last_block` (mở `layer4`) vs `full_difflr` (mở toàn bộ với tốc độ học phân tầng).
2. **TN2 (Curriculum & Multi-Task Ablation):** Học thẳng 36 lớp vs Học 2 chặng (Chặng 1: 14 loài cây → Chặng 2: 36 lớp) vs 2 chặng + Đa nhiệm giữ nhánh loài cây song song.
3. **TN3 (Mask-Guided XAI Attention Ablation):** Không dùng Mask `PlantSeg` vs Có dùng hàm phạt **CAM-Mask Alignment** (`mask_loss_weight=0.35`) — đo trực tiếp năng lượng XAI rơi vào đúng vết bệnh (`Energy-in-Mask %`, `Pointing Game %`) và vẽ đối chiếu trực quan."""
        ),
        code_cell(
            """import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

cwd = Path.cwd().resolve()
ROOT_DIR = next((p for p in [cwd, *cwd.parents] if (p / "scripts" / "outdoor_engine.py").exists()), cwd)
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.outdoor_engine import (
    CLEAN_DATA_DIR,
    FIG_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODELS_DIR,
    REPORTS_DIR,
    DualHeadLeafNet,
    cleanup_memory,
    load_mapping_36,
    train_experiment,
)
from torchvision import transforms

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

print(f"Dữ liệu sạch sẵn sàng: Train={len(df_train):,} (mask={df_train['has_mask'].sum():,}) | Valid={len(df_valid):,} (mask={df_valid['has_mask'].sum():,})")"""
        ),
        md_cell(
            """## Thí nghiệm 1 (TN1): Chiến lược Đóng băng vs Mở khóa tầng (`Layer Freezing Ablation`)

So sánh 3 chế độ trên cùng kiến trúc `ResNet-18` (8 epochs, cùng dữ liệu, cùng `SEED=42`):
- **TN1-A (`fc_only`):** Đóng băng toàn bộ 17 tầng tích chập, chỉ train tầng phân loại cuối.
- **TN1-B (`last_block`):** Mở khóa khối sâu cuối cùng (`layer4`) + tầng phân loại.
- **TN1-C (`full_difflr`):** Khởi động đóng băng 1 epoch → Mở khóa toàn bộ 18 tầng với tốc độ học phân tầng (`early=3e-5`, `late=1.5e-4`, `head=8e-4`)."""
        ),
        code_cell(
            """tn1_results = {}
for key, mode, warmup in [
    ("TN1_A_fc_only", "fc_only", 0),
    ("TN1_B_last_block", "last_block", 1),
    ("TN1_C_full_difflr", "full_difflr", 1),
]:
    print(f"\\n>>> Running {key} (mode={mode}) ...")
    tn1_results[key] = train_experiment(
        arch="resnet18",
        df_train=df_train,
        df_valid=df_valid,
        mapping=mapping,
        run_name=key,
        wandb_group="TN1_freezing",
        save_ckpt_path=MODELS_DIR / f"{key.lower()}_best.pth",
        task="disease",
        freeze_mode=mode,
        warmup_epochs=warmup,
        total_epochs=8,
        batch_size=32,
        use_multitask_crop=False,
        mask_loss_weight=0.0,
        use_wandb=True,
    )

df_tn1 = pd.DataFrame([
    {"Cấu hình": k, **v["best_metrics"], "Best Epoch": v["best_epoch"], "Time (s)": v["total_time_s"]}
    for k, v in tn1_results.items()
])
display(df_tn1)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
colors_tn1 = {"TN1_A_fc_only": C_RED, "TN1_B_last_block": C_ORANGE, "TN1_C_full_difflr": C_GREEN}
labels_tn1 = {"TN1_A_fc_only": "A: Đóng băng 100% Conv", "TN1_B_last_block": "B: Mở layer4 + head", "TN1_C_full_difflr": "C: Mở toàn bộ (Diff-LR)"}

for k, res in tn1_results.items():
    eps = [h["epoch"] for h in res["history"]]
    f1s = [h["val_macro_f1"] for h in res["history"]]
    axes[0].plot(eps, f1s, marker="o", linewidth=2.0, color=colors_tn1[k], label=labels_tn1[k])

axes[0].set_xlabel("Epoch", fontsize=10)
axes[0].set_ylabel("Validation Macro-F1 (%)", fontsize=10)
axes[0].set_title("(a) Đường cong hội tụ Macro-F1 theo chiến lược mở tầng", fontsize=10.8, fontweight="bold", pad=10)
axes[0].legend(frameon=False, fontsize=8.8)

names = [labels_tn1[k] for k in tn1_results]
best_f1s = [tn1_results[k]["best_metrics"]["val_macro_f1"] for k in tn1_results]
best_accs = [tn1_results[k]["best_metrics"]["val_acc"] for k in tn1_results]
x = np.arange(len(names))
w = 0.34
axes[1].bar(x - w/2, best_accs, w, color=C_BLUE, label="Val Accuracy (%)")
axes[1].bar(x + w/2, best_f1s, w, color=C_GREEN, label="Val Macro-F1 (%)")
axes[1].set_xticks(x)
axes[1].set_xticklabels(["A: Khóa Conv", "B: Mở layer4", "C: Mở Full\\n(Diff-LR)"], fontsize=9.5)
axes[1].set_ylabel("Điểm số (%)", fontsize=10)
axes[1].set_title("(b) So sánh hiệu năng đỉnh giữa 3 cấu hình TN1", fontsize=10.8, fontweight="bold", pad=10)
axes[1].legend(frameon=False, fontsize=9)
axes[1].set_ylim(0, 100)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig8_tn1_freezing_ablation.png", bbox_inches="tight")
plt.show()"""
        ),
        md_cell(
            """## Thí nghiệm 2 (TN2): Học thẳng 36 lớp vs Học cuốn chiếu 2 chặng (Cây → Bệnh) + Đa nhiệm

Kiểm chứng giả thuyết trọng tâm:
- **TN2-A (Flat 36-class):** Chính là mốc `TN1_C_full_difflr` (học thẳng 36 lớp từ ImageNet).
- **Stage 1 (Crop Pre-training):** Huấn luyện `ResNet-18` học chuyên nhận diện **14 loài cây** trong 5 epochs.
- **TN2-B (2-Stage Curriculum):** Kế thừa backbone đã thuộc 14 loài cây từ Stage 1 → học tiếp 36 lớp (8 epochs).
- **TN2-C (2-Stage + Multi-Task):** Kế thừa backbone từ Stage 1 → học 36 lớp **đồng thời giữ nhánh nhận diện 14 loài cây song song** (`crop_loss_weight=0.25`)."""
        ),
        code_cell(
            """print(">>> Running TN2_Stage1_ResNet18_14Crops (5 epochs) ...")
tn2_stage1 = train_experiment(
    arch="resnet18",
    df_train=df_train,
    df_valid=df_valid,
    mapping=mapping,
    run_name="TN2_Stage1_ResNet18_14Crops",
    wandb_group="TN2_curriculum",
    save_ckpt_path=MODELS_DIR / "tn2_stage1_resnet18_crop14_best.pth",
    task="crop",
    freeze_mode="full_difflr",
    warmup_epochs=1,
    total_epochs=5,
    batch_size=32,
    use_wandb=True,
)

print("\\n>>> Running TN2_B_2Stage_NoMultiTask ...")
tn2_b = train_experiment(
    arch="resnet18",
    df_train=df_train,
    df_valid=df_valid,
    mapping=mapping,
    run_name="TN2_B_2Stage_NoMultiTask",
    wandb_group="TN2_curriculum",
    save_ckpt_path=MODELS_DIR / "tn2_b_2stage_nomultitask_best.pth",
    task="disease",
    freeze_mode="full_difflr",
    warmup_epochs=1,
    total_epochs=8,
    batch_size=32,
    use_multitask_crop=False,
    mask_loss_weight=0.0,
    init_backbone_from=MODELS_DIR / "tn2_stage1_resnet18_crop14_best.pth",
    use_wandb=True,
)

print("\\n>>> Running TN2_C_2Stage_MultiTask ...")
tn2_c = train_experiment(
    arch="resnet18",
    df_train=df_train,
    df_valid=df_valid,
    mapping=mapping,
    run_name="TN2_C_2Stage_MultiTask",
    wandb_group="TN2_curriculum",
    save_ckpt_path=MODELS_DIR / "tn2_c_2stage_multitask_best.pth",
    task="disease",
    freeze_mode="full_difflr",
    warmup_epochs=1,
    total_epochs=8,
    batch_size=32,
    use_multitask_crop=True,
    crop_loss_weight=0.25,
    mask_loss_weight=0.0,
    init_backbone_from=MODELS_DIR / "tn2_stage1_resnet18_crop14_best.pth",
    use_wandb=True,
)

tn2_results = {
    "TN2_A_Flat_36c": tn1_results["TN1_C_full_difflr"],
    "TN2_B_2Stage_Curriculum": tn2_b,
    "TN2_C_2Stage_MultiTask": tn2_c,
}
df_tn2 = pd.DataFrame([
    {"Cấu hình": k, **v["best_metrics"]}
    for k, v in tn2_results.items()
])
display(df_tn2)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
keys_tn2 = list(tn2_results.keys())
short_lbl = ["A: Học thẳng\\n36 lớp", "B: Cuốn chiếu\\nCây -> Bệnh", "C: Cuốn chiếu\\n+ Đa nhiệm"]
f1_vals = [tn2_results[k]["best_metrics"]["val_macro_f1"] for k in keys_tn2]
crop_vals = [tn2_results[k]["best_metrics"]["val_crop_acc"] for k in keys_tn2]
err_crop_vals = [tn2_results[k]["best_metrics"]["wrong_crop_pct_of_errors"] for k in keys_tn2]

x = np.arange(len(keys_tn2))
w = 0.34
axes[0].bar(x - w/2, f1_vals, w, color=C_GREEN, label="Val Macro-F1 36 lớp (%)")
axes[0].bar(x + w/2, crop_vals, w, color=C_BLUE, label="Độ chính xác 14 Loài cây (%)")
axes[0].set_xticks(x)
axes[0].set_xticklabels(short_lbl, fontsize=9.2)
axes[0].set_ylabel("Điểm số (%)", fontsize=10)
axes[0].set_title("(a) Hiệu quả Học cuốn chiếu Cây -> Bệnh & Đa nhiệm", fontsize=10.8, fontweight="bold", pad=10)
axes[0].legend(frameon=False, fontsize=8.8)
axes[0].set_ylim(0, 105)

axes[1].bar(short_lbl, err_crop_vals, color=[C_RED, C_ORANGE, C_GREEN], width=0.48, edgecolor="#1e293b", linewidth=0.6)
axes[1].set_ylabel("% ca đoán sai do nhầm loài cây (thấp hơn = tốt hơn)", fontsize=9.5)
axes[1].set_title("(b) Tỷ lệ lỗi nhầm loài cây trong tổng số ca sai", fontsize=10.8, fontweight="bold", pad=10)
axes[1].set_ylim(0, max(err_crop_vals) + 15)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig9_tn2_curriculum_ablation.png", bbox_inches="tight")
plt.show()"""
        ),
        md_cell(
            """## Thí nghiệm 3 (TN3): Hiệu quả của Mask `PlantSeg` lên độ chuẩn XAI tô đốm bệnh

So sánh trực tiếp trên cùng nền tảng tốt nhất của TN2 (`2-Stage + Multi-Task`):
- **TN3-A (`No Mask Loss`):** Chính là `TN2_C_2Stage_MultiTask` (`mask_loss_weight = 0.0`).
- **TN3-B (`With PlantSeg Mask Attention`):** Thêm hàm phạt bám sát bản đồ Mask chuyên gia (`mask_loss_weight = 0.35`).
Đánh giá cả **Macro-F1** lẫn **XAI Energy-in-Mask (%)** và **XAI Pointing Game (%)**, kèm ảnh đối chiếu trực quan 4 cột."""
        ),
        code_cell(
            """print(">>> Running TN3_B_With_Mask_Attention ...")
tn3_b = train_experiment(
    arch="resnet18",
    df_train=df_train,
    df_valid=df_valid,
    mapping=mapping,
    run_name="TN3_B_With_Mask_Attention",
    wandb_group="TN3_mask_xai",
    save_ckpt_path=MODELS_DIR / "tn3_b_resnet18_mask_xai_best.pth",
    task="disease",
    freeze_mode="full_difflr",
    warmup_epochs=1,
    total_epochs=8,
    batch_size=32,
    use_multitask_crop=True,
    crop_loss_weight=0.25,
    mask_loss_weight=0.35,
    init_backbone_from=MODELS_DIR / "tn2_stage1_resnet18_crop14_best.pth",
    use_wandb=True,
)

tn3_results = {
    "TN3_A_No_Mask": tn2_c,
    "TN3_B_With_Mask": tn3_b,
}
df_tn3 = pd.DataFrame([
    {"Cấu hình": k, **v["best_metrics"]}
    for k, v in tn3_results.items()
])
display(df_tn3)

# Soi trực quan 4 cột: Đơn lá | Mask chuyên gia | XAI Không Mask | XAI Có Mask
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
m_nomask = DualHeadLeafNet("resnet18", mapping["num_classes"], mapping["num_crops"], pretrained=False).to(device)
m_nomask.load_state_dict(torch.load(MODELS_DIR / "tn2_c_2stage_multitask_best.pth", map_location=device, weights_only=False)["model_state_dict"])
m_nomask.eval()

m_mask = DualHeadLeafNet("resnet18", mapping["num_classes"], mapping["num_crops"], pretrained=False).to(device)
m_mask.load_state_dict(torch.load(MODELS_DIR / "tn3_b_resnet18_mask_xai_best.pth", map_location=device, weights_only=False)["model_state_dict"])
m_mask.eval()

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

df_val_masked = df_valid[(df_valid["has_mask"] == True) & (df_valid["mask_pct"] >= 6.0) & (df_valid["mask_pct"] <= 35.0)]
chosen_rows = []
seen_cls = set()
for _, r in df_val_masked.iterrows():
    if r["class_36"] not in seen_cls:
        chosen_rows.append(r)
        seen_cls.add(r["class_36"])
    if len(chosen_rows) == 4:
        break

def render_cam_overlay(rgb_224: np.ndarray, cam_7x7: np.ndarray) -> np.ndarray:
    heat = cv2.resize(cam_7x7, (224, 224), interpolation=cv2.INTER_CUBIC)
    heat = np.clip(heat, 0.0, 1.0)
    cmap = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    cmap = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)
    return (rgb_224 * 0.55 + cmap * 0.45).astype(np.uint8)

fig, axes = plt.subplots(len(chosen_rows), 4, figsize=(12.5, 3.0 * len(chosen_rows)))
with torch.no_grad():
    for i, r in enumerate(chosen_rows):
        img_pil = Image.open(CLEAN_DATA_DIR / r["image_rel"]).convert("RGB")
        rgb_224 = np.array(img_pil.resize((224, 224)))
        msk_224 = np.array(Image.open(CLEAN_DATA_DIR / r["mask_rel"]).convert("L").resize((224, 224), Image.NEAREST)) > 127
        msk_ov = rgb_224.copy()
        msk_ov[msk_224] = (msk_ov[msk_224] * 0.45 + np.array([239, 68, 68]) * 0.55).astype(np.uint8)

        x_in = val_tf(img_pil).unsqueeze(0).to(device)
        y_idx = torch.tensor([mapping["class_to_idx"][r["class_36"]]], device=device)

        _, _, f1 = m_nomask(x_in)
        cam1 = m_nomask.compute_cam(f1.float(), y_idx)[0].cpu().numpy()
        _, _, f2 = m_mask(x_in)
        cam2 = m_mask.compute_cam(f2.float(), y_idx)[0].cpu().numpy()

        axes[i, 0].imshow(rgb_224)
        axes[i, 0].set_title(f"{r['class_36']}", fontsize=8.2, fontweight="bold")
        axes[i, 1].imshow(msk_ov)
        axes[i, 1].set_title("Mask chuyên gia (PlantSeg)", fontsize=8.2, fontweight="bold")
        axes[i, 2].imshow(render_cam_overlay(rgb_224, cam1))
        axes[i, 2].set_title("XAI (Không Mask Loss)", fontsize=8.2, fontweight="bold")
        axes[i, 3].imshow(render_cam_overlay(rgb_224, cam2))
        axes[i, 3].set_title("XAI (Có Mask Loss)", fontsize=8.2, fontweight="bold")
        for j in range(4):
            axes[i, j].axis("off")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig10_tn3_mask_xai_comparison.png", bbox_inches="tight")
plt.show()

del m_nomask, m_mask
cleanup_memory()

out_json = REPORTS_DIR / "ablation_tn1_tn2_tn3_results.json"
with open(out_json, "w", encoding="utf-8") as f:
    json.dump({
        "tn1_freezing": tn1_results,
        "tn2_stage1_crop": tn2_stage1,
        "tn2_curriculum": tn2_results,
        "tn3_mask_xai": tn3_results,
    }, f, indent=2, ensure_ascii=False)
print("Đã lưu kết quả TN1–TN3 tại:", out_json)"""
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
