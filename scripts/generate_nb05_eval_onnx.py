#!/usr/bin/env python3
"""
Tạo Notebook 05 (TN5 & TN6):
- TN5: Đánh giá thực tế trên tập thi độc lập `data/internet_test/` (1,221 ảnh) — So sánh:
  (1) Trước YOLO (nguyên ảnh gốc)
  (2) Sau YOLO + Hard Majority Voting
  (3) Sau YOLO + Equal Soft Voting
  (4) Sau YOLO + Weighted Soft Voting (Diện tích × Độ nét)
  (5) Sau YOLO + Weighted Soft Voting + Khi người dùng chọn sẵn loài cây trên Web (Oracle Crop Filter)
- TN6: Xuất ONNX FP32 & INT8 cho cả 4 kiến trúc, đo dung lượng (MB), độ trễ CPU/GPU (ms) và vẽ Biểu đồ Pareto
  để chốt mô hình Production tối ưu & rẻ nhất.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
NB_PATH = ROOT_DIR / "notebooks" / "05_eval_internet_and_onnx_pareto_tn5_tn6.ipynb"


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
            """# Notebook 05 (TN5 & TN6): Đánh Giá Thực Tế Trước/Sau YOLO, Nén ONNX INT8 & Biểu Đồ Pareto

**Áp dụng Chip Huyen (*Designing ML Systems* — Chương 7 & 8):**
- **TN5 (Domain Shift & Voting Ablation trên `internet_test`):** Kiểm chứng độc lập trên 1,221 ảnh ngoài tự nhiên (0% rò rỉ), đối chứng trực tiếp **Trước YOLO** vs **Sau YOLO** với 3 thuật toán tổng hợp nhiều lá (Hard Majority, Equal Soft, **Area × Sharpness Weighted Soft Voting**) và kịch bản người dùng chọn loài cây trên Web.
- **TN6 (Model Compression & Pareto Trade-off):** Chuyển đổi cả 4 kiến trúc sang **ONNX FP32 & INT8**, đo tốc độ CPU/GPU (ms/ảnh), dung lượng (MB) và độ chính xác sau nén → Chốt mô hình **tối ưu & rẻ nhất** cho Production Web/Mobile."""
        ),
        code_cell(
            """import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torchvision import transforms
from ultralytics import YOLO

cwd = Path.cwd().resolve()
ROOT_DIR = next((p for p in [cwd, *cwd.parents] if (p / "scripts" / "outdoor_engine.py").exists()), cwd)
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.outdoor_engine import (
    FIG_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INTERNET_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    DualHeadLeafNet,
    cleanup_memory,
    load_mapping_36,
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

C_BLUE, C_GREEN, C_ORANGE, C_RED, C_SLATE = "#0072B2", "#009E73", "#E69F00", "#D55E00", "#64748B"

mapping = load_mapping_36()
class_to_idx = mapping["class_to_idx"]
crop_to_idx = mapping["crop_to_idx"]
cls_to_crop = {int(k): int(v) for k, v in mapping["class_idx_to_crop_idx"].items()}
YOLO_PATH = ROOT_DIR / "models" / "yolo" / "yolov8n_leaf.pt"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Đọc danh sách ảnh internet_test (chỉ lấy các lớp nằm trong 36 lớp mục tiêu)
inet_items = []
for cls_dir in sorted(INTERNET_DIR.iterdir()):
    if cls_dir.is_dir() and cls_dir.name in class_to_idx:
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                inet_items.append({
                    "path": p,
                    "class_36": cls_dir.name,
                    "y_cls": class_to_idx[cls_dir.name],
                    "y_crop": crop_to_idx[cls_dir.name.split("___")[0]],
                })

print(f"Internet Test: {len(inet_items):,} ảnh trên {len(set(x['class_36'] for x in inet_items))} lớp")"""
        ),
        md_cell(
            """## Thí nghiệm 5 (TN5): Tiền cắt YOLO trên `internet_test` & Đối chứng 4 mô hình (Trước vs Sau YOLO + 3 phép Biểu quyết)"""
        ),
        code_cell(
            """# Chạy YOLO một lần duy nhất trên internet_test để lưu danh sách khung lá + diện tích + độ nét (tiết kiệm RAM)
def expand_box(box, w_img, h_img, margin=0.10):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    return (
        max(0, int(round(x1 - bw * margin))),
        max(0, int(round(y1 - bh * margin))),
        min(w_img, int(round(x2 + bw * margin))),
        min(h_img, int(round(y2 + bh * margin))),
    )

def sharpness_score(rgb_arr: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
    return float(max(1.0, cv2.Laplacian(gray, cv2.CV_64F).var()))

yolo = YOLO(str(YOLO_PATH))
inet_boxes_meta = []
BATCH = 16
for start in range(0, len(inet_items), BATCH):
    batch = inet_items[start : start + BATCH]
    paths = [str(x["path"]) for x in batch]
    for item, res in zip(batch, yolo.predict(paths, conf=0.30, imgsz=640, stream=True, verbose=False)):
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        with Image.open(item["path"]) as im_tmp:
            rgb = np.array(im_tmp.convert("RGB"))
        h_img, w_img = rgb.shape[:2]
        crops_meta = []
        if len(boxes) > 0:
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            order = np.argsort(-areas)[:5]  # tối đa 5 lá lớn nhất/ảnh
            for idx_b in order:
                x1, y1, x2, y2 = expand_box(boxes[idx_b], w_img, h_img)
                cw, ch = x2 - x1, y2 - y1
                if min(cw, ch) < 64:
                    continue
                crop_rgb = rgb[y1:y2, x1:x2]
                crops_meta.append({
                    "box": (x1, y1, x2, y2),
                    "area": float(cw * ch),
                    "sharpness": sharpness_score(crop_rgb),
                })
        inet_boxes_meta.append(crops_meta)
        del rgb
    if (start // BATCH) % 10 == 0:
        gc.collect()

del yolo
cleanup_memory()
detected_pct = sum(1 for m in inet_boxes_meta if len(m) > 0) / len(inet_boxes_meta) * 100.0
print(f"YOLO phát hiện được >=1 lá trên {detected_pct:.2f}% ảnh internet_test")"""
        ),
        code_cell(
            """val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

ARCHS = [
    ("efficientnet_b0", "EfficientNet-B0"),
    ("resnet18", "ResNet-18"),
    ("resnet50", "ResNet-50"),
    ("convnext_tiny", "ConvNeXt-Tiny"),
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
y_true = np.array([x["y_cls"] for x in inet_items])
y_true_crop = np.array([x["y_crop"] for x in inet_items])
crop_to_class_idxs = {}
for ci in range(mapping["num_crops"]):
    crop_to_class_idxs[ci] = [k for k, v in cls_to_crop.items() if v == ci]

@torch.no_grad()
def predict_batch_tta(model: DualHeadLeafNet, pil_list: list[Image.Image]) -> np.ndarray:
    xs = torch.stack([val_tf(im) for im in pil_list]).to(device)
    with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        p1 = F.softmax(model(xs)[0].float(), dim=1)
        p2 = F.softmax(model(torch.flip(xs, dims=[3]))[0].float(), dim=1)
    return (0.5 * (p1 + p2)).cpu().numpy()

tn5_results = {}
for arch, disp in ARCHS:
    ckpt_p = MODELS_DIR / f"tn4_{arch}_stage2_36c_best.pth"
    model = DualHeadLeafNet(arch, mapping["num_classes"], mapping["num_crops"], pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()

    probs_before = []
    probs_hard = []
    probs_equal = []
    probs_area_sharp = []
    probs_dual = []

    for item, c_metas in zip(inet_items, inet_boxes_meta):
        with Image.open(item["path"]) as im_raw:
            im_rgb = im_raw.convert("RGB")
            p_raw = predict_batch_tta(model, [im_rgb])[0]
            probs_before.append(p_raw)

            if len(c_metas) == 0:
                probs_hard.append(p_raw)
                probs_equal.append(p_raw)
                probs_area_sharp.append(p_raw)
                probs_dual.append(p_raw)
            else:
                crop_pils = [im_rgb.crop(cm["box"]) for cm in c_metas]
                p_crops = predict_batch_tta(model, crop_pils)

                # 1. Hard Majority Voting
                votes = Counter(p_crops.argmax(axis=1).tolist())
                top_cls = votes.most_common(1)[0][0]
                one_hot = np.zeros_like(p_raw)
                one_hot[top_cls] = 1.0
                probs_hard.append(one_hot)

                # 2. Equal Soft Voting
                probs_equal.append(p_crops.mean(axis=0))

                # 3. Area x log(Sharpness) Weighted Soft Voting
                w = np.array([cm["area"] * np.log1p(cm["sharpness"]) for cm in c_metas], dtype=np.float64)
                w = w / np.maximum(w.sum(), 1e-8)
                p_as = (p_crops * w[:, None]).sum(axis=0)
                probs_area_sharp.append(p_as)

                # 4. Dual-View (50% Raw + 50% Area*Sharpness YOLO)
                probs_dual.append(0.5 * p_raw + 0.5 * p_as)

    def score_probs(P: np.ndarray):
        pred = P.argmax(axis=1)
        acc = accuracy_score(y_true, pred) * 100.0
        mf1 = f1_score(y_true, pred, average="macro", zero_division=0) * 100.0
        top3 = np.mean([y_true[i] in np.argsort(-P[i])[:3] for i in range(len(y_true))]) * 100.0
        # Kịch bản người dùng chọn sẵn loài cây trên Web (Known Crop Filter)
        oracle_pred = []
        for i in range(len(y_true)):
            idxs = crop_to_class_idxs[y_true_crop[i]]
            oracle_pred.append(idxs[int(np.argmax(P[i, idxs]))])
        known_crop_acc = accuracy_score(y_true, oracle_pred) * 100.0
        return {
            "top1_acc": round(acc, 2),
            "top3_acc": round(top3, 2),
            "macro_f1": round(mf1, 2),
            "known_crop_acc": round(known_crop_acc, 2),
        }

    tn5_results[arch] = {
        "display": disp,
        "before_yolo": score_probs(np.array(probs_before)),
        "after_yolo_hard": score_probs(np.array(probs_hard)),
        "after_yolo_equal": score_probs(np.array(probs_equal)),
        "after_yolo_area_sharp": score_probs(np.array(probs_area_sharp)),
        "dual_view_area_sharp": score_probs(np.array(probs_dual)),
    }
    print(f"[{disp:16s}] Before={tn5_results[arch]['before_yolo']['top1_acc']:.2f}% | YOLO Hard={tn5_results[arch]['after_yolo_hard']['top1_acc']:.2f}% | YOLO Equal={tn5_results[arch]['after_yolo_equal']['top1_acc']:.2f}% | YOLO Area*Sharp={tn5_results[arch]['after_yolo_area_sharp']['top1_acc']:.2f}% | Dual={tn5_results[arch]['dual_view_area_sharp']['top1_acc']:.2f}% | KnownCrop={tn5_results[arch]['after_yolo_area_sharp']['known_crop_acc']:.2f}%")

    del model
    cleanup_memory()

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
arch_names = [disp for _, disp in ARCHS]
x = np.arange(len(ARCHS))
w = 0.19
modes = [
    ("before_yolo", "Trước YOLO (Nguyên ảnh)", C_SLATE),
    ("after_yolo_hard", "YOLO + Hard Voting", C_RED),
    ("after_yolo_equal", "YOLO + Equal Soft", C_ORANGE),
    ("after_yolo_area_sharp", "YOLO + Diện tích × Độ nét", C_GREEN),
]
for idx_m, (mk, ml, mc) in enumerate(modes):
    vals = [tn5_results[a][mk]["top1_acc"] for a, _ in ARCHS]
    axes[0].bar(x + (idx_m - 1.5) * w, vals, w, color=mc, label=ml)
axes[0].set_xticks(x)
axes[0].set_xticklabels(arch_names, fontsize=9.5)
axes[0].set_ylabel("Internet Test Top-1 Accuracy (%)", fontsize=10)
axes[0].set_title("(a) Đối chứng Trước vs Sau YOLO & 3 phép Biểu quyết (TN5)", fontsize=10.8, fontweight="bold", pad=10)
axes[0].legend(frameon=False, fontsize=8.2)
axes[0].set_ylim(0, 90)

auto_vals = [tn5_results[a]["after_yolo_area_sharp"]["top1_acc"] for a, _ in ARCHS]
known_vals = [tn5_results[a]["after_yolo_area_sharp"]["known_crop_acc"] for a, _ in ARCHS]
w2 = 0.34
axes[1].bar(x - w2/2, auto_vals, w2, color=C_BLUE, label="Tự động đoán hoàn toàn (36 lớp)")
axes[1].bar(x + w2/2, known_vals, w2, color=C_GREEN, label="Khi chọn sẵn loài cây trên Web")
axes[1].set_xticks(x)
axes[1].set_xticklabels(arch_names, fontsize=9.5)
axes[1].set_ylabel("Internet Test Top-1 Accuracy (%)", fontsize=10)
axes[1].set_title("(b) Lợi ích khi người dùng chọn loài cây trên giao diện Web", fontsize=10.8, fontweight="bold", pad=10)
axes[1].legend(frameon=False, fontsize=8.8)
axes[1].set_ylim(0, 100)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig12_tn5_yolo_voting_comparison.png", bbox_inches="tight")
plt.show()"""
        ),
        md_cell(
            """## Thí nghiệm 6 (TN6): Nén ONNX (FP32 → INT8) & Biểu đồ Pareto (Độ chính xác vs Chi phí phần cứng)

Xuất 4 mô hình sang ONNX (trả về đồng thời `logits_36`, `logits_14_crop`, `feat_map_7x7` để Web chạy trực tiếp **XAI Grad-CAM** không cần PyTorch!), nén INT8 và đo dung lượng + tốc độ CPU thực tế."""
        ),
        code_cell(
            """class OnnxExportWrapper(nn.Module):
    def __init__(self, core: DualHeadLeafNet):
        super().__init__()
        self.core = core
    def forward(self, x: torch.Tensor):
        return self.core(x)

def benchmark_ort_cpu(onnx_path: Path, n_warmup: int = 8, n_runs: int = 30) -> float:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)
    for _ in range(n_warmup):
        sess.run(None, {in_name: dummy})
    t0 = time.perf_counter()
    for _ in range(n_runs):
        sess.run(None, {in_name: dummy})
    ms = (time.perf_counter() - t0) / n_runs * 1000.0
    del sess
    return round(ms, 2)

tn6_rows = []
dummy_t = torch.randn(1, 3, 224, 224)

for arch, disp in ARCHS:
    ckpt_p = MODELS_DIR / f"tn4_{arch}_stage2_36c_best.pth"
    model = DualHeadLeafNet(arch, mapping["num_classes"], mapping["num_crops"], pretrained=False)
    model.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=False)["model_state_dict"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    fp32_path = MODELS_DIR / f"tn6_{arch}_fp32.onnx"
    int8_path = MODELS_DIR / f"tn6_{arch}_int8.onnx"

    torch.onnx.export(
        OnnxExportWrapper(model),
        dummy_t,
        str(fp32_path),
        input_names=["input"],
        output_names=["logits_disease", "logits_crop", "feat_map"],
        dynamic_axes={"input": {0: "batch"}, "logits_disease": {0: "batch"}, "logits_crop": {0: "batch"}, "feat_map": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(
        str(fp32_path),
        str(int8_path),
        weight_type=QuantType.QUInt8,
        extra_options={"DisableShapeInference": True},
    )

    fp32_mb = round(fp32_path.stat().st_size / (1024 * 1024), 2)
    int8_mb = round(int8_path.stat().st_size / (1024 * 1024), 2)
    cpu_fp32_ms = benchmark_ort_cpu(fp32_path)
    cpu_int8_ms = benchmark_ort_cpu(int8_path)

    # Kiểm tra nhanh độ chính xác INT8 trên 200 ảnh mẫu internet_test (Before YOLO) để đo độ lệch nén
    sess_i8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    in_name = sess_i8.get_inputs()[0].name
    step_idx = np.linspace(0, len(inet_items) - 1, min(250, len(inet_items)), dtype=int)
    preds_i8, preds_f32_ref = [], []
    with torch.no_grad():
        for i in step_idx:
            with Image.open(inet_items[i]["path"]) as im_tmp:
                x_np = val_tf(im_tmp.convert("RGB")).unsqueeze(0).numpy()
            out_i8 = sess_i8.run(None, {in_name: x_np})[0][0]
            out_f32 = model(torch.from_numpy(x_np))[0][0].numpy()
            preds_i8.append(int(np.argmax(out_i8)))
            preds_f32_ref.append(int(np.argmax(out_f32)))
    agreement_pct = round(np.mean(np.array(preds_i8) == np.array(preds_f32_ref)) * 100.0, 2)
    del sess_i8, model
    cleanup_memory()

    tn6_rows.append({
        "arch": arch,
        "display": disp,
        "params_M": round(n_params / 1e6, 2),
        "fp32_mb": fp32_mb,
        "int8_mb": int8_mb,
        "cpu_fp32_ms": cpu_fp32_ms,
        "cpu_int8_ms": cpu_int8_ms,
        "int8_agreement_pct": agreement_pct,
        "inet_yolo_acc": tn5_results[arch]["after_yolo_area_sharp"]["top1_acc"],
        "inet_dual_acc": tn5_results[arch]["dual_view_area_sharp"]["top1_acc"],
        "inet_known_crop_acc": tn5_results[arch]["after_yolo_area_sharp"]["known_crop_acc"],
    })

df_tn6 = pd.DataFrame(tn6_rows)
display(df_tn6)

# Vẽ Fig 13: Biểu đồ Pareto (Độ chính xác Internet Test vs Độ trễ CPU INT8 & Dung lượng INT8 MB)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
colors_p = [C_GREEN, C_BLUE, C_ORANGE, C_RED]

for idx_r, row in df_tn6.iterrows():
    axes[0].scatter(row["cpu_int8_ms"], row["inet_dual_acc"], s=row["int8_mb"] * 14 + 90, color=colors_p[idx_r], edgecolors="#1e293b", linewidth=1.0, alpha=0.9, label=f"{row['display']} ({row['int8_mb']} MB)")
axes[0].set_xlabel("Độ trễ suy luận CPU INT8 (ms/ảnh — nhỏ hơn là nhanh hơn)", fontsize=9.8)
axes[0].set_ylabel("Internet Test Top-1 Accuracy (%)", fontsize=10)
axes[0].set_title("(a) Biểu đồ Pareto: Độ chính xác vs Tốc độ CPU", fontsize=11, fontweight="bold", pad=10)
axes[0].legend(frameon=False, fontsize=8.8)

x = np.arange(len(df_tn6))
w = 0.35
axes[1].bar(x - w/2, df_tn6["fp32_mb"], w, color=C_SLATE, label="ONNX FP32 (MB)")
axes[1].bar(x + w/2, df_tn6["int8_mb"], w, color=C_GREEN, label="ONNX INT8 (MB)")
axes[1].set_xticks(x)
axes[1].set_xticklabels(df_tn6["display"], fontsize=9.5)
axes[1].set_ylabel("Dung lượng file mô hình (MB)", fontsize=10)
axes[1].set_title("(b) So sánh dung lượng trước và sau nén lượng tử hóa INT8", fontsize=11, fontweight="bold", pad=10)
axes[1].legend(frameon=False, fontsize=9)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig13_tn6_pareto_cost_vs_acc.png", bbox_inches="tight")
plt.show()

# Log bảng tổng kết TN5 & TN6 lên W&B
try:
    import wandb
    wb_run = wandb.init(project="plant-disease-outdoor-36c", group="TN5_TN6_eval_pareto", name="TN5_TN6_Grand_Summary", reinit="finish_previous")
    wb_run.log({"tn5_tn6_summary": wandb.Table(dataframe=df_tn6)})
    wb_run.finish()
except Exception as exc:
    print("[W&B Warn]", exc)

out_json = REPORTS_DIR / "tn5_tn6_eval_onnx_results.json"
with open(out_json, "w", encoding="utf-8") as f:
    json.dump({"tn5_internet_eval": tn5_results, "tn6_onnx_pareto": tn6_rows}, f, indent=2, ensure_ascii=False)
print("Đã lưu kết quả TN5 & TN6 tại:", out_json)

# Tự động đóng gói bản Production (chọn mô hình tối ưu nhất theo Pareto Accuracy / Latency) cho Web Demo
import shutil
best_prod = max(tn6_rows, key=lambda r: r["inet_dual_acc"] - 0.08 * r["cpu_int8_ms"])
prod_arch = best_prod["arch"]
shutil.copy2(MODELS_DIR / f"tn6_{prod_arch}_int8.onnx", MODELS_DIR / "production_best_int8.onnx")

prod_ckpt = torch.load(MODELS_DIR / f"tn4_{prod_arch}_stage2_36c_best.pth", map_location="cpu", weights_only=False)
cam_w = prod_ckpt["model_state_dict"]["head_disease.weight"].numpy().astype(np.float32)
np.save(MODELS_DIR / "production_cam_weights.npy", cam_w)

with open(MODELS_DIR / "production_meta.json", "w", encoding="utf-8") as f:
    json.dump({
        "arch": prod_arch,
        "display_name": best_prod["display"],
        "int8_mb": best_prod["int8_mb"],
        "cpu_int8_ms": best_prod["cpu_int8_ms"],
        "inet_yolo_acc": best_prod["inet_yolo_acc"],
        "inet_dual_acc": best_prod["inet_dual_acc"],
        "inet_known_crop_acc": best_prod["inet_known_crop_acc"],
    }, f, indent=2, ensure_ascii=False)
print(f"[Production] Đã đóng gói {best_prod['display']} ({best_prod['int8_mb']} MB, {best_prod['cpu_int8_ms']} ms CPU) -> models/production_best_int8.onnx")"""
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
