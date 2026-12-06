#!/usr/bin/env python3
"""
Bước 1: Thử nghiệm tận dụng nhánh `head_crop` (Hierarchical Inference: P(disease) * P(crop)^alpha)
và Test-Time Augmentation (TTA: ảnh gốc + lật ngang) KHÔNG cần train lại
trên bộ PlantDoc Zero-Leakage (2,453 ảnh) cho cả 4 kiến trúc TN4.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from outdoor_engine import DualHeadLeafNet, IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

MAPPING_PATH = REPO_ROOT / "data" / "clean_outdoor" / "class_mapping_36.json"
PLANTDOC_DIR = REPO_ROOT / "data" / "plantdoc_test"
PLANTDOC_MANIFEST = PLANTDOC_DIR / "plantdoc_clean_manifest.json"
YOLO_PATH = REPO_ROOT / "models" / "yolo" / "yolov8n_leaf.pt"
OUT_JSON = REPO_ROOT / "notebooks" / "eda_reports" / "hierarchical_tta_results.json"

MODELS_4 = [
    ("efficientnet_b0", "EfficientNet-B0", REPO_ROOT / "models" / "tn4_efficientnet_b0_stage2_36c_best.pth"),
    ("resnet18", "ResNet-18", REPO_ROOT / "models" / "tn4_resnet18_stage2_36c_best.pth"),
    ("resnet50", "ResNet-50", REPO_ROOT / "models" / "tn4_resnet50_stage2_36c_best.pth"),
    ("convnext_tiny", "ConvNeXt-Tiny", REPO_ROOT / "models" / "tn4_convnext_tiny_stage2_36c_best.pth"),
]

MEAN_T = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
STD_T = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)


def sharpness(rgb: np.ndarray) -> float:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA)
    return float(max(1.0, cv2.Laplacian(g, cv2.CV_64F).var()))


def to_u8_224(rgb: np.ndarray) -> np.ndarray:
    return np.transpose(cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR), (2, 0, 1))


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(MAPPING_PATH, encoding="utf-8") as f:
        mapping = json.load(f)
    class_to_idx: Dict[str, int] = mapping["class_to_idx"]
    idx_to_class: Dict[int, str] = {int(k): v for k, v in mapping["idx_to_class"].items()}
    crop_to_idx: Dict[str, int] = mapping["crop_to_idx"]
    num_classes = mapping["num_classes"]
    class_crop_idx = np.array([crop_to_idx[idx_to_class[i].split("___")[0]] for i in range(num_classes)], dtype=np.int64)

    with open(PLANTDOC_MANIFEST, encoding="utf-8") as f:
        saved = json.load(f)
    samples = [(PLANTDOC_DIR / r["rel"], class_to_idx[r["cls"]]) for r in saved["samples"]]
    print(f"Loaded {len(samples)} zero-leak PlantDoc images.")

    yolo = YOLO(str(YOLO_PATH))
    global_u8: List[np.ndarray] = []
    crop_u8: List[np.ndarray] = []
    crop_slices: List[Tuple[int, int]] = []
    crop_weights: List[np.ndarray] = []
    true_labels: List[int] = []

    BATCH = 16
    for s in range(0, len(samples), BATCH):
        chunk = samples[s : s + BATCH]
        res_iter = yolo.predict([str(p) for p, _ in chunk], conf=0.25, iou=0.5, imgsz=640, verbose=False, stream=True)
        for (_, lbl), res in zip(chunk, res_iter):
            bgr = res.orig_img
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            H, W = rgb.shape[:2]
            true_labels.append(lbl)
            global_u8.append(to_u8_224(rgb))
            cs = len(crop_u8)
            wl = []
            if res.boxes is not None and len(res.boxes) > 0:
                for box in res.boxes.xyxy.cpu().numpy():
                    x1, y1, x2, y2 = [int(round(v)) for v in box]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(W, x2), min(H, y2)
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 128 or bh < 128:
                        continue
                    c_rgb = rgb[y1:y2, x1:x2]
                    wl.append((float(bw * bh) / float(W * H)) * math.log1p(sharpness(c_rgb)))
                    crop_u8.append(to_u8_224(c_rgb))
            crop_slices.append((cs, len(crop_u8)))
            crop_weights.append(np.array(wl, dtype=np.float32))
        del res_iter
        if (s // BATCH) % 25 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    del yolo
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    N = len(true_labels)
    global_arr = np.stack(global_u8, axis=0)
    crop_arr = np.stack(crop_u8, axis=0)
    del global_u8, crop_u8
    gc.collect()

    @torch.no_grad()
    def infer_dual(model: torch.nn.Module, arr_u8: np.ndarray, tta: bool = False, bs: int = 64):
        out_cls, out_crop = [], []
        mean_d = MEAN_T.to(device)
        std_d = STD_T.to(device)
        for s in range(0, len(arr_u8), bs):
            x = torch.from_numpy(arr_u8[s : s + bs]).to(device, dtype=torch.float32) / 255.0
            x = (x - mean_d) / std_d
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                lc, lk, _ = model(x)
                pc = F.softmax(lc.float(), dim=1)
                pk = F.softmax(lk.float(), dim=1)
                if tta:
                    xf = torch.flip(x, dims=[3])
                    lc2, lk2, _ = model(xf)
                    pc = 0.5 * (pc + F.softmax(lc2.float(), dim=1))
                    pk = 0.5 * (pk + F.softmax(lk2.float(), dim=1))
            out_cls.append(pc.cpu().numpy())
            out_crop.append(pk.cpu().numpy())
        return np.concatenate(out_cls, axis=0), np.concatenate(out_crop, axis=0)

    def aggregate(p_g, p_c):
        res = np.zeros((N, p_g.shape[1]), dtype=np.float32)
        for i in range(N):
            cs, ce = crop_slices[i]
            if ce > cs:
                w = crop_weights[i]
                wn = w / (w.sum() + 1e-8)
                res[i] = (p_c[cs:ce] * wn[:, None]).sum(axis=0)
            else:
                res[i] = p_g[i]
        return res

    def score(probs: np.ndarray):
        top1 = top3 = kc = 0
        for i, lbl in enumerate(true_labels):
            p = probs[i]
            if int(np.argmax(p)) == lbl:
                top1 += 1
            if lbl in np.argsort(p)[-3:]:
                top3 += 1
            tc = class_crop_idx[lbl]
            mask = (class_crop_idx == tc).astype(np.float32)
            if int(np.argmax(p * mask)) == lbl:
                kc += 1
        return round(100.0 * top1 / N, 2), round(100.0 * top3 / N, 2), round(100.0 * kc / N, 2)

    results = {}
    print(f"\n{'Model':<16} | {'Base':>6} | {'+Hier(0.5)':>10} | {'+TTA':>6} | {'+TTA+Hier':>9} | {'Top-3':>6} | {'KC':>6}")
    print("-" * 78)

    for arch, disp, ckpt in MODELS_4:
        model = DualHeadLeafNet(arch=arch, num_classes=num_classes, num_crops=14, pretrained=False)
        st = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(st["model_state_dict"] if isinstance(st, dict) and "model_state_dict" in st else st)
        model.to(device).eval()

        pg, kg = infer_dual(model, global_arr, tta=False)
        pc, kc_c = infer_dual(model, crop_arr, tta=False)
        base_p = aggregate(pg, pc)
        base_k = aggregate(kg, kc_c)
        hier_p = base_p * (base_k[:, class_crop_idx] ** 0.5)
        hier_p /= (hier_p.sum(axis=1, keepdims=True) + 1e-8)

        pg_t, kg_t = infer_dual(model, global_arr, tta=True)
        pc_t, kc_t = infer_dual(model, crop_arr, tta=True)
        tta_p = aggregate(pg_t, pc_t)
        tta_k = aggregate(kg_t, kc_t)
        tta_hier_p = tta_p * (tta_k[:, class_crop_idx] ** 0.5)
        tta_hier_p /= (tta_hier_p.sum(axis=1, keepdims=True) + 1e-8)

        b1, _, _ = score(base_p)
        h1, _, _ = score(hier_p)
        t1, _, _ = score(tta_p)
        th1, th3, thk = score(tta_hier_p)
        print(f"{disp:<16} | {b1:5.2f}% | {h1:9.2f}% | {t1:5.2f}% | {th1:8.2f}% | {th3:5.2f}% | {thk:5.2f}%")

        results[arch] = {
            "display_name": disp,
            "base_top1": b1,
            "hier_top1": h1,
            "tta_top1": t1,
            "tta_hier_top1": th1,
            "tta_hier_top3": th3,
            "tta_hier_kc": thk,
        }
        del model, st
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {OUT_JSON} (elapsed: {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
