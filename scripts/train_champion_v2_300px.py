#!/usr/bin/env python3
"""
Bước 2 — Champion v2: Progressive Resolution Fine-Tuning (`224px -> 300px`) cho `ConvNeXt-Tiny`
Áp dụng trực tiếp các phát hiện từ Error Analysis:
  1. Nâng độ phân giải đầu vào `224×224 -> 300×300` (feature map 9×9) để giữ rõ đốm bệnh nhỏ
     (Early Blight vs Late Blight vs Septoria).
  2. Chống nhiễu nhãn web bằng Label Smoothing (0.10) + MixUp (alpha=0.2, p=0.4).
  3. Giữ nguyên công thức thắng cuộc TN1–TN3: Multi-Task Crop (0.25) + Mask-Guided XAI (0.20) + Differential LR.
  4. Đánh giá công bằng trên cả 3 tập: Valid (2,779 lá), internet_test (1,221 ảnh), PlantDoc Zero-Leak (2,453 ảnh).
"""

from __future__ import annotations

import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from outdoor_engine import (  # noqa: E402
    CLEAN_DATA_DIR,
    DualHeadLeafNet,
    IMAGENET_MEAN,
    IMAGENET_STD,
    OutdoorLeafDataset,
    compute_mask_alignment_loss,
)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

MAPPING_PATH = CLEAN_DATA_DIR / "class_mapping_36.json"
MANIFEST_PATH = CLEAN_DATA_DIR / "manifest.csv"
INIT_CKPT = REPO_ROOT / "models" / "tn4_convnext_tiny_stage2_36c_best.pth"
OUT_CKPT = REPO_ROOT / "models" / "champion_v2_convnext_tiny_300px_best.pth"
OUT_JSON = REPO_ROOT / "notebooks" / "eda_reports" / "champion_v2_300px_results.json"
YOLO_PATH = REPO_ROOT / "models" / "yolo" / "yolov8n_leaf.pt"
INET_DIR = REPO_ROOT / "data" / "internet_test"
PLANTDOC_DIR = REPO_ROOT / "data" / "plantdoc_test"
PLANTDOC_MANIFEST = PLANTDOC_DIR / "plantdoc_clean_manifest.json"

IMG_SIZE = 300
MASK_SIZE = 9  # ConvNeXt-Tiny @ 300px -> floor(300/32) = 9x9
EPOCHS = 12
BATCH_SIZE = 16
GRAD_ACCUM = 2  # Effective batch size = 32 (an toàn 6GB VRAM)
MEAN_T = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
STD_T = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)


def sharpness(rgb: np.ndarray) -> float:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA)
    return float(max(1.0, cv2.Laplacian(g, cv2.CV_64F).var()))


def to_u8(rgb: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    return np.transpose(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR), (2, 0, 1))


@torch.no_grad()
def evaluate_valid(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    all_y, all_p = [], []
    hits, total_m = 0, 0
    for x, y_cls, _, msk, has_m in loader:
        x = x.to(device, non_blocking=True)
        y_cls = y_cls.to(device, non_blocking=True)
        msk = msk.to(device, non_blocking=True)
        has_m = has_m.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            lc, _, fmap = model(x)
        preds = lc.argmax(dim=1)
        all_y.extend(y_cls.cpu().tolist())
        all_p.extend(preds.cpu().tolist())
        if has_m.sum().item() > 0:
            cam = model.compute_cam(fmap.float(), y_cls)
            valid_idx = torch.nonzero(has_m > 0.5, as_tuple=False).squeeze(1)
            for vi in valid_idx.tolist():
                c_flat = cam[vi].view(-1)
                peak = int(torch.argmax(c_flat).item())
                m_flat = msk[vi].view(-1)
                if m_flat[peak].item() > 0.5:
                    hits += 1
                total_m += 1
    acc = 100.0 * float(np.mean(np.array(all_y) == np.array(all_p)))
    f1 = 100.0 * float(f1_score(all_y, all_p, average="macro", zero_division=0))
    xai = 100.0 * hits / max(total_m, 1)
    return {"val_acc": round(acc, 2), "val_macro_f1": round(f1, 2), "xai_pointing_pct": round(xai, 2)}


def eval_outdoor_folder(
    model: nn.Module,
    samples: List[Tuple[Path, int]],
    class_crop_idx: np.ndarray,
    num_classes: int,
    device: torch.device,
    name: str,
) -> Dict[str, float]:
    t0 = time.time()
    yolo = YOLO(str(YOLO_PATH))
    global_u8, crop_u8, crop_slices, crop_weights, true_labels = [], [], [], [], []
    for s in range(0, len(samples), 16):
        chunk = samples[s : s + 16]
        res_iter = yolo.predict([str(p) for p, _ in chunk], conf=0.25, iou=0.5, imgsz=640, verbose=False, stream=True)
        for (_, lbl), res in zip(chunk, res_iter):
            bgr = res.orig_img
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            H, W = rgb.shape[:2]
            true_labels.append(lbl)
            global_u8.append(to_u8(rgb, IMG_SIZE))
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
                    crop_u8.append(to_u8(c_rgb, IMG_SIZE))
            crop_slices.append((cs, len(crop_u8)))
            crop_weights.append(np.array(wl, dtype=np.float32))
        del res_iter
        if (s // 16) % 25 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    del yolo
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    N = len(true_labels)
    g_arr = np.stack(global_u8, axis=0)
    c_arr = np.stack(crop_u8, axis=0) if crop_u8 else np.zeros((0, 3, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    del global_u8, crop_u8
    gc.collect()

    @torch.no_grad()
    def infer(arr_u8: np.ndarray, tta: bool = True, bs: int = 32):
        if len(arr_u8) == 0:
            return np.zeros((0, num_classes), dtype=np.float32)
        outs = []
        md, sd = MEAN_T.to(device), STD_T.to(device)
        for s in range(0, len(arr_u8), bs):
            x = torch.from_numpy(arr_u8[s : s + bs]).to(device, dtype=torch.float32) / 255.0
            x = (x - md) / sd
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                lc, _, _ = model(x)
                p = F.softmax(lc.float(), dim=1)
                if tta:
                    lc2, _, _ = model(torch.flip(x, dims=[3]))
                    p = 0.5 * (p + F.softmax(lc2.float(), dim=1))
            outs.append(p.cpu().numpy())
        return np.concatenate(outs, axis=0)

    pg = infer(g_arr, tta=False)
    pc = infer(c_arr, tta=False)
    pg_tta = infer(g_arr, tta=True)
    pc_tta = infer(c_arr, tta=True)

    def agg(p_g, p_c):
        out = np.zeros((N, num_classes), dtype=np.float32)
        for i in range(N):
            cs, ce = crop_slices[i]
            if ce > cs:
                w = crop_weights[i]
                wn = w / (w.sum() + 1e-8)
                out[i] = (p_c[cs:ce] * wn[:, None]).sum(axis=0)
            else:
                out[i] = p_g[i]
        return out

    def sc(probs):
        t1 = t3 = kc = 0
        for i, lbl in enumerate(true_labels):
            p = probs[i]
            if int(np.argmax(p)) == lbl:
                t1 += 1
            if lbl in np.argsort(p)[-3:]:
                t3 += 1
            mask = (class_crop_idx == class_crop_idx[lbl]).astype(np.float32)
            if int(np.argmax(p * mask)) == lbl:
                kc += 1
        return round(100.0 * t1 / N, 2), round(100.0 * t3 / N, 2), round(100.0 * kc / N, 2)

    b1, _, _ = sc(pg)
    w1, w3, wk = sc(agg(pg, pc))
    t1, t3, tk = sc(agg(pg_tta, pc_tta))
    print(f"[{name}] N={N} | Before YOLO: {b1:.2f}% | YOLO+WVote: {w1:.2f}% (KC: {wk:.2f}%) | +TTA: {t1:.2f}% (Top-3: {t3:.2f}%, KC: {tk:.2f}%) [{time.time()-t0:.1f}s]")
    del g_arr, c_arr
    gc.collect()
    return {
        "n_images": N,
        "before_yolo_acc": b1,
        "yolo_wvote_top1": w1,
        "yolo_wvote_top3": w3,
        "yolo_wvote_kc": wk,
        "yolo_wvote_tta_top1": t1,
        "yolo_wvote_tta_top3": t3,
        "yolo_wvote_tta_kc": tk,
    }


def main() -> None:
    seed_everything(42)
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(MAPPING_PATH, encoding="utf-8") as f:
        mapping = json.load(f)
    df = pd.read_csv(MANIFEST_PATH)
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "valid"].reset_index(drop=True)

    ds_tr = OutdoorLeafDataset(df_tr, mapping, is_train=True, img_size=IMG_SIZE, mask_size=MASK_SIZE)
    ds_va = OutdoorLeafDataset(df_va, mapping, is_train=False, img_size=IMG_SIZE, mask_size=MASK_SIZE)

    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    model = DualHeadLeafNet(arch="convnext_tiny", num_classes=36, num_crops=14, pretrained=False)
    st = torch.load(INIT_CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(st["model_state_dict"] if isinstance(st, dict) and "model_state_dict" in st else st)
    model.to(device)

    # Optional W&B logging
    wb_run = None
    try:
        import wandb  # type: ignore
        wb_run = wandb.init(
            project="plant-disease-outdoor-36c",
            name="champion_v2_convnext_tiny_300px",
            config={
                "arch": "convnext_tiny",
                "img_size": IMG_SIZE,
                "epochs": EPOCHS,
                "label_smoothing": 0.10,
                "mixup_alpha": 0.20,
                "mixup_prob": 0.40,
                "mask_weight": 0.20,
                "crop_weight": 0.25,
            },
        )
    except Exception as e:
        print(f"[W&B skipped]: {e}")

    # Differential LR for progressive resolution fine-tuning
    backbone_params, head_params = [], []
    for n, p in model.named_parameters():
        if "head_" in n:
            head_params.append(p)
        else:
            backbone_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 4e-5, "weight_decay": 1e-2},
            {"params": head_params, "lr": 2e-4, "weight_decay": 1e-2},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=2e-6)
    ce_cls = nn.CrossEntropyLoss(label_smoothing=0.10)
    ce_crop = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_f1 = -1.0
    best_val_metrics = {}
    history = []

    print(f"=== Training Champion v2: ConvNeXt-Tiny @ {IMG_SIZE}x{IMG_SIZE} ({EPOCHS} epochs, MixUp + LS=0.10) ===")
    for ep in range(1, EPOCHS + 1):
        ep_t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tr_loss = 0.0
        steps = 0

        for step, (x, y_cls, y_crop, msk, has_m) in enumerate(dl_tr, 1):
            x = x.to(device, non_blocking=True)
            y_cls = y_cls.to(device, non_blocking=True)
            y_crop = y_crop.to(device, non_blocking=True)
            msk = msk.to(device, non_blocking=True)
            has_m = has_m.to(device, non_blocking=True)

            use_mixup = (random.random() < 0.40) and (x.size(0) > 1)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                if use_mixup:
                    lam = float(np.random.beta(0.2, 0.2))
                    perm = torch.randperm(x.size(0), device=device)
                    x_mix = lam * x + (1.0 - lam) * x[perm]
                    lc, lk, _ = model(x_mix)
                    loss_c = lam * ce_cls(lc, y_cls) + (1.0 - lam) * ce_cls(lc, y_cls[perm])
                    loss_k = lam * ce_crop(lk, y_crop) + (1.0 - lam) * ce_crop(lk, y_crop[perm])
                    loss = loss_c + 0.25 * loss_k
                else:
                    lc, lk, fmap = model(x)
                    loss_c = ce_cls(lc, y_cls)
                    loss_k = ce_crop(lk, y_crop)
                    loss_m = torch.tensor(0.0, device=device)
                    if has_m.sum().item() > 0:
                        cam = model.compute_cam(fmap.float(), y_cls)
                        loss_m = compute_mask_alignment_loss(cam, msk, has_m)
                    loss = loss_c + 0.25 * loss_k + 0.20 * loss_m

                loss_scaled = loss / GRAD_ACCUM

            scaler.scale(loss_scaled).backward()
            if step % GRAD_ACCUM == 0 or step == len(dl_tr):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            tr_loss += float(loss.item())
            steps += 1

        scheduler.step()
        val_m = evaluate_valid(model, dl_va, device)
        row = {"epoch": ep, "train_loss": round(tr_loss / max(steps, 1), 4), **val_m, "sec": round(time.time() - ep_t0, 1)}
        history.append(row)
        print(f"  Ep {ep:02d}/{EPOCHS} | loss={row['train_loss']:.4f} | Val Acc={row['val_acc']:.2f}% | Macro-F1={row['val_macro_f1']:.2f}% | XAI={row['xai_pointing_pct']:.2f}% ({row['sec']}s)")

        if wb_run is not None:
            wb_run.log(row)

        if val_m["val_macro_f1"] > best_f1:
            best_f1 = val_m["val_macro_f1"]
            best_val_metrics = val_m
            torch.save({"model_state_dict": model.state_dict(), "img_size": IMG_SIZE, "val_metrics": val_m}, OUT_CKPT)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nBest Champion v2 Valid: {best_val_metrics} -> saved to {OUT_CKPT.name}\n")

    # Reload best weights & evaluate on BOTH internet_test and PlantDoc Zero-Leak!
    best_st = torch.load(OUT_CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(best_st["model_state_dict"])
    model.to(device).eval()

    class_to_idx = mapping["class_to_idx"]
    idx_to_class = {int(k): v for k, v in mapping["idx_to_class"].items()}
    crop_to_idx = mapping["crop_to_idx"]
    class_crop_idx = np.array([crop_to_idx[idx_to_class[i].split("___")[0]] for i in range(36)], dtype=np.int64)

    inet_samples = []
    for cls_dir in sorted(INET_DIR.iterdir()):
        if cls_dir.is_dir() and cls_dir.name in class_to_idx:
            lbl = class_to_idx[cls_dir.name]
            for p in sorted(cls_dir.iterdir()):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                    inet_samples.append((p, lbl))

    with open(PLANTDOC_MANIFEST, encoding="utf-8") as f:
        pd_saved = json.load(f)
    pd_samples = [(PLANTDOC_DIR / r["rel"], class_to_idx[r["cls"]]) for r in pd_saved["samples"]]

    inet_res = eval_outdoor_folder(model, inet_samples, class_crop_idx, 36, device, "internet_test")
    pd_res = eval_outdoor_folder(model, pd_samples, class_crop_idx, 36, device, "PlantDoc")

    summary = {
        "model": "ConvNeXt-Tiny Champion v2 (300px + MixUp + LabelSmoothing=0.10)",
        "img_size": IMG_SIZE,
        "epochs": EPOCHS,
        "best_valid": best_val_metrics,
        "internet_test": inet_res,
        "plantdoc_zero_leak": pd_res,
        "history": history,
        "total_time_sec": round(time.time() - t_start, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if wb_run is not None:
        wb_run.summary.update({
            "best_val_acc": best_val_metrics["val_acc"],
            "best_val_macro_f1": best_val_metrics["val_macro_f1"],
            "inet_yolo_tta_top1": inet_res["yolo_wvote_tta_top1"],
            "inet_yolo_tta_kc": inet_res["yolo_wvote_tta_kc"],
            "plantdoc_yolo_tta_top1": pd_res["yolo_wvote_tta_top1"],
            "plantdoc_yolo_tta_kc": pd_res["yolo_wvote_tta_kc"],
        })
        wb_run.finish()

    print(f"\nALL DONE -> {OUT_JSON}")


if __name__ == "__main__":
    main()
