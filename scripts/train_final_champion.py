#!/usr/bin/env python3
"""
Giai Đoạn 4 (Final Champion): Huấn luyện mô hình ResNet-18 tối ưu cuối cùng
kết hợp toàn bộ kết quả đã chứng minh qua Thí nghiệm 1 -> 2 -> 3:
1. Kế thừa backbone đã mở khóa trên dataset_v2 (run_02).
2. Mở khóa 18 tầng với tốc độ học chậm (từ Thí nghiệm 2: Nhánh C thắng cuộc).
3. Cân bằng đều 38 lớp + Ghép nền tự nhiên cho ảnh Lab (từ Thí nghiệm 3).
4. Huấn luyện 14 epochs + TTA 3 góc nhìn (Gốc, Lật ngang, Cận trung tâm 88%) + Xuất ONNX FP32/INT8.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_3datasets import _calc_metrics, load_plantdoc_split_sets
from scripts.exp1_utils import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    SEED,
    ensure_yolo_crops,
    load_class_mapping,
    load_three_datasets,
    set_seed,
)
from scripts.quantize_onnx import quantize_model
from scripts.run_exp2_ablation import build_val_loader, get_field_aug
from scripts.run_exp3_domain_mix import BgSwapDataset, build_bg_balanced_items

BG_PATCHES_DIR = ROOT_DIR / "datav4" / "bg_patches"
RUN02_CKPT = ROOT_DIR / "models" / "resnet18_long_v2_run_02.pth"
CHAMPION_RESULTS_PATH = ROOT_DIR / "notebooks" / "eda_reports" / "exp4_champion_results.json"


class _ViewEvalDataset(Dataset):
    def __init__(self, paths: List[Path], mode: str):
        self.paths = paths
        self.mode = mode  # "orig" | "flip" | "zoom"

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as im:
            rgb = im.convert("RGB")
            if self.mode == "zoom":
                w, h = rgb.size
                dx, dy = int(w * 0.06), int(h * 0.06)
                rgb = rgb.crop((dx, dy, max(dx + 10, w - dx), max(dy + 10, h - dy)))
            im_224 = rgb.resize((224, 224), Image.BILINEAR)
            if self.mode == "flip":
                im_224 = im_224.transpose(Image.FLIP_LEFT_RIGHT)
        arr = (np.asarray(im_224, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(np.transpose(arr, (2, 0, 1)))


def infer_probs_3tta(model: nn.Module, paths: List[Path], device: torch.device, use_tta: bool) -> np.ndarray:
    model.eval()
    modes = ["orig", "flip", "zoom"] if use_tta else ["orig"]
    probs_sum = None
    for m_name in modes:
        loader = DataLoader(_ViewEvalDataset(paths, m_name), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
        out = []
        with torch.no_grad():
            for xb in loader:
                out.append(torch.softmax(model(xb.to(device, non_blocking=True)), dim=1).cpu().numpy())
        p = np.vstack(out)
        probs_sum = p if probs_sum is None else (probs_sum + p)
    return probs_sum / len(modes)


def eval_3datasets_champion(model: nn.Module, device: torch.device, use_tta: bool) -> Dict:
    class_to_idx, _ = load_class_mapping()
    datasets = load_three_datasets(class_to_idx, v2_max_per_class=80)
    covered_ids, _ = load_plantdoc_split_sets()
    out = {}
    for ds_key, items in datasets.items():
        meta = ensure_yolo_crops(ds_key, items, device=device)
        raw_paths = [ROOT_DIR / r["img_rel"] for r in meta["images"]]
        y_true = np.array([int(r["label"]) for r in meta["images"]])

        crop_paths, slices, cur = [], [], 0
        for r in meta["images"]:
            c_rels = r["crop_rels"]
            crop_paths.extend(ROOT_DIR / cp for cp in c_rels)
            slices.append((cur, cur + len(c_rels)))
            cur += len(c_rels)

        probs_raw = infer_probs_3tta(model, raw_paths, device, use_tta=use_tta)
        probs_crops = infer_probs_3tta(model, crop_paths, device, use_tta=use_tta)
        probs_mean = np.vstack([np.mean(probs_crops[s:e], axis=0) for s, e in slices])
        out[ds_key] = {
            "before_yolo": _calc_metrics(y_true, probs_raw, covered_ids),
            "after_yolo": _calc_metrics(y_true, probs_mean, covered_ids),
        }
    return out


def main() -> None:
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_to_idx, idx_to_class = load_class_mapping()
    bg_paths = sorted(BG_PATCHES_DIR.glob("*.jpg"))
    val_loader = build_val_loader(class_to_idx)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))
    ckpt = torch.load(RUN02_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model = model.to(device)

    backbone_early = [p for n, p in model.named_parameters() if not n.startswith("layer4") and not n.startswith("fc")]
    optimizer = optim.AdamW([
        {"params": backbone_early, "lr": 1.5e-5},
        {"params": model.layer4.parameters(), "lr": 5e-5},
        {"params": model.fc.parameters(), "lr": 2.5e-4},
    ], weight_decay=1e-3)

    epochs = 14
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    field_tf = get_field_aug()

    best_f1, best_epoch, best_state = -1.0, 0, None
    history = []

    print("=== GIAI ĐOẠN 4: HUẤN LUYỆN MÔ HÌNH CHỐT CUỐI (14 epochs) ===")
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_items = build_bg_balanced_items(class_to_idx, per_class=300, epoch_seed=SEED + ep * 11)
        tr_loader = DataLoader(
            BgSwapDataset(tr_items, bg_paths, field_tf, swap_prob=0.80, seed=SEED + ep * 23),
            batch_size=64, shuffle=True, num_workers=4, pin_memory=True,
        )
        model.train()
        tr_ok, tr_n = 0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_ok += (logits.argmax(1) == yb).sum().item()
            tr_n += yb.size(0)
        scheduler.step()

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb.to(device, non_blocking=True))
                val_preds.extend(logits.argmax(1).cpu().numpy().tolist())
                val_targets.extend(yb.numpy().tolist())
        val_acc = float(np.mean(np.array(val_preds) == np.array(val_targets))) * 100.0
        val_f1 = float(f1_score(val_targets, val_preds, average="macro", zero_division=0)) * 100.0
        dur = round(time.time() - t0, 1)
        history.append({"epoch": ep, "duration_s": dur, "train_acc": round(tr_ok / tr_n * 100, 2), "val_acc": round(val_acc, 2), "val_macro_f1": round(val_f1, 2)})
        mark = ""
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, ep
            best_state = copy.deepcopy(model.state_dict())
            mark = " [BEST]"
        print(f"  [Ep {ep:02d}/{epochs}] ({dur:4.1f}s) | Train Acc {tr_ok/tr_n*100:5.2f}% | Val Acc {val_acc:5.2f}% Macro-F1 {val_f1:5.2f}%{mark}")

    model.load_state_dict(best_state)
    pth_out = ROOT_DIR / "models" / "resnet18_v2_champion_best.pth"
    onnx_out = ROOT_DIR / "models" / "resnet18_v2_champion_best.onnx"
    int8_out = ROOT_DIR / "models" / "resnet18_v2_champion_best_int8.onnx"

    torch.save({
        "model_name": "resnet18",
        "author": "long",
        "num_classes": len(class_to_idx),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 2),
        "model_state_dict": best_state,
        "class_indices": idx_to_class,
    }, pth_out)

    eval_std = eval_3datasets_champion(model, device, use_tta=False)
    eval_3tta = eval_3datasets_champion(model, device, use_tta=True)

    for tag, ev in [("Champion (Chuẩn)", eval_std), ("Champion + 3-View TTA", eval_3tta)]:
        print(f"\n--- {tag} ---")
        for ds in ["dataset_v2", "plantdoc", "internet"]:
            b, a = ev[ds]["before_yolo"], ev[ds]["after_yolo"]
            print(f"  {ds:10s} | Trước YOLO: {b['top1_acc']:5.2f}% (28L={b['covered28_top1']:5.2f}%, 10L={b['missing10_top1']:5.2f}%) "
                  f"| Sau YOLO: {a['top1_acc']:5.2f}% (28L={a['covered28_top1']:5.2f}%, 10L={a['missing10_top1']:5.2f}%)")

    # Xuất ONNX & INT8
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model_cpu, dummy, str(onnx_out),
        export_params=True, opset_version=17, do_constant_folding=True,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )
    quantize_model(onnx_out, int8_out)
    print(f"\n[EXPORT] {pth_out.name} | {onnx_out.name} ({onnx_out.stat().st_size/1024**2:.1f} MB) | {int8_out.name} ({int8_out.stat().st_size/1024**2:.1f} MB)")

    payload = {
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 2),
        "checkpoint": str(pth_out.relative_to(ROOT_DIR)),
        "onnx": str(onnx_out.relative_to(ROOT_DIR)),
        "onnx_int8": str(int8_out.relative_to(ROOT_DIR)),
        "history": history,
        "eval_standard": eval_std,
        "eval_3view_tta": eval_3tta,
    }
    CHAMPION_RESULTS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[DONE] Đã lưu kết quả Champion ->", CHAMPION_RESULTS_PATH)


if __name__ == "__main__":
    main()
