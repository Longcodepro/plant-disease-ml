#!/usr/bin/env python3
"""
Huấn luyện & Đối chiếu trên nhánh feat/plantwild-convnext-long:
1. ResNet-18 + PlantWild (kế thừa run_02_lab + 34 lớp PlantWild + 4 lớp BgSwap Lab).
2. ConvNeXt-Tiny + PlantWild (2-Phase: Warmup Head 2 ep -> Full Fine-tune 8 ep).

Đánh giá cả 2 mô hình trên 3 bộ dữ liệu chuẩn (dataset_v2, plantdoc, internet)
bằng phương pháp tốt nhất đã chứng minh: YOLOv8n + Area-Weighted + 3-View TTA.
"""

from __future__ import annotations

import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torchvision import models

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_3datasets import load_plantdoc_split_sets
from scripts.exp1_utils import SEED, ensure_yolo_crops, load_class_mapping, load_three_datasets, set_seed
from scripts.run_exp2_ablation import PathLabelDataset, get_eval_tf, get_field_aug
from scripts.run_exp3_domain_mix import BgSwapDataset
from scripts.train_final_champion import infer_probs_3tta

LAB_TRAIN_DIR = ROOT_DIR / "data_v2" / "train"
LAB_VAL_DIR = ROOT_DIR / "data_v2" / "valid"
PW_TRAIN_DIR = ROOT_DIR / "datav4" / "plantwild_split" / "train"
PW_VAL_DIR = ROOT_DIR / "datav4" / "plantwild_split" / "val"
BG_PATCHES_DIR = ROOT_DIR / "datav4" / "bg_patches"
RUN02_CKPT = ROOT_DIR / "models" / "resnet18_long_v2_run_02.pth"
OUT_JSON = ROOT_DIR / "notebooks" / "eda_reports" / "exp5_plantwild_convnext_results.json"


def build_pw_balanced_items(class_to_idx: Dict[str, int], per_class: int = 260, epoch_seed: int = SEED) -> List[Tuple[Path, int, bool]]:
    rng = random.Random(epoch_seed)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    items: List[Tuple[Path, int, bool]] = []
    for cname, cid in sorted(class_to_idx.items(), key=lambda x: x[1]):
        pw_dir = PW_TRAIN_DIR / cname
        lb_dir = LAB_TRAIN_DIR / cname
        pw_files = sorted(f for f in pw_dir.glob("*") if f.suffix.lower() in exts) if pw_dir.is_dir() else []
        lb_files = sorted(f for f in lb_dir.glob("*") if f.suffix.lower() in exts) if lb_dir.is_dir() else []

        if pw_files:
            n_pw = min(170, per_class)
            n_lb = per_class - n_pw
            sel_pw = rng.sample(pw_files, n_pw) if len(pw_files) >= n_pw else rng.choices(pw_files, k=n_pw)
            sel_lb = rng.sample(lb_files, n_lb) if len(lb_files) >= n_lb else rng.choices(lb_files, k=n_lb)
            items.extend((p, cid, False) for p in sel_pw)
            items.extend((p, cid, True) for p in sel_lb)
        else:
            sel_lb = rng.sample(lb_files, per_class) if len(lb_files) >= per_class else rng.choices(lb_files, k=per_class)
            items.extend((p, cid, True) for p in sel_lb)
    rng.shuffle(items)
    return items


def build_pw_val_loader(class_to_idx: Dict[str, int]) -> DataLoader:
    rng = random.Random(SEED)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    items: List[Tuple[Path, int]] = []
    for cname, cid in sorted(class_to_idx.items(), key=lambda x: x[1]):
        pv = PW_VAL_DIR / cname
        lv = LAB_VAL_DIR / cname
        if pv.is_dir():
            for f in sorted(pv.glob("*")):
                if f.suffix.lower() in exts:
                    items.append((f, cid))
        if lv.is_dir():
            l_files = sorted(f for f in lv.glob("*") if f.suffix.lower() in exts)
            for f in rng.sample(l_files, min(25, len(l_files))):
                items.append((f, cid))
    return DataLoader(PathLabelDataset(items, get_eval_tf()), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)


def eval_3ds_area_tta(model: nn.Module, device: torch.device) -> Dict:
    class_to_idx, _ = load_class_mapping()
    datasets = load_three_datasets(class_to_idx, v2_max_per_class=80)
    covered_ids, _ = load_plantdoc_split_sets()
    out = {}
    for ds_key, items in datasets.items():
        meta = ensure_yolo_crops(ds_key, items, device=device)
        raw_paths = [ROOT_DIR / r["img_rel"] for r in meta["images"]]
        y_true = np.array([int(r["label"]) for r in meta["images"]])
        cov_mask = np.array([int(y) in covered_ids for y in y_true])

        crop_paths, slices, areas = [], [], []
        cur = 0
        for r in meta["images"]:
            for cp, b in zip(r["crop_rels"], r["norm_boxes"]):
                crop_paths.append(ROOT_DIR / cp)
                areas.append(max(1e-4, (b[2] - b[0]) * (b[3] - b[1])))
            slices.append((cur, cur + len(r["crop_rels"])))
            cur += len(r["crop_rels"])

        probs_raw = infer_probs_3tta(model, raw_paths, device, use_tta=True)
        probs_crops = infer_probs_3tta(model, crop_paths, device, use_tta=True)
        areas_arr = np.array(areas, dtype=np.float32)

        probs_aw = []
        for s, e in slices:
            w = areas_arr[s:e] / areas_arr[s:e].sum()
            probs_aw.append(np.sum(probs_crops[s:e] * w[:, None], axis=0))
        probs_aw = np.vstack(probs_aw)

        def _m(p_arr):
            preds = np.argmax(p_arr, axis=1)
            return {
                "top1_acc": round(float(accuracy_score(y_true, preds)) * 100, 2),
                "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)) * 100, 2),
                "covered28_top1": round(float(accuracy_score(y_true[cov_mask], preds[cov_mask])) * 100, 2) if cov_mask.any() else 0.0,
                "missing10_top1": round(float(accuracy_score(y_true[~cov_mask], preds[~cov_mask])) * 100, 2) if (~cov_mask).any() else 0.0,
            }

        out[ds_key] = {"before_yolo": _m(probs_raw), "after_yolo_area_tta": _m(probs_aw)}
    return out


def train_model_loop(
    name: str,
    model: nn.Module,
    optimizer: optim.Optimizer,
    epochs: int,
    class_to_idx: Dict[str, int],
    bg_paths: List[Path],
    val_loader: DataLoader,
    device: torch.device,
    ckpt_path: Path,
) -> Dict:
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    field_tf = get_field_aug()

    best_f1, best_ep, best_state = -1.0, 0, None
    history = []
    print(f"\n=== HUẤN LUYỆN {name} ({epochs} epochs) ===")
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_items = build_pw_balanced_items(class_to_idx, per_class=260, epoch_seed=SEED + ep * 13)
        tr_loader = DataLoader(BgSwapDataset(tr_items, bg_paths, field_tf, swap_prob=0.80, seed=SEED + ep * 19),
                               batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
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
        vp, vt = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                vp.extend(model(xb.to(device, non_blocking=True)).argmax(1).cpu().numpy().tolist())
                vt.extend(yb.numpy().tolist())
        va = float(np.mean(np.array(vp) == np.array(vt))) * 100.0
        vf1 = float(f1_score(vt, vp, average="macro", zero_division=0)) * 100.0
        dur = round(time.time() - t0, 1)
        history.append({"epoch": ep, "duration_s": dur, "train_acc": round(tr_ok / tr_n * 100, 2), "val_acc": round(va, 2), "val_macro_f1": round(vf1, 2)})
        mark = ""
        if vf1 > best_f1:
            best_f1, best_ep = vf1, ep
            best_state = copy.deepcopy(model.state_dict())
            mark = " [BEST]"
        print(f"  [Ep {ep:02d}/{epochs}] ({dur:4.1f}s) | Train {tr_ok/tr_n*100:5.2f}% | Val Acc {va:5.2f}% Macro-F1 {vf1:5.2f}%{mark}")

    model.load_state_dict(best_state)
    torch.save({"model_name": name, "best_epoch": best_ep, "best_val_macro_f1": round(best_f1, 2), "model_state_dict": best_state}, ckpt_path)
    ev = eval_3ds_area_tta(model, device)
    for ds in ["dataset_v2", "plantdoc", "internet"]:
        b, a = ev[ds]["before_yolo"], ev[ds]["after_yolo_area_tta"]
        print(f"  -> {ds:10s} | Trước YOLO: {b['top1_acc']:5.2f}% | Sau YOLO (Area+3TTA): {a['top1_acc']:5.2f}% (28L={a['covered28_top1']:5.2f}%, 10L={a['missing10_top1']:5.2f}%)")
    return {"best_epoch": best_ep, "best_val_macro_f1": round(best_f1, 2), "history": history, "eval_3datasets": ev}


def main() -> None:
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_to_idx, _ = load_class_mapping()
    bg_paths = sorted(BG_PATCHES_DIR.glob("*.jpg"))
    val_loader = build_pw_val_loader(class_to_idx)
    results = {}

    # 1. ResNet-18 + PlantWild
    r18 = models.resnet18(weights=None)
    r18.fc = nn.Linear(r18.fc.in_features, len(class_to_idx))
    ckpt = torch.load(RUN02_CKPT, map_location="cpu", weights_only=False)
    r18.load_state_dict(ckpt.get("model_state_dict", ckpt))
    r18 = r18.to(device)
    early_r18 = [p for n, p in r18.named_parameters() if not n.startswith("layer4") and not n.startswith("fc")]
    opt_r18 = optim.AdamW([
        {"params": early_r18, "lr": 1.5e-5},
        {"params": r18.layer4.parameters(), "lr": 5e-5},
        {"params": r18.fc.parameters(), "lr": 2.5e-4},
    ], weight_decay=1e-3)
    results["resnet18_plantwild"] = train_model_loop(
        "ResNet-18 + PlantWild", r18, opt_r18, 10, class_to_idx, bg_paths, val_loader, device,
        ROOT_DIR / "models" / "resnet18_v2_plantwild_best.pth"
    )

    # 2. ConvNeXt-Tiny + PlantWild (2 epochs warmup head + 8 epochs full)
    cnx = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    cnx.classifier[2] = nn.Linear(cnx.classifier[2].in_features, len(class_to_idx))
    cnx = cnx.to(device)
    for p in cnx.parameters():
        p.requires_grad = False
    for p in cnx.classifier.parameters():
        p.requires_grad = True
    opt_cnx_p1 = optim.AdamW(cnx.classifier.parameters(), lr=1e-3, weight_decay=1e-3)
    _ = train_model_loop(
        "ConvNeXt-Tiny Warmup (P1)", cnx, opt_cnx_p1, 2, class_to_idx, bg_paths, val_loader, device,
        ROOT_DIR / "models" / "convnext_tiny_plantwild_p1.pth"
    )
    for p in cnx.parameters():
        p.requires_grad = True
    opt_cnx_p2 = optim.AdamW([
        {"params": cnx.features.parameters(), "lr": 5e-5},
        {"params": cnx.classifier.parameters(), "lr": 3e-4},
    ], weight_decay=1e-3)
    results["convnext_tiny_plantwild"] = train_model_loop(
        "ConvNeXt-Tiny + PlantWild (P2)", cnx, opt_cnx_p2, 8, class_to_idx, bg_paths, val_loader, device,
        ROOT_DIR / "models" / "convnext_tiny_plantwild_best.pth"
    )

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[DONE] Đã lưu kết quả PlantWild + ConvNeXt-Tiny ->", OUT_JSON)


if __name__ == "__main__":
    main()
