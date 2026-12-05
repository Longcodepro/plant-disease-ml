#!/usr/bin/env python3
"""
Nhánh feat/yolo-backbone-long:
1. Kiểm chứng thân trích xuất nét của yolov8n_leaf.pt (0 epoch train bệnh) qua k-NN & Linear Probe.
2. Huấn luyện YOLOv8n-Leaf-Classifier (2-Phase: Warmup Head 2 ep -> Full Fine-tune 10 ep)
   trên cùng dữ liệu PlantWild + dataset_v2 + BgSwap để so sánh trực tiếp với ResNet-18 và ConvNeXt-Tiny.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from torch.utils.data import DataLoader
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.exp1_utils import (
    LAB_TRAIN_DIR,
    SEED,
    YOLO_PATH,
    collect_items,
    ensure_yolo_crops,
    extract_features,
    extract_yolo_pooled_features,
    load_class_mapping,
    load_three_datasets,
    set_seed,
)
from scripts.run_exp2_ablation import get_field_aug
from scripts.run_exp3_domain_mix import BgSwapDataset
from scripts.train_plantwild_models import (
    BG_PATCHES_DIR,
    build_pw_balanced_items,
    build_pw_val_loader,
    eval_3ds_area_tta,
)

OUT_JSON = ROOT_DIR / "notebooks" / "eda_reports" / "exp6_yolo_backbone_results.json"


class YoloLeafClassifier(nn.Module):
    """Kiến trúc phân loại 38 lớp dùng thẳng backbone[:10] của yolov8n_leaf.pt."""

    def __init__(self, yolo_pt_path: Path, num_classes: int = 38):
        super().__init__()
        yolo = YOLO(str(yolo_pt_path))
        self.backbone = nn.Sequential(*list(yolo.model.model[:10]))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone(x)
        return torch.flatten(self.pool(f), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(x))


class _YoloFeatWrapper(nn.Module):
    def __init__(self, cls_model: YoloLeafClassifier):
        super().__init__()
        self.m = cls_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.m.forward_features(x)


def eval_frozen_yolo_backbone(cls_model: YoloLeafClassifier, device: torch.device) -> Dict:
    class_to_idx, _ = load_class_mapping()
    train_items = collect_items(LAB_TRAIN_DIR, class_to_idx, max_per_class=150)
    datasets = load_three_datasets(class_to_idx, v2_max_per_class=80)
    yolo_metas = {k: ensure_yolo_crops(k, v, device=device) for k, v in datasets.items()}

    feat_net = _YoloFeatWrapper(cls_model).to(device).eval()
    X_tr, y_tr = extract_features(feat_net, train_items, device)

    knn = KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="distance", n_jobs=-1)
    knn.fit(X_tr, y_tr)
    clf = LogisticRegression(max_iter=500, C=5.0, random_state=SEED)
    clf.fit(X_tr, y_tr)

    out = {}
    for ds_key, items in datasets.items():
        X_raw, y_raw = extract_features(feat_net, items, device)
        _, y_yolo, X_crops, slices = extract_yolo_pooled_features(feat_net, yolo_metas[ds_key], device)

        p_raw_knn, p_raw_lp = knn.predict(X_raw), clf.predict(X_raw)
        crop_p_knn, crop_p_lp = knn.predict_proba(X_crops), clf.predict_proba(X_crops)
        p_yolo_knn = np.array([int(knn.classes_[np.argmax(np.mean(crop_p_knn[s:e], axis=0))]) for s, e in slices])
        p_yolo_lp = np.array([int(clf.classes_[np.argmax(np.mean(crop_p_lp[s:e], axis=0))]) for s, e in slices])

        out[ds_key] = {
            "before_yolo": {
                "knn_acc": round(float(accuracy_score(y_raw, p_raw_knn)) * 100, 2),
                "linear_acc": round(float(accuracy_score(y_raw, p_raw_lp)) * 100, 2),
            },
            "after_yolo": {
                "knn_acc": round(float(accuracy_score(y_yolo, p_yolo_knn)) * 100, 2),
                "linear_acc": round(float(accuracy_score(y_yolo, p_yolo_lp)) * 100, 2),
            },
        }
        print(f"  [Frozen YOLO | {ds_key:10s}] k-NN: {out[ds_key]['before_yolo']['knn_acc']}% -> {out[ds_key]['after_yolo']['knn_acc']}% | "
              f"Linear: {out[ds_key]['before_yolo']['linear_acc']}% -> {out[ds_key]['after_yolo']['linear_acc']}%")
    return out


def main() -> None:
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_to_idx, _ = load_class_mapping()
    bg_paths = sorted(BG_PATCHES_DIR.glob("*.jpg"))
    val_loader = build_pw_val_loader(class_to_idx)

    model = YoloLeafClassifier(YOLO_PATH, num_classes=len(class_to_idx)).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] YoloLeafClassifier: {total_params:,} tham số")

    print("\n=== BƯỚC 1: KIỂM CHỨNG THÂN YOLOv8n_leaf.pt (0 EPOCH TRAIN BỆNH) ===")
    frozen_res = eval_frozen_yolo_backbone(model, device)

    # Phase 1: Warmup Head (2 epochs)
    print("\n=== BƯỚC 2: HUẤN LUYỆN YOLOv8n-CLS (P1: 2 ep đóng băng + P2: 10 ep mở toàn bộ) ===")
    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    field_tf = get_field_aug()
    opt_p1 = optim.AdamW(model.fc.parameters(), lr=2e-3, weight_decay=1e-3)

    for ep in range(1, 3):
        t0 = time.time()
        tr_items = build_pw_balanced_items(class_to_idx, per_class=260, epoch_seed=SEED + ep)
        tr_loader = DataLoader(BgSwapDataset(tr_items, bg_paths, field_tf, swap_prob=0.80, seed=SEED + ep),
                               batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt_p1.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt_p1)
            scaler.update()
        print(f"  [P1 {ep}/2] ({time.time()-t0:.1f}s)")

    # Phase 2: Full Fine-tune (10 epochs)
    for p in model.parameters():
        p.requires_grad = True
    opt_p2 = optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 2e-4},
        {"params": model.fc.parameters(), "lr": 5e-4},
    ], weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt_p2, T_max=10, eta_min=1e-6)

    best_f1, best_ep, best_state = -1.0, 0, None
    history = []
    for ep in range(1, 11):
        t0 = time.time()
        tr_items = build_pw_balanced_items(class_to_idx, per_class=260, epoch_seed=SEED + ep * 17)
        tr_loader = DataLoader(BgSwapDataset(tr_items, bg_paths, field_tf, swap_prob=0.80, seed=SEED + ep * 29),
                               batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
        model.train()
        tr_ok, tr_n = 0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt_p2.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt_p2)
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
        print(f"  [P2 {ep:02d}/10] ({dur:4.1f}s) | Train {tr_ok/tr_n*100:5.2f}% | Val Acc {va:5.2f}% Macro-F1 {vf1:5.2f}%{mark}")

    model.load_state_dict(best_state)
    ckpt_path = ROOT_DIR / "models" / "yolov8n_leaf_cls_plantwild_best.pth"
    torch.save({"model_name": "yolov8n_leaf_cls", "best_epoch": best_ep, "best_val_macro_f1": round(best_f1, 2), "model_state_dict": best_state}, ckpt_path)

    ev = eval_3ds_area_tta(model, device)
    print("\n=== KẾT QUẢ YOLOv8n-Leaf-Cls (PlantWild + BgSwap) TRÊN 3 TẬP ===")
    for ds in ["dataset_v2", "plantdoc", "internet"]:
        b, a = ev[ds]["before_yolo"], ev[ds]["after_yolo_area_tta"]
        print(f"  -> {ds:10s} | Trước YOLO: {b['top1_acc']:5.2f}% | Sau YOLO (Area+3TTA): {a['top1_acc']:5.2f}% (28L={a['covered28_top1']:5.2f}%, 10L={a['missing10_top1']:5.2f}%)")

    payload = {
        "total_params": total_params,
        "frozen_backbone_probes": frozen_res,
        "best_epoch": best_ep,
        "best_val_macro_f1": round(best_f1, 2),
        "history": history,
        "eval_3datasets": ev,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[DONE] Đã lưu kết quả YOLOv8n-Leaf-Cls ->", OUT_JSON)


if __name__ == "__main__":
    main()
