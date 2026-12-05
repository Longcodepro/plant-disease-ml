#!/usr/bin/env python3
"""
Thí Nghiệm 2: Đối chứng chiến lược Fine-tuning từ resnet18_long_v2_run_02 ra Thực địa
với dữ liệu cân bằng đều 38 lớp (Balanced 38-Class Mix).

So sánh 3 nhánh trên CÙNG 1 điều kiện dữ liệu, seed, hàm loss và số epoch:
- Nhánh A (fc_only)   : Đóng băng 17 tầng Conv của run_02, chỉ train lại tầng fc.
- Nhánh B (layer4_fc) : Đóng băng 13 tầng đầu (conv1..layer3), chỉ mở layer4 + fc.
- Nhánh C (full_slow) : Mở toàn bộ 18 tầng với tốc độ học nhỏ (Conv 3e-5, fc 2e-4).

Đánh giá tất cả các nhánh trên cả 3 tập (dataset_v2, plantdoc, internet) Trước & Sau YOLO.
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
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_3datasets import evaluate_model_on_3_datasets
from scripts.exp1_utils import IMAGENET_MEAN, IMAGENET_STD, SEED, load_class_mapping, set_seed

LAB_TRAIN_DIR = ROOT_DIR / "data_v2" / "train"
PLANTDOC_TRAIN_DIR = ROOT_DIR / "data_plantdoc_leaves" / "train_split"
PLANTDOC_VAL_DIR = ROOT_DIR / "data_plantdoc_leaves" / "val_split"
RUN02_CKPT = ROOT_DIR / "models" / "resnet18_long_v2_run_02.pth"
RESULTS_PATH = ROOT_DIR / "notebooks" / "eda_reports" / "exp2_results.json"
ANCHORS_PATH = ROOT_DIR / "notebooks" / "eda_reports" / "exp2_baseline_anchors.json"


def get_field_aug(image_size: int = 224) -> transforms.Compose:
    """Augmentation giả lập điều kiện thực địa cho ảnh lá."""
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.55, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
    ])


def get_eval_tf(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
    ])


class PathLabelDataset(Dataset):
    def __init__(self, items: List[Tuple[Path, int]], transform):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        p, y = self.items[idx]
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        return self.transform(rgb), y


def build_balanced_train_items(
    class_to_idx: Dict[str, int], per_class_total: int = 250, epoch_seed: int = SEED
) -> List[Tuple[Path, int]]:
    """
    Mỗi epoch lấy đúng `per_class_total` ảnh cho MỖI lớp trong 38 lớp:
    - 28 lớp có PlantDoc: 150 ảnh PlantDoc (lấy có lặp nếu ít hơn 150) + 100 ảnh Lab data_v2.
    - 10 lớp thiếu PlantDoc: 250 ảnh Lab data_v2 (sẽ đi qua Field-Style Augmentation).
    """
    rng = random.Random(epoch_seed)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    items: List[Tuple[Path, int]] = []

    for cname, cid in sorted(class_to_idx.items(), key=lambda x: x[1]):
        pd_dir = PLANTDOC_TRAIN_DIR / cname
        lb_dir = LAB_TRAIN_DIR / cname
        pd_files = sorted(f for f in pd_dir.glob("*") if f.suffix.lower() in exts) if pd_dir.is_dir() else []
        lb_files = sorted(f for f in lb_dir.glob("*") if f.suffix.lower() in exts) if lb_dir.is_dir() else []

        if pd_files:
            n_pd = min(150, per_class_total)
            n_lb = per_class_total - n_pd
            sel_pd = rng.sample(pd_files, n_pd) if len(pd_files) >= n_pd else rng.choices(pd_files, k=n_pd)
            sel_lb = rng.sample(lb_files, n_lb) if len(lb_files) >= n_lb else rng.choices(lb_files, k=n_lb)
            chosen = sel_pd + sel_lb
        else:
            chosen = rng.sample(lb_files, per_class_total) if len(lb_files) >= per_class_total else rng.choices(lb_files, k=per_class_total)

        for p in chosen:
            items.append((p, cid))
    rng.shuffle(items)
    return items


def build_val_loader(class_to_idx: Dict[str, int], batch_size: int = 64) -> DataLoader:
    """Tập validation cân bằng gồm toàn bộ PlantDoc val_split + 40 ảnh/lớp từ data_v2/valid."""
    rng = random.Random(SEED)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    items: List[Tuple[Path, int]] = []
    for cname, cid in sorted(class_to_idx.items(), key=lambda x: x[1]):
        pv = PLANTDOC_VAL_DIR / cname
        lv = ROOT_DIR / "data_v2" / "valid" / cname
        if pv.is_dir():
            for f in sorted(pv.glob("*")):
                if f.suffix.lower() in exts:
                    items.append((f, cid))
        if lv.is_dir():
            l_files = sorted(f for f in lv.glob("*") if f.suffix.lower() in exts)
            for f in rng.sample(l_files, min(40, len(l_files))):
                items.append((f, cid))
    ds = PathLabelDataset(items, get_eval_tf())
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)


def run_branch(
    branch_key: str,
    branch_label: str,
    mode: str,
    class_to_idx: Dict[str, int],
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 8,
) -> Dict:
    set_seed(SEED)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))
    ckpt = torch.load(RUN02_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model = model.to(device)

    for p in model.parameters():
        p.requires_grad = False

    if mode == "fc_only":
        for p in model.fc.parameters():
            p.requires_grad = True
        optimizer = optim.AdamW(model.fc.parameters(), lr=3e-4, weight_decay=1e-3)
    elif mode == "layer4_fc":
        for p in model.layer4.parameters():
            p.requires_grad = True
        for p in model.fc.parameters():
            p.requires_grad = True
        optimizer = optim.AdamW([
            {"params": model.layer4.parameters(), "lr": 5e-5},
            {"params": model.fc.parameters(), "lr": 2e-4},
        ], weight_decay=1e-3)
    elif mode == "full_slow":
        for p in model.parameters():
            p.requires_grad = True
        backbone_early = [p for n, p in model.named_parameters() if not n.startswith("layer4") and not n.startswith("fc")]
        optimizer = optim.AdamW([
            {"params": backbone_early, "lr": 1.5e-5},
            {"params": model.layer4.parameters(), "lr": 4e-5},
            {"params": model.fc.parameters(), "lr": 2e-4},
        ], weight_decay=1e-3)
    else:
        raise ValueError(mode)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    field_tf = get_field_aug()

    best_f1, best_epoch = -1.0, 0
    best_state = None
    history = []

    print(f"\n=== NHÁNH {branch_key}: {branch_label} (trainable={trainable_params:,} params) ===")
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_items = build_balanced_train_items(class_to_idx, per_class_total=250, epoch_seed=SEED + ep)
        tr_loader = DataLoader(
            PathLabelDataset(tr_items, field_tf),
            batch_size=64,
            shuffle=True,
            num_workers=4,
            pin_memory=(device.type == "cuda"),
        )

        model.train()
        tr_loss, tr_ok, tr_n = 0.0, 0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += loss.item() * xb.size(0)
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

        history.append({
            "epoch": ep,
            "duration_s": dur,
            "train_loss": round(tr_loss / tr_n, 4),
            "train_acc": round(tr_ok / tr_n * 100, 2),
            "val_acc": round(val_acc, 2),
            "val_macro_f1": round(val_f1, 2),
        })
        mark = ""
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            mark = " [BEST]"
        print(f"  [Ep {ep:02d}/{epochs}] ({dur:4.1f}s) | Train Acc {tr_ok/tr_n*100:5.2f}% | Val Acc {val_acc:5.2f}% Macro-F1 {val_f1:5.2f}%{mark}")

    model.load_state_dict(best_state)
    ckpt_out = ROOT_DIR / "models" / f"exp2_{branch_key}.pth"
    torch.save({"model_name": "resnet18", "branch": branch_key, "best_epoch": best_epoch, "model_state_dict": best_state}, ckpt_out)

    eval_3ds = evaluate_model_on_3_datasets(model, device)
    for ds in ["dataset_v2", "plantdoc", "internet"]:
        b, a = eval_3ds[ds]["before_yolo"], eval_3ds[ds]["after_yolo"]
        print(f"  -> {ds:10s} | Trước YOLO: {b['top1_acc']:5.2f}% (28L={b['covered28_top1']:5.2f}%, 10L={b['missing10_top1']:5.2f}%) "
              f"| Sau YOLO: {a['top1_acc']:5.2f}% (28L={a['covered28_top1']:5.2f}%, 10L={a['missing10_top1']:5.2f}%)")

    return {
        "label": branch_label,
        "mode": mode,
        "trainable_params": trainable_params,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 2),
        "checkpoint": str(ckpt_out.relative_to(ROOT_DIR)),
        "history": history,
        "eval_3datasets": eval_3ds,
    }


def main() -> None:
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_to_idx, _ = load_class_mapping()
    val_loader = build_val_loader(class_to_idx)

    anchors = json.loads(ANCHORS_PATH.read_text(encoding="utf-8")) if ANCHORS_PATH.exists() else {}
    out = {"anchors": anchors, "branches": {}}

    for b_key, b_label, mode in [
        ("A_fc_only", "Nhánh A: Đóng băng 17 tầng Conv, chỉ sửa fc", "fc_only"),
        ("B_layer4_fc", "Nhánh B: Mở layer4 + fc (đóng băng 13 tầng đầu)", "layer4_fc"),
        ("C_full_slow", "Nhánh C: Mở toàn bộ 18 tầng (học chậm + cân bằng 38 lớp)", "full_slow"),
    ]:
        out["branches"][b_key] = run_branch(b_key, b_label, mode, class_to_idx, val_loader, device, epochs=8)
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n[DONE] Đã hoàn tất Thí nghiệm 2 ->", RESULTS_PATH)


if __name__ == "__main__":
    main()
