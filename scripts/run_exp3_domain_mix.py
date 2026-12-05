#!/usr/bin/env python3
"""
Thí Nghiệm 3: Khử học vẹt nền phòng Lab (Background Shortcut Removal)
bằng phép Ghép nền ngoài trời (Outdoor Background Swap) + Test-Time Augmentation (TTA).

Giả thuyết:
- Ở Thí nghiệm 2, 28 lớp có ảnh nền ngoài trời (PlantDoc) còn 10 lớp thiếu chỉ có ảnh nền xám (dataset_v2).
- Mạng nơ-ron học mẹo "nền ngoài trời => thuộc 28 lớp", làm 10 lớp kia tụt mạnh trên tập internet.
- Khi tách lá nền xám của dataset_v2 và ghép lên nền tự nhiên (trích từ vùng rìa plantdoc/train),
  mô hình buộc phải học đúng triệu chứng trên phiến lá thay vì nhìn nền.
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
from PIL import Image, ImageFilter
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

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
from scripts.run_exp2_ablation import build_val_loader, get_field_aug

LAB_TRAIN_DIR = ROOT_DIR / "data_v2" / "train"
PLANTDOC_TRAIN_DIR = ROOT_DIR / "data_plantdoc_leaves" / "train_split"
BG_PATCHES_DIR = ROOT_DIR / "datav4" / "bg_patches"
RUN02_CKPT = ROOT_DIR / "models" / "resnet18_long_v2_run_02.pth"
EXP2_RESULTS_PATH = ROOT_DIR / "notebooks" / "eda_reports" / "exp2_results.json"
EXP3_RESULTS_PATH = ROOT_DIR / "notebooks" / "eda_reports" / "exp3_results.json"


def swap_studio_background(leaf_rgb: Image.Image, bg_paths: List[Path], rng: random.Random) -> Image.Image:
    """Tách nền xám/tối đồng nhất của ảnh dataset_v2 và ghép lên nền tự nhiên."""
    arr = np.asarray(leaf_rgb.resize((224, 224), Image.BILINEAR), dtype=np.float32)
    mx = arr.max(axis=2)
    mn = arr.min(axis=2)
    sat = (mx - mn) / (mx + 1e-5)
    bg_mask = (sat < 0.18) | (mx < 35.0)
    ratio = float(bg_mask.mean())
    if ratio < 0.12 or ratio > 0.82 or not bg_paths:
        return leaf_rgb

    bg_path = rng.choice(bg_paths)
    with Image.open(bg_path) as bg_im:
        bg_arr = np.asarray(bg_im.convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.float32)

    # Làm mềm viền mặt nạ 1px để lá hòa tự nhiên vào nền
    fg_alpha = Image.fromarray(((~bg_mask).astype(np.uint8) * 255)).filter(ImageFilter.GaussianBlur(radius=1.0))
    alpha = (np.asarray(fg_alpha, dtype=np.float32) / 255.0)[..., None]
    blended = np.clip(alpha * arr + (1.0 - alpha) * bg_arr, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


class BgSwapDataset(Dataset):
    def __init__(
        self,
        items: List[Tuple[Path, int, bool]],
        bg_paths: List[Path],
        transform,
        swap_prob: float = 0.75,
        seed: int = SEED,
    ):
        self.items = items
        self.bg_paths = bg_paths
        self.transform = transform
        self.swap_prob = swap_prob
        self.seed = seed

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        p, y, is_lab = self.items[idx]
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        if is_lab:
            rng = random.Random(self.seed + idx * 131)
            if rng.random() < self.swap_prob:
                rgb = swap_studio_background(rgb, self.bg_paths, rng)
        return self.transform(rgb), y


def build_bg_balanced_items(class_to_idx: Dict[str, int], per_class: int = 280, epoch_seed: int = SEED) -> List[Tuple[Path, int, bool]]:
    rng = random.Random(epoch_seed)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    items: List[Tuple[Path, int, bool]] = []

    for cname, cid in sorted(class_to_idx.items(), key=lambda x: x[1]):
        pd_dir = PLANTDOC_TRAIN_DIR / cname
        lb_dir = LAB_TRAIN_DIR / cname
        pd_files = sorted(f for f in pd_dir.glob("*") if f.suffix.lower() in exts) if pd_dir.is_dir() else []
        lb_files = sorted(f for f in lb_dir.glob("*") if f.suffix.lower() in exts) if lb_dir.is_dir() else []

        if pd_files:
            n_pd = min(160, per_class)
            n_lb = per_class - n_pd
            sel_pd = rng.sample(pd_files, n_pd) if len(pd_files) >= n_pd else rng.choices(pd_files, k=n_pd)
            sel_lb = rng.sample(lb_files, n_lb) if len(lb_files) >= n_lb else rng.choices(lb_files, k=n_lb)
            items.extend((p, cid, False) for p in sel_pd)
            items.extend((p, cid, True) for p in sel_lb)
        else:
            sel_lb = rng.sample(lb_files, per_class) if len(lb_files) >= per_class else rng.choices(lb_files, k=per_class)
            items.extend((p, cid, True) for p in sel_lb)

    rng.shuffle(items)
    return items


class _TtaEvalDataset(Dataset):
    def __init__(self, paths: List[Path], flip: bool = False):
        self.paths = paths
        self.flip = flip

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as im:
            im_224 = im.convert("RGB").resize((224, 224), Image.BILINEAR)
            if self.flip:
                im_224 = im_224.transpose(Image.FLIP_LEFT_RIGHT)
        arr = (np.asarray(im_224, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(np.transpose(arr, (2, 0, 1)))


def infer_probs_with_tta(model: nn.Module, paths: List[Path], device: torch.device, use_tta: bool) -> np.ndarray:
    model.eval()

    def _run(flip_flag: bool) -> np.ndarray:
        loader = DataLoader(_TtaEvalDataset(paths, flip=flip_flag), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
        out = []
        with torch.no_grad():
            for xb in loader:
                out.append(torch.softmax(model(xb.to(device, non_blocking=True)), dim=1).cpu().numpy())
        return np.vstack(out)

    p1 = _run(False)
    if not use_tta:
        return p1
    p2 = _run(True)
    return 0.5 * (p1 + p2)


def evaluate_3ds_tta(model: nn.Module, device: torch.device, use_tta: bool) -> Dict:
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

        probs_raw = infer_probs_with_tta(model, raw_paths, device, use_tta=use_tta)
        probs_crops = infer_probs_with_tta(model, crop_paths, device, use_tta=use_tta)
        probs_mean = np.vstack([np.mean(probs_crops[s:e], axis=0) for s, e in slices])
        out[ds_key] = {
            "before_yolo": _calc_metrics(y_true, probs_raw, covered_ids),
            "after_yolo": _calc_metrics(y_true, probs_mean, covered_ids),
        }
    return out


def main() -> None:
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_to_idx, _ = load_class_mapping()
    bg_paths = sorted(BG_PATCHES_DIR.glob("*.jpg"))
    val_loader = build_val_loader(class_to_idx)

    # Đọc nhánh thắng từ Thí nghiệm 2 để dùng đúng chiến lược mở khóa tốt nhất
    exp2_data = json.loads(EXP2_RESULTS_PATH.read_text(encoding="utf-8"))
    best_b_key = max(exp2_data["branches"], key=lambda k: exp2_data["branches"][k]["eval_3datasets"]["internet"]["after_yolo"]["top1_acc"])
    best_mode = exp2_data["branches"][best_b_key]["mode"]
    print(f"[INFO] Thí nghiệm 3 kế thừa cơ chế mở khóa tốt nhất từ Thí nghiệm 2: {best_b_key} (mode={best_mode})")
    print(f"[INFO] Số mẫu nền tự nhiên (bg_patches): {len(bg_paths)}")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))
    ckpt = torch.load(RUN02_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model = model.to(device)

    for p in model.parameters():
        p.requires_grad = False
    if best_mode == "layer4_fc":
        for p in model.layer4.parameters():
            p.requires_grad = True
        for p in model.fc.parameters():
            p.requires_grad = True
        optimizer = optim.AdamW([
            {"params": model.layer4.parameters(), "lr": 5e-5},
            {"params": model.fc.parameters(), "lr": 2e-4},
        ], weight_decay=1e-3)
    else:
        for p in model.parameters():
            p.requires_grad = True
        backbone_early = [p for n, p in model.named_parameters() if not n.startswith("layer4") and not n.startswith("fc")]
        optimizer = optim.AdamW([
            {"params": backbone_early, "lr": 1.5e-5},
            {"params": model.layer4.parameters(), "lr": 4e-5},
            {"params": model.fc.parameters(), "lr": 2e-4},
        ], weight_decay=1e-3)

    epochs = 10
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    field_tf = get_field_aug()

    best_f1, best_epoch, best_state = -1.0, 0, None
    history = []

    print(f"\n=== THÍ NGHIỆM 3: GHÉP NỀN NGOÀI TRỜI CHO ẢNH LAB (10 epochs) ===")
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_items = build_bg_balanced_items(class_to_idx, per_class=280, epoch_seed=SEED + ep * 7)
        tr_loader = DataLoader(
            BgSwapDataset(tr_items, bg_paths, field_tf, swap_prob=0.75, seed=SEED + ep * 17),
            batch_size=64, shuffle=True, num_workers=4, pin_memory=True,
        )
        model.train()
        tr_loss, tr_ok, tr_n = 0.0, 0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad()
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
        history.append({"epoch": ep, "duration_s": dur, "train_acc": round(tr_ok / tr_n * 100, 2), "val_acc": round(val_acc, 2), "val_macro_f1": round(val_f1, 2)})
        mark = ""
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, ep
            best_state = copy.deepcopy(model.state_dict())
            mark = " [BEST]"
        print(f"  [Ep {ep:02d}/{epochs}] ({dur:4.1f}s) | Train Acc {tr_ok/tr_n*100:5.2f}% | Val Acc {val_acc:5.2f}% Macro-F1 {val_f1:5.2f}%{mark}")

    model.load_state_dict(best_state)
    ckpt_out = ROOT_DIR / "models" / "exp3_bgswap_best.pth"
    torch.save({"model_name": "resnet18", "best_epoch": best_epoch, "best_val_macro_f1": round(best_f1, 2), "model_state_dict": best_state}, ckpt_out)

    eval_no_tta = evaluate_3ds_tta(model, device, use_tta=False)
    eval_with_tta = evaluate_3ds_tta(model, device, use_tta=True)

    for tag, ev in [("3A: Ghép nền (No TTA)", eval_no_tta), ("3B: Ghép nền + TTA (Gốc + Lật ngang)", eval_with_tta)]:
        print(f"\n--- {tag} ---")
        for ds in ["dataset_v2", "plantdoc", "internet"]:
            b, a = ev[ds]["before_yolo"], ev[ds]["after_yolo"]
            print(f"  {ds:10s} | Trước YOLO: {b['top1_acc']:5.2f}% (28L={b['covered28_top1']:5.2f}%, 10L={b['missing10_top1']:5.2f}%) "
                  f"| Sau YOLO: {a['top1_acc']:5.2f}% (28L={a['covered28_top1']:5.2f}%, 10L={a['missing10_top1']:5.2f}%)")

    payload = {
        "inherited_exp2_branch": best_b_key,
        "inherited_mode": best_mode,
        "n_bg_patches": len(bg_paths),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 2),
        "checkpoint": str(ckpt_out.relative_to(ROOT_DIR)),
        "history": history,
        "eval_no_tta": eval_no_tta,
        "eval_with_tta": eval_with_tta,
    }
    EXP3_RESULTS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[DONE] Đã lưu kết quả Thí nghiệm 3 ->", EXP3_RESULTS_PATH)


if __name__ == "__main__":
    main()
