#!/usr/bin/env python3
"""
Engine huấn luyện, đánh giá XAI (Grad-CAM / Mask Alignment) và xuất ONNX dùng chung
cho nhánh `feat/crop-disease-curriculum-long` (36 lớp / 14 loài cây ngoài trời).

Áp dụng nguyên lý từ:
- Designing Machine Learning Systems (Chip Huyen): Class-Weighted Loss, Macro-F1,
  Slice-based Evaluation, Data Leakage Prevention, ONNX INT8 Compression.
- Hands-On Machine Learning (Aurélien Géron): Warm-up + Differential LR, AdamW,
  CosineAnnealingLR, Gradient Clipping, Transfer Learning Ablation.
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.transforms import functional as TF

ROOT_DIR = Path(__file__).resolve().parent.parent
CLEAN_DATA_DIR = ROOT_DIR / "data" / "clean_outdoor"
INTERNET_DIR = ROOT_DIR / "data" / "internet_test"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "notebooks" / "eda_reports"
FIG_DIR = REPORTS_DIR / "figures"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cleanup_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_mapping_36() -> Dict[str, Any]:
    with open(CLEAN_DATA_DIR / "class_mapping_36.json", encoding="utf-8") as f:
        return json.load(f)


class OutdoorLeafDataset(Dataset):
    """Đọc ảnh đơn lá trực tiếp từ ổ cứng (không cache RAM), đồng bộ phép biến đổi không gian cho ảnh + Mask."""

    def __init__(
        self,
        df: pd.DataFrame,
        mapping: Dict[str, Any],
        is_train: bool = True,
        img_size: int = IMG_SIZE,
        mask_size: int = 7,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.class_to_idx = mapping["class_to_idx"]
        self.crop_to_idx = mapping["crop_to_idx"]
        self.is_train = is_train
        self.img_size = img_size
        self.mask_size = mask_size
        self.color_jitter = transforms.ColorJitter(
            brightness=0.25, contrast=0.25, saturation=0.20, hue=0.04
        )
        self.normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = CLEAN_DATA_DIR / row["image_rel"]
        with Image.open(img_path) as im:
            img = im.convert("RGB")

        has_mask = bool(row["has_mask"]) and isinstance(row["mask_rel"], str) and len(row["mask_rel"]) > 0
        if has_mask:
            msk_path = CLEAN_DATA_DIR / row["mask_rel"]
            with Image.open(msk_path) as mk:
                msk = mk.convert("L")
        else:
            msk = Image.new("L", img.size, 0)

        if self.is_train:
            # Phép biến đổi không gian đồng bộ giữa ảnh và mask
            i, j, h, w = transforms.RandomResizedCrop.get_params(
                img, scale=(0.75, 1.0), ratio=(0.85, 1.18)
            )
            img = TF.resized_crop(img, i, j, h, w, [self.img_size, self.img_size], interpolation=TF.InterpolationMode.BILINEAR)
            msk = TF.resized_crop(msk, i, j, h, w, [self.img_size, self.img_size], interpolation=TF.InterpolationMode.NEAREST)

            if random.random() < 0.5:
                img = TF.hflip(img)
                msk = TF.hflip(msk)
            if random.random() < 0.25:
                img = TF.vflip(img)
                msk = TF.vflip(msk)
            if random.random() < 0.5:
                angle = random.uniform(-22.0, 22.0)
                img = TF.rotate(img, angle, interpolation=TF.InterpolationMode.BILINEAR)
                msk = TF.rotate(msk, angle, interpolation=TF.InterpolationMode.NEAREST)

            img = self.color_jitter(img)
        else:
            img = TF.resize(img, [self.img_size, self.img_size], interpolation=TF.InterpolationMode.BILINEAR)
            msk = TF.resize(msk, [self.img_size, self.img_size], interpolation=TF.InterpolationMode.NEAREST)

        img_t = self.normalize(TF.to_tensor(img))
        msk_t = (TF.to_tensor(msk) > 0.5).float()  # (1, H, W)
        # Giảm kích thước mask về kích thước bản đồ đặc trưng cuối (7x7) bằng max_pool + avg_pool pha trộn
        msk_small = F.adaptive_max_pool2d(msk_t, (self.mask_size, self.mask_size)).squeeze(0)  # (7, 7)
        if msk_small.sum().item() < 1e-4:
            has_mask = False

        y_cls = self.class_to_idx[row["class_36"]]
        y_crop = self.crop_to_idx[row["crop_14"]]
        return img_t, y_cls, y_crop, msk_small, torch.tensor(1.0 if has_mask else 0.0, dtype=torch.float32)


class DualHeadLeafNet(nn.Module):
    """
    Kiến trúc 2 đầu ra thống nhất cho cả 4 họ CNN:
    - Backbone trích xuất bản đồ đặc trưng không gian `feat_map` (B, C, 7, 7) -> dùng trực tiếp cho XAI CAM & Mask Loss.
    - `head_crop`: 14 loài cây.
    - `head_disease`: 36 lớp bệnh/khỏe.
    """

    def __init__(self, arch: str, num_classes: int = 36, num_crops: int = 14, pretrained: bool = True) -> None:
        super().__init__()
        self.arch = arch
        self.num_classes = num_classes
        self.num_crops = num_crops

        if arch == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.resnet18(weights=weights)
            self.feat_dim = 512
            self.stem_early = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool, base.layer1, base.layer2, base.layer3)
            self.last_block = base.layer4
            self.norm_after_pool = nn.Identity()
        elif arch == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            base = models.resnet50(weights=weights)
            self.feat_dim = 2048
            self.stem_early = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool, base.layer1, base.layer2, base.layer3)
            self.last_block = base.layer4
            self.norm_after_pool = nn.Identity()
        elif arch == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.efficientnet_b0(weights=weights)
            self.feat_dim = 1280
            self.stem_early = base.features[:6]
            self.last_block = base.features[6:]
            self.norm_after_pool = nn.Identity()
        elif arch == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.convnext_tiny(weights=weights)
            self.feat_dim = 768
            self.stem_early = base.features[:6]
            self.last_block = base.features[6:]
            self.norm_after_pool = nn.LayerNorm(self.feat_dim, eps=1e-6)
        else:
            raise ValueError(f"Unsupported arch: {arch}")

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=0.25)
        self.head_crop = nn.Linear(self.feat_dim, num_crops)
        self.head_disease = nn.Linear(self.feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem_early(x)
        feat_map = self.last_block(x)  # (B, C, 7, 7)
        pooled = self.pool(feat_map).flatten(1)
        pooled = self.norm_after_pool(pooled)
        emb = self.dropout(pooled)
        logits_disease = self.head_disease(emb)
        logits_crop = self.head_crop(emb)
        return logits_disease, logits_crop, feat_map

    def compute_cam(self, feat_map: torch.Tensor, class_indices: torch.Tensor) -> torch.Tensor:
        """Tính Class Activation Map (CAM) khả vi (B, 7, 7) theo đúng trọng số lớp mục tiêu trong head_disease."""
        # weight: (num_classes, C) -> chọn trọng số của từng mẫu -> (B, C, 1, 1)
        w = self.head_disease.weight[class_indices].unsqueeze(-1).unsqueeze(-1)
        cam = (feat_map * w).sum(dim=1)  # (B, 7, 7)
        cam = F.relu(cam)
        # Chuẩn hóa về [0, 1] cho từng mẫu
        b = cam.shape[0]
        flat = cam.view(b, -1)
        c_max = flat.max(dim=1, keepdim=True)[0].clamp(min=1e-6)
        cam_norm = (flat / c_max).view_as(cam)
        return cam_norm


def configure_trainable_params(
    model: DualHeadLeafNet,
    mode: str,
    lr_head: float = 5e-4,
    lr_late: float = 1e-4,
    lr_early: float = 2e-5,
) -> List[Dict[str, Any]]:
    """Cấu hình đóng băng / mở khóa tầng và Differential LR (TN1 & Géron Chương 11)."""
    for p in model.parameters():
        p.requires_grad = False

    head_params = list(model.head_disease.parameters()) + list(model.head_crop.parameters()) + list(model.norm_after_pool.parameters())
    for p in head_params:
        p.requires_grad = True

    if mode == "fc_only":
        return [{"params": head_params, "lr": lr_head}]

    late_params = list(model.last_block.parameters())
    for p in late_params:
        p.requires_grad = True

    if mode == "last_block":
        return [
            {"params": late_params, "lr": lr_late},
            {"params": head_params, "lr": lr_head},
        ]

    if mode == "full_difflr":
        early_params = list(model.stem_early.parameters())
        for p in early_params:
            p.requires_grad = True
        return [
            {"params": early_params, "lr": lr_early},
            {"params": late_params, "lr": lr_late},
            {"params": head_params, "lr": lr_head},
        ]

    raise ValueError(f"Unknown freezing mode: {mode}")


def compute_mask_alignment_loss(
    cam_norm: torch.Tensor,
    target_mask: torch.Tensor,
    has_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Hàm phạt XAI Mask Alignment (chỉ tính trên các ảnh có Mask từ PlantSeg):
    Kết hợp Soft-Dice + Energy-Outside-Mask Penalty để ép CAM bám chặt vào đốm bệnh.
    """
    valid = has_mask > 0.5
    if not valid.any():
        return torch.tensor(0.0, device=cam_norm.device, dtype=cam_norm.dtype)

    c = cam_norm[valid].float()
    m = target_mask[valid].float()

    # 1. Soft Dice Loss (ép vùng sáng CAM phủ đúng vùng Mask)
    inter = (c * m).sum(dim=(1, 2))
    denom = c.sum(dim=(1, 2)) + m.sum(dim=(1, 2)) + 1e-6
    dice_loss = (1.0 - (2.0 * inter + 1e-6) / denom).mean()

    # 2. Phạt năng lượng chú ý rơi ra ngoài vết bệnh (background suppression)
    outside_energy = ((c * (1.0 - m)).sum(dim=(1, 2)) / (c.sum(dim=(1, 2)) + 1e-6)).mean()

    return 0.65 * dice_loss + 0.35 * outside_energy


@torch.no_grad()
def evaluate_model(
    model: DualHeadLeafNet,
    loader: DataLoader,
    device: torch.device,
    task: str = "disease",
    class_idx_to_crop_idx: Optional[Dict[int, int]] = None,
) -> Dict[str, float]:
    """Đánh giá đầy đủ: Accuracy, Macro-F1, Crop Accuracy, Tỷ lệ nhầm loài cây, XAI Energy-in-Mask & Pointing Game."""
    model.eval()
    all_y_cls, all_p_cls = [], []
    all_y_crop, all_p_crop = [], []
    xai_energies, xai_hits = [], []

    for imgs, y_cls, y_crop, msks, has_m in loader:
        imgs = imgs.to(device, non_blocking=False)
        y_cls_d = y_cls.to(device)
        y_crop_d = y_crop.to(device)
        msks_d = msks.to(device)
        has_m_d = has_m.to(device)

        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits_dis, logits_cr, feat_map = model(imgs)

        if task == "crop":
            preds_cr = logits_cr.argmax(dim=1).cpu().numpy()
            all_y_crop.extend(y_crop.numpy().tolist())
            all_p_crop.extend(preds_cr.tolist())
        else:
            preds_cls = logits_dis.argmax(dim=1).cpu().numpy()
            all_y_cls.extend(y_cls.numpy().tolist())
            all_p_cls.extend(preds_cls.tolist())
            all_y_crop.extend(y_crop.numpy().tolist())
            if class_idx_to_crop_idx is not None:
                all_p_crop.extend([class_idx_to_crop_idx[int(p)] for p in preds_cls])
            else:
                all_p_crop.extend(logits_cr.argmax(dim=1).cpu().numpy().tolist())

            # Đo độ chuẩn XAI trên các ảnh valid có Mask PlantSeg
            valid = has_m_d > 0.5
            if valid.any():
                cam = model.compute_cam(feat_map[valid].float(), y_cls_d[valid])
                m = msks_d[valid].float()
                for ci, mi in zip(cam, m):
                    tot_e = float(ci.sum().item())
                    if tot_e > 1e-6:
                        xai_energies.append(float((ci * mi).sum().item() / tot_e * 100.0))
                        peak_flat = int(ci.view(-1).argmax().item())
                        hit = float(mi.view(-1)[peak_flat].item() > 0.5) * 100.0
                        xai_hits.append(hit)

    if task == "crop":
        acc = accuracy_score(all_y_crop, all_p_crop) * 100.0
        mf1 = f1_score(all_y_crop, all_p_crop, average="macro", zero_division=0) * 100.0
        return {"val_crop_acc": round(acc, 2), "val_crop_macro_f1": round(mf1, 2)}

    acc = accuracy_score(all_y_cls, all_p_cls) * 100.0
    mf1 = f1_score(all_y_cls, all_p_cls, average="macro", zero_division=0) * 100.0
    crop_acc = accuracy_score(all_y_crop, all_p_crop) * 100.0
    errs = [i for i in range(len(all_y_cls)) if all_y_cls[i] != all_p_cls[i]]
    wrong_crop_among_errs = (
        sum(1 for i in errs if all_y_crop[i] != all_p_crop[i]) / max(1, len(errs)) * 100.0
    )
    return {
        "val_acc": round(acc, 2),
        "val_macro_f1": round(mf1, 2),
        "val_crop_acc": round(crop_acc, 2),
        "wrong_crop_pct_of_errors": round(wrong_crop_among_errs, 2),
        "xai_energy_in_mask_pct": round(float(np.mean(xai_energies)) if xai_energies else 0.0, 2),
        "xai_pointing_acc_pct": round(float(np.mean(xai_hits)) if xai_hits else 0.0, 2),
    }


def build_class_weights(df_train: pd.DataFrame, mapping: Dict[str, Any], target: str = "disease") -> torch.Tensor:
    """Tính trọng số lớp nghịch đảo căn bậc 2 (Chip Huyen Ch. 4: xử lý mất cân bằng nhẹ nhàng, ổn định)."""
    if target == "crop":
        counts = np.zeros(mapping["num_crops"], dtype=np.float64)
        for cr in df_train["crop_14"]:
            counts[mapping["crop_to_idx"][cr]] += 1
    else:
        counts = np.zeros(mapping["num_classes"], dtype=np.float64)
        for c in df_train["class_36"]:
            counts[mapping["class_to_idx"][c]] += 1
    counts = np.maximum(counts, 1.0)
    w = 1.0 / np.sqrt(counts)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def train_experiment(
    arch: str,
    df_train: pd.DataFrame,
    df_valid: pd.DataFrame,
    mapping: Dict[str, Any],
    run_name: str,
    wandb_group: str,
    save_ckpt_path: Path,
    task: str = "disease",
    freeze_mode: str = "full_difflr",
    warmup_epochs: int = 1,
    total_epochs: int = 8,
    batch_size: int = 32,
    grad_accum: int = 1,
    use_multitask_crop: bool = True,
    crop_loss_weight: float = 0.25,
    mask_loss_weight: float = 0.0,
    init_backbone_from: Optional[Path] = None,
    use_wandb: bool = True,
) -> Dict[str, Any]:
    """Hàm train chuẩn hóa cho mọi thí nghiệm TN1–TN4, quản lý chặt RAM/VRAM và log W&B tự động."""
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = OutdoorLeafDataset(df_train, mapping, is_train=True)
    valid_ds = OutdoorLeafDataset(df_valid, mapping, is_train=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=False, drop_last=True)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=False)

    model = DualHeadLeafNet(arch=arch, num_classes=mapping["num_classes"], num_crops=mapping["num_crops"], pretrained=True)

    # Nếu kế thừa trọng số từ Stage 1 (Học Cây trước)
    if init_backbone_from is not None and init_backbone_from.exists():
        ckpt = torch.load(init_backbone_from, map_location="cpu", weights_only=False)
        state = ckpt["model_state_dict"]
        # Nạp toàn bộ backbone + head_crop, bỏ qua head_disease để học mới 36 lớp
        filtered = {k: v for k, v in state.items() if not k.startswith("head_disease.")}
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        print(f"  [Init Stage 1] Đã nạp backbone + head_crop từ {init_backbone_from.name} (missing={len(missing)})")

    model.to(device)
    cls_to_crop = {int(k): int(v) for k, v in mapping["class_idx_to_crop_idx"].items()}

    w_dis = build_class_weights(df_train, mapping, "disease").to(device)
    w_cr = build_class_weights(df_train, mapping, "crop").to(device)
    crit_dis = nn.CrossEntropyLoss(weight=w_dis, label_smoothing=0.05)
    crit_cr = nn.CrossEntropyLoss(weight=w_cr, label_smoothing=0.03)

    wb_run = None
    if use_wandb:
        try:
            import wandb
            wb_run = wandb.init(
                project="plant-disease-outdoor-36c",
                group=wandb_group,
                name=run_name,
                reinit="finish_previous",
                config={
                    "arch": arch,
                    "task": task,
                    "freeze_mode": freeze_mode,
                    "warmup_epochs": warmup_epochs,
                    "total_epochs": total_epochs,
                    "batch_size": batch_size * grad_accum,
                    "use_multitask_crop": use_multitask_crop,
                    "crop_loss_weight": crop_loss_weight,
                    "mask_loss_weight": mask_loss_weight,
                    "init_stage1": init_backbone_from.name if init_backbone_from else None,
                    "seed": SEED,
                },
            )
        except Exception as exc:
            print(f"  [W&B Warn] Không thể khởi tạo W&B: {exc}")

    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history: List[Dict[str, Any]] = []
    best_score = -1.0
    best_metrics: Dict[str, float] = {}
    best_epoch = 0

    # Thiết lập tốc độ học theo nhóm kiến trúc
    lr_head = 8e-4 if arch in ("resnet18", "efficientnet_b0") else 5e-4
    lr_late = 1.5e-4 if arch in ("resnet18", "efficientnet_b0") else 8e-5
    lr_early = 3e-5 if arch in ("resnet18", "efficientnet_b0") else 2e-5

    optimizer = None
    scheduler = None
    t_total_start = time.time()

    for epoch in range(1, total_epochs + 1):
        t0 = time.time()
        # Warm-up đóng băng ở các epoch đầu (trừ khi chế độ chính là fc_only)
        cur_mode = "fc_only" if (epoch <= warmup_epochs and freeze_mode != "fc_only") else freeze_mode
        if epoch == 1 or (epoch == warmup_epochs + 1 and freeze_mode != "fc_only"):
            param_groups = configure_trainable_params(model, cur_mode, lr_head=lr_head, lr_late=lr_late, lr_early=lr_early)
            optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-2)
            rem_epochs = total_epochs - epoch + 1
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, rem_epochs), eta_min=1e-6)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        tr_loss_sum, tr_ce_sum, tr_msk_sum, tr_correct, tr_total = 0.0, 0.0, 0.0, 0, 0

        for step, (imgs, y_cls, y_crop, msks, has_m) in enumerate(train_loader, start=1):
            imgs = imgs.to(device)
            y_cls = y_cls.to(device)
            y_crop = y_crop.to(device)
            msks = msks.to(device)
            has_m = has_m.to(device)

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits_dis, logits_cr, feat_map = model(imgs)
                if task == "crop":
                    ce_loss = crit_cr(logits_cr, y_crop)
                    msk_loss = torch.tensor(0.0, device=device)
                    loss = ce_loss
                    preds = logits_cr.argmax(dim=1)
                    targets = y_crop
                else:
                    ce_dis = crit_dis(logits_dis, y_cls)
                    ce_cr = crit_cr(logits_cr, y_crop) if use_multitask_crop else torch.tensor(0.0, device=device)
                    ce_loss = ce_dis + (crop_loss_weight * ce_cr if use_multitask_crop else 0.0)
                    if mask_loss_weight > 0.0:
                        cam = model.compute_cam(feat_map.float(), y_cls)
                        msk_loss = compute_mask_alignment_loss(cam, msks, has_m)
                    else:
                        msk_loss = torch.tensor(0.0, device=device)
                    loss = ce_loss + mask_loss_weight * msk_loss
                    preds = logits_dis.argmax(dim=1)
                    targets = y_cls

            scaler.scale(loss / grad_accum).backward()
            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            bs = imgs.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_ce_sum += float(ce_loss.item()) * bs
            tr_msk_sum += float(msk_loss.item()) * bs
            tr_correct += int((preds == targets).sum().item())
            tr_total += bs

        scheduler.step()
        val_m = evaluate_model(model, valid_loader, device, task=task, class_idx_to_crop_idx=cls_to_crop)
        dur = round(time.time() - t0, 1)
        tr_loss = round(tr_loss_sum / max(1, tr_total), 4)
        tr_ce = round(tr_ce_sum / max(1, tr_total), 4)
        tr_msk = round(tr_msk_sum / max(1, tr_total), 4)
        tr_acc = round(tr_correct / max(1, tr_total) * 100.0, 2)
        cur_lr = optimizer.param_groups[-1]["lr"]

        score_key = "val_crop_macro_f1" if task == "crop" else "val_macro_f1"
        cur_score = val_m[score_key]

        rec = {
            "epoch": epoch,
            "mode": cur_mode,
            "duration_s": dur,
            "lr": cur_lr,
            "train_loss": tr_loss,
            "train_ce_loss": tr_ce,
            "train_mask_loss": tr_msk,
            "train_acc": tr_acc,
            **val_m,
        }
        history.append(rec)

        if wb_run is not None:
            wb_run.log(
                {
                    "epoch": epoch,
                    "lr": cur_lr,
                    "train/loss": tr_loss,
                    "train/ce_loss": tr_ce,
                    "train/mask_loss": tr_msk,
                    "train/acc": tr_acc,
                    **{f"val/{k}": v for k, v in val_m.items()},
                }
            )

        if cur_score > best_score:
            best_score = cur_score
            best_metrics = dict(val_m)
            best_epoch = epoch
            save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "arch": arch,
                    "task": task,
                    "num_classes": mapping["num_classes"],
                    "num_crops": mapping["num_crops"],
                    "best_epoch": best_epoch,
                    "best_metrics": best_metrics,
                    "model_state_dict": model.state_dict(),
                },
                save_ckpt_path,
            )

        print(
            f"  [{run_name}] Ep {epoch:02d}/{total_epochs:02d} ({cur_mode:11s}, {dur:4.1f}s) | "
            f"Loss={tr_loss:.3f} (Msk={tr_msk:.3f}) | TrAcc={tr_acc:5.1f}% | "
            f"{score_key}={cur_score:5.2f}%"
            + (f" | XAI_E={val_m.get('xai_energy_in_mask_pct', 0):.1f}%" if task == "disease" else "")
        )

    total_time = round(time.time() - t_total_start, 1)
    if wb_run is not None:
        wb_run.summary.update({"best_epoch": best_epoch, "total_time_s": total_time, **best_metrics})
        wb_run.finish()

    result = {
        "run_name": run_name,
        "arch": arch,
        "task": task,
        "freeze_mode": freeze_mode,
        "use_multitask_crop": use_multitask_crop,
        "mask_loss_weight": mask_loss_weight,
        "best_epoch": best_epoch,
        "total_time_s": total_time,
        "ckpt_path": str(save_ckpt_path.relative_to(ROOT_DIR)),
        "best_metrics": best_metrics,
        "history": history,
    }

    del model, optimizer, scheduler, scaler, train_loader, valid_loader, train_ds, valid_ds
    cleanup_memory()
    return result
