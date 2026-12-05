#!/usr/bin/env python3
"""
Bộ đánh giá chuẩn trên cả 3 tập dữ liệu (dataset_v2, plantdoc, internet) — Trước & Sau YOLOv8n.
Tái sử dụng cache YOLO tại datav4/exp1_yolo_cache/ để bảo đảm so sánh công bằng 100% giữa mọi thí nghiệm.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models

ROOT_DIR = Path(__file__).resolve().parent.parent
CLASS_INDICES_PATH = ROOT_DIR / "models" / "class_indices.json"
PLANTDOC_TRAIN_DIR = ROOT_DIR / "data_plantdoc_leaves" / "train_split"

IMAGE_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class _EvalDataset(Dataset):
    def __init__(self, paths: List[Path]):
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as im:
            im_224 = im.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        arr = (np.asarray(im_224, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(np.transpose(arr, (2, 0, 1)))


def load_plantdoc_split_sets() -> Tuple[set[int], set[int]]:
    mapping = json.loads(CLASS_INDICES_PATH.read_text(encoding="utf-8"))
    class_to_idx = mapping["class_to_idx"]
    covered = set()
    for cname, cid in class_to_idx.items():
        d = PLANTDOC_TRAIN_DIR / cname
        if d.is_dir() and any(d.iterdir()):
            covered.add(int(cid))
    missing = set(range(len(class_to_idx))) - covered
    return covered, missing


def infer_probs(model: nn.Module, paths: List[Path], device: torch.device, batch_size: int = 64) -> np.ndarray:
    ds = _EvalDataset(paths)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))
    model.eval()
    probs_all = []
    with torch.no_grad():
        for xb in loader:
            logits = model(xb.to(device, non_blocking=True))
            probs_all.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.vstack(probs_all)


def _calc_metrics(y_true: np.ndarray, probs: np.ndarray, covered_ids: set[int]) -> Dict[str, float]:
    preds = np.argmax(probs, axis=1)
    top3_hits = np.array([y_true[i] in np.argsort(probs[i])[::-1][:3] for i in range(len(y_true))])
    cov_mask = np.array([int(y) in covered_ids for y in y_true])
    mis_mask = ~cov_mask
    return {
        "n": int(len(y_true)),
        "top1_acc": round(float(accuracy_score(y_true, preds)) * 100, 2),
        "top3_acc": round(float(np.mean(top3_hits)) * 100, 2),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)) * 100, 2),
        "covered28_top1": round(float(accuracy_score(y_true[cov_mask], preds[cov_mask])) * 100, 2) if cov_mask.any() else 0.0,
        "missing10_top1": round(float(accuracy_score(y_true[mis_mask], preds[mis_mask])) * 100, 2) if mis_mask.any() else 0.0,
    }


def evaluate_model_on_3_datasets(model: nn.Module, device: torch.device) -> Dict[str, Any]:
    """Đánh giá model PyTorch (38 lớp) trên cả 3 tập Trước & Sau YOLO."""
    from scripts.exp1_utils import ensure_yolo_crops, load_class_mapping, load_three_datasets

    class_to_idx, _ = load_class_mapping()
    datasets = load_three_datasets(class_to_idx, v2_max_per_class=80)
    covered_ids, _ = load_plantdoc_split_sets()
    out: Dict[str, Any] = {}

    for ds_key, items in datasets.items():
        meta = ensure_yolo_crops(ds_key, items, device=device)
        raw_paths = [ROOT_DIR / r["img_rel"] for r in meta["images"]]
        y_true = np.array([int(r["label"]) for r in meta["images"]])

        crop_paths: List[Path] = []
        slices: List[Tuple[int, int]] = []
        cur = 0
        for r in meta["images"]:
            c_rels = r["crop_rels"]
            crop_paths.extend(ROOT_DIR / cp for cp in c_rels)
            slices.append((cur, cur + len(c_rels)))
            cur += len(c_rels)

        probs_raw = infer_probs(model, raw_paths, device)
        probs_crops = infer_probs(model, crop_paths, device)
        probs_mean = np.vstack([np.mean(probs_crops[s:e], axis=0) for s, e in slices])

        out[ds_key] = {
            "before_yolo": _calc_metrics(y_true, probs_raw, covered_ids),
            "after_yolo": _calc_metrics(y_true, probs_mean, covered_ids),
        }
    return out


def build_resnet18_from_ckpt(ckpt_path: Path, device: torch.device) -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 38)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state_dict)
    return model.to(device).eval()
