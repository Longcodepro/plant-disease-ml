"""
Tiện ích dùng chung cho Thí nghiệm 1 (Kiểm chứng 17 tầng Conv ResNet-18 gốc ImageNet)
trên 3 bộ dữ liệu (dataset_v2, plantdoc, internet) — Trước và Sau khi dùng YOLOv8n.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import silhouette_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models

ROOT_DIR = Path(__file__).resolve().parent.parent
CLASS_INDICES_PATH = ROOT_DIR / "models" / "class_indices.json"
LAB_TRAIN_DIR = ROOT_DIR / "data_v2" / "train"
LAB_VALID_DIR = ROOT_DIR / "data_v2" / "valid"
PLANTDOC_TEST_DIR = ROOT_DIR / "data_plantdoc" / "test"
INTERNET_DIR = ROOT_DIR / "datav4" / "internet_test"
YOLO_PATH = ROOT_DIR / "models" / "yolo" / "yolov8n_leaf.pt"
YOLO_CACHE_DIR = ROOT_DIR / "datav4" / "exp1_yolo_cache"
RESULTS_JSON_PATH = ROOT_DIR / "notebooks" / "eda_reports" / "exp1_results.json"

IMAGE_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_class_mapping() -> Tuple[Dict[str, int], Dict[int, str]]:
    mapping = json.loads(CLASS_INDICES_PATH.read_text(encoding="utf-8"))
    class_to_idx: Dict[str, int] = mapping["class_to_idx"]
    idx_to_class: Dict[int, str] = {int(k): v for k, v in mapping["idx_to_class"].items()}
    return class_to_idx, idx_to_class


def update_exp1_results(section: str, payload: Dict[str, Any]) -> Path:
    """Cập nhật kết quả của từng cách (1/2/3) vào 1 file JSON duy nhất."""
    RESULTS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    if RESULTS_JSON_PATH.exists():
        data = json.loads(RESULTS_JSON_PATH.read_text(encoding="utf-8"))
    else:
        data = {}
    data[section] = payload
    RESULTS_JSON_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return RESULTS_JSON_PATH


class ImagePathDataset(Dataset):
    """Dataset nạp ảnh chuẩn ImageNet 224x224."""

    def __init__(self, items: List[Tuple[Path, int]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        p, y = self.items[idx]
        with Image.open(p) as im:
            im_224 = im.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        arr = (np.asarray(im_224, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(np.transpose(arr, (2, 0, 1))), y


def collect_items(
    root: Path, class_to_idx: Dict[str, int], max_per_class: int | None = None
) -> List[Tuple[Path, int]]:
    items: List[Tuple[Path, int]] = []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    rng = random.Random(SEED)
    for cls_name, idx in sorted(class_to_idx.items(), key=lambda x: x[1]):
        cls_dir = root / cls_name
        if not cls_dir.is_dir():
            continue
        files = sorted(f for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in exts)
        if max_per_class is not None and len(files) > max_per_class:
            files = rng.sample(files, max_per_class)
        for f in files:
            items.append((f, idx))
    return items


def load_three_datasets(
    class_to_idx: Dict[str, int], v2_max_per_class: int = 80
) -> Dict[str, List[Tuple[Path, int]]]:
    """Nạp đồng nhất 3 bộ dữ liệu: dataset_v2, plantdoc, internet."""
    return {
        "dataset_v2": collect_items(LAB_VALID_DIR, class_to_idx, max_per_class=v2_max_per_class),
        "plantdoc": collect_items(PLANTDOC_TEST_DIR, class_to_idx, max_per_class=None),
        "internet": collect_items(INTERNET_DIR, class_to_idx, max_per_class=None),
    }


def ensure_yolo_crops(
    dataset_key: str,
    items: List[Tuple[Path, int]],
    device: torch.device,
    conf_thres: float = 0.30,
) -> Dict[str, Any]:
    """
    Chạy YOLOv8n cắt phiến lá cho toàn bộ tập ảnh (nới biên 5%, fallback 85% trung tâm),
    cache kết quả tại datav4/exp1_yolo_cache/<dataset_key>/.
    """
    ds_cache = YOLO_CACHE_DIR / dataset_key
    meta_path = ds_cache / "crops_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if len(meta.get("images", [])) == len(items):
            return meta

    from ultralytics import YOLO

    ds_cache.mkdir(parents=True, exist_ok=True)
    crops_dir = ds_cache / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    yolo = YOLO(str(YOLO_PATH))
    yolo_dev: Any = 0 if device.type == "cuda" else "cpu"
    batch_size = 16
    records: List[Dict[str, Any]] = []
    detected_cnt = 0
    total_crops = 0

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        paths = [str(p) for p, _ in batch]
        try:
            results = yolo.predict(paths, conf=conf_thres, verbose=False, device=yolo_dev)
        except Exception:
            results = [yolo.predict(sp, conf=conf_thres, verbose=False, device=yolo_dev)[0] for sp in paths]

        for idx_in_batch, ((img_path, label_idx), res) in enumerate(zip(batch, results)):
            global_idx = start + idx_in_batch
            with Image.open(img_path) as im:
                pil_im = im.convert("RGB")
            w, h = pil_im.size
            boxes = res.boxes if res is not None else None
            leaf_paths: List[str] = []
            norm_boxes: List[List[float]] = []

            if boxes is not None and len(boxes) > 0:
                detected_cnt += 1
                used_fb = False
                for b_idx, box in enumerate(boxes):
                    x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                    bw, bh = x2 - x1, y2 - y1
                    x1p = max(0, min(w - 1, int(x1 - bw * 0.05)))
                    y1p = max(0, min(h - 1, int(y1 - bh * 0.05)))
                    x2p = max(x1p + 15, min(w, int(x2 + bw * 0.05)))
                    y2p = max(y1p + 15, min(h, int(y2 + bh * 0.05)))
                    cp = crops_dir / f"img_{global_idx:05d}_leaf_{b_idx}.jpg"
                    pil_im.crop((x1p, y1p, x2p, y2p)).save(cp, quality=92)
                    leaf_paths.append(str(cp.relative_to(ROOT_DIR)))
                    norm_boxes.append([x1p / w, y1p / h, x2p / w, y2p / h])
            else:
                used_fb = True
                cx1, cy1 = int(w * 0.075), int(h * 0.075)
                cx2, cy2 = max(cx1 + 15, int(w * 0.925)), max(cy1 + 15, int(h * 0.925))
                cp = crops_dir / f"img_{global_idx:05d}_fb.jpg"
                pil_im.crop((cx1, cy1, cx2, cy2)).save(cp, quality=92)
                leaf_paths.append(str(cp.relative_to(ROOT_DIR)))
                norm_boxes.append([0.075, 0.075, 0.925, 0.925])

            total_crops += len(leaf_paths)
            records.append(
                {
                    "img_rel": str(img_path.relative_to(ROOT_DIR)),
                    "label": int(label_idx),
                    "yolo_detected": not used_fb,
                    "norm_boxes": norm_boxes,
                    "crop_rels": leaf_paths,
                }
            )

    meta = {
        "dataset": dataset_key,
        "n_images": len(items),
        "yolo_detected_count": detected_cnt,
        "yolo_detected_pct": round(detected_cnt / max(len(items), 1) * 100.0, 2),
        "total_crops": total_crops,
        "images": records,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def build_raw_backbone(pretrained: bool, device: torch.device) -> nn.Module:
    """Khởi tạo ResNet-18 nguyên bản (bỏ tầng fc để lấy thẳng 512 đặc trưng sau avgpool)."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet18(weights=weights)
    net.fc = nn.Identity()
    return net.to(device).eval()


def extract_features(
    backbone: nn.Module, items: List[Tuple[Path, int]], device: torch.device, batch_size: int = 64
) -> Tuple[np.ndarray, np.ndarray]:
    """Trích xuất vector 512 chiều chuẩn hóa L2 từ 17 tầng Conv (0 epoch train)."""
    ds = ImagePathDataset(items)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))
    feats, labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            feats.append(backbone(xb).cpu().numpy())
            labels.append(yb.numpy())
    X = np.vstack(feats).astype(np.float32)
    y = np.concatenate(labels)
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    return X / norms, y


def extract_yolo_pooled_features(
    backbone: nn.Module, yolo_meta: Dict[str, Any], device: torch.device, batch_size: int = 64
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """
    Trích xuất 512 đặc trưng cho toàn bộ phiến lá cắt từ YOLO, đồng thời tính
    vector đại diện trung bình chuẩn hóa L2 (Mean Pooled) cho từng ảnh gốc.
    Trả về: (X_img_pooled, y_img, X_all_crops, crop_slices)
    """
    crop_items: List[Tuple[Path, int]] = []
    slices: List[Tuple[int, int]] = []
    y_img = []
    cur = 0
    for rec in yolo_meta["images"]:
        lbl = int(rec["label"])
        y_img.append(lbl)
        c_paths = rec["crop_rels"]
        for cp in c_paths:
            crop_items.append((ROOT_DIR / cp, lbl))
        slices.append((cur, cur + len(c_paths)))
        cur += len(c_paths)

    X_crops, _ = extract_features(backbone, crop_items, device, batch_size=batch_size)
    X_pooled = np.zeros((len(slices), X_crops.shape[1]), dtype=np.float32)
    for i, (s, e) in enumerate(slices):
        v = np.mean(X_crops[s:e], axis=0)
        X_pooled[i] = v / (np.linalg.norm(v) + 1e-8)
    return X_pooled, np.array(y_img), X_crops, slices


def compute_cosine_separation(X: np.ndarray, y: np.ndarray, max_samples: int = 1200) -> Dict[str, float]:
    """Đo độ tương đồng Cosine cùng bệnh vs khác bệnh và chỉ số tách cụm Silhouette."""
    rng = np.random.default_rng(SEED)
    if len(X) > max_samples:
        idx = rng.choice(len(X), size=max_samples, replace=False)
        Xs, ys = X[idx], y[idx]
    else:
        Xs, ys = X, y
    sim = Xs @ Xs.T
    eye_mask = ~np.eye(len(Xs), dtype=bool)
    same_mask = (ys[:, None] == ys[None, :]) & eye_mask
    diff_mask = (ys[:, None] != ys[None, :]) & eye_mask
    intra = float(sim[same_mask].mean()) if same_mask.any() else 0.0
    inter = float(sim[diff_mask].mean()) if diff_mask.any() else 0.0
    sil = float(silhouette_score(Xs, ys, metric="cosine")) if len(np.unique(ys)) > 1 else 0.0
    return {
        "intra_class_cosine": round(intra, 4),
        "inter_class_cosine": round(inter, 4),
        "separation_gap": round(intra - inter, 4),
        "silhouette_cosine": round(sil, 4),
    }


def jet_rgb(norm_2d: np.ndarray) -> np.ndarray:
    x = np.clip(norm_2d, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def compute_layer4_activation_map(
    backbone: nn.Module, img_path: Path, device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trả về (rgb_224, heat_norm_224, overlay_224) từ năng lượng L2 tầng layer4."""
    with Image.open(img_path) as im:
        im_224 = im.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    rgb = np.asarray(im_224, dtype=np.float32) / 255.0
    arr = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1)))[None, ...].to(device)

    activations: List[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        activations.append(out.detach().cpu())

    handle = backbone.layer4.register_forward_hook(_hook)
    with torch.no_grad():
        backbone(tensor)
    handle.remove()

    fmap = activations[0][0].numpy()
    energy = np.sqrt(np.mean(fmap ** 2, axis=0))
    e_min, e_max = float(energy.min()), float(energy.max())
    norm_7x7 = (energy - e_min) / (e_max - e_min + 1e-8)

    heat_pil = Image.fromarray((norm_7x7 * 255).astype(np.uint8)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
    heat_norm = np.asarray(heat_pil, dtype=np.float32) / 255.0
    overlay = np.clip(0.55 * rgb + 0.45 * jet_rgb(heat_norm), 0.0, 1.0)
    return rgb, heat_norm, overlay
