#!/usr/bin/env python3
"""
Tải bộ kiểm thử thực địa PlantDoc (`Project-AgML/plant_doc_classification` trên HuggingFace),
lọc trùng 100% MD5 với dữ liệu huấn luyện (`PlantWild` + `PlantSeg`),
và đánh giá công bằng cả 4 kiến trúc TN4 (`EfficientNet-B0`, `ResNet-18`, `ResNet-50`, `ConvNeXt-Tiny`) trên GPU!
"""

from __future__ import annotations

import gc
import hashlib
import io
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from outdoor_engine import DualHeadLeafNet, IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

MAPPING_PATH = REPO_ROOT / "data" / "clean_outdoor" / "class_mapping_36.json"
PLANTDOC_DIR = REPO_ROOT / "data" / "plantdoc_test"
PARQUET_DIR = PLANTDOC_DIR / "_parquet"
IMG_DIR = PLANTDOC_DIR / "images"
YOLO_PATH = REPO_ROOT / "models" / "yolo" / "yolov8n_leaf.pt"
OUT_JSON = REPO_ROOT / "notebooks" / "eda_reports" / "plantdoc_cross_domain_results.json"

PARQUET_URLS = [
    "https://huggingface.co/datasets/Project-AgML/plant_doc_classification/resolve/main/data/train-00000-of-00002.parquet",
    "https://huggingface.co/datasets/Project-AgML/plant_doc_classification/resolve/main/data/train-00001-of-00002.parquet",
]

# Ánh xạ 27/28 lớp PlantDoc -> 36 lớp chuẩn (bỏ nhãn 25 'two spotted spider mites' chỉ có 2 ảnh không thuộc 36 lớp)
PLANTDOC_TO_36: Dict[int, str] = {
    0: "Apple___Apple_scab",
    1: "Apple___healthy",
    2: "Apple___Cedar_apple_rust",
    3: "Pepper,_bell___healthy",
    4: "Pepper,_bell___Bacterial_spot",
    5: "Blueberry___healthy",
    6: "Cherry_(including_sour)___healthy",
    7: "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    8: "Corn_(maize)___Northern_Leaf_Blight",
    9: "Corn_(maize)___Common_rust_",
    10: "Peach___healthy",
    11: "Potato___Early_blight",
    12: "Potato___Late_blight",
    13: "Raspberry___healthy",
    14: "Soybean___healthy",
    15: "Squash___Powdery_mildew",
    16: "Strawberry___healthy",
    17: "Tomato___Early_blight",
    18: "Tomato___Septoria_leaf_spot",
    19: "Tomato___healthy",
    20: "Tomato___Bacterial_spot",
    21: "Tomato___Late_blight",
    22: "Tomato___Tomato_mosaic_virus",
    23: "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    24: "Tomato___Leaf_Mold",
    26: "Grape___healthy",
    27: "Grape___Black_rot",
}

MODELS_4 = [
    ("efficientnet_b0", "EfficientNet-B0", REPO_ROOT / "models" / "tn4_efficientnet_b0_stage2_36c_best.pth"),
    ("resnet18", "ResNet-18", REPO_ROOT / "models" / "tn4_resnet18_stage2_36c_best.pth"),
    ("resnet50", "ResNet-50", REPO_ROOT / "models" / "tn4_resnet50_stage2_36c_best.pth"),
    ("convnext_tiny", "ConvNeXt-Tiny", REPO_ROOT / "models" / "tn4_convnext_tiny_stage2_36c_best.pth"),
]

MEAN_T = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
STD_T = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)


def md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def collect_train_md5s() -> Set[str]:
    hashes: Set[str] = set()
    for folder in [REPO_ROOT / "data" / "plantwild_v1", REPO_ROOT / "data" / "plantseg_raw"]:
        if not folder.exists():
            continue
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                try:
                    hashes.add(md5_bytes(p.read_bytes()))
                except OSError:
                    pass
    return hashes


def download_and_extract_plantdoc(train_md5s: Set[str]) -> Tuple[List[Tuple[Path, str]], Dict[str, int]]:
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    meta_file = PLANTDOC_DIR / "plantdoc_clean_manifest.json"
    if meta_file.exists():
        with open(meta_file, encoding="utf-8") as f:
            saved = json.load(f)
        samples = [(PLANTDOC_DIR / r["rel"], r["cls"]) for r in saved["samples"]]
        return samples, saved["stats"]

    pq_paths = []
    for i, url in enumerate(PARQUET_URLS):
        dst = PARQUET_DIR / f"part_{i}.parquet"
        if not dst.exists():
            print(f"[DOWNLOAD] {url} -> {dst.name}")
            urllib.request.urlretrieve(url, dst)
        pq_paths.append(dst)

    total_rows = 0
    skipped_unmapped = 0
    skipped_md5_leak = 0
    skipped_self_dup = 0
    seen_md5: Set[str] = set()
    samples: List[Tuple[Path, str]] = []
    manifest_rows = []

    idx_counter = 0
    for pq in pq_paths:
        df = pd.read_parquet(pq)
        for _, row in df.iterrows():
            total_rows += 1
            lbl_id = int(row["label"])
            if lbl_id not in PLANTDOC_TO_36:
                skipped_unmapped += 1
                continue
            cls_36 = PLANTDOC_TO_36[lbl_id]
            img_obj = row["image"]
            raw_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
            h = md5_bytes(raw_bytes)
            if h in train_md5s:
                skipped_md5_leak += 1
                continue
            if h in seen_md5:
                skipped_self_dup += 1
                continue
            seen_md5.add(h)

            # Validate & save RGB JPEG
            try:
                im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            except Exception:
                continue

            cls_dir = IMG_DIR / cls_36
            cls_dir.mkdir(parents=True, exist_ok=True)
            out_path = cls_dir / f"pd_{idx_counter:05d}.jpg"
            im.save(out_path, format="JPEG", quality=95)
            idx_counter += 1
            rel = str(out_path.relative_to(PLANTDOC_DIR))
            samples.append((out_path, cls_36))
            manifest_rows.append({"rel": rel, "cls": cls_36})

    stats = {
        "total_raw_plantdoc": total_rows,
        "skipped_unmapped_class": skipped_unmapped,
        "skipped_md5_train_leak": skipped_md5_leak,
        "skipped_internal_dup": skipped_self_dup,
        "final_zero_leak_images": len(samples),
    }
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump({"stats": stats, "samples": manifest_rows}, f, indent=2)
    return samples, stats


def sharpness(rgb: np.ndarray) -> float:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA)
    return float(max(1.0, cv2.Laplacian(g, cv2.CV_64F).var()))


def to_tensor_224(rgb: np.ndarray) -> np.ndarray:
    r = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    return np.transpose(r, (2, 0, 1))  # uint8 (3, 224, 224) to save RAM!


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    with open(MAPPING_PATH, encoding="utf-8") as f:
        mapping = json.load(f)
    class_to_idx: Dict[str, int] = mapping["class_to_idx"]
    idx_to_class: Dict[int, str] = {int(k): v for k, v in mapping["idx_to_class"].items()}
    num_classes = mapping["num_classes"]
    class_to_crop = {i: idx_to_class[i].split("___")[0] for i in range(num_classes)}

    print("Computing MD5 hashes of training sources (PlantWild + PlantSeg) for Zero-Leakage filter...")
    train_md5s = collect_train_md5s()
    print(f"  Indexed {len(train_md5s):,} unique training MD5 hashes.")

    samples, stats = download_and_extract_plantdoc(train_md5s)
    print(f"PlantDoc Zero-Leakage stats: {json.dumps(stats, indent=2)}")

    # Step 1: Run YOLO once (BATCH=16, stream=True) and cache uint8 224x224 crops in RAM (very lightweight!)
    print("\nRunning YOLOv8n-Leaf once on PlantDoc...")
    yolo = YOLO(str(YOLO_PATH))
    global_u8: List[np.ndarray] = []
    crop_u8: List[np.ndarray] = []
    crop_slices: List[Tuple[int, int]] = []
    crop_weights: List[np.ndarray] = []
    true_labels: List[int] = []

    BATCH = 16
    for start in range(0, len(samples), BATCH):
        chunk = samples[start : start + BATCH]
        paths = [str(p) for p, _ in chunk]
        results = yolo.predict(paths, conf=0.25, iou=0.5, imgsz=640, verbose=False, stream=True)
        for (_, cls_36), res in zip(chunk, results):
            bgr = res.orig_img
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            H, W = rgb.shape[:2]
            true_labels.append(class_to_idx[cls_36])
            global_u8.append(to_tensor_224(rgb))

            c_start = len(crop_u8)
            w_list = []
            if res.boxes is not None and len(res.boxes) > 0:
                for box in res.boxes.xyxy.cpu().numpy():
                    x1, y1, x2, y2 = [int(round(v)) for v in box]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(W, x2), min(H, y2)
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 128 or bh < 128:
                        continue
                    c_rgb = rgb[y1:y2, x1:x2]
                    area = float(bw * bh) / float(W * H)
                    w_list.append(area * math.log1p(sharpness(c_rgb)))
                    crop_u8.append(to_tensor_224(c_rgb))
            c_end = len(crop_u8)
            crop_slices.append((c_start, c_end))
            crop_weights.append(np.array(w_list, dtype=np.float32))
        del results
        if (start // BATCH) % 20 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    del yolo
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    N = len(true_labels)
    print(f"YOLO done in {time.time() - t0:.1f}s | {N} images -> {len(crop_u8)} clean leaf crops (>=128px).\n")

    global_arr = np.stack(global_u8, axis=0)
    crop_arr = np.stack(crop_u8, axis=0) if crop_u8 else np.zeros((0, 3, 224, 224), dtype=np.uint8)
    del global_u8, crop_u8
    gc.collect()

    @torch.no_grad()
    def infer_array(model: torch.nn.Module, arr_u8: np.ndarray, bs: int = 64) -> np.ndarray:
        if len(arr_u8) == 0:
            return np.zeros((0, num_classes), dtype=np.float32)
        out_list = []
        mean_d = MEAN_T.to(device)
        std_d = STD_T.to(device)
        for s in range(0, len(arr_u8), bs):
            x = torch.from_numpy(arr_u8[s : s + bs]).to(device, dtype=torch.float32) / 255.0
            x = (x - mean_d) / std_d
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits_cls, _, _ = model(x)
                probs = F.softmax(logits_cls.float(), dim=1)
            out_list.append(probs.cpu().numpy())
        return np.concatenate(out_list, axis=0)

    def score_probs(probs: np.ndarray) -> Dict[str, float]:
        top1 = top3 = kc = 0
        for i, lbl in enumerate(true_labels):
            p = probs[i]
            if int(np.argmax(p)) == lbl:
                top1 += 1
            if lbl in np.argsort(p)[-3:]:
                top3 += 1
            tc = class_to_crop[lbl]
            mask = np.array([class_to_crop[c] == tc for c in range(num_classes)], dtype=np.float32)
            if int(np.argmax(p * mask)) == lbl:
                kc += 1
        return {
            "top1_acc": round(100.0 * top1 / N, 2),
            "top3_acc": round(100.0 * top3 / N, 2),
            "known_crop_acc": round(100.0 * kc / N, 2),
        }

    all_results: Dict[str, Dict] = {"stats": stats, "models": {}}
    ens_yolo_probs = np.zeros((N, num_classes), dtype=np.float32)

    print(f"{'Model':<18} | {'Before YOLO':>11} | {'YOLO + W-Vote':>13} | {'Gain':>7} | {'Top-3':>7} | {'Known-Crop':>10}")
    print("-" * 82)

    for arch, disp, ckpt_path in MODELS_4:
        model = DualHeadLeafNet(arch=arch, num_classes=num_classes, num_crops=14, pretrained=False)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state)
        model.to(device).eval()

        p_global = infer_array(model, global_arr, bs=64)
        p_crops = infer_array(model, crop_arr, bs=64)

        p_yolo = np.zeros((N, num_classes), dtype=np.float32)
        for i in range(N):
            cs, ce = crop_slices[i]
            if ce > cs:
                w = crop_weights[i]
                wn = w / (w.sum() + 1e-8)
                p_yolo[i] = (p_crops[cs:ce] * wn[:, None]).sum(axis=0)
            else:
                p_yolo[i] = p_global[i]

        s_before = score_probs(p_global)
        s_after = score_probs(p_yolo)
        gain = round(s_after["top1_acc"] - s_before["top1_acc"], 2)
        print(
            f"{disp:<18} | {s_before['top1_acc']:10.2f}% | {s_after['top1_acc']:12.2f}% | "
            f"{gain:+6.2f}% | {s_after['top3_acc']:6.2f}% | {s_after['known_crop_acc']:9.2f}%"
        )

        all_results["models"][arch] = {
            "display_name": disp,
            "before_yolo": s_before,
            "after_yolo_weighted": s_after,
            "gain_top1": gain,
        }
        ens_yolo_probs += p_yolo / len(MODELS_4)

        del model, state, p_global, p_crops, p_yolo
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    s_ens = score_probs(ens_yolo_probs)
    print("-" * 82)
    print(
        f"{'4-Model Ensemble':<18} | {'—':>11} | {s_ens['top1_acc']:12.2f}% | "
        f"{'—':>7} | {s_ens['top3_acc']:6.2f}% | {s_ens['known_crop_acc']:9.2f}%"
    )
    all_results["ensemble_4models"] = s_ens

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full results -> {OUT_JSON} (total time: {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
