#!/usr/bin/env python3
"""
Đánh giá toàn diện mô hình trên tập ảnh Internet độc lập (38 lớp, 14 loại cây).

So sánh trực tiếp:
1. Model 2 (Active Production ONNX INT8): resnet18_long_v2_finetuned_best_int8.onnx
2. Model 2 (PyTorch FP32 Best):          resnet18_long_v2_finetuned_best.pth
3. Model 1 (Lab Baseline PyTorch FP32):  resnet18_long_v2_run_01.pth

Đo lường cả 3 chế độ suy luận chuẩn của dự án:
- Monolithic (Single-Stage / Full Image - giống backend/service.py)
- Two-Stage (YOLOv8n Leaf Detector + Mean Softmax Pooling)
- Two-Stage Any-Hit (cảnh báo bệnh sớm) & False Alarm Rate trên 12 lớp lá khỏe
Cùng bảng phân tích chi tiết theo từng cây (14 loài) và từng lớp bệnh (38 lớp).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torchvision import models
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT_DIR / "datav4" / "internet_test"
DEFAULT_CROP_DIR = ROOT_DIR / "datav4" / "internet_test_yolo_crops"
REPORTS_DIR = ROOT_DIR / "notebooks" / "eda_reports"
CLASS_INDICES_PATH = ROOT_DIR / "models" / "class_indices.json"
YOLO_PATH = ROOT_DIR / "models" / "yolo" / "yolov8n_leaf.pt"

IMAGE_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_pil(img: Image.Image) -> np.ndarray:
    resized = img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    arr = (np.asarray(resized, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))


def softmax_2d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def run_yolo_leaf_extraction(
    image_paths: List[Path],
    crop_dir: Path,
    yolo_path: Path,
    conf_thres: float = 0.30,
) -> List[Dict[str, Any]]:
    """Chạy YOLOv8n để cắt phiến lá (nới biên 5%, fallback 85% trung tâm nếu không thấy lá)."""
    if crop_dir.exists():
        import shutil
        shutil.rmtree(crop_dir)
    crop_dir.mkdir(parents=True, exist_ok=True)

    device_arg: Any = 0 if torch.cuda.is_available() else "cpu"
    yolo = YOLO(str(yolo_path))
    records: List[Dict[str, Any]] = []
    batch_size = 16

    for start in range(0, len(image_paths), batch_size):
        batch = image_paths[start : start + batch_size]
        try:
            results = yolo.predict([str(p) for p in batch], conf=conf_thres, verbose=False, device=device_arg)
        except Exception:
            results = []
            for p in batch:
                try:
                    results.append(yolo.predict(str(p), conf=conf_thres, verbose=False, device=device_arg)[0])
                except Exception:
                    results.append(None)

        for img_path, res in zip(batch, results):
            gt_class = img_path.parent.name
            dst_dir = crop_dir / gt_class
            dst_dir.mkdir(parents=True, exist_ok=True)
            with Image.open(img_path) as im:
                pil_img = im.convert("RGB")
            w, h = pil_img.size
            boxes = res.boxes if res is not None else None

            leaf_paths: List[Path] = []
            confs: List[float] = []
            used_fallback = False

            if boxes is not None and len(boxes) > 0:
                for b_idx, box in enumerate(boxes):
                    x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                    cval = float(box.conf[0])
                    bw, bh = x2 - x1, y2 - y1
                    x1p = max(0, min(w - 1, int(x1 - bw * 0.05)))
                    y1p = max(0, min(h - 1, int(y1 - bh * 0.05)))
                    x2p = max(x1p + 15, min(w, int(x2 + bw * 0.05)))
                    y2p = max(y1p + 15, min(h, int(y2 + bh * 0.05)))
                    crop_im = pil_img.crop((x1p, y1p, x2p, y2p))
                    cp = dst_dir / f"{img_path.stem}__leaf_{b_idx}.jpg"
                    crop_im.save(cp, quality=92)
                    leaf_paths.append(cp)
                    confs.append(cval)
            else:
                used_fallback = True
                cx1, cy1 = int(w * 0.075), int(h * 0.075)
                cx2, cy2 = max(cx1 + 15, int(w * 0.925)), max(cy1 + 15, int(h * 0.925))
                crop_im = pil_img.crop((cx1, cy1, cx2, cy2))
                cp = dst_dir / f"{img_path.stem}__leaf_fb.jpg"
                crop_im.save(cp, quality=92)
                leaf_paths.append(cp)
                confs.append(0.0)

            records.append(
                {
                    "img_path": img_path,
                    "gt_class": gt_class,
                    "yolo_detected": not used_fallback,
                    "num_leaves": len(leaf_paths),
                    "max_yolo_conf": round(max(confs), 4),
                    "leaf_paths": leaf_paths,
                }
            )
    return records


def infer_onnx_probs(onnx_path: Path, paths: List[Path], batch_size: int = 32) -> Tuple[np.ndarray, float]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    all_probs: List[np.ndarray] = []
    t0 = time.perf_counter()
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start : start + batch_size]
        arrs = []
        for p in batch_paths:
            with Image.open(p) as im:
                arrs.append(preprocess_pil(im))
        batch_np = np.stack(arrs, axis=0)
        logits = sess.run([out_name], {inp_name: batch_np})[0]
        all_probs.append(softmax_2d(np.asarray(logits, dtype=np.float32)))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return np.vstack(all_probs), elapsed_ms / max(len(paths), 1)


def infer_pytorch_probs(
    pth_path: Path, paths: List[Path], num_classes: int, batch_size: int = 64
) -> Tuple[np.ndarray, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    ckpt = torch.load(pth_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state_dict)
    model.to(device).eval()

    all_probs: List[np.ndarray] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            arrs = []
            for p in batch_paths:
                with Image.open(p) as im:
                    arrs.append(preprocess_pil(im))
            tensor = torch.from_numpy(np.stack(arrs, axis=0)).to(device)
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return np.vstack(all_probs), elapsed_ms / max(len(paths), 1)


def compute_metrics(
    records: List[Dict[str, Any]],
    probs_raw: np.ndarray,
    probs_crops: np.ndarray,
    crop_slices: List[Tuple[int, int]],
    class_to_idx: Dict[str, int],
    idx_to_class: Dict[int, str],
    subset_mask: np.ndarray | None = None,
) -> Dict[str, Any]:
    y_true = np.array([class_to_idx[r["gt_class"]] for r in records])
    is_healthy_arr = np.array([r["gt_class"].endswith("___healthy") for r in records])

    # 1. Monolithic (Single-stage)
    mono_top1 = np.argmax(probs_raw, axis=1)
    mono_top3_hits = np.array(
        [y_true[i] in np.argsort(probs_raw[i])[::-1][:3] for i in range(len(records))]
    )

    # 2. Two-stage Mean Softmax Pooling & Any-Hit
    mean_probs = np.zeros_like(probs_raw)
    anyhit_top1 = np.zeros(len(records), dtype=bool)
    anyhit_top3 = np.zeros(len(records), dtype=bool)
    healthy_false_alarm = np.zeros(len(records), dtype=bool)

    for i, (s, e) in enumerate(crop_slices):
        c_probs = probs_crops[s:e]
        mean_probs[i] = np.mean(c_probs, axis=0)
        leaf_top1s = np.argmax(c_probs, axis=1)
        anyhit_top1[i] = y_true[i] in leaf_top1s
        anyhit_top3[i] = any(
            y_true[i] in np.argsort(c_probs[k])[::-1][:3] for k in range(len(c_probs))
        )
        if is_healthy_arr[i]:
            healthy_false_alarm[i] = any(
                not idx_to_class[int(pred_idx)].endswith("___healthy") for pred_idx in leaf_top1s
            )

    two_top1 = np.argmax(mean_probs, axis=1)
    two_top3_hits = np.array(
        [y_true[i] in np.argsort(mean_probs[i])[::-1][:3] for i in range(len(records))]
    )

    mask = np.ones(len(records), dtype=bool) if subset_mask is None else subset_mask
    yt = y_true[mask]
    m1 = mono_top1[mask]
    t1 = two_top1[mask]
    diseased_mask = mask & (~is_healthy_arr)
    healthy_mask = mask & is_healthy_arr

    return {
        "n_images": int(mask.sum()),
        "mono_top1_acc": round(float(accuracy_score(yt, m1)) * 100, 2),
        "mono_top3_acc": round(float(np.mean(mono_top3_hits[mask])) * 100, 2),
        "mono_macro_f1": round(float(f1_score(yt, m1, average="macro", zero_division=0)) * 100, 2),
        "two_stage_mean_top1_acc": round(float(accuracy_score(yt, t1)) * 100, 2),
        "two_stage_mean_top3_acc": round(float(np.mean(two_top3_hits[mask])) * 100, 2),
        "two_stage_mean_macro_f1": round(float(f1_score(yt, t1, average="macro", zero_division=0)) * 100, 2),
        "anyhit_diseased_top1": round(float(np.mean(anyhit_top1[diseased_mask])) * 100, 2) if diseased_mask.any() else 0.0,
        "anyhit_diseased_top3": round(float(np.mean(anyhit_top3[diseased_mask])) * 100, 2) if diseased_mask.any() else 0.0,
        "healthy_false_alarm_rate": round(float(np.mean(healthy_false_alarm[healthy_mask])) * 100, 2) if healthy_mask.any() else 0.0,
        "mono_preds": mono_top1,
        "two_preds": two_top1,
        "mean_probs": mean_probs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PlantGuard models on internet test images.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--crop-dir", type=Path, default=DEFAULT_CROP_DIR)
    args = parser.parse_args()

    with open(CLASS_INDICES_PATH, encoding="utf-8") as f:
        mapping = json.load(f)
    class_to_idx: Dict[str, int] = mapping["class_to_idx"]
    idx_to_class: Dict[int, str] = {int(k): v for k, v in mapping["idx_to_class"].items()}
    num_classes = len(class_to_idx)

    image_paths = sorted(
        p
        for cls_dir in args.data_dir.iterdir()
        if cls_dir.is_dir() and cls_dir.name in class_to_idx
        for p in cls_dir.glob("*.jpg")
    )
    print(f"[INFO] Tìm thấy {len(image_paths):,} ảnh Internet hợp lệ thuộc {len({p.parent.name for p in image_paths})} lớp.")
    if not image_paths:
        raise SystemExit("Không có ảnh để kiểm thử.")

    print("[1/4] Đang chạy YOLOv8n Leaf Detector trên ảnh Internet...")
    t0 = time.time()
    records = run_yolo_leaf_extraction(image_paths, args.crop_dir, YOLO_PATH, conf_thres=0.30)
    yolo_detected_mask = np.array([r["yolo_detected"] for r in records])
    crop_paths: List[Path] = []
    crop_slices: List[Tuple[int, int]] = []
    cur = 0
    for r in records:
        crop_paths.extend(r["leaf_paths"])
        crop_slices.append((cur, cur + len(r["leaf_paths"])))
        cur += len(r["leaf_paths"])
    print(
        f"      YOLO hoàn tất trong {time.time() - t0:.1f}s | Phát hiện lá trực tiếp: "
        f"{yolo_detected_mask.sum()}/{len(records)} ({yolo_detected_mask.mean() * 100:.1f}%) | "
        f"Tổng phiến lá cắt: {len(crop_paths):,}"
    )

    models_to_eval = [
        ("m2_onnx_int8", "Model 2: ResNet-18 v2 Finetuned (ONNX INT8 - Production)", "onnx", ROOT_DIR / "models" / "resnet18_long_v2_finetuned_best_int8.onnx"),
        ("m2_pth_fp32", "Model 2: ResNet-18 v2 Finetuned (PyTorch FP32 Best)", "pytorch", ROOT_DIR / "models" / "resnet18_long_v2_finetuned_best.pth"),
        ("m1_pth_lab", "Model 1: ResNet-18 v2 Lab Baseline (PyTorch FP32)", "pytorch", ROOT_DIR / "models" / "resnet18_long_v2_run_01.pth"),
    ]

    summary_rows: List[Dict[str, Any]] = []
    detailed_outputs: Dict[str, Dict[str, Any]] = {}

    for step_idx, (m_key, m_label, m_type, m_path) in enumerate(models_to_eval, 2):
        print(f"[{step_idx}/4] Đang suy luận {m_label}...")
        if m_type == "onnx":
            probs_raw, ms_raw = infer_onnx_probs(m_path, [r["img_path"] for r in records])
            probs_crops, ms_crop = infer_onnx_probs(m_path, crop_paths)
        else:
            probs_raw, ms_raw = infer_pytorch_probs(m_path, [r["img_path"] for r in records], num_classes)
            probs_crops, ms_crop = infer_pytorch_probs(m_path, crop_paths, num_classes)

        metrics_all = compute_metrics(records, probs_raw, probs_crops, crop_slices, class_to_idx, idx_to_class)
        metrics_yolo = compute_metrics(
            records, probs_raw, probs_crops, crop_slices, class_to_idx, idx_to_class, subset_mask=yolo_detected_mask
        )

        detailed_outputs[m_key] = {
            "label": m_label,
            "ms_per_image": round(ms_raw, 2),
            "ms_per_crop": round(ms_crop, 2),
            "all": {k: v for k, v in metrics_all.items() if k not in ("mono_preds", "two_preds", "mean_probs")},
            "yolo_confirmed": {k: v for k, v in metrics_yolo.items() if k not in ("mono_preds", "two_preds", "mean_probs")},
            "probs_raw": probs_raw,
            "metrics_all_raw": metrics_all,
        }
        summary_rows.append(
            {
                "model": m_label,
                "ms_per_img": round(ms_raw, 2),
                **detailed_outputs[m_key]["all"],
                "yolo_subset_mono_top1": detailed_outputs[m_key]["yolo_confirmed"]["mono_top1_acc"],
                "yolo_subset_two_stage_top1": detailed_outputs[m_key]["yolo_confirmed"]["two_stage_mean_top1_acc"],
            }
        )

    # Phân tích chi tiết từng lớp & từng cây cho Model 2 ONNX INT8 (Production) và Model 2 PyTorch
    prod = detailed_outputs["m2_onnx_int8"]["metrics_all_raw"]
    prod_probs_raw = detailed_outputs["m2_onnx_int8"]["probs_raw"]
    m1_res = detailed_outputs["m1_pth_lab"]["metrics_all_raw"]

    per_class_stats: List[Dict[str, Any]] = []
    per_crop_buckets: Dict[str, List[int]] = defaultdict(list)
    per_crop_mono_ok: Dict[str, int] = Counter()
    per_crop_two_ok: Dict[str, int] = Counter()
    per_crop_m1_ok: Dict[str, int] = Counter()
    confusion_pairs: Counter[Tuple[str, str]] = Counter()
    prediction_rows: List[Dict[str, Any]] = []

    y_true_all = np.array([class_to_idx[r["gt_class"]] for r in records])

    for i, r in enumerate(records):
        gt_cls = r["gt_class"]
        crop_name = gt_cls.split("___")[0]
        gt_idx = class_to_idx[gt_cls]

        mono_pred_idx = int(prod["mono_preds"][i])
        two_pred_idx = int(prod["two_preds"][i])
        m1_two_idx = int(m1_res["two_preds"][i])

        mono_pred_cls = idx_to_class[mono_pred_idx]
        two_pred_cls = idx_to_class[two_pred_idx]

        per_crop_buckets[crop_name].append(i)
        if mono_pred_idx == gt_idx:
            per_crop_mono_ok[crop_name] += 1
        if two_pred_idx == gt_idx:
            per_crop_two_ok[crop_name] += 1
        else:
            confusion_pairs[(gt_cls, two_pred_cls)] += 1
        if m1_two_idx == gt_idx:
            per_crop_m1_ok[crop_name] += 1

        prediction_rows.append(
            {
                "rel_path": str(r["img_path"].relative_to(ROOT_DIR)),
                "crop": crop_name,
                "gt_class": gt_cls,
                "yolo_detected": r["yolo_detected"],
                "num_leaves": r["num_leaves"],
                "mono_pred": mono_pred_cls,
                "mono_conf": round(float(prod_probs_raw[i, mono_pred_idx]), 4),
                "mono_correct": mono_pred_idx == gt_idx,
                "two_stage_pred": two_pred_cls,
                "two_stage_conf": round(float(prod["mean_probs"][i, two_pred_idx]), 4),
                "two_stage_correct": two_pred_idx == gt_idx,
                "two_stage_top3_hit": gt_idx in np.argsort(prod["mean_probs"][i])[::-1][:3],
            }
        )

    for cls_name, cls_idx in class_to_idx.items():
        idxs = [i for i, r in enumerate(records) if r["gt_class"] == cls_name]
        if not idxs:
            continue
        n_cls = len(idxs)
        mono_ok = sum(1 for i in idxs if int(prod["mono_preds"][i]) == cls_idx)
        two_ok = sum(1 for i in idxs if int(prod["two_preds"][i]) == cls_idx)
        two_top3_ok = sum(
            1 for i in idxs if cls_idx in np.argsort(prod["mean_probs"][i])[::-1][:3]
        )
        m1_ok = sum(1 for i in idxs if int(m1_res["two_preds"][i]) == cls_idx)
        yolo_ok = sum(1 for i in idxs if records[i]["yolo_detected"])
        per_class_stats.append(
            {
                "class_name": cls_name,
                "crop": cls_name.split("___")[0],
                "condition": cls_name.split("___")[1],
                "n_images": n_cls,
                "yolo_detected_pct": round(yolo_ok / n_cls * 100, 1),
                "m2_mono_top1_pct": round(mono_ok / n_cls * 100, 1),
                "m2_two_stage_top1_pct": round(two_ok / n_cls * 100, 1),
                "m2_two_stage_top3_pct": round(two_top3_ok / n_cls * 100, 1),
                "m1_two_stage_top1_pct": round(m1_ok / n_cls * 100, 1),
            }
        )

    per_crop_stats: List[Dict[str, Any]] = []
    for crop_name, idxs in sorted(per_crop_buckets.items()):
        n_c = len(idxs)
        per_crop_stats.append(
            {
                "crop": crop_name,
                "n_classes": len({records[i]["gt_class"] for i in idxs}),
                "n_images": n_c,
                "m2_mono_top1_pct": round(per_crop_mono_ok[crop_name] / n_c * 100, 1),
                "m2_two_stage_top1_pct": round(per_crop_two_ok[crop_name] / n_c * 100, 1),
                "m1_two_stage_top1_pct": round(per_crop_m1_ok[crop_name] / n_c * 100, 1),
            }
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_json = {
        "total_images": len(records),
        "total_classes": len(per_class_stats),
        "yolo_detected_count": int(yolo_detected_mask.sum()),
        "yolo_detected_pct": round(float(yolo_detected_mask.mean()) * 100, 2),
        "total_yolo_crops": len(crop_paths),
        "leaderboard": summary_rows,
        "top_confusions_two_stage_m2": [
            {"gt": gt, "pred": pred, "count": cnt} for (gt, pred), cnt in confusion_pairs.most_common(15)
        ],
    }
    (REPORTS_DIR / "internet_eval_summary.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for fname, rows in (
        ("internet_eval_per_class.csv", per_class_stats),
        ("internet_eval_per_crop.csv", per_crop_stats),
        ("internet_eval_predictions.csv", prediction_rows),
    ):
        if rows:
            with open(REPORTS_DIR / fname, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

    print("\n================ KẾT QUẢ KIỂM THỬ ẢNH INTERNET ĐỘC LẬP ================")
    for row in summary_rows:
        print(
            f"\n▶ {row['model']} ({row['ms_per_img']} ms/img)\n"
            f"   • Toàn bộ ({row['n_images']} ảnh): Mono Top-1={row['mono_top1_acc']}% (Top-3={row['mono_top3_acc']}%, F1={row['mono_macro_f1']}%) | "
            f"Two-Stage Mean Top-1={row['two_stage_mean_top1_acc']}% (Top-3={row['two_stage_mean_top3_acc']}%, F1={row['two_stage_mean_macro_f1']}%)\n"
            f"   • Any-Hit Bệnh: Top-1={row['anyhit_diseased_top1']}% / Top-3={row['anyhit_diseased_top3']}% | "
            f"Báo động giả trên lá khỏe: {row['healthy_false_alarm_rate']}%\n"
            f"   • Tập ảnh YOLO xác nhận có lá ({yolo_detected_mask.sum()} ảnh): "
            f"Mono Top-1={row['yolo_subset_mono_top1']}% | Two-Stage Top-1={row['yolo_subset_two_stage_top1']}%"
        )

    print("\n--- TỔNG HỢP THEO TỪNG LOẠI CÂY (14 LOÀI) [Model 2 ONNX INT8 vs Model 1] ---")
    for c in per_crop_stats:
        print(
            f"  {c['crop']:22s} ({c['n_classes']:2d} lớp, {c['n_images']:3d} ảnh) -> "
            f"M2 Mono: {c['m2_mono_top1_pct']:5.1f}% | M2 Two-Stage: {c['m2_two_stage_top1_pct']:5.1f}% | "
            f"M1 Lab: {c['m1_two_stage_top1_pct']:5.1f}%"
        )


if __name__ == "__main__":
    main()
