#!/usr/bin/env python3
"""
PlantGuard Simple Web Demo — FastAPI Backend (ONNX INT8 + YOLOv8n + XAI CAM + Weighted Voting)
Chạy trực quan toàn bộ quy trình:
1. Ảnh gốc -> YOLO tách đơn lá
2. Từng đơn lá -> Chạy ONNX INT8 + XAI Grad-CAM tô đốm bệnh + Kết luận riêng
3. Biểu quyết trọng số (Diện tích x log(1 + Độ nét)) -> Kết luận cuối cùng
"""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from PIL import Image
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT_DIR / "backend" / "static"
MAPPING_PATH = ROOT_DIR / "data" / "clean_outdoor" / "class_mapping_36.json"
YOLO_PATH = ROOT_DIR / "models" / "yolo" / "yolov8n_leaf.pt"
PROD_ONNX_PATH = ROOT_DIR / "models" / "production_best.onnx"
PROD_CAM_W_PATH = ROOT_DIR / "models" / "production_cam_weights.npy"
PROD_META_PATH = ROOT_DIR / "models" / "production_meta.json"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

app = FastAPI(title="Plant Disease XAI Simple Demo", version="1.0.0")

_STATE: Dict[str, Any] = {}


def _to_b64_jpeg(rgb_arr: np.ndarray, quality: int = 90) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_arr).save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _preprocess_224(rgb_arr: np.ndarray) -> np.ndarray:
    resized = cv2.resize(rgb_arr, (224, 224), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    norm = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return norm[None, ...]


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def _sharpness(rgb_arr: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
    return float(max(1.0, cv2.Laplacian(gray, cv2.CV_64F).var()))


def _render_xai_overlay(rgb_crop: np.ndarray, feat_map_7x7: np.ndarray, cam_w: np.ndarray, pred_idx: int) -> np.ndarray:
    # feat_map_7x7: (C, 7, 7), cam_w: (36, C)
    w = cam_w[pred_idx][:, None, None]
    cam = np.maximum(0.0, np.sum(feat_map_7x7 * w, axis=0))
    c_max = float(cam.max())
    if c_max > 1e-6:
        cam = cam / c_max
    h, w_img = rgb_crop.shape[:2]
    heat = cv2.resize(cam.astype(np.float32), (w_img, h), interpolation=cv2.INTER_CUBIC)
    heat = np.clip(heat, 0.0, 1.0)
    cmap = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    cmap_rgb = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)
    # Chỉ tô nổi bật vùng có cường độ > 0.25 để nhìn rõ đốm bệnh trên nền lá thật
    alpha = np.where(heat > 0.25, 0.48 * heat, 0.0)[..., None]
    out = rgb_crop.astype(np.float32) * (1.0 - alpha) + cmap_rgb.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def _load_resources() -> None:
    if _STATE.get("loaded"):
        return
    with open(MAPPING_PATH, encoding="utf-8") as f:
        mapping = json.load(f)
    meta = {}
    if PROD_META_PATH.exists():
        with open(PROD_META_PATH, encoding="utf-8") as f:
            meta = json.load(f)
    _STATE["mapping"] = mapping
    _STATE["meta"] = meta
    _STATE["yolo"] = YOLO(str(YOLO_PATH))
    _STATE["sess"] = ort.InferenceSession(str(PROD_ONNX_PATH), providers=["CPUExecutionProvider"])
    _STATE["in_name"] = _STATE["sess"].get_inputs()[0].name
    _STATE["cam_w"] = np.load(PROD_CAM_W_PATH)
    _STATE["loaded"] = True


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"), media_type="text/html")


@app.get("/api/info")
def get_info():
    _load_resources()
    mapping = _STATE["mapping"]
    crops = [mapping["idx_to_crop"][str(i)] for i in range(mapping["num_crops"])]
    return JSONResponse({
        "model_meta": _STATE["meta"],
        "crops": crops,
        "num_classes": mapping["num_classes"],
    })


class DiagnoseRequest(BaseModel):
    image_b64: str
    selected_crop: Optional[str] = "auto"


@app.post("/api/diagnose")
async def diagnose(req: DiagnoseRequest):
    _load_resources()
    t0 = time.perf_counter()
    selected_crop = req.selected_crop or "auto"
    b64_str = req.image_b64.split(",")[-1]
    try:
        raw_bytes = base64.b64decode(b64_str)
        img_pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Không đọc được file ảnh hợp lệ.")

    rgb = np.array(img_pil)
    h_img, w_img = rgb.shape[:2]

    # 1. Tầng 1: YOLO phát hiện & tách đơn lá
    yolo = _STATE["yolo"]
    res = yolo.predict(rgb, conf=0.30, imgsz=640, verbose=False)[0]
    boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
    confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.zeros((0,))

    orig_annotated = rgb.copy()
    leaf_items = []
    used_fallback = False

    if len(boxes) > 0:
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        order = np.argsort(-areas)[:6]
        for idx_num, idx_b in enumerate(order, start=1):
            x1, y1, x2, y2 = boxes[idx_b]
            bw, bh = x2 - x1, y2 - y1
            nx1 = max(0, int(round(x1 - bw * 0.10)))
            ny1 = max(0, int(round(y1 - bh * 0.10)))
            nx2 = min(w_img, int(round(x2 + bw * 0.10)))
            ny2 = min(h_img, int(round(y2 + bh * 0.10)))
            if min(nx2 - nx1, ny2 - ny1) < 48:
                continue
            cv2.rectangle(orig_annotated, (nx1, ny1), (nx2, ny2), (22, 163, 74), max(2, w_img // 220))
            cv2.putText(
                orig_annotated, f"La {idx_num}", (nx1 + 4, max(20, ny1 + 22)),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.55, w_img / 1100.0), (22, 163, 74), 2, cv2.LINE_AA,
            )
            crop_rgb = rgb[ny1:ny2, nx1:nx2]
            leaf_items.append({
                "leaf_id": idx_num,
                "box": [nx1, ny1, nx2, ny2],
                "yolo_conf": round(float(confs[idx_b]) * 100.0, 1),
                "rgb": crop_rgb,
                "area": float((nx2 - nx1) * (ny2 - ny1)),
                "sharpness": _sharpness(crop_rgb),
            })

    if len(leaf_items) == 0:
        used_fallback = True
        leaf_items.append({
            "leaf_id": 1,
            "box": [0, 0, w_img, h_img],
            "yolo_conf": 0.0,
            "rgb": rgb,
            "area": float(w_img * h_img),
            "sharpness": _sharpness(rgb),
        })

    # 2. Tầng 2: Chạy ONNX INT8 + XAI tô đốm bệnh trên từng đơn lá
    mapping = _STATE["mapping"]
    idx_to_class = mapping["idx_to_class"]
    cls_to_crop = {int(k): int(v) for k, v in mapping["class_idx_to_crop_idx"].items()}
    crop_to_idx = mapping["crop_to_idx"]
    sess = _STATE["sess"]
    in_name = _STATE["in_name"]
    cam_w = _STATE["cam_w"]

    crop_mask = None
    if selected_crop and selected_crop != "auto" and selected_crop in crop_to_idx:
        target_crop_i = crop_to_idx[selected_crop]
        crop_mask = np.array([1.0 if cls_to_crop[i] == target_crop_i else 0.0 for i in range(mapping["num_classes"])], dtype=np.float64)

    raw_weights = np.array([it["area"] * np.log1p(it["sharpness"]) for it in leaf_items], dtype=np.float64)
    norm_weights = raw_weights / np.maximum(raw_weights.sum(), 1e-8)

    leaf_outputs = []
    agg_probs = np.zeros(mapping["num_classes"], dtype=np.float64)
    diseased_count = 0

    for it, w_norm, w_raw in zip(leaf_items, norm_weights, raw_weights):
        x_in = _preprocess_224(it["rgb"])
        logits_dis, logits_cr, feat_map = sess.run(None, {in_name: x_in})
        probs = _softmax(logits_dis[0].astype(np.float64))
        if crop_mask is not None:
            masked = probs * crop_mask
            probs = masked / max(masked.sum(), 1e-8)
        else:
            # Tận dụng nhánh head_crop (Hierarchical Inference: P(disease) * P(crop)^0.5 — tăng điểm miễn phí 0ms!)
            crop_probs = _softmax(logits_cr[0].astype(np.float64))
            crop_prior = np.array([crop_probs[cls_to_crop[i]] for i in range(mapping["num_classes"])], dtype=np.float64)
            hier = probs * np.sqrt(np.maximum(crop_prior, 1e-8))
            probs = hier / max(hier.sum(), 1e-8)

        pred_idx = int(np.argmax(probs))
        pred_label = idx_to_class[str(pred_idx)]
        pred_conf = float(probs[pred_idx]) * 100.0
        is_healthy = pred_label.endswith("healthy")
        if not is_healthy:
            diseased_count += 1

        agg_probs += w_norm * probs
        xai_rgb = _render_xai_overlay(it["rgb"], feat_map[0], cam_w, pred_idx)

        leaf_outputs.append({
            "leaf_id": it["leaf_id"],
            "yolo_conf": it["yolo_conf"],
            "area_px": int(it["area"]),
            "sharpness": round(it["sharpness"], 1),
            "raw_weight": round(float(w_raw), 1),
            "norm_weight_pct": round(float(w_norm) * 100.0, 2),
            "pred_class": pred_label,
            "pred_crop": pred_label.split("___")[0],
            "pred_disease": pred_label.split("___")[1].replace("_", " "),
            "is_healthy": is_healthy,
            "confidence_pct": round(pred_conf, 2),
            "crop_b64": _to_b64_jpeg(it["rgb"]),
            "xai_b64": _to_b64_jpeg(xai_rgb),
        })

    # 3. Tổng hợp kết quả biểu quyết cuối cùng
    top3_idx = np.argsort(-agg_probs)[:3]
    top3_voting = [
        {
            "class_36": idx_to_class[str(int(i))],
            "crop": idx_to_class[str(int(i))].split("___")[0],
            "disease": idx_to_class[str(int(i))].split("___")[1].replace("_", " "),
            "score_pct": round(float(agg_probs[int(i)]) * 100.0, 2),
        }
        for i in top3_idx
    ]

    final_idx = int(top3_idx[0])
    final_label = idx_to_class[str(final_idx)]
    final_conf = round(float(agg_probs[final_idx]) * 100.0, 2)
    is_low_conf = final_conf < 55.0
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return JSONResponse({
        "elapsed_ms": elapsed_ms,
        "used_fallback_full_image": used_fallback,
        "num_leaves": len(leaf_outputs),
        "diseased_leaves": diseased_count,
        "healthy_leaves": len(leaf_outputs) - diseased_count,
        "selected_crop_filter": selected_crop,
        "original_with_yolo_b64": _to_b64_jpeg(orig_annotated),
        "leaves": leaf_outputs,
        "voting_formula": "w_i = Diện tích_i × log(1 + Độ nét_i)  |  P_chung = Σ (w_i / Σw) × P_i",
        "top3_voting": top3_voting,
        "final_conclusion": {
            "class_36": final_label,
            "crop": final_label.split("___")[0],
            "disease": final_label.split("___")[1].replace("_", " "),
            "is_healthy": final_label.endswith("healthy"),
            "confidence_pct": final_conf,
            "is_low_confidence": is_low_conf,
            "low_confidence_advice": (
                "Độ tin cậy thấp (< 55%): Ảnh có thể bị mờ, ngược sáng hoặc lá thuộc loài khó phân biệt. "
                "Hãy tham khảo Top-3 gợi ý bên dưới, chọn đúng loại cây ở ô lọc, hoặc chụp cận cảnh rõ đốm bệnh hơn."
                if is_low_conf else ""
            ),
        },
    })
