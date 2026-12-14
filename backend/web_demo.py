#!/usr/bin/env python3
"""
PlantGuard Outdoor 36-Class Web API & UI Server
Kết hợp:
- Giao diện Web chuyên nghiệp (React + Vite + TypeScript + Tailwind + Recharts tại `frontend/dist/`)
- Engine Chẩn đoán Ngoài trời 36 lớp / 14 loài cây:
  YOLOv8n-Leaf + EfficientNet-B0 ONNX FP32 (15.53 MB) + Hierarchical head_crop +
  Weighted Soft Voting (Area × log(1 + Sharpness)) + Mask-Guided XAI CAM + Agronomy Advisory.
- Tương thích 100% hợp đồng REST API của nhóm (/api/health, /api/model-info, /api/samples,
  /api/predict, /api/predict-batch, /api/metrics) + giữ nguyên /api/info & /api/diagnose.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import time
from collections import Counter, OrderedDict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from backend.agronomy import format_label, get_advisory, infer_sample_metadata  # noqa: E402

FRONTEND_DIST_DIR = ROOT_DIR / "frontend" / "dist"
STATIC_SIMPLE_DIR = ROOT_DIR / "backend" / "static"
SAMPLES_DIR = ROOT_DIR / "data" / "test"
MAPPING_PATH = ROOT_DIR / "data" / "clean_outdoor" / "class_mapping_36.json"
YOLO_PATH = ROOT_DIR / "models" / "yolo" / "yolov8n_leaf.pt"
PROD_ONNX_PATH = ROOT_DIR / "models" / "production_best.onnx"
PROD_CAM_W_PATH = ROOT_DIR / "models" / "production_cam_weights.npy"
PROD_META_PATH = ROOT_DIR / "models" / "production_meta.json"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
CONFIDENCE_THRESHOLD = 0.55
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_BATCH_FILES = 32
CACHE_MAX_SIZE = 256
MODEL_VERSION = "outdoor-36c-effb0-onnx-fp32-v1.1"

app = FastAPI(
    title="PlantGuard AI — Outdoor 36-Class Plant Disease Diagnosis API",
    version="1.1.0",
    description="YOLOv8n-Leaf + EfficientNet-B0 ONNX FP32 + Hierarchical head_crop + Weighted Soft Voting + Mask-Guided XAI CAM",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATE: Dict[str, Any] = {
    "loaded": False,
    "start_time": time.time(),
    "cache": OrderedDict(),
    "total_requests": 0,
    "total_images_predicted": 0,
    "cache_hits": 0,
    "uncertain_count": 0,
    "latencies": deque(maxlen=500),
    "class_counts": Counter(),
    "history": deque(maxlen=100),
}


def _to_b64_jpeg(rgb_arr: np.ndarray, quality: int = 90) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_arr).save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _to_b64_png_rgba(rgba_arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgba_arr, mode="RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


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


def _compute_cam_2d(feat_map_7x7: np.ndarray, cam_w: np.ndarray, pred_idx: int, out_w: int, out_h: int) -> np.ndarray:
    w = cam_w[pred_idx][:, None, None]
    cam = np.maximum(0.0, np.sum(feat_map_7x7 * w, axis=0))
    c_max = float(cam.max())
    if c_max > 1e-6:
        cam = cam / c_max
    heat = cv2.resize(cam.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    return np.clip(heat, 0.0, 1.0)


def _render_xai_rgba_and_overlay(rgb_img: np.ndarray, heat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cmap = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    cmap_rgb = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)
    alpha_f = np.where(heat > 0.20, np.clip(heat * 0.85, 0.0, 0.85), 0.0)
    rgba = np.dstack([cmap_rgb, (alpha_f * 255).astype(np.uint8)])
    overlay = rgb_img.astype(np.float32) * (1.0 - 0.55 * alpha_f[..., None]) + cmap_rgb.astype(np.float32) * (0.55 * alpha_f[..., None])
    return rgba, np.clip(overlay, 0, 255).astype(np.uint8)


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
    # Warmup ONNX
    dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
    _STATE["sess"].run(None, {_STATE["in_name"]: dummy})
    _STATE["loaded"] = True


def _decode_image_bytes(raw: bytes) -> np.ndarray:
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="File ảnh rỗng.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File ảnh vượt quá giới hạn 10 MB.")
    try:
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.array(pil_img)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không thể giải mã ảnh hợp lệ: {exc}")


def _record_metrics(
    latency_ms: float,
    confidence: float,
    predicted_class: str,
    plant: str,
    condition: str,
    cache_hit: bool,
    is_uncertain: bool,
) -> None:
    _STATE["total_requests"] += 1
    _STATE["total_images_predicted"] += 1
    if cache_hit:
        _STATE["cache_hits"] += 1
    if is_uncertain:
        _STATE["uncertain_count"] += 1
    _STATE["latencies"].append(latency_ms)
    _STATE["class_counts"][predicted_class] += 1
    _STATE["history"].append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "latency_ms": round(latency_ms, 2),
        "confidence": round(confidence, 4),
        "predicted_class": predicted_class,
        "plant": plant,
        "condition": condition,
        "cache_hit": cache_hit,
        "is_uncertain": is_uncertain,
    })


def _run_outdoor_pipeline(
    rgb: np.ndarray,
    include_xai: bool = True,
    selected_crop: str = "auto",
) -> Dict[str, Any]:
    _load_resources()
    t0 = time.perf_counter()
    h_img, w_img = rgb.shape[:2]

    # 1. YOLO phát hiện từng đơn lá
    yolo = _STATE["yolo"]
    res = yolo.predict(rgb, conf=0.25, iou=0.50, imgsz=640, verbose=False)[0]
    leaf_items = []
    orig_annotated = rgb.copy()

    if res.boxes is not None and len(res.boxes) > 0:
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for idx, (box, cf) in enumerate(zip(boxes, confs)):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_img, x2), min(h_img, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 64 or bh < 64:
                continue
            crop = rgb[y1:y2, x1:x2]
            leaf_items.append({
                "leaf_id": len(leaf_items) + 1,
                "box": [x1, y1, x2, y2],
                "yolo_conf": round(float(cf), 3),
                "rgb": crop,
                "area": float(bw * bh),
                "sharpness": _sharpness(crop),
            })
            cv2.rectangle(orig_annotated, (x1, y1), (x2, y2), (16, 185, 129), max(2, min(w_img, h_img) // 220))
            cv2.putText(
                orig_annotated,
                f"Leaf #{len(leaf_items)} ({cf:.2f})",
                (x1 + 4, max(20, y1 + 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.5, min(w_img, h_img) / 900.0),
                (16, 185, 129),
                2,
                cv2.LINE_AA,
            )

    used_fallback = False
    if not leaf_items:
        used_fallback = True
        leaf_items.append({
            "leaf_id": 1,
            "box": [0, 0, w_img, h_img],
            "yolo_conf": 0.0,
            "rgb": rgb,
            "area": float(w_img * h_img),
            "sharpness": _sharpness(rgb),
        })

    # 2. Chạy ONNX FP32 + Hierarchical head_crop + Weighted Soft Voting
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
        crop_mask = np.array(
            [1.0 if cls_to_crop[i] == target_crop_i else 0.0 for i in range(mapping["num_classes"])],
            dtype=np.float64,
        )

    raw_weights = np.array([it["area"] * np.log1p(it["sharpness"]) for it in leaf_items], dtype=np.float64)
    norm_weights = raw_weights / np.maximum(raw_weights.sum(), 1e-8)

    agg_probs = np.zeros(mapping["num_classes"], dtype=np.float64)
    full_heat = np.zeros((h_img, w_img), dtype=np.float32)
    leaf_outputs = []
    diseased_count = 0

    t_xai_start = time.perf_counter()
    for it, w_norm, w_raw in zip(leaf_items, norm_weights, raw_weights):
        x_in = _preprocess_224(it["rgb"])
        logits_dis, logits_cr, feat_map = sess.run(None, {in_name: x_in})
        probs = _softmax(logits_dis[0].astype(np.float64))
        if crop_mask is not None:
            masked = probs * crop_mask
            probs = masked / max(masked.sum(), 1e-8)
        else:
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

        x1, y1, x2, y2 = it["box"]
        if include_xai:
            crop_heat = _compute_cam_2d(feat_map[0], cam_w, pred_idx, x2 - x1, y2 - y1)
            full_heat[y1:y2, x1:x2] = np.maximum(full_heat[y1:y2, x1:x2], crop_heat)
            _, crop_overlay = _render_xai_rgba_and_overlay(it["rgb"], crop_heat)
            xai_b64 = _to_b64_jpeg(crop_overlay)
        else:
            xai_b64 = None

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
            "crop_b64": _to_b64_jpeg(it["rgb"]) if include_xai else None,
            "xai_b64": xai_b64,
        })

    # Normalize full-image XAI heatmap for Khôi's interactive XaiInspector (60fps slider)
    orig_b64 = None
    heat_only_b64 = None
    heat_overlay_b64 = None
    explain_ms = None
    if include_xai:
        # Resize display canvas to max 768px for fast transfer & crisp 60fps UI
        scale = min(1.0, 768.0 / max(h_img, w_img))
        disp_w, disp_h = max(64, int(round(w_img * scale))), max(64, int(round(h_img * scale)))
        disp_rgb = cv2.resize(orig_annotated, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        disp_heat = cv2.resize(full_heat, (disp_w, disp_h), interpolation=cv2.INTER_CUBIC)
        rgba_map, overlay_rgb = _render_xai_rgba_and_overlay(disp_rgb, np.clip(disp_heat, 0.0, 1.0))
        orig_b64 = _to_b64_jpeg(disp_rgb)
        heat_only_b64 = _to_b64_png_rgba(rgba_map)
        heat_overlay_b64 = _to_b64_jpeg(overlay_rgb)
        explain_ms = round((time.perf_counter() - t_xai_start) * 1000.0, 2)

    top3_idx = np.argsort(-agg_probs)[:3]
    final_idx = int(top3_idx[0])
    final_label = idx_to_class[str(final_idx)]
    final_conf = float(agg_probs[final_idx])
    plant_vn, cond_vn, is_healthy_final = format_label(final_label)
    is_uncertain = final_conf < CONFIDENCE_THRESHOLD
    warning_msg = (
        f"Độ tin cậy thấp ({final_conf*100:.1f}% < {CONFIDENCE_THRESHOLD*100:.0f}%): "
        "Ảnh có thể mờ, ngược sáng hoặc lá thuộc loài dễ nhầm. Vui lòng xem Top-3 gợi ý hoặc chụp cận cảnh rõ đốm bệnh hơn."
        if is_uncertain
        else None
    )

    top_3 = []
    for i in top3_idx:
        lbl = idx_to_class[str(int(i))]
        p_vn, c_vn, _ = format_label(lbl)
        top_3.append({
            "class_name": lbl,
            "plant": p_vn,
            "condition": c_vn,
            "confidence": round(float(agg_probs[int(i)]), 4),
        })

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "predicted_class": final_label,
        "plant": plant_vn,
        "condition": cond_vn,
        "is_healthy": is_healthy_final,
        "confidence": round(final_conf, 4),
        "top_3": top_3,
        "is_uncertain": is_uncertain,
        "warning": warning_msg,
        "cache_hit": False,
        "inference_time_ms": elapsed_ms,
        "explain_time_ms": explain_ms,
        "xai_method": "Mask-Guided CAM (YOLOv8n-Leaf + EfficientNet-B0 ONNX FP32)" if include_xai else None,
        "original_image_base64": orig_b64,
        "heatmap_only_base64": heat_only_b64,
        "heatmap_overlay_base64": heat_overlay_b64,
        "advisory": get_advisory(final_label),
        "model_version": MODEL_VERSION,
        # Extra outdoor metadata (also useful for Postman & /api/diagnose)
        "outdoor_details": {
            "used_fallback_full_image": used_fallback,
            "num_leaves": len(leaf_outputs),
            "diseased_leaves": diseased_count,
            "healthy_leaves": len(leaf_outputs) - diseased_count,
            "selected_crop_filter": selected_crop,
            "voting_formula": "w_i = Area_i × log(1 + Sharpness_i) | Hierarchical head_crop prior",
            "leaves": leaf_outputs,
        },
    }


def _predict_with_cache(raw_bytes: bytes, include_xai: bool = True, selected_crop: str = "auto") -> Dict[str, Any]:
    t0 = time.perf_counter()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    cache_key = f"{sha}:{int(include_xai)}:{selected_crop}"
    cache: OrderedDict = _STATE["cache"]
    if cache_key in cache:
        cache.move_to_end(cache_key)
        cached = dict(cache[cache_key])
        cached["cache_hit"] = True
        cached["inference_time_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        _record_metrics(
            cached["inference_time_ms"],
            cached["confidence"],
            cached["predicted_class"],
            cached["plant"],
            cached["condition"],
            True,
            cached["is_uncertain"],
        )
        return cached

    rgb = _decode_image_bytes(raw_bytes)
    res = _run_outdoor_pipeline(rgb, include_xai=include_xai, selected_crop=selected_crop)
    cache[cache_key] = dict(res)
    if len(cache) > CACHE_MAX_SIZE:
        cache.popitem(last=False)

    _record_metrics(
        res["inference_time_ms"],
        res["confidence"],
        res["predicted_class"],
        res["plant"],
        res["condition"],
        False,
        res["is_uncertain"],
    )
    return res


# ===================== KHÔI'S STANDARD REST API CONTRACT =====================

@app.get("/api/health")
@app.get("/health")
def api_health():
    _load_resources()
    return {
        "status": "ok",
        "model_loaded": bool(_STATE.get("loaded")),
        "model_version": MODEL_VERSION,
    }


@app.get("/api/model-info")
def api_model_info():
    _load_resources()
    meta = _STATE.get("meta", {})
    return {
        "model_name": "PlantGuard Outdoor 36-Class (EfficientNet-B0 + YOLOv8n-Leaf)",
        "model_version": MODEL_VERSION,
        "backend_type": "onnxruntime-fp32 + ultralytics-yolov8n",
        "architecture": "EfficientNet-B0 (DualHead + Mask-Guided XAI)",
        "num_classes": 36,
        "val_macro_f1": 0.7227,
        "val_accuracy": 0.7398,
        "test_accuracy": 0.7707,
        "model_size_mb": float(meta.get("size_mb", 15.53)),
        "device": "CPU (ONNX Runtime)",
        "providers": _STATE["sess"].get_providers(),
        "xai_method": "Mask-Guided CAM (PlantSeg XAI Pointing 90.71%)",
        "confidence_threshold": CONFIDENCE_THRESHOLD,
    }


@app.get("/api/samples")
def api_samples():
    samples = []
    if SAMPLES_DIR.exists():
        for p in sorted(SAMPLES_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                plant, cond, is_h = infer_sample_metadata(p.name)
                samples.append({
                    "filename": p.name,
                    "plant": plant,
                    "condition": cond,
                    "is_healthy": is_h,
                    "url": f"/api/samples/{p.name}",
                })
    return {"count": len(samples), "samples": samples}


@app.get("/api/samples/{filename}")
def api_sample_file(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Tên file không hợp lệ.")
    target = (SAMPLES_DIR / filename).resolve()
    if not target.exists() or target.parent != SAMPLES_DIR.resolve():
        raise HTTPException(status_code=404, detail="Không tìm thấy ảnh mẫu.")
    return FileResponse(str(target))


@app.post("/api/predict")
async def api_predict(
    file: Optional[UploadFile] = File(default=None),
    sample_name: Optional[str] = Form(default=None),
    include_xai: bool = Form(default=True),
    crop_filter: str = Form(default="auto"),
):
    if file is not None:
        raw = await file.read(MAX_UPLOAD_BYTES + 1)
    elif sample_name:
        if "/" in sample_name or "\\" in sample_name or ".." in sample_name:
            raise HTTPException(status_code=400, detail="Tên ảnh mẫu không hợp lệ.")
        target = (SAMPLES_DIR / sample_name).resolve()
        if not target.exists() or target.parent != SAMPLES_DIR.resolve():
            raise HTTPException(status_code=404, detail=f"Không tìm thấy ảnh mẫu '{sample_name}'.")
        raw = target.read_bytes()
    else:
        raise HTTPException(status_code=400, detail="Vui lòng gửi 'file' hoặc 'sample_name'.")

    res = _predict_with_cache(raw, include_xai=include_xai, selected_crop=crop_filter)
    return JSONResponse(res)


@app.post("/api/predict-batch")
async def api_predict_batch(
    files: List[UploadFile] = File(...),
    crop_filter: str = Form(default="auto"),
):
    if not files:
        raise HTTPException(status_code=400, detail="Danh sách ảnh trống.")
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail=f"Tối đa {MAX_BATCH_FILES} ảnh mỗi batch.")

    t0 = time.perf_counter()
    results = []
    for f in files:
        raw = await f.read(MAX_UPLOAD_BYTES + 1)
        res = _predict_with_cache(raw, include_xai=False, selected_crop=crop_filter)
        results.append({
            "filename": f.filename or "unknown.jpg",
            "predicted_class": res["predicted_class"],
            "plant": res["plant"],
            "condition": res["condition"],
            "is_healthy": res["is_healthy"],
            "confidence": res["confidence"],
            "top_3": res["top_3"],
            "is_uncertain": res["is_uncertain"],
            "warning": res["warning"],
            "advisory": res["advisory"],
        })

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    avg_ms = round(total_ms / max(len(results), 1), 2)
    return {
        "count": len(results),
        "total_inference_time_ms": total_ms,
        "avg_time_per_image_ms": avg_ms,
        "model_version": MODEL_VERSION,
        "results": results,
    }


@app.get("/api/metrics")
def api_metrics():
    lats = list(_STATE["latencies"])
    if lats:
        arr = np.array(lats, dtype=np.float64)
        lat_stats = {
            "avg": round(float(arr.mean()), 2),
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "min": round(float(arr.min()), 2),
            "max": round(float(arr.max()), 2),
        }
    else:
        lat_stats = {"avg": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}

    total_req = _STATE["total_requests"]
    cache_hits = _STATE["cache_hits"]
    uncertain = _STATE["uncertain_count"]
    return {
        "uptime_seconds": round(time.time() - _STATE["start_time"], 1),
        "model_version": MODEL_VERSION,
        "backend_type": "onnxruntime-fp32 + ultralytics-yolov8n",
        "total_requests": total_req,
        "total_images_predicted": _STATE["total_images_predicted"],
        "cache_hits": cache_hits,
        "cache_hit_rate": round(cache_hits / max(total_req, 1), 4),
        "uncertain_count": uncertain,
        "uncertain_rate": round(uncertain / max(total_req, 1), 4),
        "latency_ms": lat_stats,
        "top_predicted_classes": dict(_STATE["class_counts"].most_common(8)),
        "history": list(_STATE["history"]),
    }


# ===================== BACKWARD-COMPATIBLE SIMPLE ENDPOINTS =====================

@app.get("/api/info")
def api_info():
    _load_resources()
    mapping = _STATE["mapping"]
    crops = [mapping["idx_to_crop"][str(i)] for i in range(mapping["num_crops"])]
    return {
        "model_meta": _STATE["meta"],
        "crops": crops,
        "num_classes": mapping["num_classes"],
    }


class DiagnoseRequest(BaseModel):
    image_base64: str
    selected_crop: str = "auto"


@app.post("/api/diagnose")
async def api_diagnose(payload: DiagnoseRequest):
    b64_str = payload.image_base64.split(",", 1)[1] if "," in payload.image_base64 else payload.image_base64
    try:
        raw = base64.b64decode(b64_str)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Dữ liệu base64 không hợp lệ: {exc}")
    res = _predict_with_cache(raw, include_xai=True, selected_crop=payload.selected_crop)
    od = res["outdoor_details"]
    return {
        "elapsed_ms": res["inference_time_ms"],
        "used_fallback_full_image": od["used_fallback_full_image"],
        "num_leaves": od["num_leaves"],
        "diseased_leaves": od["diseased_leaves"],
        "healthy_leaves": od["healthy_leaves"],
        "selected_crop_filter": od["selected_crop_filter"],
        "original_with_yolo_b64": res["original_image_base64"],
        "leaves": od["leaves"],
        "voting_formula": od["voting_formula"],
        "top3_voting": [
            {
                "class_36": t["class_name"],
                "crop": t["plant"],
                "disease": t["condition"],
                "score_pct": round(t["confidence"] * 100.0, 2),
            }
            for t in res["top_3"]
        ],
        "final_conclusion": {
            "class_36": res["predicted_class"],
            "crop": res["plant"],
            "disease": res["condition"],
            "is_healthy": res["is_healthy"],
            "confidence_pct": round(res["confidence"] * 100.0, 2),
            "is_low_confidence": res["is_uncertain"],
            "low_confidence_advice": res["warning"] or "",
        },
    }


@app.get("/simple")
def simple_ui():
    return FileResponse(str(STATIC_SIMPLE_DIR / "index.html"))


# ===================== SERVE KHÔI'S REACT FRONTEND (frontend/dist) =====================

if (FRONTEND_DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST_DIR / "assets")), name="assets")


@app.get("/")
def serve_react_index():
    if (FRONTEND_DIST_DIR / "index.html").exists():
        return FileResponse(str(FRONTEND_DIST_DIR / "index.html"))
    return FileResponse(str(STATIC_SIMPLE_DIR / "index.html"))
