"""Shared 5-scenario evaluation, feature extraction, and latency profiling engine
for unbiased cross-architecture & team-wide benchmarking (ResNet-18, EfficientNet-B0,
ConvNeXt-Tiny, and YOLOv8n-Cls — explicitly excluding ResNet-50).
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from scripts.exp1_utils import (
    ROOT_DIR as EXP1_ROOT_DIR,
    SEED,
    YOLO_PATH,
    ensure_yolo_crops,
    load_class_mapping,
    load_three_datasets,
)
from scripts.mobile_preprocessing_tri import (
    DeterministicGaussianNoisePIL,
    DeterministicLightingShiftPIL,
    MobileLeafPreprocessor,
)
from scripts.run_yolo_backbone_exp import YoloLeafClassifier

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

MOBILE_STRESS_DIR = ROOT_DIR / "datav4" / "mobile_stress_v2"
PLANTDOC_TRAIN_DIR = ROOT_DIR / "data_plantdoc_leaves" / "train_split"
PLANTWILD_TRAIN_DIR = ROOT_DIR / "datav4" / "plantwild_split" / "train"
PLANTWILD_VAL_DIR = ROOT_DIR / "datav4" / "plantwild_split" / "val"
PLANTWILD_TEST_DIR = ROOT_DIR / "datav4" / "plantwild_split" / "test"
FAIR_PROBS_CACHE_DIR = ROOT_DIR / "datav4" / "fair_probs_cache"

SCENARIO_KEYS = [
    "dataset_v2",
    "dataset_v2_mobile_stress",
    "plantdoc",
    "plantwild_test",
    "internet",
]

SCENARIO_META = {
    "dataset_v2": {"title": "Lab Clean (dataset_v2)", "domain": "Lab"},
    "dataset_v2_mobile_stress": {"title": "Mobile Stress Lab (Dark+Noise)", "domain": "Degraded Lab"},
    "plantdoc": {"title": "PlantDoc Test (27 classes)", "domain": "Field"},
    "plantwild_test": {"title": "PlantWild Held-out (34 classes)", "domain": "Field"},
    "internet": {"title": "Internet Clean (38 classes)", "domain": "Web Field"},
}

FEATURE_DIMS = {
    "resnet18": 512,
    "efficientnet_b0": 1280,
    "convnext_tiny": 768,
    "yolov8n_cls": 256,
}


def collect_image_items(
    root_dir: Path, class_to_idx: Dict[str, int]
) -> List[Tuple[Path, int]]:
    """Deterministically collect (image_path, class_idx) pairs sorted by class & filename."""
    items: List[Tuple[Path, int]] = []
    if not root_dir.exists():
        return items
    for cls_dir in sorted(root_dir.iterdir()):
        if not cls_dir.is_dir() or cls_dir.name not in class_to_idx:
            continue
        cls_idx = class_to_idx[cls_dir.name]
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                items.append((img_path, cls_idx))
    return items


def get_domain_coverage_sets(class_to_idx: Dict[str, int]) -> Dict[str, Set[int]]:
    """Return class ID sets covered by PlantDoc train (28), PlantWild train (34), and their union (35)."""
    pd_ids = {class_to_idx[d.name] for d in PLANTDOC_TRAIN_DIR.iterdir() if d.is_dir() and d.name in class_to_idx}
    pw_ids = {class_to_idx[d.name] for d in PLANTWILD_TRAIN_DIR.iterdir() if d.is_dir() and d.name in class_to_idx}
    return {
        "plantdoc28": pd_ids,
        "plantwild34": pw_ids,
        "union35": pd_ids | pw_ids,
    }


def ensure_mobile_stress_dataset(
    clean_items: Sequence[Tuple[Path, int]], idx_to_class: Dict[int, str]
) -> List[Tuple[Path, int]]:
    """Deterministically create Trí's LightingShift(0.55, 0.75) + GaussianNoise(sigma=18) mobile stress images."""
    MOBILE_STRESS_DIR.mkdir(parents=True, exist_ok=True)
    light_tf = DeterministicLightingShiftPIL(brightness_factor=0.55, contrast_factor=0.75)
    noise_tf = DeterministicGaussianNoisePIL(sigma=18.0, seed=SEED)

    stress_items: List[Tuple[Path, int]] = []
    existing_count = sum(1 for _ in MOBILE_STRESS_DIR.rglob("*.png"))
    need_generate = existing_count != len(clean_items)

    for idx, (src_path, label) in enumerate(clean_items):
        cls_name = idx_to_class[label]
        cls_dir = MOBILE_STRESS_DIR / cls_name
        out_path = cls_dir / f"{idx:05d}_{src_path.stem}.png"
        if need_generate or not out_path.exists():
            cls_dir.mkdir(parents=True, exist_ok=True)
            with Image.open(src_path) as im:
                degraded = noise_tf(light_tf(im.convert("RGB")))
                degraded.save(out_path, format="PNG")
        stress_items.append((out_path, label))
    return stress_items


def build_5_scenarios(
    device: torch.device, conf_thres: float = 0.30
) -> Tuple[Dict[str, int], Dict[int, str], Dict[str, Dict[str, Any]]]:
    """Load all 5 zero-leakage test scenarios and ensure YOLOv8n Stage-1 crop caches."""
    class_to_idx, idx_to_class = load_class_mapping()
    three_ds = load_three_datasets(class_to_idx, v2_max_per_class=80)
    pw_test_items = collect_image_items(PLANTWILD_TEST_DIR, class_to_idx)
    stress_items = ensure_mobile_stress_dataset(three_ds["dataset_v2"], idx_to_class)

    raw_scenarios = {
        "dataset_v2": three_ds["dataset_v2"],
        "dataset_v2_mobile_stress": stress_items,
        "plantdoc": three_ds["plantdoc"],
        "plantwild_test": pw_test_items,
        "internet": three_ds["internet"],
    }

    bundle: Dict[str, Dict[str, Any]] = {}
    for key in SCENARIO_KEYS:
        items = raw_scenarios[key]
        yolo_meta = ensure_yolo_crops(key, items, device=device, conf_thres=conf_thres)
        paths = [p for p, _ in items]
        labels = np.array([y for _, y in items], dtype=np.int64)
        bundle[key] = {
            "items": items,
            "paths": paths,
            "labels": labels,
            "yolo_meta": yolo_meta,
            "n_images": len(items),
            "n_classes_present": len(set(labels.tolist())),
        }
    return class_to_idx, idx_to_class, bundle


class ImageEvalDataset(Dataset):
    """Dataset returning preprocessed image tensors from disk paths."""

    def __init__(
        self,
        paths: Sequence[Path],
        image_size: int = IMAGE_SIZE,
        pre_pil_fn: Optional[Callable[[Image.Image], Image.Image]] = None,
        hflip: bool = False,
    ) -> None:
        self.paths = [Path(p) for p in paths]
        self.image_size = image_size
        self.pre_pil_fn = pre_pil_fn
        self.hflip = hflip
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
            if self.hflip:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if self.pre_pil_fn is not None:
                img = self.pre_pil_fn(img)
            return self.normalize(self.to_tensor(img))


def _make_loader(
    paths: Sequence[Path],
    batch_size: int = 64,
    pre_pil_fn: Optional[Callable[[Image.Image], Image.Image]] = None,
    hflip: bool = False,
    num_workers: int = 4,
) -> DataLoader:
    ds = ImageEvalDataset(paths, IMAGE_SIZE, pre_pil_fn=pre_pil_fn, hflip=hflip)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def build_arch_model(
    arch_name: str, num_classes: int = 38, pretrained: bool = True, dropout: float = 0.3
) -> nn.Module:
    """Build one of the 4 benchmark architectures cleanly (never ResNet-50)."""
    if arch_name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        return model
    if arch_name == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.convnext_tiny(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)
        return model
    if arch_name == "yolov8n_cls":
        return YoloLeafClassifier(YOLO_PATH, num_classes=num_classes)
    raise ValueError(f"Unsupported architecture: {arch_name}")


def get_classifier_head(model: nn.Module, arch_name: str) -> nn.Module:
    """Return the final Linear classification layer for penultimate feature hooking."""
    if arch_name in ("resnet18", "yolov8n_cls"):
        return model.fc
    if arch_name == "efficientnet_b0":
        return model.classifier[1]
    if arch_name == "convnext_tiny":
        return model.classifier[2]
    raise ValueError(f"Unsupported architecture: {arch_name}")


def extract_model_state_dict(ckpt_obj: Any) -> Dict[str, torch.Tensor]:
    """Safely unwrap checkpoint dicts saved by Long, Trí, or raw state_dict."""
    if isinstance(ckpt_obj, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in ckpt_obj and isinstance(ckpt_obj[key], dict):
                return ckpt_obj[key]
    return ckpt_obj


def load_arch_checkpoint(
    arch_name: str, ckpt_path: Path, device: torch.device, num_classes: int = 38
) -> nn.Module:
    """Instantiate model architecture and load checkpoint weights."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = extract_model_state_dict(ckpt)
    dropout = float(ckpt.get("dropout", 0.3)) if isinstance(ckpt, dict) else 0.3
    model = build_arch_model(arch_name, num_classes=num_classes, pretrained=False, dropout=dropout)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def predict_probs_torch(
    model: nn.Module,
    paths: Sequence[Path],
    device: torch.device,
    batch_size: int = 64,
    pre_pil_fn: Optional[Callable[[Image.Image], Image.Image]] = None,
    tta_flip: bool = False,
) -> np.ndarray:
    """Run batched softmax prediction with optional horizontal flip TTA."""
    if len(paths) == 0:
        return np.zeros((0, 38), dtype=np.float32)

    model.eval()
    use_amp = device.type == "cuda"

    def _single_pass(hflip: bool) -> np.ndarray:
        loader = _make_loader(paths, batch_size=batch_size, pre_pil_fn=pre_pil_fn, hflip=hflip)
        chunks: List[np.ndarray] = []
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(batch)
                probs = F.softmax(logits.float(), dim=1)
            chunks.append(probs.cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    p_orig = _single_pass(False)
    if not tta_flip:
        return p_orig
    p_flip = _single_pass(True)
    return 0.5 * (p_orig + p_flip)


def _numpy_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=1, keepdims=True)).astype(np.float32)


def predict_probs_onnx(
    onnx_path: Path,
    paths: Sequence[Path],
    batch_size: int = 64,
    pre_pil_fn: Optional[Callable[[Image.Image], Image.Image]] = None,
    tta_flip: bool = False,
) -> np.ndarray:
    """Run ONNX Runtime CPU batched inference for Khôi's INT8 quantized ONNX models."""
    if len(paths) == 0:
        return np.zeros((0, 38), dtype=np.float32)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    def _single_pass(hflip: bool) -> np.ndarray:
        loader = _make_loader(paths, batch_size=batch_size, pre_pil_fn=pre_pil_fn, hflip=hflip)
        chunks: List[np.ndarray] = []
        for batch in loader:
            arr = batch.numpy().astype(np.float32)
            logits = sess.run(None, {in_name: arr})[0]
            chunks.append(_numpy_softmax(logits))
        return np.concatenate(chunks, axis=0)

    p_orig = _single_pass(False)
    if not tta_flip:
        return p_orig
    p_flip = _single_pass(True)
    return 0.5 * (p_orig + p_flip)


@torch.inference_mode()
def extract_penultimate_features(
    arch_name: str,
    model: nn.Module,
    paths: Sequence[Path],
    device: torch.device,
    batch_size: int = 64,
    pre_pil_fn: Optional[Callable[[Image.Image], Image.Image]] = None,
) -> np.ndarray:
    """Extract raw penultimate embedding matrix (N, D) using a pre-hook on final Linear."""
    if len(paths) == 0:
        return np.zeros((0, FEATURE_DIMS[arch_name]), dtype=np.float32)

    model.eval()
    head = get_classifier_head(model, arch_name)
    captured: List[torch.Tensor] = []

    def _hook(_mod: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> None:
        captured.append(inputs[0].detach().float().cpu())

    handle = head.register_forward_pre_hook(_hook)
    use_amp = device.type == "cuda"
    feats_list: List[np.ndarray] = []
    try:
        loader = _make_loader(paths, batch_size=batch_size, pre_pil_fn=pre_pil_fn, hflip=False)
        for batch in loader:
            captured.clear()
            batch = batch.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                _ = model(batch)
            feats_list.append(captured[0].numpy().astype(np.float32))
    finally:
        handle.remove()
    return np.concatenate(feats_list, axis=0)


def collect_yolo_crop_paths(yolo_meta: Dict[str, Any]) -> Tuple[List[Path], List[Tuple[int, int, List[float]]]]:
    """Flatten all cached YOLO crops in a scenario for single-pass batched inference."""
    crop_paths: List[Path] = []
    slices: List[Tuple[int, int, List[float]]] = []
    for entry in yolo_meta["images"]:
        start = len(crop_paths)
        weights: List[float] = []
        if entry["yolo_detected"] and entry["crop_rels"]:
            for crop_rel, box in zip(entry["crop_rels"], entry["norm_boxes"]):
                crop_paths.append(ROOT_DIR / crop_rel)
                x1, y1, x2, y2 = box
                area = max((x2 - x1) * (y2 - y1), 1e-4)
                weights.append(float(area))
        end = len(crop_paths)
        slices.append((start, end, weights))
    return crop_paths, slices


def aggregate_yolo_area_weighted(
    raw_probs: np.ndarray, crop_probs: np.ndarray, slices: Sequence[Tuple[int, int, List[float]]]
) -> np.ndarray:
    """Combine multi-leaf crop probabilities by bounding box area, falling back to raw if 0 crops."""
    n = len(slices)
    out = np.empty_like(raw_probs)
    for i, (start, end, weights) in enumerate(slices):
        if start == end:
            out[i] = raw_probs[i]
        else:
            w = np.asarray(weights, dtype=np.float32)
            w /= w.sum()
            out[i] = np.sum(crop_probs[start:end] * w[:, None], axis=0)
    return out


def top_k_accuracy(y_true: np.ndarray, probs: np.ndarray, k: int = 3) -> float:
    topk = np.argsort(probs, axis=1)[:, -k:]
    hits = [int(y_true[i] in topk[i]) for i in range(len(y_true))]
    return float(100.0 * np.mean(hits))


def compute_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    coverage_sets: Optional[Dict[str, Set[int]]] = None,
) -> Dict[str, Any]:
    """Compute standardized accuracy, F1, confidence, and domain-gap subset scores."""
    preds = np.argmax(probs, axis=1)
    present_labels = sorted(set(y_true.tolist()))
    top1 = float(100.0 * accuracy_score(y_true, preds))
    top3 = top_k_accuracy(y_true, probs, k=3)
    macro_f1 = float(
        100.0 * f1_score(y_true, preds, labels=present_labels, average="macro", zero_division=0)
    )
    weighted_f1 = float(
        100.0 * f1_score(y_true, preds, labels=present_labels, average="weighted", zero_division=0)
    )
    mean_conf = float(100.0 * np.mean(np.max(probs, axis=1)))

    res: Dict[str, Any] = {
        "top1_acc": round(top1, 2),
        "top3_acc": round(top3, 2),
        "macro_f1": round(macro_f1, 2),
        "weighted_f1": round(weighted_f1, 2),
        "mean_conf": round(mean_conf, 2),
    }

    if coverage_sets is not None:
        pd_ids = coverage_sets["plantdoc28"]
        union_ids = coverage_sets["union35"]
        mask_m10 = np.array([y not in pd_ids for y in y_true])
        mask_m3 = np.array([y not in union_ids for y in y_true])
        if mask_m10.any():
            res["missing10_top1"] = round(float(100.0 * np.mean(preds[mask_m10] == y_true[mask_m10])), 2)
        if mask_m3.any():
            res["missing3_labonly_top1"] = round(float(100.0 * np.mean(preds[mask_m3] == y_true[mask_m3])), 2)
    return res


def evaluate_predictor_across_scenarios(
    infer_fn: Callable[[Sequence[Path], bool], np.ndarray],
    scenarios: Dict[str, Dict[str, Any]],
    coverage_sets: Dict[str, Set[int]],
    tta_flip: bool = False,
    save_probs_prefix: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run Before-YOLO and After-YOLO Area-Weighted evaluation across all 5 scenarios."""
    results: Dict[str, Dict[str, Any]] = {}
    for sc_key in SCENARIO_KEYS:
        sc = scenarios[sc_key]
        y_true = sc["labels"]
        raw_probs = infer_fn(sc["paths"], False)
        crop_paths, slices = collect_yolo_crop_paths(sc["yolo_meta"])
        crop_probs = infer_fn(crop_paths, False) if crop_paths else np.zeros((0, 38), dtype=np.float32)
        yolo_probs = aggregate_yolo_area_weighted(raw_probs, crop_probs, slices)

        entry = {
            "n_images": int(sc["n_images"]),
            "before_yolo": compute_metrics(y_true, raw_probs, coverage_sets),
            "after_yolo_area": compute_metrics(y_true, yolo_probs, coverage_sets),
        }

        if tta_flip:
            raw_tta = infer_fn(sc["paths"], True)
            crop_tta = infer_fn(crop_paths, True) if crop_paths else np.zeros((0, 38), dtype=np.float32)
            yolo_tta = aggregate_yolo_area_weighted(raw_tta, crop_tta, slices)
            entry["before_yolo_tta"] = compute_metrics(y_true, raw_tta, coverage_sets)
            entry["after_yolo_area_tta"] = compute_metrics(y_true, yolo_tta, coverage_sets)

        if save_probs_prefix is not None:
            save_probs_prefix.mkdir(parents=True, exist_ok=True)
            np.save(save_probs_prefix / f"{sc_key}_raw.npy", raw_probs.astype(np.float16))
            np.save(save_probs_prefix / f"{sc_key}_yolo_area.npy", yolo_probs.astype(np.float16))
            if tta_flip:
                np.save(save_probs_prefix / f"{sc_key}_raw_tta.npy", raw_tta.astype(np.float16))
                np.save(save_probs_prefix / f"{sc_key}_yolo_area_tta.npy", yolo_tta.astype(np.float16))

        results[sc_key] = entry
    return results


def benchmark_torch_latency(
    model: nn.Module, ckpt_path: Optional[Path], device: torch.device, n_warmup: int = 8, n_runs: int = 30
) -> Dict[str, Any]:
    """Measure parameters, disk size, GPU latency (ms/img) and CPU latency (ms/img)."""
    n_params = sum(p.numel() for p in model.parameters())
    disk_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2) if (ckpt_path and ckpt_path.exists()) else None
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)

    gpu_ms = None
    if device.type == "cuda":
        model_gpu = model.to(device).eval()
        x_gpu = dummy.to(device)
        with torch.inference_mode():
            for _ in range(n_warmup):
                _ = model_gpu(x_gpu)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_runs):
                _ = model_gpu(x_gpu)
            torch.cuda.synchronize()
            gpu_ms = round((time.perf_counter() - t0) * 1000.0 / n_runs, 2)

    cpu_model = model.to("cpu").eval()
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    with torch.inference_mode():
        for _ in range(max(4, n_warmup // 2)):
            _ = cpu_model(dummy)
        t0 = time.perf_counter()
        runs_cpu = max(12, n_runs // 2)
        for _ in range(runs_cpu):
            _ = cpu_model(dummy)
        cpu_ms = round((time.perf_counter() - t0) * 1000.0 / runs_cpu, 2)
    torch.set_num_threads(prev_threads)

    if device.type == "cuda":
        model.to(device)

    return {
        "params": int(n_params),
        "disk_mb": disk_mb,
        "gpu_latency_ms": gpu_ms,
        "cpu_latency_ms": cpu_ms,
    }


def benchmark_onnx_latency(
    onnx_path: Path, approx_params: int, n_warmup: int = 8, n_runs: int = 25
) -> Dict[str, Any]:
    """Measure CPU latency (ms/img) and disk size for INT8 quantized ONNX models."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    dummy = np.random.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE).astype(np.float32)

    for _ in range(n_warmup):
        _ = sess.run(None, {in_name: dummy})
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = sess.run(None, {in_name: dummy})
    cpu_ms = round((time.perf_counter() - t0) * 1000.0 / n_runs, 2)

    return {
        "params": int(approx_params),
        "disk_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "gpu_latency_ms": None,
        "cpu_latency_ms": cpu_ms,
    }


def main_smoke_test() -> None:
    """Verify the 5-scenario builder and YOLO caches work deterministically."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SmokeTest] Using device: {device}")
    c2i, i2c, bundle = build_5_scenarios(device)
    print(f"[SmokeTest] Total classes: {len(c2i)}")
    for k in SCENARIO_KEYS:
        sc = bundle[k]
        print(
            f"  - {k:25s}: {sc['n_images']:4d} imgs | {sc['n_classes_present']:2d} classes | "
            f"YOLO detected {sc['yolo_meta']['yolo_detected_pct']:5.1f}% "
            f"({sc['yolo_meta']['total_crops']} crops)"
        )


if __name__ == "__main__":
    main_smoke_test()
