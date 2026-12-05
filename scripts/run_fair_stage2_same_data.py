"""Stage 2: Fair, identical-data multi-domain training & 5-scenario evaluation
for all 4 architectures (ResNet-18, EfficientNet-B0, ConvNeXt-Tiny, YOLOv8n-Cls).
Excludes ResNet-50 as requested.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from scripts.exp1_utils import LAB_TRAIN_DIR, SEED
from scripts.fair_eval_engine import (
    FAIR_PROBS_CACHE_DIR,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PLANTDOC_TRAIN_DIR,
    PLANTWILD_TRAIN_DIR,
    PLANTWILD_VAL_DIR,
    SCENARIO_KEYS,
    benchmark_torch_latency,
    build_5_scenarios,
    build_arch_model,
    collect_image_items,
    evaluate_predictor_across_scenarios,
    get_classifier_head,
    get_domain_coverage_sets,
    load_arch_checkpoint,
    predict_probs_torch,
)
from scripts.mobile_preprocessing_tri import RandomGaussianNoisePIL

ARCH_ORDER = ["resnet18", "efficientnet_b0", "convnext_tiny", "yolov8n_cls"]
ARCH_DISPLAY = {
    "resnet18": "ResNet-18 (Fair Unified)",
    "efficientnet_b0": "EfficientNet-B0 (Fair Unified)",
    "convnext_tiny": "ConvNeXt-Tiny (Fair Unified)",
    "yolov8n_cls": "YOLOv8n-Cls (Fair Unified)",
}

BG_PATCHES_DIR = ROOT_DIR / "datav4" / "bg_patches"
PLANTDOC_VAL_DIR = ROOT_DIR / "data_plantdoc_leaves" / "val_split"
OUT_JSON = ROOT_DIR / "notebooks" / "eda_reports" / "fair_stage2_same_data.json"


def load_bg_patches() -> List[np.ndarray]:
    """Preload natural field background patches into RGB uint8 arrays for fast BgSwap."""
    patches: List[np.ndarray] = []
    if not BG_PATCHES_DIR.exists():
        return patches
    for p in sorted(BG_PATCHES_DIR.glob("*.jpg")):
        bgr = cv2.imread(str(p))
        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            patches.append(cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA))
    return patches


def swap_studio_background_pil(
    img: Image.Image, bg_patches: Sequence[np.ndarray], rng: random.Random
) -> Image.Image:
    """Replace uniform PlantVillage lab background with a natural outdoor crop."""
    if not bg_patches:
        return img
    arr = np.asarray(
        img.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    mx = arr.max(axis=2)
    mn = arr.min(axis=2)
    sat = (mx - mn) / (mx + 1e-5)
    bg_mask = (sat < 0.18) | (mx < 35.0)
    ratio = float(bg_mask.mean())
    if ratio < 0.12 or ratio > 0.82:
        return img

    bg_src = bg_patches[rng.randrange(len(bg_patches))]
    if bg_src.shape[0] != 256 or bg_src.shape[1] != 256:
        bg_src = cv2.resize(bg_src, (256, 256), interpolation=cv2.INTER_LINEAR)

    fg_u8 = ((~bg_mask).astype(np.uint8)) * 255
    alpha = (cv2.GaussianBlur(fg_u8, (3, 3), 1.0).astype(np.float32) / 255.0)[:, :, None]
    comp = np.clip(arr * alpha + bg_src.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
    return Image.fromarray(comp, mode="RGB")


def build_training_pools_and_val(
    class_to_idx: Dict[str, int]
) -> Tuple[Dict[int, Dict[str, List[Path]]], List[Tuple[Path, int]]]:
    """Construct strict zero-leakage per-class source pools and unified 38-class validation set."""
    pools: Dict[int, Dict[str, List[Path]]] = {
        c: {"lab": [], "pd": [], "pw": []} for c in range(len(class_to_idx))
    }

    val_items: List[Tuple[Path, int]] = []
    # 1. Held-out slice (first 15 sorted images/class) from data_v2/train -> strictly Lab val, excluded from train!
    lab_all = collect_image_items(LAB_TRAIN_DIR, class_to_idx)
    lab_by_cls: Dict[int, List[Path]] = {c: [] for c in range(len(class_to_idx))}
    for p, y in lab_all:
        lab_by_cls[y].append(p)
    for c, plist in lab_by_cls.items():
        val_take = plist[:15]
        train_take = plist[15:]
        for vp in val_take:
            val_items.append((vp, c))
        pools[c]["lab"] = train_take

    # 2. PlantDoc train_split & val_split (both disjoint from data_plantdoc/test)
    for p, y in collect_image_items(PLANTDOC_TRAIN_DIR, class_to_idx):
        pools[y]["pd"].append(p)
    pd_val_by_cls: Dict[int, List[Path]] = {}
    for p, y in collect_image_items(PLANTDOC_VAL_DIR, class_to_idx):
        pd_val_by_cls.setdefault(y, []).append(p)
    for c, plist in sorted(pd_val_by_cls.items()):
        for vp in plist[:22]:
            val_items.append((vp, c))

    # 3. PlantWild train & val (both disjoint from datav4/plantwild_split/test)
    for p, y in collect_image_items(PLANTWILD_TRAIN_DIR, class_to_idx):
        pools[y]["pw"].append(p)
    val_items.extend(collect_image_items(PLANTWILD_VAL_DIR, class_to_idx))

    return pools, val_items


def sample_balanced_epoch_items(
    pools: Dict[int, Dict[str, List[Path]]],
    samples_per_class: int,
    epoch_seed: int,
) -> List[Tuple[Path, int, str]]:
    """Sample exact class-balanced (path, label, source_tag) tuples identically across models."""
    rng = random.Random(epoch_seed)
    epoch_items: List[Tuple[Path, int, str]] = []

    for c, src in sorted(pools.items()):
        has_pw = len(src["pw"]) > 0
        has_pd = len(src["pd"]) > 0

        if has_pw and has_pd:
            n_pw = int(round(samples_per_class * 0.50))
            n_pd = int(round(samples_per_class * 0.30))
            n_lab = samples_per_class - n_pw - n_pd
        elif has_pw:
            n_pw = int(round(samples_per_class * 0.70))
            n_pd = 0
            n_lab = samples_per_class - n_pw
        elif has_pd:
            n_pw = 0
            n_pd = int(round(samples_per_class * 0.70))
            n_lab = samples_per_class - n_pd
        else:
            n_pw = 0
            n_pd = 0
            n_lab = samples_per_class

        for src_tag, count in [("pw", n_pw), ("pd", n_pd), ("lab", n_lab)]:
            plist = src[src_tag]
            if count > 0 and plist:
                chosen = rng.choices(plist, k=count)
                for p in chosen:
                    epoch_items.append((p, c, src_tag))

    rng.shuffle(epoch_items)
    return epoch_items


class MultiDomainTrainDataset(Dataset):
    """Unified training dataset applying BgSwap to lab images and mobile/field augs to all images."""

    def __init__(
        self,
        items: Sequence[Tuple[Path, int, str]],
        bg_patches: Sequence[np.ndarray],
        epoch_seed: int,
    ) -> None:
        self.items = list(items)
        self.bg_patches = bg_patches
        self.base_seed = epoch_seed
        self.geom_color_tf = transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.60, 1.0), ratio=(0.80, 1.25)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.2),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.45, contrast=0.40, saturation=0.25, hue=0.03),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.5, 2.0))], p=0.25),
            RandomGaussianNoisePIL(sigma_min=5.0, sigma_max=20.0, p=0.40),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.15, scale=(0.03, 0.15), value=0.0),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label, src_tag = self.items[idx]
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            if src_tag == "lab":
                rng = random.Random(self.base_seed + idx * 1315423911)
                bg_prob = 0.80
                if rng.random() < bg_prob:
                    rgb = swap_studio_background_pil(rgb, self.bg_patches, rng)
            tensor = self.geom_color_tf(rgb)
        return tensor, label


def set_backbone_grad(model: nn.Module, arch_name: str, trainable: bool) -> List[nn.Parameter]:
    """Toggle gradients on backbone layers vs classification head, returning head params."""
    head = model.classifier if arch_name in ("efficientnet_b0", "convnext_tiny") else model.fc
    head_param_ids = {id(p) for p in head.parameters()}
    head_params: List[nn.Parameter] = []
    for p in model.parameters():
        if id(p) in head_param_ids:
            p.requires_grad = True
            head_params.append(p)
        else:
            p.requires_grad = trainable
    return head_params


def evaluate_val_unified(
    model: nn.Module, val_paths: Sequence[Path], val_labels: np.ndarray, device: torch.device
) -> Tuple[float, float]:
    """Compute Top-1 Acc (%) and Macro-F1 (%) on the 38-class unified validation set."""
    probs = predict_probs_torch(model, val_paths, device=device, batch_size=64, tta_flip=False)
    preds = np.argmax(probs, axis=1)
    acc = 100.0 * accuracy_score(val_labels, preds)
    f1 = 100.0 * f1_score(val_labels, preds, average="macro", zero_division=0)
    return round(float(acc), 2), round(float(f1), 2)


def train_one_architecture(
    arch_name: str,
    pools: Dict[int, Dict[str, List[Path]]],
    val_paths: Sequence[Path],
    val_labels: np.ndarray,
    bg_patches: Sequence[np.ndarray],
    device: torch.device,
    samples_per_class: int = 220,
    p1_epochs: int = 2,
    p2_epochs: int = 9,
    batch_size: int = 64,
    accum_steps: int = 1,
) -> Tuple[Path, Dict[str, Any]]:
    """Train one architecture cleanly under exact unified multi-domain schedule."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    print(f"\n=== Training {ARCH_DISPLAY[arch_name]} ({samples_per_class*38} imgs/ep | {p1_epochs} P1 + {p2_epochs} P2) ===")
    model = build_arch_model(arch_name, num_classes=38, pretrained=True, dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    ckpt_path = ROOT_DIR / "models" / f"fair_{arch_name}_best.pth"
    best_val_f1 = -1.0
    best_epoch = 0
    history: List[Dict[str, Any]] = []

    def _run_phase(phase_name: str, n_epochs: int, epoch_offset: int, optimizer: torch.optim.Optimizer, scheduler: Any) -> None:
        nonlocal best_val_f1, best_epoch
        for local_ep in range(1, n_epochs + 1):
            ep_idx = epoch_offset + local_ep
            t0 = time.time()
            ep_items = sample_balanced_epoch_items(pools, samples_per_class=samples_per_class, epoch_seed=SEED + ep_idx * 1009)
            ds = MultiDomainTrainDataset(ep_items, bg_patches, epoch_seed=SEED + ep_idx * 7919)
            loader = DataLoader(
                ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=(device.type == "cuda")
            )

            model.train()
            optimizer.zero_grad()
            total_loss = 0.0
            correct = 0
            total = 0

            for step, (x, y) in enumerate(loader, start=1):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    logits = model(x)
                    loss = criterion(logits, y) / accum_steps

                scaler.scale(loss).backward()
                if (step % accum_steps == 0) or (step == len(loader)):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

                total_loss += float(loss.item() * accum_steps) * x.size(0)
                correct += int((logits.argmax(dim=1) == y).sum().item())
                total += int(x.size(0))

            scheduler.step()
            train_acc = round(100.0 * correct / max(total, 1), 2)
            train_loss = round(total_loss / max(total, 1), 4)
            val_acc, val_f1 = evaluate_val_unified(model, val_paths, val_labels, device)
            dur = round(time.time() - t0, 1)

            history.append({
                "epoch": ep_idx,
                "phase": phase_name,
                "duration_s": dur,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
            })

            mark = ""
            if phase_name == "P2" and val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = ep_idx
                torch.save({
                    "arch": arch_name,
                    "epoch": ep_idx,
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                    "dropout": 0.3,
                    "model_state_dict": model.state_dict(),
                }, ckpt_path)
                mark = " *BEST*"
            elif phase_name == "P1" and not ckpt_path.exists() and val_f1 > best_val_f1:
                # Fallback checkpoint only until P2 produces first full checkpoint
                torch.save({
                    "arch": arch_name,
                    "epoch": ep_idx,
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                    "dropout": 0.3,
                    "model_state_dict": model.state_dict(),
                }, ckpt_path)

            print(
                f"  [{phase_name} Ep {ep_idx:2d}] {dur:5.1f}s | Loss {train_loss:.3f} | "
                f"Train {train_acc:5.2f}% | Val Acc {val_acc:5.2f}% | Val Macro-F1 {val_f1:5.2f}%{mark}"
            )

    # Phase 1: Frozen backbone head warmup
    head_params = set_backbone_grad(model, arch_name, trainable=False)
    opt_p1 = torch.optim.AdamW(head_params, lr=1e-3, weight_decay=1e-4)
    sch_p1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p1, T_max=p1_epochs)
    _run_phase("P1", p1_epochs, 0, opt_p1, sch_p1)

    # Phase 2: Full differential fine-tuning (reset best_val_f1 so P2 selects best unfrozen epoch)
    best_val_f1 = -1.0
    head_params = set_backbone_grad(model, arch_name, trainable=True)
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    bb_lr, hd_lr = (2e-4, 5e-4) if arch_name == "yolov8n_cls" else (8e-5, 3e-4)
    opt_p2 = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": bb_lr},
            {"params": head_params, "lr": hd_lr},
        ],
        weight_decay=1e-4,
    )
    sch_p2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p2, T_max=p2_epochs)
    _run_phase("P2", p2_epochs, p1_epochs, opt_p2, sch_p2)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return ckpt_path, {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-train", action="store_true", help="Evaluate already-saved fair checkpoints.")
    parser.add_argument("--archs", nargs="+", default=ARCH_ORDER, choices=ARCH_ORDER)
    args = parser.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 2] Unified 4-Model Training & 5-Scenario Evaluation on {device}")

    class_to_idx, _, scenarios = build_5_scenarios(device)
    coverage_sets = get_domain_coverage_sets(class_to_idx)
    pools, val_items = build_training_pools_and_val(class_to_idx)
    bg_patches = load_bg_patches()

    val_paths = [p for p, _ in val_items]
    val_labels = np.array([y for _, y in val_items], dtype=np.int64)
    print(f"[Stage 2] Val Unified: {len(val_paths)} imgs across {len(set(val_labels.tolist()))} classes | Bg patches: {len(bg_patches)}")

    FAIR_PROBS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(FAIR_PROBS_CACHE_DIR / "val_unified_labels.npy", val_labels)
    for sc_k in SCENARIO_KEYS:
        np.save(FAIR_PROBS_CACHE_DIR / f"{sc_k}_labels.npy", scenarios[sc_k]["labels"])

    existing_models: Dict[str, Any] = {}
    if OUT_JSON.exists() and args.skip_train:
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            prev = json.load(f)
        for m in prev.get("models", []):
            existing_models[m["arch"]] = m

    for arch_name in args.archs:
        ckpt_path = ROOT_DIR / "models" / f"fair_{arch_name}_best.pth"
        if not args.skip_train or not ckpt_path.exists():
            ckpt_path, train_info = train_one_architecture(
                arch_name=arch_name,
                pools=pools,
                val_paths=val_paths,
                val_labels=val_labels,
                bg_patches=bg_patches,
                device=device,
            )
        else:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            train_info = {
                "best_epoch": ckpt.get("epoch", 0),
                "best_val_macro_f1": ckpt.get("val_macro_f1", 0.0),
                "history": existing_models.get(arch_name, {}).get("training", {}).get("history", []),
            }

        model = load_arch_checkpoint(arch_name, ckpt_path, device)
        profile = benchmark_torch_latency(model, ckpt_path, device)
        prob_dir = FAIR_PROBS_CACHE_DIR / arch_name
        prob_dir.mkdir(parents=True, exist_ok=True)

        # Cache validation predictions (clean & flip TTA) for Stage 4 meta-learning
        val_raw = predict_probs_torch(model, val_paths, device=device, batch_size=64, tta_flip=False)
        val_tta = predict_probs_torch(model, val_paths, device=device, batch_size=64, tta_flip=True)
        np.save(prob_dir / "val_unified_raw.npy", val_raw.astype(np.float16))
        np.save(prob_dir / "val_unified_raw_tta.npy", val_tta.astype(np.float16))

        infer_fn = lambda paths, tta=False, m=model: predict_probs_torch(
            m, paths, device=device, batch_size=64, tta_flip=tta
        )
        eval_res = evaluate_predictor_across_scenarios(
            infer_fn, scenarios, coverage_sets, tta_flip=True, save_probs_prefix=prob_dir
        )

        print(f"\n[Summary {ARCH_DISPLAY[arch_name]} | Best Ep {train_info['best_epoch']} | Params {profile['params']:,} | GPU {profile['gpu_latency_ms']}ms | CPU {profile['cpu_latency_ms']}ms]")
        for sc_k in SCENARIO_KEYS:
            b = eval_res[sc_k]["before_yolo"]
            a = eval_res[sc_k]["after_yolo_area_tta"]
            print(
                f"  - {sc_k:25s}: Before {b['top1_acc']:5.2f}% | "
                f"After YOLO Area+TTA {a['top1_acc']:5.2f}% (F1 {a['macro_f1']:5.2f}%)"
            )

        avg_raw = round(sum(eval_res[k]["before_yolo"]["top1_acc"] for k in SCENARIO_KEYS) / len(SCENARIO_KEYS), 2)
        avg_yolo_tta = round(sum(eval_res[k]["after_yolo_area_tta"]["top1_acc"] for k in SCENARIO_KEYS) / len(SCENARIO_KEYS), 2)

        existing_models[arch_name] = {
            "arch": arch_name,
            "display_name": ARCH_DISPLAY[arch_name],
            "ckpt_rel": str(ckpt_path.relative_to(ROOT_DIR)),
            "profile": profile,
            "training": train_info,
            "macro_avg_top1_before_yolo": avg_raw,
            "macro_avg_top1_after_yolo_tta": avg_yolo_tta,
            "scenarios": eval_res,
        }

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Save incrementally after every architecture finishes so long runs remain resumable
        ordered_models = [existing_models[a] for a in ARCH_ORDER if a in existing_models]
        payload = {
            "stage": "stage2_fair_same_data",
            "elapsed_s": round(time.time() - t_start, 1),
            "train_config": {
                "samples_per_class_per_epoch": 220,
                "total_samples_per_epoch": 220 * 38,
                "p1_epochs": 2,
                "p2_epochs": 9,
                "effective_batch_size": 64,
                "val_unified_count": len(val_paths),
            },
            "models": ordered_models,
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\n[Stage 2] Finished cleanly in {round(time.time() - t_start, 1)}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
