"""Exp 10: Fair 2-Stage Curriculum Feature Learning & Clean High-Res Field Data
across ALL 4 architectures (ResNet-18, EfficientNet-B0, ConvNeXt-Tiny, YOLOv8n-Cls; no ResNet-50).

Motivation from Diagnostic Audit:
1. Stage 3 proved classifier heads (k-NN, LogReg, LinearSVC, RF) cannot beat the neural head when
   the backbone features themselves are noisy -> bottleneck is Backbone Feature Extraction.
2. Why were Stage-2 features degraded on Lab (87-92% vs 98-99%) and YOLOv8n (53.6% vs 76.1%)?
   - `data_plantdoc_leaves/train_split` has median min-side = 64px (61.8% < 80px blurry crops)!
   - By contrast, full `data_plantdoc/train` has median min-side = 614px (0% < 80px), and PlantWild = 480px.
   - Stage 2 trained cold from ImageNet directly on heavy noise + 64px fragments with only ~4% clean Lab imgs.
3. Fix tested fairly on all 4 models:
   - Strict MD5 deduplication against all 5 test sets (removes 19 exact overlaps in raw PlantDoc train).
   - Stage A (4 epochs): Master all 38 clean disease symptoms on `data_v2/train`.
   - Stage B (9 epochs): Gentle differential-LR adaptation on sharp `data_plantdoc/train` + `PlantWild`
     + 37.5% Lab (half kept clean, half BgSwap; 75% BgSwap for the 3 Lab-only classes) + mobile noise aug.
"""

import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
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
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PLANTWILD_TRAIN_DIR,
    PLANTWILD_VAL_DIR,
    SCENARIO_KEYS,
    benchmark_torch_latency,
    build_5_scenarios,
    build_arch_model,
    collect_image_items,
    evaluate_predictor_across_scenarios,
    get_domain_coverage_sets,
    load_arch_checkpoint,
    predict_probs_torch,
)
from scripts.mobile_preprocessing_tri import RandomGaussianNoisePIL
from scripts.run_fair_stage2_same_data import (
    ARCH_DISPLAY,
    ARCH_ORDER,
    evaluate_val_unified,
    load_bg_patches,
    set_backbone_grad,
    swap_studio_background_pil,
)

PLANTDOC_RAW_TRAIN_DIR = ROOT_DIR / "data_plantdoc" / "train"
EXP10_PROBS_DIR = ROOT_DIR / "datav4" / "exp10_probs_cache"
OUT_JSON = ROOT_DIR / "notebooks" / "eda_reports" / "exp10_curriculum_clean_features.json"


def compute_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def collect_test_md5_blacklist(scenarios: Dict[str, Dict[str, Any]]) -> Set[str]:
    """Hash every test image across the 5 scenarios to guarantee 0.0% byte-level leakage."""
    blacklist: Set[str] = set()
    for key in ["dataset_v2", "plantdoc", "plantwild_test", "internet"]:
        for p in scenarios[key]["paths"]:
            blacklist.add(compute_md5(p))
    return blacklist


def build_clean_pools_and_val(
    class_to_idx: Dict[str, int], test_md5s: Set[str]
) -> Tuple[Dict[int, Dict[str, List[Path]]], List[Tuple[Path, int]], int]:
    """Build leak-free pools using sharp `data_plantdoc/train` (614px) instead of 64px leaf fragments."""
    n_cls = len(class_to_idx)
    pools: Dict[int, Dict[str, List[Path]]] = {c: {"lab": [], "pd_full": [], "pw": []} for c in range(n_cls)}
    val_items: List[Tuple[Path, int]] = []
    removed_dups = 0

    # 1. Lab data_v2/train (reserve first 15/class for val_unified, rest for training)
    lab_by_cls: Dict[int, List[Path]] = {c: [] for c in range(n_cls)}
    for p, y in collect_image_items(LAB_TRAIN_DIR, class_to_idx):
        if compute_md5(p) in test_md5s:
            removed_dups += 1
            continue
        lab_by_cls[y].append(p)
    for c, plist in lab_by_cls.items():
        for vp in plist[:15]:
            val_items.append((vp, c))
        pools[c]["lab"] = plist[15:]

    # 2. Sharp full-scene data_plantdoc/train (reserve 10% up to 8/class for val, rest for train)
    pd_by_cls: Dict[int, List[Path]] = {}
    for p, y in collect_image_items(PLANTDOC_RAW_TRAIN_DIR, class_to_idx):
        if compute_md5(p) in test_md5s:
            removed_dups += 1
            continue
        pd_by_cls.setdefault(y, []).append(p)
    for c, plist in sorted(pd_by_cls.items()):
        n_val = max(2, min(8, len(plist) // 10))
        for vp in plist[:n_val]:
            val_items.append((vp, c))
        pools[c]["pd_full"] = plist[n_val:]

    # 3. PlantWild train & val
    for p, y in collect_image_items(PLANTWILD_TRAIN_DIR, class_to_idx):
        if compute_md5(p) in test_md5s:
            removed_dups += 1
            continue
        pools[y]["pw"].append(p)
    for p, y in collect_image_items(PLANTWILD_VAL_DIR, class_to_idx):
        if compute_md5(p) not in test_md5s:
            val_items.append((p, y))

    return pools, val_items, removed_dups


def sample_stage_a_lab_items(
    pools: Dict[int, Dict[str, List[Path]]], per_class: int, epoch_seed: int
) -> List[Tuple[Path, int]]:
    rng = random.Random(epoch_seed)
    items: List[Tuple[Path, int]] = []
    for c, src in sorted(pools.items()):
        plist = src["lab"]
        chosen = rng.sample(plist, per_class) if len(plist) >= per_class else rng.choices(plist, k=per_class)
        items.extend((p, c) for p in chosen)
    rng.shuffle(items)
    return items


def sample_stage_b_curriculum_items(
    pools: Dict[int, Dict[str, List[Path]]], per_class: int, epoch_seed: int
) -> List[Tuple[Path, int, float]]:
    """Return (path, label, bgswap_prob) tuples keeping clean Lab retention + sharp Field scenes."""
    rng = random.Random(epoch_seed)
    items: List[Tuple[Path, int, float]] = []
    for c, src in sorted(pools.items()):
        has_pw = len(src["pw"]) > 0
        has_pd = len(src["pd_full"]) > 0
        if has_pw and has_pd:
            n_pw, n_pd = int(round(per_class * 0.44)), int(round(per_class * 0.19))
            n_lab = per_class - n_pw - n_pd  # ~37% Lab (half clean, half BgSwap)
            bg_p = 0.50
        elif has_pw:
            n_pw, n_pd = int(round(per_class * 0.62)), 0
            n_lab = per_class - n_pw
            bg_p = 0.50
        elif has_pd:
            n_pw, n_pd = 0, int(round(per_class * 0.55))
            n_lab = per_class - n_pd
            bg_p = 0.50
        else:
            # 3 Lab-only classes: stronger BgSwap so outdoor internet generalizes while keeping 25% clean Lab
            n_pw, n_pd, n_lab = 0, 0, per_class
            bg_p = 0.75

        for tag, cnt, sp in [("pw", n_pw, 0.0), ("pd_full", n_pd, 0.0), ("lab", n_lab, bg_p)]:
            plist = src[tag]
            if cnt > 0 and plist:
                chosen = rng.sample(plist, cnt) if len(plist) >= cnt else rng.choices(plist, k=cnt)
                items.extend((p, c, sp) for p in chosen)
    rng.shuffle(items)
    return items


class StageACleanLabDataset(Dataset):
    def __init__(self, items: Sequence[Tuple[Path, int]]) -> None:
        self.items = list(items)
        self.tf = transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.2),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        p, y = self.items[idx]
        with Image.open(p) as im:
            return self.tf(im.convert("RGB")), y


class StageBFieldAdaptDataset(Dataset):
    def __init__(
        self,
        items: Sequence[Tuple[Path, int, float]],
        bg_patches: Sequence[np.ndarray],
        epoch_seed: int,
    ) -> None:
        self.items = list(items)
        self.bg_patches = bg_patches
        self.base_seed = epoch_seed
        self.tf = transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.55, 1.0), ratio=(0.80, 1.25)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.2),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.42, contrast=0.38, saturation=0.25, hue=0.03),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.5, 1.8))], p=0.20),
            RandomGaussianNoisePIL(sigma_min=5.0, sigma_max=18.0, p=0.35),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.15, scale=(0.03, 0.14), value=0.0),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        p, y, swap_p = self.items[idx]
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if swap_p > 0.0:
                rng = random.Random(self.base_seed + idx * 2654435761)
                if rng.random() < swap_p:
                    rgb = swap_studio_background_pil(rgb, self.bg_patches, rng)
            return self.tf(rgb), y


def train_curriculum_arch(
    arch_name: str,
    pools: Dict[int, Dict[str, List[Path]]],
    val_paths: Sequence[Path],
    val_labels: np.ndarray,
    bg_patches: Sequence[np.ndarray],
    device: torch.device,
) -> Tuple[Path, Dict[str, Any]]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    is_yolo = arch_name == "yolov8n_cls"
    print(f"\n=== [Exp 10 Curriculum] {ARCH_DISPLAY[arch_name]} (Stage A: 4 ep Clean Lab -> Stage B: 9 ep Sharp Field) ===", flush=True)
    model = build_arch_model(arch_name, num_classes=38, pretrained=True, dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    ckpt_path = ROOT_DIR / "models" / f"exp10_{arch_name}_curriculum_best.pth"
    history: List[Dict[str, Any]] = []

    def _step_epoch(loader: DataLoader, opt: torch.optim.Optimizer) -> Tuple[float, float]:
        model.train()
        tot_loss, ok, tot = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.item()) * x.size(0)
            ok += int((logits.argmax(1) == y).sum().item())
            tot += int(x.size(0))
        return round(tot_loss / max(tot, 1), 4), round(100.0 * ok / max(tot, 1), 2)

    # --- STAGE A: Clean Lab Symptom Mastery (1 ep head warmup + 3 ep full) ---
    head_params = set_backbone_grad(model, arch_name, trainable=False)
    opt_a1 = torch.optim.AdamW(head_params, lr=2e-3 if is_yolo else 1.5e-3, weight_decay=1e-4)
    t0 = time.time()
    ds_a1 = StageACleanLabDataset(sample_stage_a_lab_items(pools, 180, SEED + 101))
    tl, ta = _step_epoch(DataLoader(ds_a1, batch_size=64, shuffle=True, num_workers=4, pin_memory=True), opt_a1)
    va, vf1 = evaluate_val_unified(model, val_paths, val_labels, device)
    print(f"  [StageA-Head Ep 1] {time.time()-t0:4.1f}s | Train {ta:5.2f}% | Val Acc {va:5.2f}% | Val F1 {vf1:5.2f}%", flush=True)
    history.append({"epoch": 1, "stage": "A_head", "train_loss": tl, "train_acc": ta, "val_acc": va, "val_macro_f1": vf1})

    head_params = set_backbone_grad(model, arch_name, trainable=True)
    head_ids = {id(p) for p in head_params}
    bb_params = [p for p in model.parameters() if id(p) not in head_ids]
    opt_a2 = torch.optim.AdamW(
        [{"params": bb_params, "lr": 4e-4 if is_yolo else 1.5e-4}, {"params": head_params, "lr": 1e-3 if is_yolo else 4e-4}],
        weight_decay=1e-4,
    )
    sch_a2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a2, T_max=3)
    for ep_a in range(2, 5):
        t0 = time.time()
        ds_a = StageACleanLabDataset(sample_stage_a_lab_items(pools, 180, SEED + ep_a * 101))
        tl, ta = _step_epoch(DataLoader(ds_a, batch_size=64, shuffle=True, num_workers=4, pin_memory=True), opt_a2)
        sch_a2.step()
        va, vf1 = evaluate_val_unified(model, val_paths, val_labels, device)
        print(f"  [StageA-Full Ep {ep_a}] {time.time()-t0:4.1f}s | Train {ta:5.2f}% | Val Acc {va:5.2f}% | Val F1 {vf1:5.2f}%", flush=True)
        history.append({"epoch": ep_a, "stage": "A_full", "train_loss": tl, "train_acc": ta, "val_acc": va, "val_macro_f1": vf1})

    # --- STAGE B: Sharp Field + Clean/BgSwap Lab + Mobile Noise Adaptation (9 epochs) ---
    opt_b = torch.optim.AdamW(
        [{"params": bb_params, "lr": 1.8e-4 if is_yolo else 5e-5}, {"params": head_params, "lr": 4.5e-4 if is_yolo else 2e-4}],
        weight_decay=1e-4,
    )
    sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=9, eta_min=1e-6)
    best_f1, best_ep = -1.0, 0

    for idx_b in range(1, 10):
        ep_global = 4 + idx_b
        t0 = time.time()
        items_b = sample_stage_b_curriculum_items(pools, 240, SEED + ep_global * 1301)
        ds_b = StageBFieldAdaptDataset(items_b, bg_patches, SEED + ep_global * 7919)
        tl, ta = _step_epoch(DataLoader(ds_b, batch_size=64, shuffle=True, num_workers=4, pin_memory=True), opt_b)
        sch_b.step()
        va, vf1 = evaluate_val_unified(model, val_paths, val_labels, device)
        dur = round(time.time() - t0, 1)
        mark = ""
        if vf1 > best_f1:
            best_f1, best_ep = vf1, ep_global
            torch.save({
                "arch": arch_name, "epoch": ep_global, "val_acc": va, "val_macro_f1": vf1,
                "dropout": 0.3, "model_state_dict": model.state_dict(),
            }, ckpt_path)
            mark = " *BEST*"
        print(f"  [StageB Ep {ep_global:2d}/13] {dur:4.1f}s | Train {ta:5.2f}% | Val Acc {va:5.2f}% | Val F1 {vf1:5.2f}%{mark}", flush=True)
        history.append({"epoch": ep_global, "stage": "B_field", "duration_s": dur, "train_loss": tl, "train_acc": ta, "val_acc": va, "val_macro_f1": vf1})

    del model
    torch.cuda.empty_cache()
    return ckpt_path, {"best_epoch": best_ep, "best_val_macro_f1": best_f1, "history": history}


def main() -> None:
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c2i, _, scenarios = build_5_scenarios(device)
    cov = get_domain_coverage_sets(c2i)
    test_md5s = collect_test_md5_blacklist(scenarios)
    pools, val_items, removed_dups = build_clean_pools_and_val(c2i, test_md5s)
    bg_patches = load_bg_patches()

    val_paths = [p for p, _ in val_items]
    val_labels = np.array([y for _, y in val_items], dtype=np.int64)
    print(f"[Exp 10] Removed {removed_dups} exact MD5 test overlaps from training pools | Val Unified: {len(val_paths)} imgs", flush=True)

    EXP10_PROBS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EXP10_PROBS_DIR / "val_unified_labels.npy", val_labels)
    for sc_k in SCENARIO_KEYS:
        np.save(EXP10_PROBS_DIR / f"{sc_k}_labels.npy", scenarios[sc_k]["labels"])

    try:
        import wandb
        os.environ.setdefault("WANDB_MODE", "offline")
        wrun = wandb.init(project="plant-disease-fair-bench", name="exp10_curriculum_clean_4models", mode="offline")
    except Exception:
        wrun = None

    stage2_ref = json.loads((ROOT_DIR / "notebooks" / "eda_reports" / "fair_stage2_same_data.json").read_text(encoding="utf-8"))
    s2_map = {m["arch"]: m for m in stage2_ref["models"]}

    out_models = []
    for arch in ARCH_ORDER:
        ckpt_path, tr_info = train_curriculum_arch(arch, pools, val_paths, val_labels, bg_patches, device)
        model = load_arch_checkpoint(arch, ckpt_path, device)
        prob_dir = EXP10_PROBS_DIR / arch
        prob_dir.mkdir(parents=True, exist_ok=True)

        val_tta = predict_probs_torch(model, val_paths, device=device, batch_size=64, tta_flip=True)
        np.save(prob_dir / "val_unified_raw_tta.npy", val_tta.astype(np.float16))

        fn = lambda paths, tta=False, m=model: predict_probs_torch(m, paths, device=device, batch_size=64, tta_flip=tta)
        ev = evaluate_predictor_across_scenarios(fn, scenarios, cov, tta_flip=True, save_probs_prefix=prob_dir)

        avg_b = round(float(np.mean([ev[k]["before_yolo_tta"]["top1_acc"] for k in SCENARIO_KEYS])), 2)
        avg_a = round(float(np.mean([ev[k]["after_yolo_area_tta"]["top1_acc"] for k in SCENARIO_KEYS])), 2)
        old_b = round(float(np.mean([s2_map[arch]["scenarios"][k]["before_yolo_tta"]["top1_acc"] for k in SCENARIO_KEYS])), 2)
        old_a = s2_map[arch]["macro_avg_top1_after_yolo_tta"]

        print(f"\n>>> [Exp 10 vs Stage 2 | {arch}] Before+TTA: {old_b:.2f}% -> {avg_b:.2f}% ({avg_b-old_b:+.2f}) | "
              f"After YOLO+TTA: {old_a:.2f}% -> {avg_a:.2f}% ({avg_a-old_a:+.2f})", flush=True)
        for k in SCENARIO_KEYS:
            print(f"    {k:25s}: Stage2 {s2_map[arch]['scenarios'][k]['after_yolo_area_tta']['top1_acc']:5.2f}% -> "
                  f"Exp10 Before {ev[k]['before_yolo_tta']['top1_acc']:5.2f}% | YOLO+TTA {ev[k]['after_yolo_area_tta']['top1_acc']:5.2f}%", flush=True)

        if wrun is not None:
            wrun.log({f"{arch}/exp10_avg_before_tta": avg_b, f"{arch}/exp10_avg_yolo_tta": avg_a})

        out_models.append({
            "arch": arch,
            "display_name": ARCH_DISPLAY[arch],
            "training": tr_info,
            "stage2_avg_before_tta": old_b,
            "stage2_avg_after_yolo_tta": old_a,
            "exp10_avg_before_tta": avg_b,
            "exp10_avg_after_yolo_tta": avg_a,
            "scenarios": ev,
        })
        del model
        torch.cuda.empty_cache()

        OUT_JSON.write_text(json.dumps({
            "experiment": "exp10_curriculum_clean_features",
            "removed_md5_test_overlaps": removed_dups,
            "val_unified_count": len(val_paths),
            "elapsed_s": round(time.time() - t_start, 1),
            "models": out_models,
        }, indent=2), encoding="utf-8")

    if wrun is not None:
        wrun.finish()
    print(f"\n[Exp 10] All 4 models completed in {time.time()-t_start:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
