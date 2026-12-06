"""Exp 9: ConvNeXt-Tiny retrained with STRONGER augmentation. Only the augmentation
changes (TrivialAugmentWide, smaller crops, more erasing); data, schedule, seed, LR identical
to the fair Stage-2 run so the comparison is clean.
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import scripts.run_fair_stage2_same_data as s2
from scripts.fair_eval_engine import (
    IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, SCENARIO_KEYS, build_5_scenarios,
    evaluate_predictor_across_scenarios, get_domain_coverage_sets, load_arch_checkpoint,
    predict_probs_torch,
)
from scripts.mobile_preprocessing_tri import RandomGaussianNoisePIL

ARCH = "convnext_tiny"
BASE_CKPT = ROOT_DIR / "models" / f"fair_{ARCH}_best.pth"
BACKUP = ROOT_DIR / "models" / f"fair_{ARCH}_best_baseline_backup.pth"
NEW_CKPT = ROOT_DIR / "models" / "exp9_convnext_strong_aug_best.pth"
OUT_JSON = ROOT_DIR / "notebooks" / "eda_reports" / "exp9_strong_aug_results.json"


class StrongDS(s2.MultiDomainTrainDataset):
    def __init__(self, items, bg_patches, epoch_seed):
        super().__init__(items, bg_patches, epoch_seed)
        self.geom_color_tf = transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.35, 1.0), ratio=(0.75, 1.33)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.2),
            transforms.TrivialAugmentWide(),
            transforms.ColorJitter(brightness=0.5, contrast=0.45, saturation=0.3, hue=0.03),
            RandomGaussianNoisePIL(sigma_min=5.0, sigma_max=20.0, p=0.40),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.30, scale=(0.03, 0.20), value=0.0),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])


def main():
    t0 = time.time()
    device = torch.device("cuda")
    c2i, _, scenarios = build_5_scenarios(device)
    cov = get_domain_coverage_sets(c2i)
    pools, val_items = s2.build_training_pools_and_val(c2i)
    val_paths = [p for p, _ in val_items]
    val_labels = np.array([y for _, y in val_items], dtype=np.int64)
    bg = s2.load_bg_patches()

    shutil.copy2(BASE_CKPT, BACKUP)
    s2.MultiDomainTrainDataset = StrongDS
    try:
        _, info = s2.train_one_architecture(ARCH, pools, val_paths, val_labels, bg, device)
        shutil.move(str(BASE_CKPT), str(NEW_CKPT))
    finally:
        shutil.copy2(BACKUP, BASE_CKPT)  # always restore baseline
        BACKUP.unlink(missing_ok=True)

    model = load_arch_checkpoint(ARCH, NEW_CKPT, device)
    fn = lambda paths, tta=False, m=model: predict_probs_torch(m, paths, device=device, batch_size=64, tta_flip=tta)
    r = evaluate_predictor_across_scenarios(fn, scenarios, cov, tta_flip=True)
    for k in SCENARIO_KEYS:
        print(f"{k}: Before+TTA {r[k]['before_yolo_tta']['top1_acc']} | After YOLO+TTA {r[k]['after_yolo_area_tta']['top1_acc']}", flush=True)
    avg_b = np.mean([r[k]["before_yolo_tta"]["top1_acc"] for k in SCENARIO_KEYS])
    avg_a = np.mean([r[k]["after_yolo_area_tta"]["top1_acc"] for k in SCENARIO_KEYS])
    print(f"AVG Before+TTA {avg_b:.2f} | After YOLO+TTA {avg_a:.2f} | best val F1 {info['best_val_macro_f1']}", flush=True)
    OUT_JSON.write_text(json.dumps({"train": info, "scenarios": r, "avg_before_tta": avg_b, "avg_after_yolo_tta": avg_a}, indent=2), encoding="utf-8")
    print(f"[Exp9] done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
