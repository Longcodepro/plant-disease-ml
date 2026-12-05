"""Exp 7: Does Tri's MobileLeafPreprocessor (LAB bilateral + CLAHE + adaptive unsharp)
applied BEFORE Stage-1 YOLO and the classifiers help? Same 4 fair models, same 5 scenarios.
Logs to wandb in offline mode (no network) and to a JSON report.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.exp1_utils import ensure_yolo_crops
from scripts.fair_eval_engine import (
    SCENARIO_KEYS, build_5_scenarios, evaluate_predictor_across_scenarios,
    get_domain_coverage_sets, load_arch_checkpoint, predict_probs_torch,
)
from scripts.mobile_preprocessing_tri import MobileLeafPreprocessor
from scripts.run_fair_stage2_same_data import ARCH_ORDER

PRE_DIR = ROOT_DIR / "datav4" / "preproc_scenarios"
OUT_JSON = ROOT_DIR / "notebooks" / "eda_reports" / "exp7_preprocessing_results.json"


def build_preprocessed(scenarios, device):
    pre = MobileLeafPreprocessor()
    out = {}
    for key in SCENARIO_KEYS:
        sc = scenarios[key]
        d = PRE_DIR / key
        d.mkdir(parents=True, exist_ok=True)
        new_items = []
        for i, (p, y) in enumerate(sc["items"]):
            q = d / f"{i:05d}.png"
            if not q.exists():
                with Image.open(p) as im:
                    pre(im.convert("RGB")).save(q)
            new_items.append((q, y))
        meta = ensure_yolo_crops(f"{key}_pre", new_items, device=device, conf_thres=0.30)
        out[key] = {
            "items": new_items, "paths": [q for q, _ in new_items], "labels": sc["labels"],
            "yolo_meta": meta, "n_images": len(new_items),
            "n_classes_present": sc["n_classes_present"],
        }
        print(f"  [{key}] YOLO detect raw {sc['yolo_meta']['yolo_detected_pct']}% -> preprocessed {meta['yolo_detected_pct']}%")
    return out


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c2i, _, scenarios = build_5_scenarios(device)
    cov = get_domain_coverage_sets(c2i)
    print("[Exp7] Building preprocessed scenarios + YOLO crops")
    pre_sc = build_preprocessed(scenarios, device)

    try:
        import wandb
        os.environ.setdefault("WANDB_MODE", "offline")
        run = wandb.init(project="plant-disease-fair-bench", name="exp7_preprocessing", mode="offline")
    except Exception as e:
        print("wandb unavailable:", e)
        run = None

    res = {"yolo_detect_pct": {k: {"raw": scenarios[k]["yolo_meta"]["yolo_detected_pct"],
                                    "pre": pre_sc[k]["yolo_meta"]["yolo_detected_pct"]} for k in SCENARIO_KEYS},
           "models": {}}
    for arch in ARCH_ORDER:
        model = load_arch_checkpoint(arch, ROOT_DIR / "models" / f"fair_{arch}_best.pth", device)
        fn = lambda paths, tta=False, m=model: predict_probs_torch(m, paths, device=device, batch_size=64, tta_flip=tta)
        r = evaluate_predictor_across_scenarios(fn, pre_sc, cov, tta_flip=True)
        res["models"][arch] = r
        avg_b = np.mean([r[k]["before_yolo_tta"]["top1_acc"] for k in SCENARIO_KEYS])
        avg_a = np.mean([r[k]["after_yolo_area_tta"]["top1_acc"] for k in SCENARIO_KEYS])
        print(f"[{arch}] preprocessed: Before+TTA {avg_b:.2f}% | After YOLO+TTA {avg_a:.2f}% | " +
              " ".join(f"{k}={r[k]['after_yolo_area_tta']['top1_acc']}" for k in SCENARIO_KEYS))
        if run is not None:
            run.log({f"{arch}/avg_before_tta": avg_b, f"{arch}/avg_after_yolo_tta": avg_a})
        del model
        torch.cuda.empty_cache()
    if run is not None:
        run.finish()
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Exp7] done in {time.time()-t0:.0f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
