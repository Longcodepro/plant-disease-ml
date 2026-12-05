"""Exp 8: lower the Stage-1 YOLO confidence threshold (0.30 -> 0.10, 0.05) on the
Mobile Stress scenario only. Same 4 fair models. Question: does detecting more leaves
on dark/noisy photos raise accuracy?
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.exp1_utils import ensure_yolo_crops
from scripts.fair_eval_engine import (
    build_5_scenarios, evaluate_predictor_across_scenarios, get_domain_coverage_sets,
    load_arch_checkpoint, predict_probs_torch, SCENARIO_KEYS,
)
from scripts.run_fair_stage2_same_data import ARCH_ORDER

OUT_JSON = ROOT_DIR / "notebooks" / "eda_reports" / "exp8_yolo_threshold_results.json"
KEY = "dataset_v2_mobile_stress"


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c2i, _, scenarios = build_5_scenarios(device)
    cov = get_domain_coverage_sets(c2i)
    base = scenarios[KEY]
    models = {a: load_arch_checkpoint(a, ROOT_DIR / "models" / f"fair_{a}_best.pth", device) for a in ARCH_ORDER}
    res = {}
    for conf in [0.30, 0.10, 0.05]:
        meta = base["yolo_meta"] if conf == 0.30 else ensure_yolo_crops(f"{KEY}_conf{int(conf*100):02d}", base["items"], device=device, conf_thres=conf)
        sc = {KEY: {**base, "yolo_meta": meta}}
        res[str(conf)] = {"detect_pct": meta["yolo_detected_pct"], "total_crops": meta["total_crops"], "models": {}}
        for a, m in models.items():
            fn = lambda paths, tta=False, mm=m: predict_probs_torch(mm, paths, device=device, batch_size=64, tta_flip=tta)
            # evaluate only the stress scenario
            import scripts.fair_eval_engine as fe
            old = fe.SCENARIO_KEYS
            fe.SCENARIO_KEYS = [KEY]
            try:
                r = evaluate_predictor_across_scenarios(fn, sc, cov, tta_flip=True)[KEY]
            finally:
                fe.SCENARIO_KEYS = old
            res[str(conf)]["models"][a] = r
            print(f"conf={conf} detect={meta['yolo_detected_pct']}% crops={meta['total_crops']} {a}: "
                  f"Before+TTA {r['before_yolo_tta']['top1_acc']}% | After YOLO+TTA {r['after_yolo_area_tta']['top1_acc']}%", flush=True)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Exp8] done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
