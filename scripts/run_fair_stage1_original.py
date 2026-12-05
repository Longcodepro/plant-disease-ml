"""Stage 1: Unbiased 5-scenario audit of all 7 original team model checkpoints
(Long's ResNet-18 & YOLOv8n-Cls, Tri's EfficientNet-B0, Khoi's ConvNeXt-Tiny INT8 ONNX).
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from scripts.fair_eval_engine import (
    SCENARIO_KEYS,
    benchmark_onnx_latency,
    benchmark_torch_latency,
    build_5_scenarios,
    evaluate_predictor_across_scenarios,
    get_domain_coverage_sets,
    load_arch_checkpoint,
    predict_probs_onnx,
    predict_probs_torch,
)
from scripts.mobile_preprocessing_tri import MobileLeafPreprocessor

OUT_JSON = ROOT_DIR / "notebooks" / "eda_reports" / "fair_stage1_original_models.json"


def get_team_model_registry() -> List[Dict[str, Any]]:
    """Return uniform specification table for the 7 existing team models (no ResNet-50)."""
    return [
        {
            "id": "resnet18_lab_run02",
            "display_name": "ResNet-18 Lab (run_02)",
            "author": "Long",
            "arch": "resnet18",
            "kind": "torch",
            "path": ROOT_DIR / "models" / "resnet18_long_v2_run_02.pth",
            "use_mobile_preproc": False,
            "notes": "Retrained cleanly on PlantVillage v2 Lab data (Before Stage 2 adaptation).",
        },
        {
            "id": "resnet18_champion_bgswap",
            "display_name": "ResNet-18 Champion (Exp4)",
            "author": "Long",
            "arch": "resnet18",
            "kind": "torch",
            "path": ROOT_DIR / "models" / "resnet18_v2_champion_best.pth",
            "use_mobile_preproc": False,
            "notes": "PlantDoc + Lab BgSwap (14 epochs, trained before PlantWild addition).",
        },
        {
            "id": "efficientnet_b0_tri",
            "display_name": "EfficientNet-B0 Lab (Tri)",
            "author": "Tri",
            "arch": "efficientnet_b0",
            "kind": "torch",
            "path": ROOT_DIR / "models" / "team_ref" / "efficientnet_b0_tri.pth",
            "use_mobile_preproc": False,
            "notes": "Trained on PlantVillage data/train with standard transforms.",
        },
        {
            "id": "efficientnet_b0_robust_tri",
            "display_name": "EfficientNet-B0 MobileRobust (Tri)",
            "author": "Tri",
            "arch": "efficientnet_b0",
            "kind": "torch",
            "path": ROOT_DIR / "models" / "team_ref" / "efficientnet_b0_robust_tri.pth",
            "use_mobile_preproc": True,
            "notes": "Mobile blur/lighting/noise/occlusion aug + MobileLeafPreprocessor (LAB-CLAHE + Unsharp).",
        },
        {
            "id": "convnext_tiny_khoi_int8",
            "display_name": "ConvNeXt-Tiny Lab INT8 (Khoi)",
            "author": "Khoi",
            "arch": "convnext_tiny",
            "kind": "onnx",
            "approx_params": 27849350,
            "path": ROOT_DIR / "models" / "team_ref" / "convnext_tiny_khoi_int8.onnx",
            "use_mobile_preproc": False,
            "notes": "PlantVillage INT8 dynamic quantized ONNX.",
        },
        {
            "id": "convnext_tiny_field_v2_int8",
            "display_name": "ConvNeXt-Tiny Field v2 INT8 (Khoi)",
            "author": "Khoi",
            "arch": "convnext_tiny",
            "kind": "onnx",
            "approx_params": 27849350,
            "path": ROOT_DIR / "models" / "team_ref" / "convnext_tiny_field_v2_int8.onnx",
            "use_mobile_preproc": False,
            "notes": "Field domain-adapted INT8 quantized ONNX.",
        },
        {
            "id": "yolov8n_cls_plantwild",
            "display_name": "YOLOv8n-Cls PlantWild (Exp6)",
            "author": "Long",
            "arch": "yolov8n_cls",
            "kind": "torch",
            "path": ROOT_DIR / "models" / "yolov8n_leaf_cls_plantwild_best.pth",
            "use_mobile_preproc": False,
            "notes": "YOLOv8n CSPDarknet+SPPF backbone fine-tuned on PlantWild+PlantDoc+BgSwap Lab.",
        },
    ]


def main() -> None:
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 1] Auditing 7 Original Team Models on {device}...")

    class_to_idx, _, scenarios = build_5_scenarios(device)
    coverage_sets = get_domain_coverage_sets(class_to_idx)
    preproc = MobileLeafPreprocessor()

    registry = get_team_model_registry()
    model_results: List[Dict[str, Any]] = []

    for idx, spec in enumerate(registry, start=1):
        ckpt_path = spec["path"]
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing model file: {ckpt_path}")

        pre_fn = preproc if spec["use_mobile_preproc"] else None
        print(f"\n[{idx}/{len(registry)}] {spec['display_name']} ({ckpt_path.name})")

        if spec["kind"] == "torch":
            model = load_arch_checkpoint(spec["arch"], ckpt_path, device)
            profile = benchmark_torch_latency(model, ckpt_path, device)
            infer_fn = lambda paths, tta=False, m=model, pfn=pre_fn: predict_probs_torch(
                m, paths, device=device, batch_size=64, pre_pil_fn=pfn, tta_flip=tta
            )
            eval_res = evaluate_predictor_across_scenarios(infer_fn, scenarios, coverage_sets, tta_flip=False)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            profile = benchmark_onnx_latency(ckpt_path, approx_params=spec["approx_params"])
            infer_fn = lambda paths, tta=False, op=ckpt_path, pfn=pre_fn: predict_probs_onnx(
                op, paths, batch_size=64, pre_pil_fn=pfn, tta_flip=tta
            )
            eval_res = evaluate_predictor_across_scenarios(infer_fn, scenarios, coverage_sets, tta_flip=False)

        for sc_k in SCENARIO_KEYS:
            b = eval_res[sc_k]["before_yolo"]
            a = eval_res[sc_k]["after_yolo_area"]
            print(
                f"  - {sc_k:25s}: Before {b['top1_acc']:5.2f}% (F1 {b['macro_f1']:5.2f}%) | "
                f"After YOLO {a['top1_acc']:5.2f}% (F1 {a['macro_f1']:5.2f}%)"
            )

        avg_raw = round(
            sum(eval_res[k]["before_yolo"]["top1_acc"] for k in SCENARIO_KEYS) / len(SCENARIO_KEYS), 2
        )
        avg_yolo = round(
            sum(eval_res[k]["after_yolo_area"]["top1_acc"] for k in SCENARIO_KEYS) / len(SCENARIO_KEYS), 2
        )

        model_results.append({
            "id": spec["id"],
            "display_name": spec["display_name"],
            "author": spec["author"],
            "arch": spec["arch"],
            "kind": spec["kind"],
            "path_rel": str(ckpt_path.relative_to(ROOT_DIR)),
            "use_mobile_preproc": spec["use_mobile_preproc"],
            "notes": spec["notes"],
            "profile": profile,
            "macro_avg_top1_before_yolo": avg_raw,
            "macro_avg_top1_after_yolo": avg_yolo,
            "scenarios": eval_res,
        })

    payload = {
        "stage": "stage1_original_models",
        "elapsed_s": round(time.time() - t_start, 1),
        "scenario_counts": {k: int(scenarios[k]["n_images"]) for k in SCENARIO_KEYS},
        "yolo_detection_pct": {k: float(scenarios[k]["yolo_meta"]["yolo_detected_pct"]) for k in SCENARIO_KEYS},
        "models": model_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n[Stage 1] Completed in {payload['elapsed_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
