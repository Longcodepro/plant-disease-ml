"""Stage 4: Multi-Model Ensembles & Confidence-Adaptive Raw+YOLO Blending
across all 4 Stage-2 models (ResNet-18, EfficientNet-B0, ConvNeXt-Tiny, YOLOv8n-Cls)
plus Stage-3 Multi-Backbone+Handcrafted Fusion over all 5 standardized scenarios.
"""

import json
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from scripts.exp1_utils import SEED
from scripts.fair_eval_engine import (
    FAIR_PROBS_CACHE_DIR,
    SCENARIO_KEYS,
    compute_metrics,
    get_domain_coverage_sets,
    load_class_mapping,
)
from scripts.run_fair_stage2_same_data import ARCH_ORDER

ARCH_SHORT = {
    "resnet18": "ResNet18",
    "efficientnet_b0": "EffNetB0",
    "convnext_tiny": "ConvNeXt",
    "yolov8n_cls": "YOLOv8n",
}

OUT_JSON = ROOT_DIR / "notebooks" / "eda_reports" / "fair_stage4_ensemble.json"


def load_cached_probs(name: str, key: str) -> np.ndarray:
    p = FAIR_PROBS_CACHE_DIR / name / f"{key}.npy"
    return np.load(p).astype(np.float32)


def confidence_adaptive_blend(
    p_raw: np.ndarray, p_yolo: np.ndarray, gamma: float = 1.5
) -> np.ndarray:
    """Zero-parameter dynamic view fusion: weight Global (Before YOLO) vs Local (After YOLO) by confidence^gamma."""
    conf_raw = np.max(p_raw, axis=1, keepdims=True) ** gamma
    conf_yolo = np.max(p_yolo, axis=1, keepdims=True) ** gamma
    denom = conf_raw + conf_yolo + 1e-8
    return (conf_raw * p_raw + conf_yolo * p_yolo) / denom


def fixed_blend(p_raw: np.ndarray, p_yolo: np.ndarray, w_yolo: float = 0.50) -> np.ndarray:
    return (1.0 - w_yolo) * p_raw + w_yolo * p_yolo


def fit_val_weights_nll(prob_list: Sequence[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    """Find non-negative ensemble weights summing to 1 that minimize validation log-loss."""
    m = len(prob_list)
    stacked = np.stack(prob_list, axis=0)  # [M, N, C]

    def _obj(raw_w: np.ndarray) -> float:
        w = np.exp(raw_w - np.max(raw_w))
        w = w / np.sum(w)
        blend = np.tensordot(w, stacked, axes=(0, 0))
        blend = np.clip(blend, 1e-7, 1.0)
        return float(log_loss(y_val, blend, labels=list(range(blend.shape[1]))))

    res = minimize(_obj, np.zeros(m, dtype=np.float64), method="BFGS")
    w = np.exp(res.x - np.max(res.x))
    return (w / np.sum(w)).astype(np.float32)


def evaluate_method(
    name: str,
    family: str,
    probs_by_sc: Dict[str, Tuple[np.ndarray, np.ndarray]],
    labels_by_sc: Dict[str, np.ndarray],
    coverage_sets: Dict[str, Any],
    notes: str = "",
) -> Dict[str, Any]:
    """Evaluate raw, yolo_area, fixed_50_50, and confidence_adaptive modes across 5 scenarios."""
    sc_out: Dict[str, Any] = {}
    for sc_k in SCENARIO_KEYS:
        p_r, p_y = probs_by_sc[sc_k]
        p_fix = fixed_blend(p_r, p_y, w_yolo=0.50)
        p_adp = confidence_adaptive_blend(p_r, p_y, gamma=1.5)
        y = labels_by_sc[sc_k]
        sc_out[sc_k] = {
            "before_yolo": compute_metrics(y, p_r, coverage_sets),
            "after_yolo_area": compute_metrics(y, p_y, coverage_sets),
            "dual_view_50_50": compute_metrics(y, p_fix, coverage_sets),
            "confidence_adaptive": compute_metrics(y, p_adp, coverage_sets),
        }

    avgs = {}
    for mode in ["before_yolo", "after_yolo_area", "dual_view_50_50", "confidence_adaptive"]:
        avgs[f"macro_avg_{mode}"] = round(
            sum(sc_out[k][mode]["top1_acc"] for k in SCENARIO_KEYS) / len(SCENARIO_KEYS), 2
        )

    best_mode = max(
        ["before_yolo", "after_yolo_area", "dual_view_50_50", "confidence_adaptive"],
        key=lambda m: avgs[f"macro_avg_{m}"],
    )
    print(
        f"  [{family:18s}] {name:38s} | Before {avgs['macro_avg_before_yolo']:5.2f}% | "
        f"YOLO {avgs['macro_avg_after_yolo_area']:5.2f}% | Adaptive {avgs['macro_avg_confidence_adaptive']:5.2f}% | "
        f"Internet {sc_out['internet'][best_mode]['top1_acc']:5.2f}%"
    )
    return {
        "name": name,
        "family": family,
        "notes": notes,
        "best_mode": best_mode,
        "best_macro_avg_top1": avgs[f"macro_avg_{best_mode}"],
        **avgs,
        "scenarios": sc_out,
    }


def main() -> None:
    t_start = time.time()
    print("[Stage 4] Running Multi-Model Ensemble & Confidence-Adaptive Raw+YOLO Evaluation...")

    class_to_idx, _ = load_class_mapping()
    coverage_sets = get_domain_coverage_sets(class_to_idx)

    y_val = np.load(FAIR_PROBS_CACHE_DIR / "val_unified_labels.npy").astype(np.int64)
    labels_by_sc = {
        sc_k: np.load(FAIR_PROBS_CACHE_DIR / f"{sc_k}_labels.npy").astype(np.int64)
        for sc_k in SCENARIO_KEYS
    }

    # Load cached TTA probs for all 4 architectures
    val_tta = {a: load_cached_probs(a, "val_unified_raw_tta") for a in ARCH_ORDER}
    sc_probs: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {a: {} for a in ARCH_ORDER}
    for a in ARCH_ORDER:
        for sc_k in SCENARIO_KEYS:
            sc_probs[a][sc_k] = (
                load_cached_probs(a, f"{sc_k}_raw_tta"),
                load_cached_probs(a, f"{sc_k}_yolo_area_tta"),
            )

    entries: List[Dict[str, Any]] = []

    # 1. Single-model Stage 2 baselines (with Raw, YOLO Area, 50/50 Dual View, and Confidence-Adaptive)
    print("\n--- 4a. Single Models (Raw+TTA vs YOLO Area+TTA vs Adaptive Raw+YOLO) ---")
    for a in ARCH_ORDER:
        entries.append(
            evaluate_method(
                name=f"Single: {ARCH_SHORT[a]} (+Flip TTA)",
                family="Single Model",
                probs_by_sc=sc_probs[a],
                labels_by_sc=labels_by_sc,
                coverage_sets=coverage_sets,
            )
        )

    # 2. All 6 pairwise equal soft-voting ensembles
    print("\n--- 4b. Pairwise Equal Soft Voting (6 Pairs) ---")
    for a1, a2 in combinations(ARCH_ORDER, 2):
        pair_sc = {
            sc_k: (
                0.5 * (sc_probs[a1][sc_k][0] + sc_probs[a2][sc_k][0]),
                0.5 * (sc_probs[a1][sc_k][1] + sc_probs[a2][sc_k][1]),
            )
            for sc_k in SCENARIO_KEYS
        }
        entries.append(
            evaluate_method(
                name=f"Pair: {ARCH_SHORT[a1]} + {ARCH_SHORT[a2]}",
                family="Pairwise SoftVote",
                probs_by_sc=pair_sc,
                labels_by_sc=labels_by_sc,
                coverage_sets=coverage_sets,
            )
        )

    # 3. 3-Model Trios (Lightweight Trio vs Heavy Trio)
    print("\n--- 4c. 3-Model Trios & 4-Model Ensemble Strategies ---")
    trios = [
        ("Trio Light (ResNet18+EffNet+YOLO)", ["resnet18", "efficientnet_b0", "yolov8n_cls"], "Lightweight mobile-friendly trio (~16.5M params)."),
        ("Trio Deep (ResNet18+EffNet+ConvNeXt)", ["resnet18", "efficientnet_b0", "convnext_tiny"], "Full ImageNet-pretrained deep ensemble."),
    ]
    for title, mems, desc in trios:
        w = 1.0 / len(mems)
        trio_sc = {
            sc_k: (
                sum(w * sc_probs[m][sc_k][0] for m in mems),
                sum(w * sc_probs[m][sc_k][1] for m in mems),
            )
            for sc_k in SCENARIO_KEYS
        }
        entries.append(evaluate_method(title, "3-Model Trio", trio_sc, labels_by_sc, coverage_sets, desc))

    # 4. Full 4-Model Equal Soft Voting
    soft4_sc = {
        sc_k: (
            0.25 * sum(sc_probs[m][sc_k][0] for m in ARCH_ORDER),
            0.25 * sum(sc_probs[m][sc_k][1] for m in ARCH_ORDER),
        )
        for sc_k in SCENARIO_KEYS
    }
    entries.append(evaluate_method("All-4 Equal Soft Voting", "4-Model Ensemble", soft4_sc, labels_by_sc, coverage_sets))

    # 5. Full 4-Model Log-Prob / Geometric Mean Voting
    def _geom4(plist: Sequence[np.ndarray]) -> np.ndarray:
        logs = sum(0.25 * np.log(np.clip(p, 1e-7, 1.0)) for p in plist)
        shifted = logs - np.max(logs, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return (exps / np.sum(exps, axis=1, keepdims=True)).astype(np.float32)

    geom4_sc = {
        sc_k: (
            _geom4([sc_probs[m][sc_k][0] for m in ARCH_ORDER]),
            _geom4([sc_probs[m][sc_k][1] for m in ARCH_ORDER]),
        )
        for sc_k in SCENARIO_KEYS
    }
    entries.append(evaluate_method("All-4 Geometric Mean (Log-Prob)", "4-Model Ensemble", geom4_sc, labels_by_sc, coverage_sets))

    # 6. Validation-Weighted 4-Model Soft Voting (NLL optimized cleanly on val_unified)
    val_weights = fit_val_weights_nll([val_tta[m] for m in ARCH_ORDER], y_val)
    w_map = {ARCH_SHORT[m]: round(float(w), 4) for m, w in zip(ARCH_ORDER, val_weights)}
    print(f"  [Val-Weighted Weights] {w_map}")
    w4_sc = {
        sc_k: (
            sum(float(w) * sc_probs[m][sc_k][0] for m, w in zip(ARCH_ORDER, val_weights)),
            sum(float(w) * sc_probs[m][sc_k][1] for m, w in zip(ARCH_ORDER, val_weights)),
        )
        for sc_k in SCENARIO_KEYS
    }
    entries.append(
        evaluate_method(
            "All-4 Val-Weighted Soft Voting",
            "4-Model Ensemble",
            w4_sc,
            labels_by_sc,
            coverage_sets,
            notes=f"NLL-optimal validation weights: {w_map}",
        )
    )

    # 7. Classical ML Stacking Meta-Classifier (LogisticRegression on 4x38=152 log-probs fitted on val_unified)
    def _stack_feats(plist: Sequence[np.ndarray]) -> np.ndarray:
        return np.hstack([np.log(np.clip(p, 1e-5, 1.0)) for p in plist]).astype(np.float32)

    X_meta_val = _stack_feats([val_tta[m] for m in ARCH_ORDER])
    meta_clf = LogisticRegression(C=0.25, max_iter=500, random_state=SEED)
    meta_clf.fit(X_meta_val, y_val)

    stack_sc = {
        sc_k: (
            meta_clf.predict_proba(_stack_feats([sc_probs[m][sc_k][0] for m in ARCH_ORDER])).astype(np.float32),
            meta_clf.predict_proba(_stack_feats([sc_probs[m][sc_k][1] for m in ARCH_ORDER])).astype(np.float32),
        )
        for sc_k in SCENARIO_KEYS
    }
    entries.append(
        evaluate_method(
            "All-4 LogReg Stacking Meta-Classifier",
            "Stacking Meta-ML",
            stack_sc,
            labels_by_sc,
            coverage_sets,
            notes="Multinomial LogisticRegression (C=0.25) trained on zero-leakage val_unified log-probabilities.",
        )
    )

    # 8. Hybrid Ensemble: Validation-Weighted Deep 4-Model + Stage-3 Multi-Backbone+Handcrafted LogReg
    multi_dir = FAIR_PROBS_CACHE_DIR / "multi4_fusion_logreg"
    if (multi_dir / "val_unified_raw.npy").exists():
        val_m4 = load_cached_probs("multi4_fusion_logreg", "val_unified_raw")
        w_hyb = fit_val_weights_nll([val_tta[m] for m in ARCH_ORDER] + [val_m4], y_val)
        w_hyb_map = {**{ARCH_SHORT[m]: round(float(w), 4) for m, w in zip(ARCH_ORDER, w_hyb[:-1])}, "Multi4+HC_LogReg": round(float(w_hyb[-1]), 4)}
        print(f"  [Hybrid 4Deep+Classical Weights] {w_hyb_map}")
        hyb_sc = {}
        for sc_k in SCENARIO_KEYS:
            m4_r = load_cached_probs("multi4_fusion_logreg", f"{sc_k}_raw")
            m4_y = load_cached_probs("multi4_fusion_logreg", f"{sc_k}_yolo_area")
            p_r = sum(float(w) * sc_probs[m][sc_k][0] for m, w in zip(ARCH_ORDER, w_hyb[:-1])) + float(w_hyb[-1]) * m4_r
            p_y = sum(float(w) * sc_probs[m][sc_k][1] for m, w in zip(ARCH_ORDER, w_hyb[:-1])) + float(w_hyb[-1]) * m4_y
            hyb_sc[sc_k] = (p_r, p_y)
        entries.append(
            evaluate_method(
                "Hybrid: 4-Deep + Multi4+HC LogReg",
                "Hybrid Ensemble",
                hyb_sc,
                labels_by_sc,
                coverage_sets,
                notes=f"Blends 4 end-to-end CNN/ViT/YOLO heads with 36d handcrafted + 4-backbone LogReg ({w_hyb_map}).",
            )
        )

    payload = {
        "stage": "stage4_ensemble_and_adaptive_blending",
        "elapsed_s": round(time.time() - t_start, 1),
        "val_unified_samples": int(len(y_val)),
        "val_weights_4model": w_map,
        "methods": entries,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n[Stage 4] Completed in {payload['elapsed_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
