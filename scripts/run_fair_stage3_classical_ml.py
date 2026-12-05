"""Stage 3: Classical Machine Learning & Hybrid Handcrafted+Deep Feature Fusion
benchmarked fairly across all 4 backbones (ResNet-18, EfficientNet-B0, ConvNeXt-Tiny, YOLOv8n-Cls)
and all 5 scenarios. Explores k-NN, LogisticRegression, Calibrated LinearSVC, and RandomForest.
"""

import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC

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
    aggregate_yolo_area_weighted,
    build_5_scenarios,
    collect_yolo_crop_paths,
    compute_metrics,
    extract_penultimate_features,
    get_domain_coverage_sets,
    load_arch_checkpoint,
)
from scripts.run_fair_stage2_same_data import (
    ARCH_ORDER,
    build_training_pools_and_val,
    load_bg_patches,
    sample_balanced_epoch_items,
    swap_studio_background_pil,
)

HANDCRAFTED_CACHE_DIR = ROOT_DIR / "datav4" / "fair_handcrafted_cache"
BG_SWAP_TRAIN_BANK_DIR = HANDCRAFTED_CACHE_DIR / "train_bank_images"
OUT_JSON = ROOT_DIR / "notebooks" / "eda_reports" / "fair_stage3_classical_ml.json"


def compute_handcrafted_36d_single(path: Path) -> np.ndarray:
    """Extract 36 interpretable plant-pathology features:
    - 18 HSV histogram bins (H:8, S:5, V:5)
    - 10 Color & agronomy statistics (RGB mean/std [6], ExG mean/std [2], green_ratio, lesion_ratio)
    - 8 Texture & edge features (Sobel magnitude stats [4], Laplacian var [1], gray quantiles [3])
    """
    bgr = cv2.imread(str(path))
    if bgr is None:
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    bgr = cv2.resize(bgr, (160, 160), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # 1. HSV normalized histograms (8 + 5 + 5 = 18 dims)
    h_hist = cv2.calcHist([hsv], [0], None, [8], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [5], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [5], [0, 256]).flatten()
    h_hist /= h_hist.sum() + 1e-6
    s_hist /= s_hist.sum() + 1e-6
    v_hist /= v_hist.sum() + 1e-6

    # 2. RGB + Excess Green (ExG = 2G - R - B) + ratios (10 dims)
    rgb_f = rgb.astype(np.float32) / 255.0
    rgb_mean = rgb_f.mean(axis=(0, 1))
    rgb_std = rgb_f.std(axis=(0, 1))
    r_ch, g_ch, b_ch = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
    exg = 2.0 * g_ch - r_ch - b_ch
    exg_mean = float(exg.mean())
    exg_std = float(exg.std())
    green_ratio = float(np.mean((g_ch > r_ch) & (g_ch > b_ch)))
    lesion_ratio = float(np.mean((r_ch > g_ch + 0.03) & (hsv[:, :, 2] < 155)))

    # 3. Texture & edges (8 dims)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy) / 255.0
    mag_mean = float(mag.mean())
    mag_std = float(mag.std())
    mag_q75, mag_q90 = np.percentile(mag, [75, 90]).tolist()
    lap_var = float(np.var(cv2.Laplacian(gray, cv2.CV_32F)) / (255.0 ** 2))
    g_q10, g_q50, g_q90 = (np.percentile(gray, [10, 50, 90]) / 255.0).tolist()

    feat = np.concatenate([
        h_hist,
        s_hist,
        v_hist,
        rgb_mean,
        rgb_std,
        np.array([exg_mean, exg_std, green_ratio, lesion_ratio], dtype=np.float32),
        np.array([mag_mean, mag_std, mag_q75, mag_q90, lap_var, g_q10, g_q50, g_q90], dtype=np.float32),
    ]).astype(np.float32)
    return feat


def extract_handcrafted_batch(paths: Sequence[Path], max_workers: int = 8) -> np.ndarray:
    if not paths:
        return np.zeros((0, 36), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        feats = list(ex.map(compute_handcrafted_36d_single, paths))
    return np.vstack(feats).astype(np.float32)


def prepare_deterministic_train_bank(
    class_to_idx: Dict[str, int], samples_per_class: int = 120
) -> Tuple[List[Path], np.ndarray]:
    """Create a fixed, leak-free balanced training bank of 38*120 = 4,560 images (caching BgSwap Lab imgs)."""
    manifest_path = HANDCRAFTED_CACHE_DIR / "train_bank_manifest.json"
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if len(manifest) == 38 * samples_per_class:
            return [ROOT_DIR / item["rel"] for item in manifest], np.array([item["label"] for item in manifest], dtype=np.int64)

    HANDCRAFTED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    BG_SWAP_TRAIN_BANK_DIR.mkdir(parents=True, exist_ok=True)
    pools, _ = build_training_pools_and_val(class_to_idx)
    bg_patches = load_bg_patches()
    raw_bank = sample_balanced_epoch_items(pools, samples_per_class=samples_per_class, epoch_seed=SEED + 2026)

    rng = random.Random(SEED + 2026)
    manifest: List[Dict[str, Any]] = []
    paths: List[Path] = []
    labels: List[int] = []

    for idx, (src_p, y, src_tag) in enumerate(raw_bank):
        use_p = src_p
        if src_tag == "lab" and bg_patches and rng.random() < 0.75:
            out_p = BG_SWAP_TRAIN_BANK_DIR / f"bank_{idx:05d}_c{y}.png"
            if not out_p.exists():
                with Image.open(src_p) as im:
                    swapped = swap_studio_background_pil(im, bg_patches, rng)
                    swapped.save(out_p, format="PNG")
            use_p = out_p
        manifest.append({"rel": str(use_p.relative_to(ROOT_DIR)), "label": int(y)})
        paths.append(use_p)
        labels.append(int(y))

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    return paths, np.array(labels, dtype=np.int64)


def fit_and_eval_classical_suite(
    X_train: np.ndarray,
    y_train: np.ndarray,
    scenario_feats: Dict[str, Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, List[float]]]]],
    scenarios: Dict[str, Dict[str, Any]],
    coverage_sets: Dict[str, Any],
    clf_specs: List[Tuple[str, Callable[[], Any]]],
    use_l2_norm: bool = False,
    use_std_scaler: bool = True,
    val_X: np.ndarray = None,
    val_save_dir_prefix: Path = None,
) -> List[Dict[str, Any]]:
    """Train each classical ML algorithm on X_train and evaluate Before+After YOLO across 5 scenarios."""
    l2 = Normalizer(norm="l2") if use_l2_norm else None
    scaler = StandardScaler() if use_std_scaler else None

    Xt = X_train.copy()
    if l2 is not None:
        Xt = l2.transform(Xt)
    if scaler is not None:
        Xt = scaler.fit_transform(Xt)

    def _transform(X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return X
        Z = l2.transform(X) if l2 is not None else X
        Z = scaler.transform(Z) if scaler is not None else Z
        return Z

    results = []
    for clf_name, clf_factory in clf_specs:
        t0 = time.time()
        clf = clf_factory()
        clf.fit(Xt, y_train)
        fit_s = round(time.time() - t0, 2)

        sc_eval: Dict[str, Any] = {}
        for sc_k in SCENARIO_KEYS:
            X_raw, X_crop, slices = scenario_feats[sc_k]
            y_true = scenarios[sc_k]["labels"]

            p_raw = clf.predict_proba(_transform(X_raw)).astype(np.float32)
            if len(X_crop) > 0:
                p_crop = clf.predict_proba(_transform(X_crop)).astype(np.float32)
            else:
                p_crop = np.zeros((0, 38), dtype=np.float32)
            p_yolo = aggregate_yolo_area_weighted(p_raw, p_crop, slices)

            sc_eval[sc_k] = {
                "before_yolo": compute_metrics(y_true, p_raw, coverage_sets),
                "after_yolo_area": compute_metrics(y_true, p_yolo, coverage_sets),
            }

            if val_save_dir_prefix is not None and clf_name == "logreg":
                save_d = Path(f"{val_save_dir_prefix}_{clf_name}")
                save_d.mkdir(parents=True, exist_ok=True)
                np.save(save_d / f"{sc_k}_raw.npy", p_raw.astype(np.float16))
                np.save(save_d / f"{sc_k}_yolo_area.npy", p_yolo.astype(np.float16))

        if val_save_dir_prefix is not None and val_X is not None and clf_name == "logreg":
            save_d = Path(f"{val_save_dir_prefix}_{clf_name}")
            save_d.mkdir(parents=True, exist_ok=True)
            p_val = clf.predict_proba(_transform(val_X)).astype(np.float16)
            np.save(save_d / "val_unified_raw.npy", p_val)

        avg_raw = round(sum(sc_eval[k]["before_yolo"]["top1_acc"] for k in SCENARIO_KEYS) / len(SCENARIO_KEYS), 2)
        avg_yolo = round(sum(sc_eval[k]["after_yolo_area"]["top1_acc"] for k in SCENARIO_KEYS) / len(SCENARIO_KEYS), 2)
        print(
            f"    -> {clf_name:16s} ({fit_s:4.1f}s) | Avg Before {avg_raw:5.2f}% | "
            f"Avg After YOLO {avg_yolo:5.2f}% | "
            f"Mobile {sc_eval['dataset_v2_mobile_stress']['before_yolo']['top1_acc']:5.2f}% | "
            f"Internet {sc_eval['internet']['before_yolo']['top1_acc']:5.2f}% / {sc_eval['internet']['after_yolo_area']['top1_acc']:5.2f}%"
        )

        results.append({
            "classifier": clf_name,
            "fit_time_s": fit_s,
            "macro_avg_top1_before_yolo": avg_raw,
            "macro_avg_top1_after_yolo": avg_yolo,
            "scenarios": sc_eval,
        })
    return results


def make_classical_clfs() -> List[Tuple[str, Callable[[], Any]]]:
    return [
        ("knn_cosine_k15", lambda: KNeighborsClassifier(n_neighbors=15, weights="distance", metric="cosine", n_jobs=-1)),
        ("logreg", lambda: LogisticRegression(C=1.5, max_iter=600, random_state=SEED)),
        ("linear_svc_cal", lambda: CalibratedClassifierCV(LinearSVC(C=0.5, dual="auto", random_state=SEED, max_iter=2000), cv=3, method="sigmoid")),
        ("random_forest", lambda: RandomForestClassifier(n_estimators=200, max_depth=24, min_samples_leaf=2, random_state=SEED, n_jobs=-1)),
    ]


def main() -> None:
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 3] Classical ML & Hybrid Fusion across All 4 Backbones on {device}...")

    class_to_idx, _, scenarios = build_5_scenarios(device)
    coverage_sets = get_domain_coverage_sets(class_to_idx)
    _, val_items = build_training_pools_and_val(class_to_idx)
    val_paths = [p for p, _ in val_items]

    train_paths, y_train = prepare_deterministic_train_bank(class_to_idx, samples_per_class=120)
    print(f"[Stage 3] Balanced Classical ML Train Bank: {len(train_paths)} imgs (120/class x 38) | Val: {len(val_paths)} imgs")

    # 1. Extract 36-dim Handcrafted features once for train, val, and all 5 scenarios (raw + YOLO crops)
    print("\n[3a] Extracting 36-dim Handcrafted Color/ExG/Texture features...")
    t_hc = time.time()
    hc_train = extract_handcrafted_batch(train_paths)
    hc_val = extract_handcrafted_batch(val_paths)

    sc_hc_feats: Dict[str, Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, List[float]]]]] = {}
    sc_crop_info: Dict[str, Tuple[List[Path], List[Tuple[int, int, List[float]]]]] = {}
    for sc_k in SCENARIO_KEYS:
        crop_paths, slices = collect_yolo_crop_paths(scenarios[sc_k]["yolo_meta"])
        sc_crop_info[sc_k] = (crop_paths, slices)
        hc_raw = extract_handcrafted_batch(scenarios[sc_k]["paths"])
        hc_crop = extract_handcrafted_batch(crop_paths)
        sc_hc_feats[sc_k] = (hc_raw, hc_crop, slices)
    print(f"[3a] Handcrafted extraction done in {time.time() - t_hc:.1f}s. Fitting standalone Classical ML...")

    hc_only_results = fit_and_eval_classical_suite(
        hc_train,
        y_train,
        sc_hc_feats,
        scenarios,
        coverage_sets,
        make_classical_clfs(),
        use_l2_norm=False,
        use_std_scaler=True,
    )

    # Fit StandardScaler on handcrafted features for clean hybrid fusion scaling
    hc_scaler = StandardScaler().fit(hc_train)
    hc_train_std = hc_scaler.transform(hc_train)
    hc_val_std = hc_scaler.transform(hc_val)

    # 2. Extract deep features from all 4 Fair Stage-2 backbones and test Deep-only + Hybrid Fusion
    l2_norm = Normalizer(norm="l2")
    per_arch_results: Dict[str, Any] = {}
    multi_train_chunks: List[np.ndarray] = []
    multi_val_chunks: List[np.ndarray] = []
    multi_sc_raw: Dict[str, List[np.ndarray]] = {k: [] for k in SCENARIO_KEYS}
    multi_sc_crop: Dict[str, List[np.ndarray]] = {k: [] for k in SCENARIO_KEYS}

    clfs_deep_fast = make_classical_clfs()
    clfs_hybrid_fast = clfs_deep_fast[:3]  # kNN, LogReg, LinearSVC (exclude slow RF on 1300d if identical, or keep top 3 linear/metric)

    for arch_name in ARCH_ORDER:
        ckpt_path = ROOT_DIR / "models" / f"fair_{arch_name}_best.pth"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Run Stage 2 first! Missing: {ckpt_path}")

        print(f"\n[3b/3c] Extracting penultimate features for {arch_name}...")
        model = load_arch_checkpoint(arch_name, ckpt_path, device)
        d_train = l2_norm.transform(extract_penultimate_features(arch_name, model, train_paths, device, batch_size=128))
        d_val = l2_norm.transform(extract_penultimate_features(arch_name, model, val_paths, device, batch_size=128))

        multi_train_chunks.append(d_train)
        multi_val_chunks.append(d_val)

        sc_deep_feats: Dict[str, Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, List[float]]]]] = {}
        sc_hybrid_feats: Dict[str, Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, List[float]]]]] = {}

        for sc_k in SCENARIO_KEYS:
            crop_paths, slices = sc_crop_info[sc_k]
            d_raw = l2_norm.transform(extract_penultimate_features(arch_name, model, scenarios[sc_k]["paths"], device, batch_size=128))
            d_crop = (
                l2_norm.transform(extract_penultimate_features(arch_name, model, crop_paths, device, batch_size=128))
                if crop_paths
                else np.zeros((0, d_train.shape[1]), dtype=np.float32)
            )
            sc_deep_feats[sc_k] = (d_raw, d_crop, slices)
            multi_sc_raw[sc_k].append(d_raw)
            multi_sc_crop[sc_k].append(d_crop)

            hc_r, hc_c, _ = sc_hc_feats[sc_k]
            h_raw = np.hstack([d_raw, 0.25 * hc_scaler.transform(hc_r)]).astype(np.float32)
            h_crop = (
                np.hstack([d_crop, 0.25 * hc_scaler.transform(hc_c)]).astype(np.float32)
                if len(hc_c) > 0
                else np.zeros((0, d_train.shape[1] + 36), dtype=np.float32)
            )
            sc_hybrid_feats[sc_k] = (h_raw, h_crop, slices)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(f"  [3b Deep-Only Classical ML: {arch_name} ({d_train.shape[1]}-dim)]")
        deep_res = fit_and_eval_classical_suite(
            d_train, y_train, sc_deep_feats, scenarios, coverage_sets, clfs_deep_fast,
            use_l2_norm=False, use_std_scaler=False,
        )

        hyb_train = np.hstack([d_train, 0.25 * hc_train_std]).astype(np.float32)
        hyb_val = np.hstack([d_val, 0.25 * hc_val_std]).astype(np.float32)
        print(f"  [3c Hybrid Deep+Handcrafted ({hyb_train.shape[1]}-dim): {arch_name}]")
        hyb_res = fit_and_eval_classical_suite(
            hyb_train, y_train, sc_hybrid_feats, scenarios, coverage_sets, clfs_hybrid_fast,
            use_l2_norm=False, use_std_scaler=False,
            val_X=hyb_val,
            val_save_dir_prefix=FAIR_PROBS_CACHE_DIR / f"hybrid_{arch_name}",
        )

        per_arch_results[arch_name] = {
            "feature_dim": int(d_train.shape[1]),
            "deep_only": deep_res,
            "hybrid_deep_plus_handcrafted": hyb_res,
        }

    # 3. Bonus 3d: Multi-Backbone Feature Concatenation (All 4 Models + 36d Handcrafted -> Classical ML)
    print("\n[3d] All-4-Backbone + Handcrafted Multi-Feature Fusion (2,852-dim)...")
    multi_train = np.hstack([*multi_train_chunks, 0.25 * hc_train_std]).astype(np.float32)
    multi_val = np.hstack([*multi_val_chunks, 0.25 * hc_val_std]).astype(np.float32)
    sc_multi_feats: Dict[str, Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, List[float]]]]] = {}
    for sc_k in SCENARIO_KEYS:
        crop_paths, slices = sc_crop_info[sc_k]
        hc_r, hc_c, _ = sc_hc_feats[sc_k]
        m_raw = np.hstack([*multi_sc_raw[sc_k], 0.25 * hc_scaler.transform(hc_r)]).astype(np.float32)
        m_crop = (
            np.hstack([*multi_sc_crop[sc_k], 0.25 * hc_scaler.transform(hc_c)]).astype(np.float32)
            if crop_paths
            else np.zeros((0, multi_train.shape[1]), dtype=np.float32)
        )
        sc_multi_feats[sc_k] = (m_raw, m_crop, slices)

    multi_fusion_res = fit_and_eval_classical_suite(
        multi_train, y_train, sc_multi_feats, scenarios, coverage_sets,
        [
            ("knn_cosine_k15", lambda: KNeighborsClassifier(n_neighbors=15, weights="distance", metric="cosine", n_jobs=-1)),
            ("logreg", lambda: LogisticRegression(C=1.0, max_iter=600, random_state=SEED)),
            ("linear_svc_cal", lambda: CalibratedClassifierCV(LinearSVC(C=0.3, dual="auto", random_state=SEED, max_iter=2000), cv=3, method="sigmoid")),
        ],
        use_l2_norm=False, use_std_scaler=False,
        val_X=multi_val,
        val_save_dir_prefix=FAIR_PROBS_CACHE_DIR / "multi4_fusion",
    )

    payload = {
        "stage": "stage3_classical_ml_and_hybrid_fusion",
        "elapsed_s": round(time.time() - t_start, 1),
        "train_bank_size": len(train_paths),
        "handcrafted_feature_count": 36,
        "handcrafted_only": hc_only_results,
        "per_backbone": per_arch_results,
        "multi_4backbone_plus_handcrafted_fusion": multi_fusion_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n[Stage 3] Completed in {payload['elapsed_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
