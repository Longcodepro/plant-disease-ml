#!/usr/bin/env python3
"""
Chuẩn bị bộ dữ liệu thực địa PlantWild v1 tại thư mục `datav4/`.
- Tải `plantwild.zip` từ Hugging Face (`uqtwei2/PlantWild`) nếu chưa có.
- Giải nén vào `datav4/raw/` và kiểm tra tính toàn vẹn ảnh.
- Ánh xạ 34 lớp giao nhau sang chuẩn 38 lớp PlantVillage (`models/class_indices.json`)
  vào `datav4/eval_34_classes/` (dùng hardlink để không nhân đôi dung lượng đĩa).
- Gom 55 lớp ngoài phạm vi 38 lớp vào `datav4/ood_55_classes/` để kiểm thử độ tự tin OOD.
- Xuất file thống kê `datav4/plantwild_manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

from PIL import Image

PLANTWILD_URL = "https://huggingface.co/datasets/uqtwei2/PlantWild/resolve/main/plantwild.zip"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Ánh xạ tên lớp gốc PlantWild (89 lớp) -> tên lớp chuẩn PlantVillage (38 lớp)
PLANTWILD_TO_PLANTVILLAGE: dict[str, str] = {
    "apple black rot": "Apple___Black_rot",
    "apple leaf": "Apple___healthy",
    "apple rust": "Apple___Cedar_apple_rust",
    "apple scab": "Apple___Apple_scab",
    "bell pepper leaf": "Pepper,_bell___healthy",
    "bell pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "blueberry leaf": "Blueberry___healthy",
    "cherry leaf": "Cherry_(including_sour)___healthy",
    "cherry powdery mildew": "Cherry_(including_sour)___Powdery_mildew",
    "citrus greening disease": "Orange___Haunglongbing_(Citrus_greening)",
    "corn gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn leaf": "Corn_(maize)___healthy",
    "corn northern leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "corn rust": "Corn_(maize)___Common_rust_",
    "grape black rot": "Grape___Black_rot",
    "grape leaf": "Grape___healthy",
    "grape leaf spot": "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "peach leaf": "Peach___healthy",
    "potato early blight": "Potato___Early_blight",
    "potato late blight": "Potato___Late_blight",
    "potato leaf": "Potato___healthy",
    "raspberry leaf": "Raspberry___healthy",
    "soybean leaf": "Soybean___healthy",
    "squash powdery mildew": "Squash___Powdery_mildew",
    "strawberry leaf": "Strawberry___healthy",
    "strawberry leaf scorch": "Strawberry___Leaf_scorch",
    "tomato bacterial leaf spot": "Tomato___Bacterial_spot",
    "tomato early blight": "Tomato___Early_blight",
    "tomato late blight": "Tomato___Late_blight",
    "tomato leaf": "Tomato___healthy",
    "tomato leaf mold": "Tomato___Leaf_Mold",
    "tomato mosaic virus": "Tomato___Tomato_mosaic_virus",
    "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato yellow leaf curl virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
}

NEAR_SYNONYM_CLASSES = {
    "bell pepper leaf spot",
    "citrus greening disease",
    "grape leaf spot",
}


def download_zip(url: str, dst_zip: Path) -> None:
    """Tải file nén có hỗ trợ resume qua curl để ổn định với file 2.7 GB."""
    dst_zip.parent.mkdir(parents=True, exist_ok=True)
    print(f"[THÔNG TIN] Đang tải PlantWild v1 về {dst_zip}...")
    subprocess.run(
        [
            "curl", "-L", "-C", "-", "--retry", "15", "--retry-all-errors",
            "--retry-delay", "2", "-s", "-S", "-o", str(dst_zip), url,
        ],
        check=True,
    )


def find_images_root(raw_dir: Path) -> Path:
    """Tìm thư mục chứa trực tiếp 89 thư mục lớp ảnh sau khi giải nén."""
    for candidate in [raw_dir, raw_dir / "plantwild", raw_dir / "images", raw_dir / "plantwild" / "images"]:
        if candidate.exists() and candidate.is_dir():
            subdirs = [p for p in candidate.iterdir() if p.is_dir() and not p.name.startswith(".")]
            if len(subdirs) >= 50:
                return candidate
    for p in raw_dir.rglob("*"):
        if p.is_dir() and not p.name.startswith("."):
            subdirs = [c for c in p.iterdir() if c.is_dir() and not c.name.startswith(".")]
            if len(subdirs) >= 50:
                return p
    raise FileNotFoundError(f"Không tìm thấy thư mục các lớp ảnh bên trong {raw_dir}")


def link_or_copy(src: Path, dst: Path) -> None:
    """Dùng hardlink trên cùng ổ đĩa để tiết kiệm dung lượng; fallback sang copy nếu khác phân vùng."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def is_valid_image(img_path: Path) -> bool:
    """Kiểm tra giải mã đầy đủ ảnh bằng PIL để loại bỏ file hỏng hoặc bị cắt cụt (truncated)."""
    try:
        with Image.open(img_path) as im:
            im.convert("RGB")
        return True
    except Exception:
        return False


def prepare_plantwild(
    data_dir: Path,
    mapping_path: Path,
    keep_zip: bool = False,
    verify_images: bool = True,
) -> dict:
    raw_dir = data_dir / "raw"
    tmp_zip = data_dir / "_tmp" / "plantwild.zip"
    eval_dir = data_dir / "eval_34_classes"
    ood_dir = data_dir / "ood_55_classes"
    manifest_path = data_dir / "plantwild_manifest.json"

    with open(mapping_path, encoding="utf-8") as f:
        valid_pv_classes = set(json.load(f)["class_to_idx"].keys())

    for pv_cls in PLANTWILD_TO_PLANTVILLAGE.values():
        assert pv_cls in valid_pv_classes, f"Nhãn '{pv_cls}' không tồn tại trong {mapping_path}"

    # 1. Giải nén nếu raw_dir chưa có ảnh
    need_extract = not raw_dir.exists() or not any(raw_dir.iterdir())
    if need_extract:
        if not tmp_zip.exists():
            download_zip(PLANTWILD_URL, tmp_zip)
        print(f"[THÔNG TIN] Đang giải nén {tmp_zip.name} vào {raw_dir}...")
        raw_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            zf.extractall(raw_dir)
        print("[KẾT QUẢ] Giải nén hoàn tất.")

    images_root = find_images_root(raw_dir)
    print(f"[THÔNG TIN] Thư mục gốc các lớp ảnh: {images_root}")

    # Xóa liên kết cũ nếu chạy lại để đảm bảo đồng bộ sạch
    for target in (eval_dir, ood_dir):
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)

    # Tìm file split gốc nếu có (trainval.txt)
    split_lookup: dict[str, str] = {}
    split_files = list(raw_dir.rglob("trainval.txt"))
    if split_files:
        split_code_map = {"1": "train", "2": "val", "0": "test"}
        with open(split_files[0], encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split("=")
                if len(parts) == 3:
                    rel_key = "/".join(Path(parts[0]).parts[-2:])
                    split_lookup[rel_key] = split_code_map.get(parts[2], "unknown")

    mapped_stats: dict[str, dict] = {}
    ood_stats: dict[str, int] = {}
    corrupted_files: list[str] = []
    total_valid_mapped = 0
    total_valid_ood = 0

    class_dirs = sorted(p for p in images_root.iterdir() if p.is_dir() and not p.name.startswith("."))
    for cls_dir in class_dirs:
        raw_cls_name = cls_dir.name
        norm_key = raw_cls_name.lower().strip()
        pv_cls = PLANTWILD_TO_PLANTVILLAGE.get(norm_key)

        img_files = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        valid_count = 0
        split_counts = {"train": 0, "val": 0, "test": 0, "unknown": 0}
        for img_file in img_files:
            if verify_images and not is_valid_image(img_file):
                corrupted_files.append(str(img_file.relative_to(data_dir)))
                continue

            split_name = split_lookup.get(f"{raw_cls_name}/{img_file.name}", "unknown")
            split_counts[split_name] = split_counts.get(split_name, 0) + 1

            safe_name = f"pw_{raw_cls_name.replace(' ', '_')}__{img_file.name}"
            if pv_cls is not None:
                link_or_copy(img_file, eval_dir / pv_cls / safe_name)
                valid_count += 1
                total_valid_mapped += 1
            else:
                link_or_copy(img_file, ood_dir / raw_cls_name / safe_name)
                valid_count += 1
                total_valid_ood += 1

        if pv_cls is not None:
            mapped_stats[pv_cls] = {
                "plantwild_class": raw_cls_name,
                "num_images": valid_count,
                "near_synonym": norm_key in NEAR_SYNONYM_CLASSES,
                "splits": {k: v for k, v in split_counts.items() if v > 0},
            }
        else:
            ood_stats[raw_cls_name] = valid_count

    manifest = {
        "dataset": "PlantWild v1 (uqtwei2/PlantWild)",
        "data_dir": str(data_dir),
        "images_root": str(images_root),
        "total_raw_classes": len(class_dirs),
        "mapped_classes_count": len(mapped_stats),
        "ood_classes_count": len(ood_stats),
        "total_mapped_images": total_valid_mapped,
        "total_ood_images": total_valid_ood,
        "corrupted_skipped_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "has_official_split_file": bool(split_files),
        "mapped_classes": dict(sorted(mapped_stats.items())),
        "ood_classes": dict(sorted(ood_stats.items())),
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # Dọn file zip tạm sau khi đã giải nén và tạo manifest thành công
    if not keep_zip and tmp_zip.exists():
        tmp_dir = tmp_zip.parent
        tmp_zip.unlink()
        if tmp_dir.exists() and not any(tmp_dir.iterdir()):
            tmp_dir.rmdir()
        print(f"[THÔNG TIN] Đã dọn file nén tạm {tmp_zip.name} để tiết kiệm dung lượng.")

    print(f"[KẾT QUẢ] Chuẩn bị PlantWild hoàn tất tại {data_dir}/")
    print(f"  - Tổng lớp gốc        : {len(class_dirs)}")
    print(f"  - Lớp ánh xạ (34/38)  : {len(mapped_stats)} lớp ({total_valid_mapped} ảnh)")
    print(f"  - Lớp ngoài phạm vi   : {len(ood_stats)} lớp ({total_valid_ood} ảnh)")
    print(f"  - Ảnh lỗi bỏ qua       : {len(corrupted_files)}")
    print(f"  - Manifest            : {manifest_path}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tải và chuẩn hóa bộ dữ liệu PlantWild v1 vào datav4/")
    parser.add_argument("--data-dir", type=Path, default=Path("datav4"))
    parser.add_argument("--mapping", type=Path, default=Path("models/class_indices.json"))
    parser.add_argument("--keep-zip", action="store_true", help="Giữ lại file plantwild.zip tạm sau khi giải nén")
    parser.add_argument("--no-verify", action="store_true", help="Bỏ qua bước mở thử từng ảnh bằng PIL")
    args = parser.parse_args()
    prepare_plantwild(
        data_dir=args.data_dir,
        mapping_path=args.mapping,
        keep_zip=args.keep_zip,
        verify_images=not args.no_verify,
    )
