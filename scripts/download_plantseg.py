#!/usr/bin/env python3
"""
Tải bộ dữ liệu PlantSeg (LFTTim/plantseg_disease_segmentation, 11,458 ảnh ngoài trời
kèm mask phân vùng vùng bệnh) từ Hugging Face Hub vào `data/plantseg_raw/`.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "data" / "plantseg_raw"
PARQUET_DIR = OUT_DIR / "parquet"
IMAGES_DIR = OUT_DIR / "images"
MASKS_DIR = OUT_DIR / "masks"
META_CSV = OUT_DIR / "metadata.csv"

REPO_ID = "LFTTim/plantseg_disease_segmentation"
PARQUET_FILES = [
    f"data/train-{i:05d}-of-00004.parquet" for i in range(4)
]


def _extract_bytes(cell) -> bytes | None:
    """Lấy raw bytes từ cột image/mask dạng struct của Hugging Face Parquet."""
    if cell is None:
        return None
    if isinstance(cell, dict):
        return cell.get("bytes")
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    return None


def main() -> None:
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    MASKS_DIR.mkdir(parents=True, exist_ok=True)

    local_parquets: list[Path] = []
    for rel_path in PARQUET_FILES:
        print(f"[Download] {REPO_ID} -> {rel_path} ...")
        downloaded = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=rel_path,
            local_dir=str(PARQUET_DIR),
        )
        local_parquets.append(Path(downloaded))

    rows_meta: list[dict] = []
    idx = 0
    for pq_path in local_parquets:
        print(f"[Extract] Đang giải nén {pq_path.name} ...")
        table = pq.read_table(pq_path)
        records = table.to_pylist()
        for rec in records:
            img_bytes = _extract_bytes(rec.get("image"))
            mask_bytes = _extract_bytes(rec.get("mask"))
            if not img_bytes:
                continue

            plant = (rec.get("plant") or "unknown").strip()
            disease = (rec.get("disease") or "unknown").strip()
            split = (rec.get("split") or "train").strip()
            source_url = (rec.get("source_url") or "").strip()

            stem = f"{idx:05d}"
            img_rel = f"images/{stem}.jpg"
            mask_rel = f"masks/{stem}.png"

            with Image.open(io.BytesIO(img_bytes)) as im:
                im = im.convert("RGB")
                w, h = im.size
                im.save(OUT_DIR / img_rel, format="JPEG", quality=95)

            if mask_bytes:
                with Image.open(io.BytesIO(mask_bytes)) as mk:
                    mk.save(OUT_DIR / mask_rel, format="PNG")
            else:
                mask_rel = ""

            rows_meta.append({
                "id": stem,
                "image_path": img_rel,
                "mask_path": mask_rel,
                "plant": plant,
                "disease": disease,
                "split": split,
                "width": w,
                "height": h,
                "source_url": source_url,
            })
            idx += 1

    with open(META_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id", "image_path", "mask_path",
                "plant", "disease", "split",
                "width", "height", "source_url",
            ],
        )
        writer.writeheader()
        writer.writerows(rows_meta)

    print(f"[Done] Đã giải nén {len(rows_meta)} ảnh + mask vào {OUT_DIR}")
    print(f"[Done] Metadata lưu tại {META_CSV}")


if __name__ == "__main__":
    main()
