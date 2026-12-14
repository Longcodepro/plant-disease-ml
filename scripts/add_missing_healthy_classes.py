#!/usr/bin/env python3
"""
Bổ sung 2 lớp lá khỏe mạnh còn thiếu (`Squash___healthy` và `Orange___healthy`)
vào `data/plantwild_v1/` để hoàn thiện đủ 36 lớp (14 loài cây đều có lớp khỏe + bệnh).
"""

from __future__ import annotations

import io
import shutil
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
PLANTWILD_DIR = ROOT_DIR / "data" / "plantwild_v1"
SQUASH_SRC = ROOT_DIR / "_legacy_backup" / "datav4" / "ood_55_classes" / "squash leaf"
TMP_PARQUET = ROOT_DIR / "data" / "_tmp_orange_parquet"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def copy_squash_healthy() -> int:
    dst_dir = PLANTWILD_DIR / "Squash___healthy"
    dst_dir.mkdir(parents=True, exist_ok=True)
    if not SQUASH_SRC.exists():
        print(f"[Warn] Không tìm thấy {SQUASH_SRC}")
        return 0
    count = 0
    for p in sorted(SQUASH_SRC.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            shutil.copy2(p, dst_dir / p.name)
            count += 1
    print(f"[Done] Squash___healthy: {count} ảnh")
    return count


def fetch_orange_healthy(target_min: int = 300) -> int:
    dst_dir = PLANTWILD_DIR / "Orange___healthy"
    dst_dir.mkdir(parents=True, exist_ok=True)
    TMP_PARQUET.mkdir(parents=True, exist_ok=True)

    repo_id = "Project-AgML/orange_leaf_disease_classification"
    # label=5 là healthy_leaf; ưu tiên kiểm tra các shard giữa trước
    shard_order = [2, 3, 1, 4, 0, 5]
    saved = 0

    for idx in shard_order:
        if saved >= target_min:
            break
        rel = f"data/train-{idx:05d}-of-00006.parquet"
        print(f"[Download] {repo_id} -> {rel} ...")
        pq_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=rel,
                local_dir=str(TMP_PARQUET),
            )
        )
        table = pq.read_table(pq_path)
        for rec in table.to_pylist():
            if rec.get("label") != 5:
                continue
            img_cell = rec.get("image")
            img_bytes = img_cell.get("bytes") if isinstance(img_cell, dict) else img_cell
            if not img_bytes:
                continue
            with Image.open(io.BytesIO(img_bytes)) as im:
                im = im.convert("RGB")
                im.save(dst_dir / f"orange_healthy_{saved:04d}.jpg", format="JPEG", quality=95)
            saved += 1
        pq_path.unlink(missing_ok=True)

    shutil.rmtree(TMP_PARQUET, ignore_errors=True)
    print(f"[Done] Orange___healthy: {saved} ảnh")
    return saved


def main() -> None:
    copy_squash_healthy()
    fetch_orange_healthy(target_min=300)


if __name__ == "__main__":
    main()
