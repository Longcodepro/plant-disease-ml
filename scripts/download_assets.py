#!/usr/bin/env python3
"""
Tải hoặc cập nhật toàn bộ model & dataset từ Google Drive (thư mục Cuối kì)
vào đúng cấu trúc thư mục của nhánh `feat/crop-disease-curriculum-long`.

Cách dùng:
    # Chỉ tải nhóm nhẹ (~22 MB) để chạy Web Demo ngay:
    python scripts/download_assets.py --group demo

    # Tải 4 model tốt nhất của TN4 (~257 MB):
    python scripts/download_assets.py --group models

    # Tải bộ dữ liệu sạch clean_outdoor + internet_test (~2.05 GB) và tự giải nén:
    python scripts/download_assets.py --group dataset

    # Tải toàn bộ (hoặc thêm --force để ghi đè cập nhật bản mới):
    python scripts/download_assets.py --group all
    python scripts/download_assets.py --group demo --force

    # Xem danh sách file & Google Drive File ID:
    python scripts/download_assets.py --list
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent

# Thư mục gốc trên Google Drive ("Cuối kì"):
DRIVE_ROOT_FOLDER_URL = (
    "https://drive.google.com/drive/folders/1UAuZMr2ln0eybieXYFSYAIe0I_Td7hQk?usp=sharing"
)

ASSETS: Dict[str, List[Dict[str, str]]] = {
    "demo": [
        {
            "name": "production_best.onnx",
            "file_id": "1DmY7eEeDiiHorCkgR2XT2j5fBklH4oTE",
            "dest": "models/production_best.onnx",
            "size": "16 MB",
            "type": "file",
        },
        {
            "name": "production_cam_weights.npy",
            "file_id": "19BMWt5CJw6NPmFulw1rCyDI2Bwq_TviM",
            "dest": "models/production_cam_weights.npy",
            "size": "184 KB",
            "type": "file",
        },
        {
            "name": "production_meta.json",
            "file_id": "1fadnZbxuVTfcDqrP9GFobjAbseLYEtWt",
            "dest": "models/production_meta.json",
            "size": "4 KB",
            "type": "file",
        },
        {
            "name": "yolov8n_leaf.pt",
            "file_id": "1OGmMt0fXGpWyOA3yGwou3Byi1ItLTOXc",
            "dest": "models/yolo/yolov8n_leaf.pt",
            "size": "6 MB",
            "type": "file",
        },
    ],
    "models": [
        {
            "name": "tn4_convnext_tiny_stage2_36c_best.pth",
            "file_id": "1s7F3E9S4wlAqZS-xNefPzL6k3hJbzoRo",
            "dest": "models/tn4_convnext_tiny_stage2_36c_best.pth",
            "size": "107 MB",
            "type": "file",
        },
        {
            "name": "tn4_resnet50_stage2_36c_best.pth",
            "file_id": "19IbrxtgUsWOD-L4NF9DawStkdTiTF9ch",
            "dest": "models/tn4_resnet50_stage2_36c_best.pth",
            "size": "91 MB",
            "type": "file",
        },
        {
            "name": "tn4_resnet18_stage2_36c_best.pth",
            "file_id": "1YDMhyJx1HoWkMQH9lvd4ZxVdCsI374QI",
            "dest": "models/tn4_resnet18_stage2_36c_best.pth",
            "size": "43 MB",
            "type": "file",
        },
        {
            "name": "tn4_efficientnet_b0_stage2_36c_best.pth",
            "file_id": "1hsW1h2ukzq_TxKnAkyHzVHz5MN0QKm4M",
            "dest": "models/tn4_efficientnet_b0_stage2_36c_best.pth",
            "size": "16 MB",
            "type": "file",
        },
        {
            "name": "champion_v2_convnext_tiny_300px_best.pth",
            "file_id": "1TzlV55ShueQW08L0fuawODFdVRnaUdVA",
            "dest": "models/champion_v2_convnext_tiny_300px_best.pth",
            "size": "107 MB",
            "type": "file",
        },
    ],
    "dataset": [
        {
            "name": "internet_test.zip",
            "file_id": "1dJ-d9zIJGEp6TSFJcwnO_NZpdgFrudie",
            "dest": "data/internet_test",
            "zip_extract_to": "data",
            "size": "251 MB",
            "type": "zip",
        },
        {
            "name": "clean_outdoor.zip",
            "file_id": "14RBBwTYz63ug8PnKTMCF3_hC91455fXn",
            "dest": "data/clean_outdoor",
            "zip_extract_to": "data",
            "size": "1.8 GB",
            "type": "zip",
        },
        {
            "name": "plantdoc_test.zip",
            "file_id": "15WNvFn8Q7Ms-xnSZrMQXBxr00SQh9-rU",
            "dest": "data/plantdoc_test",
            "zip_extract_to": "data",
            "size": "943 MB",
            "type": "zip",
        },
    ],
}


def ensure_gdown():
    try:
        import gdown  # type: ignore
        return gdown
    except ImportError:
        print(
            "[ERROR] Thiếu thư viện `gdown`. Hãy cài bằng lệnh:\n"
            "    pip install gdown\n",
            file=sys.stderr,
        )
        sys.exit(1)


def print_asset_table() -> None:
    print(f"Google Drive Folder: {DRIVE_ROOT_FOLDER_URL}\n")
    for group, items in ASSETS.items():
        print(f"=== Nhóm: {group} ===")
        for it in items:
            dest_path = REPO_ROOT / it["dest"]
            status = "OK (đã có)" if dest_path.exists() else "CHƯA CÓ"
            print(
                f"  - {it['name']:<40} | {it['size']:<8} | ID: {it['file_id']} | {status}"
            )
        print()


def download_item(gdown, item: Dict[str, str], force: bool = False) -> None:
    dest_path = REPO_ROOT / item["dest"]
    if dest_path.exists() and not force:
        print(f"[SKIP] Đã tồn tại: {item['dest']} (thêm --force nếu muốn tải lại)")
        return

    url = f"https://drive.google.com/uc?id={item['file_id']}"

    if item["type"] == "file":
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[DOWNLOAD] {item['name']} ({item['size']}) -> {item['dest']}")
        out = gdown.download(url, str(dest_path), quiet=False)
        if not out:
            raise RuntimeError(
                f"Không tải được {item['name']} (ID: {item['file_id']}). "
                "Hãy đảm bảo thư mục Drive đã bật quyền 'Bất kỳ ai có đường liên kết đều có thể xem'."
            )
    elif item["type"] == "zip":
        extract_dir = REPO_ROOT / item["zip_extract_to"]
        extract_dir.mkdir(parents=True, exist_ok=True)
        tmp_zip = extract_dir / f".{item['name']}"
        print(f"[DOWNLOAD] {item['name']} ({item['size']}) -> {tmp_zip}")
        out = gdown.download(url, str(tmp_zip), quiet=False)
        if not out:
            raise RuntimeError(
                f"Không tải được {item['name']} (ID: {item['file_id']}). "
                "Hãy đảm bảo thư mục Drive đã bật quyền 'Bất kỳ ai có đường liên kết đều có thể xem'."
            )
        print(f"[EXTRACT] Giải nén {item['name']} vào {extract_dir} ...")
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            zf.extractall(extract_dir)
        tmp_zip.unlink(missing_ok=True)
        print(f"[DONE] Đã giải nén xong -> {item['dest']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tải model & dataset từ Google Drive cho nhánh feat/crop-disease-curriculum-long."
    )
    parser.add_argument(
        "--group",
        choices=["demo", "models", "dataset", "all"],
        default="demo",
        help="Nhóm tài nguyên cần tải (mặc định: demo).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Tải lại và ghi đè kể cả khi file/thư mục đã tồn tại.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Chỉ liệt kê danh sách file, File ID và trạng thái cục bộ.",
    )
    args = parser.parse_args()

    if args.list:
        print_asset_table()
        return

    gdown = ensure_gdown()
    groups = ["demo", "models", "dataset"] if args.group == "all" else [args.group]

    for g in groups:
        print(f"\n>>> Đang xử lý nhóm: {g}")
        for item in ASSETS[g]:
            download_item(gdown, item, force=args.force)

    print("\nHoàn tất tải tài nguyên!")


if __name__ == "__main__":
    main()
