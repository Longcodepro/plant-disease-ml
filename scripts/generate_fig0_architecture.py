#!/usr/bin/env python3
"""Vẽ sơ đồ kiến trúc toàn trình hệ thống (Fig 0, 300 DPI) cho Chương 1 của báo cáo."""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT_DIR / "notebooks" / "eda_reports" / "figures" / "fig0_system_architecture.png"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, title, subtitle, facecolor, edgecolor):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.6,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=8.5, color="#334155")


def main():
    fig, ax = plt.subplots(figsize=(13.5, 4.2), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    ax.text(
        7.0, 4.05,
        "KIẾN TRÚC HỆ THỐNG CHẨN ĐOÁN BỆNH LÁ CÂY NGOÀI TRỜI (TWO-STAGE + XAI + BIỂU QUYẾT)",
        ha="center", va="center", fontsize=12, fontweight="bold", color="#0f172a",
    )

    draw_box(ax, 0.3, 1.5, 2.1, 1.8, "1. Ảnh Đầu Vào", "Ảnh chụp ngoài vườn\n(Web / Mobile Camera)", "#f1f5f9", "#475569")
    draw_box(ax, 3.0, 1.5, 2.3, 1.8, "2. Tầng 1: YOLOv8n", "Phát hiện & cắt từng\nđơn lá (nới viền 10%)", "#e0f2fe", "#0284c7")
    draw_box(ax, 5.9, 1.5, 2.6, 1.8, "3. Tầng 2: CNN + XAI", "2 đầu ra: 14 Cây & 36 Lớp\nGrad-CAM tô đốm bệnh\n(học từ Mask PlantSeg)", "#dcfce7", "#16a34a")
    draw_box(ax, 9.1, 1.5, 2.3, 1.8, "4. Biểu Quyết", "Trọng số mỗi lá:\nDiện tích × log(Độ nét)\nWeighted Soft Voting", "#fef3c7", "#d97706")
    draw_box(ax, 12.0, 1.5, 1.7, 1.8, "5. Kết Luận", "Tên cây + Bệnh\nXAI từng lá\n(FastAPI / Web)", "#fce7f3", "#db2777")

    arrow_kw = dict(arrowstyle="->,head_width=0.28,head_length=0.32", color="#334155", lw=1.8)
    for x1, x2 in [(2.45, 2.95), (5.35, 5.85), (8.55, 9.05), (11.45, 11.95)]:
        ax.annotate("", xy=(x2, 2.4), xytext=(x1, 2.4), arrowprops=arrow_kw)

    # Nhánh dự phòng nếu ảnh chụp dí sát 1 lá (0 box YOLO)
    ax.annotate(
        "", xy=(7.2, 1.45), xytext=(1.35, 1.45),
        arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.25", color="#64748b", lw=1.2, ls="--", connectionstyle="arc3,rad=0.18"),
    )
    ax.text(4.3, 0.55, "Cơ chế dự phòng: Nếu chụp dí sát lá (0 box YOLO) → chuyển thẳng ảnh gốc sang Tầng 2", ha="center", va="center", fontsize=8.3, color="#475569", style="italic")

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight", facecolor="white")
    print("Đã xuất:", OUT_PATH)


if __name__ == "__main__":
    main()
