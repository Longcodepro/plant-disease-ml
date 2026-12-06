#!/usr/bin/env bash
# ==============================================================================
# PlantGuard AI — Máy chủ quét bệnh trên điện thoại (Mobile Web App)
# Chạy mô hình ResNet-18 INT8 phục vụ chẩn đoán tức thì qua Camera điện thoại.
# Cách dùng:  ./run_mobile.sh
# ==============================================================================

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Tự tìm Python runtime có đủ uvicorn, fastapi, onnxruntime
PYTHON_BIN=""
for candidate in \
    "/home/long/miniconda3/bin/python" \
    "$HOME/.venvs/plant-disease/bin/python" \
    "$ROOT_DIR/.venv/bin/python" \
    "$(command -v python3 || true)"; do
    if [[ -n "$candidate" && -x "$candidate" ]] && "$candidate" -c "import uvicorn, fastapi, onnxruntime" 2>/dev/null; then
        PYTHON_BIN="$candidate"
        break
    fi
done

if [[ -z "$PYTHON_BIN" ]]; then
    echo "[ERROR] Không tìm thấy môi trường Python có đủ uvicorn, fastapi, onnxruntime."
    exit 1
fi

# Tự động lấy địa chỉ IP LAN của máy tính
LAN_IP=$("$PYTHON_BIN" -c "
import socket
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.connect(('8.8.8.8', 80))
    print(s.getsockname()[0])
    s.close()
except Exception:
    print('127.0.0.1')
")

PORT=8000

echo "======================================================================"
echo " 🌿 PLANT DISEASE SCANNER — MOBILE DEV SERVER"
echo "======================================================================"
echo " 📱 HƯỚNG DẪN MỞ TRÊN ĐIỆN THOẠI:"
echo "    1. Kết nối điện thoại vào CHUNG MẠNG WI-FI với máy tính này."
echo "    2. Mở trình duyệt trên điện thoại (Chrome / Safari), truy cập:"
echo ""
echo "       👉 http://${LAN_IP}:${PORT}/mobile"
echo "       (hoặc: http://${LAN_IP}:${PORT})"
echo ""
echo "    3. Bấm 'Chụp ảnh bằng Camera' để quét mầm bệnh lá cây!"
echo ""
echo " ⚡ MÔ HÌNH: ResNet-18 v2 INT8 (10.7 MB) · Tốc độ chẩn đoán ~10ms"
echo " 🚪 Nhấn Ctrl+C để dừng máy chủ bất cứ lúc nào."
echo "======================================================================"

cd "$ROOT_DIR"
exec "$PYTHON_BIN" -m uvicorn backend.main:app --host 0.0.0.0 --port "$PORT"
