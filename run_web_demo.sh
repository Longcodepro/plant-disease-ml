#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
echo "Khởi chạy Web Demo nền trắng tại http://127.0.0.1:8000 ..."
/home/long/miniconda3/envs/MachineLearning/bin/python -m uvicorn backend.web_demo:app --host 0.0.0.0 --port 8000
