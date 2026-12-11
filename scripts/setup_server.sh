#!/usr/bin/env bash
# Cài đặt không dùng Docker (Ubuntu + NVIDIA driver + CUDA 12.x đã có sẵn).
# Dùng:  bash scripts/setup_server.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv}"
FINETRAINERS_DIR="${FINETRAINERS_DIR:-$ROOT_DIR/third_party/finetrainers}"
FINETRAINERS_REF="${FINETRAINERS_REF:-v0.2.0}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"

python3 -m venv "$VENV_DIR"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
pip install --upgrade pip wheel

pip install "torch==2.6.*" "torchvision==0.21.*" --index-url "$TORCH_INDEX"

if [ ! -d "$FINETRAINERS_DIR/.git" ]; then
  git clone --depth 1 --branch "$FINETRAINERS_REF" https://github.com/a-r-r-o-w/finetrainers.git "$FINETRAINERS_DIR"
fi
pip install -r "$FINETRAINERS_DIR/requirements.txt" "torchao>=0.7,<0.11"
pip install -r "$ROOT_DIR/backend/requirements.txt"

if [ ! -f "$ROOT_DIR/.env" ]; then
  cp "$ROOT_DIR/.env.example" "$ROOT_DIR/.env"
  sed -i "s/^ADMIN_TOKEN=.*/ADMIN_TOKEN=$(openssl rand -hex 24)/" "$ROOT_DIR/.env"
  echo "FINETRAINERS_DIR=$FINETRAINERS_DIR" >> "$ROOT_DIR/.env"
  echo "Đã tạo .env với ADMIN_TOKEN ngẫu nhiên:"
  grep ADMIN_TOKEN "$ROOT_DIR/.env"
fi

echo "Xong. Chạy server: bash scripts/run_server.sh"
