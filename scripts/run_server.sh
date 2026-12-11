#!/usr/bin/env bash
# Chạy server không dùng Docker. Khuyến nghị chạy trong tmux/screen hoặc systemd.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv}"

if [ -f "$ROOT_DIR/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi
[ -d "$VENV_DIR" ] && source "$VENV_DIR/bin/activate"

export VM_DATA_DIR="${VM_DATA_DIR:-$ROOT_DIR/workspace}"
export FINETRAINERS_DIR="${FINETRAINERS_DIR:-$ROOT_DIR/third_party/finetrainers}"

cd "$ROOT_DIR/backend"
echo "Giao diện: http://<ip-server>:${PORT:-8000}/${ADMIN_TOKEN:+#token=$ADMIN_TOKEN}"
exec uvicorn app.main:create_app --factory --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}"
