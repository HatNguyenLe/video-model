#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENV_PYTHON="$ROOT_DIR/.venv/bin/python"

if [ ! -x "$VENV_PYTHON" ]; then
  echo "Missing $VENV_PYTHON; create the server virtual environment first." >&2
  exit 1
fi

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is required to restart the server." >&2
  exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "curl is required for the post-deploy health check." >&2
  exit 1
fi

if [ -f "$ROOT_DIR/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

"$VENV_PYTHON" -m pip install -r "$ROOT_DIR/backend/requirements.txt"

if tmux has-session -t vmm 2>/dev/null; then
  tmux kill-session -t vmm
fi
tmux new-session -d -s vmm "cd \"$ROOT_DIR\" && bash \"$ROOT_DIR/scripts/run_server.sh\""

HEALTH_URL="http://127.0.0.1:${PORT:-8000}/api/health"
for attempt in {1..15}; do
  if curl --fail --silent --show-error --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
    echo "Deployment is healthy."
    exit 0
  fi
  sleep 2
done

echo "Deployment started, but the health check failed: $HEALTH_URL" >&2
exit 1
