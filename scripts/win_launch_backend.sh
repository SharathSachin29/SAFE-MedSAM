#!/usr/bin/env bash
set -euo pipefail

REPO_WSL="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PORT="${2:-8000}"

cd "$REPO_WSL"
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

PY="${SAFE_MEDSAM_PYTHON:-.venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

echo "[WSL 1/3] Checking Python environment ($PY)..."
"$PY" scripts/check_environment.py

echo "[WSL 2/3] Verifying required checkpoints (SHA-256)..."
if ! "$PY" scripts/verify_checkpoints.py; then
  echo "[WARNING] One or more checkpoints missing/mismatched. API will still start for smoke/metadata checks."
fi

mkdir -p runtime
echo "[WSL 3/3] Starting uvicorn backend.main:app on 127.0.0.1:${PORT}..."
nohup "$PY" -m uvicorn backend.main:app --host 127.0.0.1 --port "$PORT" --workers 1 > runtime/backend.log 2>&1 &
echo "$!" > runtime/backend.pid

for _ in $(seq 1 40); do
  if "$PY" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/api/health', timeout=2).read()" >/dev/null 2>&1; then
    echo "READY"
    exit 0
  fi
  sleep 0.5
done

echo "START_TIMEOUT"
exit 1
