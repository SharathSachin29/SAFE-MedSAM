#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Load .env if present (without printing secrets)
if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi

# Resolve Python interpreter cleanly (respects SAFE_MEDSAM_PYTHON, then .venv, then system python3)
if [[ -n "${SAFE_MEDSAM_PYTHON:-}" ]]; then
  PY="${SAFE_MEDSAM_PYTHON}"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PY="${REPO_ROOT}/.venv/bin/python"
else
  PY="python3"
fi

HOST="${SAFE_MEDSAM_HOST:-127.0.0.1}"
PORT="${SAFE_MEDSAM_PORT:-8000}"

echo "Starting SAFE-MedSAM Integrated Backend on http://${HOST}:${PORT} (single worker, lazy GPU loading)"
echo "Swagger UI: http://${HOST}:${PORT}/docs"
exec "${PY}" -m uvicorn backend.main:app --host "${HOST}" --port "${PORT}" --workers 1
