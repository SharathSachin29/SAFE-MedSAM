#!/usr/bin/env bash
set -euo pipefail

# SAFE-MedSAM Integrated Backend — Portable Setup Script (Ubuntu / WSL2)
# Creates an isolated venv ONLY if SAFE_MEDSAM_PYTHON is not provided.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${SAFE_MEDSAM_PYTHON:-python3}"
VENV_DIR="${SAFE_MEDSAM_VENV:-${REPO_ROOT}/.venv}"

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "Creating isolated Python environment at ${VENV_DIR} ..."
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

echo "Installing requirements (adjust torch index-url for your CUDA version if needed) ..."
"${VENV_DIR}/bin/pip" install --upgrade pip
"${VENV_DIR}/bin/pip" install -r "${REPO_ROOT}/requirements.txt"

if [[ ! -f "${REPO_ROOT}/.env" ]]; then
  cp "${REPO_ROOT}/.env.example" "${REPO_ROOT}/.env"
  echo "Created .env from .env.example — update paths before starting."
fi

"${VENV_DIR}/bin/python" "${REPO_ROOT}/scripts/check_environment.py"
echo "Setup complete. Next: run scripts/verify_checkpoints.py and scripts/start_backend.sh"
