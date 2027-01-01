"""Check Python, CUDA, GPU VRAM, disk space, and required backend dependencies."""

from __future__ import annotations

import importlib
import platform
import shutil
import sys
from pathlib import Path

REQUIRED_MODULES = [
    "torch",
    "fastapi",
    "uvicorn",
    "pydantic",
    "nibabel",
    "numpy",
    "scipy",
    "skimage",
    "cv2",
    "PIL",
]


def main() -> int:
    print(f"Python: {sys.version.split()[0]} ({platform.platform()})")
    missing = []
    for mod in REQUIRED_MODULES:
        try:
            m = importlib.import_module(mod)
            print(f"  [OK] {mod}: {getattr(m, '__version__', 'installed')}")
        except Exception as exc:
            print(f"  [MISSING] {mod}: {exc}")
            missing.append(mod)

    try:
        import torch

        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(f"  VRAM free/total: {free_b / (1024**2):.0f} / {total_b / (1024**2):.0f} MiB")
    except Exception:
        pass

    root = Path(__file__).resolve().parent.parent
    usage = shutil.disk_usage(root)
    print(f"Disk free at workspace: {usage.free / (1024**3):.2f} GiB")

    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
