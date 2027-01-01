"""Verify foundation, cardiac M&Ms V1, and prostate V1/V2 checkpoints against configs/model_registry.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.core.checkpoint_verifier import compute_sha256
from backend.core.config import load_settings
from backend.core.model_registry import ModelRegistry


def _check_one(label: str, path: Path, expected_sha: str, expected_bytes: int | None) -> str:
    if not path.is_file():
        print(f"  [MISSING] {label}: {path.name}")
        return "missing"
    sz = path.stat().st_size
    if expected_bytes is not None and sz != expected_bytes:
        print(f"  [SIZE_MISMATCH] {label}: {sz} != {expected_bytes}")
        return "mismatch"
    got = compute_sha256(path)
    if got.lower() != expected_sha.lower():
        print(f"  [HASH_MISMATCH] {label}: {got[:16]}... != {expected_sha[:16]}...")
        return "mismatch"
    print(f"  [OK] {label} ({sz:,} B, sha256={got[:12]}...)")
    return "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="Check all registered models, not just defaults.")
    args = ap.parse_args()

    settings = load_settings()
    registry = ModelRegistry(settings)

    counts = {"ok": 0, "missing": 0, "mismatch": 0}
    print("=== Foundation Backbone ===")
    fm = registry.foundation
    res = _check_one("medsam_vit_b", settings.medsam_ckpt_path, fm["sha256"], fm.get("bytes"))
    counts[res] += 1

    print("\n=== Registered Organ Models ===")
    models = registry.list_models()
    for m in models:
        if not args.all and not m["is_default"]:
            continue
        entry = registry.get_model(m["model_id"], organ=m["organ"])
        print(f"\n[{m['model_id']}] (default={m['is_default']})")
        if m["organ"] == "cardiac":
            paths = registry.resolve_cardiac_paths(entry)
            mapping = {
                "locator": (paths["locator"], entry["checkpoints"]["locator"]),
                "adapter_LV": (paths["LV"], entry["checkpoints"]["adapter_LV"]),
                "adapter_MYO": (paths["MYO"], entry["checkpoints"]["adapter_MYO"]),
                "adapter_RV": (paths["RV"], entry["checkpoints"]["adapter_RV"]),
            }
        else:
            paths = registry.resolve_prostate_paths(entry)
            mapping = {k: (paths[k], entry["checkpoints"][k]) for k in ("adapter", "locator", "calibration")}
        for k, (p, meta) in mapping.items():
            res = _check_one(k, p, meta["sha256"], meta.get("bytes"))
            counts[res] += 1

    print(f"\nSummary: OK={counts['ok']} MISSING={counts['missing']} MISMATCH={counts['mismatch']}")
    return 1 if (counts["missing"] > 0 or counts["mismatch"] > 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
