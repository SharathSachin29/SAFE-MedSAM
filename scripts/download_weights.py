"""Authorized checkpoint restoration helper for SAFE-MedSAM.

- Can download the official Apache-2.0 MedSAM ViT-B checkpoint from Zenodo with SHA-256 verification.
- Can download the authorized SAFE-MedSAM-MnMs V1 release bundle (12 folds) from GitHub Releases
  and extract selected/all folds into CARDIAC_CHECKPOINTS_DIR with SHA-256 verification.
- Prostate V1/V2 weights are NOT currently published as a GitHub release asset; instructs users
  to restore authorized local checkpoints from SharathSachin29/prostate-mri's CHECKPOINT_MANIFEST.md
  or copy them into PROSTATE_CHECKPOINTS_DIR.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARDIAC_RELEASE_TAR_URL = (
    "https://github.com/SharathSachin29/cardiac-mri/releases/download/v1.0.0/"
    "safe_medsam_mnms_v1_best_weights_12folds.tar.gz"
)
CARDIAC_RELEASE_TAR_SHA256 = "4ae35bb1ed40cbe96ebd0b1b1860ddc088da78932192a3d5e9785f9c65b91469"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_and_verify(url: str, dest: Path, expected_sha256: str, expected_bytes: int | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}\n  -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    if expected_bytes is not None and tmp.stat().st_size != expected_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded size mismatch for {dest.name}.")
    got = sha256_file(tmp)
    if got.lower() != expected_sha256.lower():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {dest.name}: {got} != {expected_sha256}")
    tmp.replace(dest)
    print(f"Verified OK: {dest} (sha256={got[:12]}...)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-medsam", action="store_true", help="Download official MedSAM ViT-B (Apache 2.0, 375 MB).")
    ap.add_argument("--medsam-dest", default=str(ROOT / "weights" / "medsam_vit_b.pth"))
    ap.add_argument("--download-cardiac-v1", action="store_true", help="Download cardiac M&Ms V1 release bundle (31 MB).")
    ap.add_argument("--cardiac-dest", default=str(ROOT / "weights" / "cardiac"))
    args = ap.parse_args()

    reg = json.loads((ROOT / "configs" / "model_registry.json").read_text(encoding="utf-8"))
    if args.download_medsam:
        fm = reg["foundation"]
        dest = Path(args.medsam_dest)
        if dest.is_file() and sha256_file(dest).lower() == fm["sha256"].lower():
            print(f"Already present & verified: {dest}")
        else:
            download_and_verify(fm["official_url"], dest, fm["sha256"], fm.get("bytes"))

    if args.download_cardiac_v1:
        dest_dir = Path(args.cardiac_dest)
        tar_path = ROOT / "runtime" / "downloads" / "safe_medsam_mnms_v1_best_weights_12folds.tar.gz"
        if not (tar_path.is_file() and sha256_file(tar_path).lower() == CARDIAC_RELEASE_TAR_SHA256.lower()):
            download_and_verify(CARDIAC_RELEASE_TAR_URL, tar_path, CARDIAC_RELEASE_TAR_SHA256)
        dest_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                # Safe extraction guard (prevent path traversal)
                if member.name.startswith("/") or ".." in Path(member.name).parts:
                    raise RuntimeError(f"Unsafe tar member skipped: {member.name}")
                # Extract checkpoints/fold_*/... -> dest_dir/fold_*/...
                parts = Path(member.name).parts
                if len(parts) >= 3 and parts[0] == "checkpoints" and parts[1].startswith("fold_"):
                    out_p = dest_dir / parts[1] / parts[2]
                    if member.isfile():
                        out_p.parent.mkdir(parents=True, exist_ok=True)
                        src = tf.extractfile(member)
                        if src is not None:
                            out_p.write_bytes(src.read())
        print(f"Extracted cardiac M&Ms V1 folds to {dest_dir}")

    if not args.download_medsam and not args.download_cardiac_v1:
        print("Usage: python scripts/download_weights.py [--download-medsam] [--download-cardiac-v1]")
        print("\nNote on prostate V1/V2 weights:")
        print("  Prostate release assets are not yet hosted on GitHub Releases.")
        print("  Place authorized checkpoints into PROSTATE_CHECKPOINTS_DIR (default ./weights/prostate):")
        print("    prostate_<SITE>/adapter_best.pth and box_locator_<SITE>.pth")
        print("  Then run: python scripts/verify_checkpoints.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
