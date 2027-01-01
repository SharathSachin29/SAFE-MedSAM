"""Alternating cardiac <-> prostate model-switching stress test against a live backend."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--cardiac-nifti", required=True)
    ap.add_argument("--prostate-nifti", required=True)
    ap.add_argument("--cardiac-slice", type=int, default=5)
    ap.add_argument("--cardiac-frame", type=int, default=0)
    ap.add_argument("--prostate-slice", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=10, help="Total alternating requests.")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    with httpx.Client(timeout=300.0) as client:
        with open(args.cardiac_nifti, "rb") as f:
            r = client.post(f"{base}/api/images/upload", files={"file": ("cardiac_anon.nii.gz", f, "application/gzip")})
        r.raise_for_status()
        c_img = r.json()["image_id"]

        with open(args.prostate_nifti, "rb") as f:
            r = client.post(f"{base}/api/images/upload", files={"file": ("prostate_anon.nii.gz", f, "application/gzip")})
        r.raise_for_status()
        p_img = r.json()["image_id"]

        records = []
        for i in range(args.rounds):
            if i % 2 == 0:
                body = {
                    "organ": "cardiac",
                    "image_id": c_img,
                    "frame_index": args.cardiac_frame,
                    "slice_index": args.cardiac_slice,
                    "structures": ["LV", "MYO", "RV"],
                    "enable_tta": True,
                    "include_overlays": False,
                }
            else:
                body = {
                    "organ": "prostate",
                    "image_id": p_img,
                    "slice_index": args.prostate_slice,
                    "structure": "whole_gland",
                    "mode": "B8",
                    "include_overlays": False,
                }
            r = client.post(f"{base}/api/segment", json=body)
            r.raise_for_status()
            d = r.json()
            records.append({
                "idx": i + 1,
                "organ": d["organ"],
                "model_id": d["model_id"],
                "fg_final": d["foreground_pixels_final"],
                "safety": d["safety_decision"],
                "rollback_verified": d["rollback_verified"],
                "latency_ms": d["latency_ms"],
                "switch_ms": d["switch_ms"],
                "vram_alloc_mib": d["vram"]["allocated_mib"],
                "vram_peak_mib": d["vram"]["peak_allocated_mib"],
            })
            print(json.dumps(records[-1]))

        # Verify exact repeatability per organ
        cardiac_fg = [x["fg_final"] for x in records if x["organ"] == "cardiac"]
        prostate_fg = [x["fg_final"] for x in records if x["organ"] == "prostate"]
        assert all(x == cardiac_fg[0] for x in cardiac_fg), f"Cardiac drift across switches: {cardiac_fg}"
        assert all(x == prostate_fg[0] for x in prostate_fg), f"Prostate drift across switches: {prostate_fg}"
        assert all(x["rollback_verified"] for x in records)
        print(f"\nALL {args.rounds} ALTERNATING SWITCHES PASSED (zero drift, rollback verified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
