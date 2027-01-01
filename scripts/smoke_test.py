"""Lightweight API smoke test (CPU/no-weights safe — verifies health, organs, models, OpenAPI, guards)."""

from __future__ import annotations

import argparse
import json
import sys
import httpx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    with httpx.Client(timeout=30.0) as client:
        r = client.get(f"{base}/api/health")
        assert r.status_code == 200, f"/api/health failed: {r.status_code} {r.text}"
        health = r.json()
        print("Health:", json.dumps(health, indent=2))

        r = client.get(f"{base}/api/organs")
        assert r.status_code == 200
        organs = [o["id"] for o in r.json()["organs"]]
        assert set(organs) == {"cardiac", "prostate"}, f"Unexpected organs: {organs}"
        print("Organs:", organs)

        r = client.get(f"{base}/api/models")
        assert r.status_code == 200
        models = r.json()
        print(f"Models registered: {models['count']}, defaults={models['defaults']}")

        r = client.get(f"{base}/openapi.json")
        assert r.status_code == 200
        paths = sorted(r.json().get("paths", {}).keys())
        print(f"OpenAPI paths ({len(paths)}): {paths}")

        # Negative guard: cross-organ mismatch must fail with 400
        r = client.post(
            f"{base}/api/segment",
            json={
                "organ": "cardiac",
                "image_id": "0000000000000000",
                "model_id": "prostate.v2.BIDMC",
            },
        )
        assert r.status_code == 400 and r.json().get("code") == "cross_organ_mismatch", (
            f"Expected 400 cross_organ_mismatch, got {r.status_code}: {r.text}"
        )
        print("Cross-organ guard: PASS (400 cross_organ_mismatch)")

        # Negative guard: prostate with LV must fail with 400
        r = client.post(
            f"{base}/api/segment",
            json={
                "organ": "prostate",
                "image_id": "0000000000000000",
                "structure": "LV",
            },
        )
        assert r.status_code == 400 and r.json().get("code") == "invalid_structure", (
            f"Expected 400 invalid_structure, got {r.status_code}: {r.text}"
        )
        print("Invalid structure guard: PASS (400 invalid_structure)")

    print("SMOKE TEST PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
