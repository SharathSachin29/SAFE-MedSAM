"""Strict checkpoint and calibration loading for prostate V1/V2."""

from __future__ import annotations

import json
from typing import Any, Dict

import torch

from backend.core.checkpoint_verifier import CheckpointVerifier
from backend.core.exceptions import CheckpointError
from backend.core.model_registry import ModelRegistry
from backend.engines.prostate.arch import CoarseProstateUNet, ResidualBottleneckAdapter


def load_prostate_bundle(
    *,
    entry: Dict[str, Any],
    registry: ModelRegistry,
    verifier: CheckpointVerifier,
    device: str,
) -> tuple[ResidualBottleneckAdapter, CoarseProstateUNet, Dict[str, Any], Dict[str, str]]:
    paths = registry.resolve_prostate_paths(entry)
    ckpts_meta = entry["checkpoints"]

    verified_hashes: Dict[str, str] = {}
    for kind in ("adapter", "locator", "calibration"):
        verified_hashes[kind] = verifier.verify_file(
            paths[kind],
            expected_sha256=ckpts_meta[kind]["sha256"],
            expected_bytes=ckpts_meta[kind].get("bytes"),
            label=f"{entry['model_id']}:{kind}",
        )

    try:
        ad_raw = torch.load(paths["adapter"], map_location="cpu", weights_only=True)
        ad_sd = ad_raw["adapter_state_dict"] if isinstance(ad_raw, dict) and "adapter_state_dict" in ad_raw else ad_raw
        adapter = ResidualBottleneckAdapter(in_channels=256, bottleneck_dim=64, num_groups=8).to(device)
        adapter.load_state_dict(ad_sd, strict=True)
        adapter.eval()

        loc_raw = torch.load(paths["locator"], map_location="cpu", weights_only=True)
        loc_sd = loc_raw["model_state_dict"] if isinstance(loc_raw, dict) and "model_state_dict" in loc_raw else loc_raw
        locator = CoarseProstateUNet(in_channels=1, base_ch=16, out_channels=1).to(device)
        locator.load_state_dict(loc_sd, strict=True)
        locator.eval()

        cal = json.loads(paths["calibration"].read_text(encoding="utf-8"))
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(
            f"Failed to load prostate checkpoint state dictionary for '{entry['model_id']}'.",
            code="checkpoint_incompatible",
            detail={"error": str(exc)},
        ) from exc

    return adapter, locator, cal, verified_hashes
