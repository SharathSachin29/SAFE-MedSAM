"""Strict checkpoint loading & SHA-256 verification for cardiac M&Ms V1."""

from __future__ import annotations

from typing import Dict

import torch

from backend.core.checkpoint_verifier import CheckpointVerifier
from backend.core.exceptions import CheckpointError
from backend.core.model_registry import ModelRegistry
from backend.engines.cardiac.arch import (
    CoarseCardiacUNet,
    ResidualBottleneckAdapter,
    SafeMedSAMAdapterModel,
)


def load_cardiac_bundle(
    *,
    entry: Dict,
    medsam_model: torch.nn.Module,
    registry: ModelRegistry,
    verifier: CheckpointVerifier,
    device: str,
) -> tuple[CoarseCardiacUNet, Dict[str, SafeMedSAMAdapterModel], Dict[str, str]]:
    """Verify SHA-256 and strictly load locator + LV/MYO/RV adapters for one M&Ms fold."""
    paths = registry.resolve_cardiac_paths(entry)
    ckpts_meta = entry["checkpoints"]

    verified_hashes: Dict[str, str] = {}
    verified_hashes["locator"] = verifier.verify_file(
        paths["locator"],
        expected_sha256=ckpts_meta["locator"]["sha256"],
        expected_bytes=ckpts_meta["locator"].get("bytes"),
        label=f"{entry['model_id']}:locator",
    )
    for struct in ("LV", "MYO", "RV"):
        key = f"adapter_{struct}"
        verified_hashes[key] = verifier.verify_file(
            paths[struct],
            expected_sha256=ckpts_meta[key]["sha256"],
            expected_bytes=ckpts_meta[key].get("bytes"),
            label=f"{entry['model_id']}:{key}",
        )

    try:
        loc_raw = torch.load(paths["locator"], map_location=device, weights_only=True)
        loc_sd = loc_raw["model"] if isinstance(loc_raw, dict) and "model" in loc_raw else loc_raw
        locator = CoarseCardiacUNet(in_channels=1, base_ch=16, out_channels=3).to(device)
        locator.load_state_dict(loc_sd, strict=True)
        locator.eval()

        adapters: Dict[str, SafeMedSAMAdapterModel] = {}
        for struct in ("LV", "MYO", "RV"):
            ad_raw = torch.load(paths[struct], map_location=device, weights_only=True)
            ad_sd = ad_raw["adapter"] if isinstance(ad_raw, dict) and "adapter" in ad_raw else ad_raw
            adapter = ResidualBottleneckAdapter(in_channels=256, bottleneck_dim=64, num_groups=8)
            adapter.load_state_dict(ad_sd, strict=True)
            adapters[struct] = SafeMedSAMAdapterModel(medsam_model=medsam_model, adapter=adapter).to(device).eval()
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(
            f"Failed to load cardiac checkpoint state dictionary for '{entry['model_id']}'.",
            code="checkpoint_incompatible",
            detail={"error": str(exc)},
        ) from exc

    return locator, adapters, verified_hashes
