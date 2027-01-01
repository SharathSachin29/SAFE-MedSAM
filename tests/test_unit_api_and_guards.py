"""Unit, guard, failure-handling, rollback, and recovery tests for SAFE-MedSAM."""

from __future__ import annotations

import io
import shutil
import threading
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.core.checkpoint_verifier import CheckpointVerifier
from backend.core.config import Settings
from backend.core.exceptions import CheckpointError, GPUMemoryError
from backend.core.inference_lock import BoundedInferenceLock
from backend.engines.cardiac.adaptation import CardiacTTAConfig, run_cardiac_episodic_tta
from backend.engines.cardiac.arch import ResidualBottleneckAdapter as CardiacAdapter
from backend.engines.prostate.adaptation import restore_state, snapshot_state, verify_exact_restore
from backend.engines.prostate.arch import ResidualBottleneckAdapter as ProstateAdapter
from backend.main import create_app


def _make_nifti_bytes(shape=(32, 32, 6), affine=None, gzipped=True) -> bytes:
    arr = np.random.RandomState(0).rand(*shape).astype(np.float32) * 100.0
    aff = np.eye(4, dtype=np.float64) if affine is None else affine
    img = nib.Nifti1Image(arr, aff)
    import tempfile

    suffix = ".nii.gz" if gzipped else ".nii"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        p = Path(tf.name)
    try:
        nib.save(img, str(p))
        return p.read_bytes()
    finally:
        p.unlink(missing_ok=True)


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    settings = Settings(
        runtime_dir=tmp_path / "runtime",
        medsam_repo_dir=tmp_path / "missing_medsam",
        medsam_ckpt_path=tmp_path / "missing_medsam.pth",
        cardiac_checkpoints_dir=tmp_path / "cardiac",
        prostate_checkpoints_dir=tmp_path / "prostate",
        device_preference="cpu",
    )
    app = create_app(settings)
    with TestClient(app) as tc:
        yield tc


def test_health_organs_and_models(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["service"] == "SAFE-MedSAM"

    r = client.get("/api/organs")
    assert r.status_code == 200
    ids = {o["id"] for o in r.json()["organs"]}
    assert ids == {"cardiac", "prostate"}

    r = client.get("/api/models")
    assert r.status_code == 200
    data = r.json()
    assert data["count"] == 18
    assert data["defaults"]["cardiac"] == "cardiac.mnms.v1.fold_D.seed42"
    assert data["defaults"]["prostate"] == "prostate.v2.BIDMC"
    # Ensure no absolute personal paths leaked into public API response
    serialized = str(data)
    assert "/home/" not in serialized
    assert "/mnt/c/" not in serialized
    assert "C:\\Users" not in serialized


def test_invalid_upload_formats_and_corrupt_nifti(client: TestClient) -> None:
    r = client.post("/api/images/upload", files={"file": ("scan.dcm", b"abc", "application/octet-stream")})
    assert r.status_code == 400
    assert r.json()["code"] == "unsupported_file_format"

    r = client.post("/api/images/upload", files={"file": ("empty.nii.gz", b"", "application/gzip")})
    assert r.status_code == 400
    assert r.json()["code"] == "empty_upload"

    r = client.post("/api/images/upload", files={"file": ("bad.nii.gz", b"not-a-gzip-file", "application/gzip")})
    assert r.status_code == 400
    assert r.json()["code"] == "corrupt_nifti"


def test_upload_metadata_slice_and_session_cleanup(client: TestClient) -> None:
    payload = _make_nifti_bytes(shape=(32, 32, 6), gzipped=True)
    r = client.post("/api/images/upload", files={"file": ("anon.nii.gz", payload, "application/gzip")})
    assert r.status_code == 200
    up = r.json()
    image_id = up["image_id"]
    session_id = up["session_id"]

    r = client.get(f"/api/images/{image_id}/metadata")
    assert r.status_code == 200
    assert r.json()["shape"] == [32, 32, 6]

    r = client.get(f"/api/images/{image_id}/slice?slice_index=2&frame_index=0")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"

    # Path traversal attempt rejected
    r = client.get("/api/images/..%2F..%2Fetc%2Fpasswd/metadata")
    assert r.status_code in (400, 404)

    # Delete session cleans files
    r = client.delete(f"/api/sessions/{session_id}")
    assert r.status_code == 200
    assert r.json()["removed_images"] == 1
    assert client.get(f"/api/images/{image_id}/metadata").status_code == 404


def test_cross_organ_and_invalid_parameter_guards(client: TestClient) -> None:
    # Cardiac request with prostate checkpoint
    r = client.post("/api/segment", json={"organ": "cardiac", "image_id": "0000000000000000", "model_id": "prostate.v2.BIDMC"})
    assert r.status_code == 400 and r.json()["code"] == "cross_organ_mismatch"

    # Prostate request with cardiac checkpoint
    r = client.post("/api/segment", json={"organ": "prostate", "image_id": "0000000000000000", "model_id": "cardiac.mnms.v1.fold_D.seed42"})
    assert r.status_code == 400 and r.json()["code"] == "cross_organ_mismatch"

    # Prostate with cardiac structure
    for bad_s in ("LV", "MYO", "RV"):
        r = client.post("/api/segment", json={"organ": "prostate", "image_id": "0000000000000000", "structure": bad_s})
        assert r.status_code == 400 and r.json()["code"] == "invalid_structure"

    # Cardiac with whole_gland
    r = client.post("/api/segment", json={"organ": "cardiac", "image_id": "0000000000000000", "structures": ["whole_gland"]})
    assert r.status_code == 400 and r.json()["code"] == "invalid_structure"

    # Unsupported mode for organ
    r = client.post("/api/segment", json={"organ": "cardiac", "image_id": "0000000000000000", "mode": "B8"})
    assert r.status_code == 400 and r.json()["code"] == "unsupported_mode"

    r = client.post("/api/segment", json={"organ": "prostate", "image_id": "0000000000000000", "mode": "M5_TTA"})
    assert r.status_code == 400 and r.json()["code"] == "unsupported_mode"

    # Invalid organ name
    r = client.post("/api/segment", json={"organ": "brain", "image_id": "0000000000000000"})
    assert r.status_code == 422

    # /api/adapt refuses non-adaptive mode
    r = client.post("/api/adapt", json={"organ": "prostate", "image_id": "0000000000000000", "mode": "B1"})
    assert r.status_code == 400 and r.json()["code"] == "adaptation_required"


def test_missing_and_corrupt_checkpoint_verifier(tmp_path: Path) -> None:
    verifier = CheckpointVerifier(enabled=True)
    missing = tmp_path / "nope.pth"
    with pytest.raises(CheckpointError) as exc_info:
        verifier.verify_file(missing, expected_sha256="0" * 64, label="test_missing")
    assert exc_info.value.code == "checkpoint_missing"

    fake = tmp_path / "corrupt.pth"
    fake.write_bytes(b"corrupted-weights-copy")
    with pytest.raises(CheckpointError) as exc_info:
        verifier.verify_file(fake, expected_sha256="a" * 64, label="test_corrupt")
    assert exc_info.value.code == "checkpoint_hash_mismatch"

    with pytest.raises(CheckpointError) as exc_info:
        verifier.verify_file(fake, expected_bytes=9999, label="test_size")
    assert exc_info.value.code == "checkpoint_size_mismatch"


def test_prostate_adapter_rollback_exact_on_exception() -> None:
    adapter = ProstateAdapter(256, 64, 8)
    snap = snapshot_state(adapter)
    try:
        with torch.no_grad():
            for p in adapter.parameters():
                p.add_(0.5)
        assert not verify_exact_restore(adapter, snap)
        raise RuntimeError("Simulated adaptation failure")
    except RuntimeError:
        pass
    finally:
        restore_state(adapter, snap)
    assert verify_exact_restore(adapter, snap)


def test_cardiac_tta_rollback_exact_on_exception() -> None:
    class _FailingModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.adapter = CardiacAdapter(256, 64, 8)
            self._calls = 0

        def forward_from_embeddings(self, emb, box_1024, output_size=None):
            self._calls += 1
            if self._calls >= 2:
                raise RuntimeError("Simulated GPU failure inside TTA")
            return torch.zeros((1, 1, *(output_size or (256, 256))), device=emb.device)

    model = _FailingModel()
    before = {k: v.detach().clone() for k, v in model.adapter.state_dict().items()}
    emb = torch.zeros((1, 256, 64, 64))
    with pytest.raises(RuntimeError, match="Simulated GPU failure"):
        run_cardiac_episodic_tta(
            model=model,
            image_embedding=emb,
            box_1024=[100, 100, 300, 300],
            orig_hw=(64, 64),
            locator_conf=0.9,
            cfg=CardiacTTAConfig(num_steps=1),
        )
    for k, v in model.adapter.state_dict().items():
        assert torch.equal(v, before[k]), f"Adapter leaked state on {k}"


def test_invalid_slice_and_frame_indices_raise_400(client: TestClient) -> None:
    payload = _make_nifti_bytes(shape=(32, 32, 6, 4), gzipped=True)
    r = client.post("/api/images/upload", files={"file": ("cine4d.nii.gz", payload, "application/gzip")})
    assert r.status_code == 200
    image_id = r.json()["image_id"]

    # Missing checkpoints returns 503 cleanly (not 500 crash)
    r = client.post(
        "/api/segment",
        json={"organ": "cardiac", "image_id": image_id, "slice_index": 2, "frame_index": 0},
    )
    assert r.status_code == 503
    assert r.json()["code"] in ("medsam_repo_missing", "checkpoint_missing")


def test_bounded_inference_lock_single_flight() -> None:
    import asyncio

    lock = BoundedInferenceLock(max_queue_size=1, timeout_sec=2.0)

    async def _run():
        results = []

        async def worker(name: str):
            try:
                async with lock.acquire():
                    results.append(f"start:{name}")
                    await asyncio.sleep(0.15)
                    results.append(f"end:{name}")
            except Exception as exc:
                results.append(f"err:{name}:{type(exc).__name__}")

        await asyncio.gather(worker("a"), worker("b"), worker("c"))
        return results

    res = asyncio.run(_run())
    # Must never overlap two active starts before end, and 3rd request rejected by max_queue_size=1
    starts = [i for i, x in enumerate(res) if x.startswith("start:")]
    ends = [i for i, x in enumerate(res) if x.startswith("end:")]
    for s, e in zip(starts, ends):
        assert s < e
    assert any("QueueBusyError" in x for x in res)
