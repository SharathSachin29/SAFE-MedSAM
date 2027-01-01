"""Regression tests for P8 opt-in prostate localization helper (largest_cc=False preserves exact L0 parity)."""

from __future__ import annotations

import numpy as np

from backend.engines.prostate.preprocessing import extract_prostate_box, interpolate_volume_boxes_l5


def test_extract_prostate_box_l0_default_keeps_union():
    prob = np.zeros((128, 128), dtype=np.float32)
    prob[40:60, 40:60] = 0.9   # Main gland blob (400 px)
    prob[5:12, 100:108] = 0.8  # Spurious distant noise island (56 px)
    b_l0 = extract_prostate_box(prob, (256, 256), threshold=0.35, min_area=20, pad=12)
    assert b_l0 is not None
    # L0 union stretches to x2 >= 216, y1 <= 10
    assert b_l0[1] <= 10 and b_l0[2] >= 216


def test_extract_prostate_box_l3_largest_cc_drops_noise_island():
    prob = np.zeros((128, 128), dtype=np.float32)
    prob[40:60, 40:60] = 0.9   # Main gland blob (400 px)
    prob[5:12, 100:108] = 0.8  # Spurious distant noise island (56 px)
    b_l3 = extract_prostate_box(prob, (256, 256), threshold=0.35, min_area=20, pad=12, largest_cc=True)
    assert b_l3 is not None
    # L3 largest CC tightly frames main blob [80..120] +/- 12 -> [68, 68, 132, 132]
    assert b_l3 == (68, 68, 132, 132)


def test_extract_prostate_box_below_min_area_returns_none():
    prob = np.zeros((128, 128), dtype=np.float32)
    prob[10:12, 10:12] = 0.9  # 4 px < min_area=20
    assert extract_prostate_box(prob, (256, 256), largest_cc=True) is None


def test_l5_volume_interpolation_fills_gap_and_drops_isolated_outlier():
    # Slice 0 is a disconnected outlier (gap=4 > max_gap=2); slices 5..7 form longest run with internal gap at z=6
    raw = [
        (10, 10, 30, 30),  # outlier
        None, None, None, None,
        (50, 60, 100, 120),
        None,              # internal gap (to be linearly interpolated)
        (54, 64, 104, 124),
        None,
    ]
    out = interpolate_volume_boxes_l5(raw, max_gap=2)
    assert out[0] is None
    assert out[5] == (50, 60, 100, 120)
    assert out[6] == (52, 62, 102, 122)
    assert out[7] == (54, 64, 104, 124)
    assert out[8] is None


def test_prostate_engine_resolve_auto_box_does_not_fallback_to_l0(tmp_path):
    """FAIL if L3 or L5 silently replaces itself with L0 union box."""
    import nibabel as nib
    from backend.engines.prostate.inference import ProstateEngine
    from backend.engines.prostate.preprocessing import load_prostate_slice

    # Create a tiny synthetic 7-slice 3D NIfTI volume
    vol = np.zeros((256, 256, 7), dtype=np.float32)
    nii_path = tmp_path / "synthetic_p.nii.gz"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(nii_path))

    # Build a fake ProstateEngine bypassing GPU loading
    eng = ProstateEngine.__new__(ProstateEngine)

    # Mock locator: z=0 is outlier blob; z=2,4 have main blob; z=3 is empty gap; z=4 ALSO has a distant FP island
    class _FakeProb:
        def __init__(self, arr):
            self._arr = arr
        def __getitem__(self, item):
            return self._arr[item]

    slice_counter = {"idx": 0}
    def fake_run_locator(slice_hw, *, largest_cc=False):
        from backend.engines.prostate.preprocessing import extract_prostate_box
        # Identify slice index via first pixel sentinel written below
        z = int(round(float(slice_hw[0, 0])))
        prob = np.zeros((128, 128), dtype=np.float32)
        if z == 0:
            prob[5:12, 5:12] = 0.9  # isolated outlier
        elif z == 2:
            prob[40:60, 40:60] = 0.9
        elif z == 3:
            pass  # internal missed gap
        elif z == 4:
            prob[40:60, 40:60] = 0.9   # main gland (400 px)
            prob[5:12, 100:108] = 0.8  # distant FP island (56 px)
        elif z == 5:
            prob[42:62, 42:62] = 0.9
        elif z == 6:
            pass
        box = extract_prostate_box(prob, (256, 256), threshold=0.35, min_area=20, pad=12, largest_cc=largest_cc)
        return box, float(np.quantile(prob, 0.98))

    # Write slice index sentinel into voxel (0, 0, z)
    for z in range(7):
        vol[0, 0, z] = float(z)
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(nii_path))

    # Stub _locator non-None and override _run_locator
    eng._locator = object()
    eng._run_locator = fake_run_locator

    # 1. Multi-blob slice z=4: L0 != L3
    ctx4 = load_prostate_slice(nii_path, slice_index=4)
    b0, _, src0, _ = eng._resolve_auto_box(nii_path, ctx4, "L0")
    b3, _, src3, _ = eng._resolve_auto_box(nii_path, ctx4, "L3")
    assert b0 is not None and b3 is not None
    assert b0 != b3, f"L3 silently matched L0 union box: {b3}"
    assert b0[1] <= 10 and b0[2] >= 216  # L0 stretched to distant island
    assert b3 == (68, 68, 132, 132)     # L3 tight around largest CC
    assert "L3" in src3 and src0 == "automatic_locator"

    # 2. Internal gap slice z=3: L3 is None, L5 linearly interpolates between z=2 and z=4!
    ctx3 = load_prostate_slice(nii_path, slice_index=3)
    b3_gap, _, _, _ = eng._resolve_auto_box(nii_path, ctx3, "L3")
    b5_gap, _, src5_gap, _ = eng._resolve_auto_box(nii_path, ctx3, "L5")
    assert b3_gap is None
    assert b5_gap == (68, 68, 132, 132), f"L5 failed to interpolate gap: {b5_gap}"
    assert "l5_interpolated" in src5_gap

    # 3. Wait: z=0 gap to z=2 is 2 (== max_gap), so it connects unless gap > max_gap!
    # Verify outlier suppression directly when z=0 is separated by >=3 empty slices from main run.
    vol2 = np.zeros((256, 256, 10), dtype=np.float32)
    for z in range(10):
        vol2[0, 0, z] = float(z)
    nii2 = tmp_path / "synthetic_outlier.nii.gz"
    nib.save(nib.Nifti1Image(vol2, np.eye(4)), str(nii2))

    def fake_run_locator2(slice_hw, *, largest_cc=False):
        from backend.engines.prostate.preprocessing import extract_prostate_box
        z = int(round(float(slice_hw[0, 0])))
        prob = np.zeros((128, 128), dtype=np.float32)
        if z == 0:
            prob[5:12, 5:12] = 0.9  # isolated outlier (gap=3 > max_gap=2 before z=4)
        elif z in (4, 5, 6):
            prob[40:60, 40:60] = 0.9
        box = extract_prostate_box(prob, (256, 256), threshold=0.35, min_area=20, pad=12, largest_cc=largest_cc)
        return box, float(np.quantile(prob, 0.98))

    eng._run_locator = fake_run_locator2
    ctx0 = load_prostate_slice(nii2, slice_index=0)
    b3_out, _, _, _ = eng._resolve_auto_box(nii2, ctx0, "L3")
    b5_out, _, src5_out, _ = eng._resolve_auto_box(nii2, ctx0, "L5")
    assert b3_out is not None
    assert b5_out is None, f"L5 failed to suppress isolated outlier: {b5_out}"
    assert "l5_suppressed_outlier" in src5_out


def test_api_rejects_prostate_localization_modes_for_cardiac(tmp_path):
    """Ensure FastAPI rejects L3/L5 when organ='cardiac' with HTTP 400."""
    import nibabel as nib
    from fastapi.testclient import TestClient
    from backend.main import create_app

    nii_path = tmp_path / "dummy.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((32, 32, 8), dtype=np.float32), np.eye(4)), str(nii_path))
    app = create_app()
    with TestClient(app) as client:
        with open(nii_path, "rb") as f:
            up = client.post("/api/images/upload", files={"file": ("dummy.nii.gz", f, "application/gzip")})
        assert up.status_code == 200
        img_id = up.json()["image_id"]
        for mode in ("L3", "L5"):
            r1 = client.post("/api/localize", json={"organ": "cardiac", "image_id": img_id, "slice_index": 0, "localization_mode": mode})
            r2 = client.post("/api/segment", json={"organ": "cardiac", "image_id": img_id, "slice_index": 0, "localization_mode": mode})
            assert r1.status_code == 400, f"/api/localize allowed cardiac+{mode}"
            assert r2.status_code == 400, f"/api/segment allowed cardiac+{mode}"
