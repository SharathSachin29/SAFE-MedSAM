# P6 — Isolated Offline Inference Report

## Test Method
Executed inside a **genuine Linux network namespace (`unshare -rn`)** with only loopback (`lo`) enabled — host internet, firewall settings, and Antigravity session remained completely untouched.

- **Script:** `runtime/tests/p6_offline_inference_test.py` (via `runtime/tests/run_p6_offline.sh`)
- **Result artifact:** `runtime/validation/p6_offline_results.json`
- **Duration:** `25 s`

## Verified Results

| Check | Status | Observed Output |
|---|---|---|
| Outbound TCP (`8.8.8.8:53`) blocked inside namespace | **PASS** | `outbound_network_blocked = true` |
| Backend startup & `GET /api/health` | **PASS** | HTTP `200` (zero external downloads) |
| Cardiac MRI segmentation (`LV`, `MYO`, `RV`, `M5_TTA`) | **PASS** | `LV=858, MYO=686, RV=866` px (`rollback_verified=true`) |
| Model switching (`cardiac → prostate`) | **PASS** | `344.2 ms` |
| Prostate MRI segmentation (`whole_gland`, `B8`) | **PASS** | `5,057` px, `decision = accept` (`rollback_verified=true`) |
| Native NIfTI mask export | **PASS** | `30,956` bytes |
| Session cleanup (`DELETE /api/sessions/{id}`) | **PASS** | HTTP `200` × 2 |
| Clean GPU unload | **PASS** | Unloaded from CUDA |

**Overall Offline Inference Verdict:** **`PASS`** — zero internet access required after local dependency installation and checkpoint restoration.
