# Integration Test Report — SAFE-MedSAM

## Summary of Executed Checks

| Test Category | Result | Evidence |
|---|---|---|
| Phase 1 Read-only audit & SHA-256 hashing (`85` files) | **PASS** | `0` mismatches before integration |
| CPU Unit / Guard / Rollback / Lock suite (`9` tests) | **PASS** | `9/9 PASSED` (`tests/test_unit_api_and_guards.py`) |
| Invalid uploads (`.dcm`, empty, corrupt `.nii.gz`) | **PASS** | HTTP `400` with standardized error codes |
| Cross-organ mismatch guards (`cardiac↔prostate`) | **PASS** | HTTP `400 cross_organ_mismatch` |
| Invalid structure / mode / `/api/adapt` guards | **PASS** | HTTP `400` / `422` |
| Path traversal attempt on `/api/images/{id}` | **PASS** | Rejected (`404`) |
| Missing/corrupt checkpoint simulation (temp copies) | **PASS** | `CheckpointError` (`checkpoint_missing`, `checkpoint_hash_mismatch`, `checkpoint_size_mismatch`) |
| Phase A/B Standalone vs Integrated Cardiac (`LV/MYO/RV`) | **PASS** | Dice `1.000000`, `0` px diff, exact box match, native NIfTI geometry OK |
| Phase A/B Standalone vs Integrated Prostate (`B8`) | **PASS** | Dice `1.000000`, `0` px diff, exact box match, `accept==accept`, native NIfTI geometry OK |
| Phase C Alternating Model Switching (`10` rounds) | **PASS** | Zero drift, flat VRAM (`361.07`/`359.73 MiB`), `10/10` rollback verified |
| Phase D Live bad slice/frame indices (`cardiac` & `prostate`) | **PASS** | All returned HTTP `400` |
| Phase D Concurrent cardiac + prostate requests | **PASS** | Both returned HTTP `200`, serialized cleanly |
| Phase D Full unload (`unload_foundation=true`) | **PASS** | VRAM dropped to `0.0 MiB` |
| Phase E Post-test original checkpoint verification (`85` files) | **PASS** | `0` mismatches |
| Real GPU OOM exhaustion test | **NOT TESTED** | Intentionally avoided exhausting real GPU; OOM handler code & `503 gpu_oom` path implemented |
| Clean-clone verification (`HEAD 0587e74`, live HTTP on `127.0.0.1:8000`) | **PASS** | `check_environment`, `verify_checkpoints` (`8/8`), `/docs` (`200`), `smoke_test`, & 4 alternating real-GPU requests (`0` drift) |
