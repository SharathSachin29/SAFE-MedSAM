# P4 — 20-Switch Model Switching Reliability Report

Source: `runtime/validation/p4_validation_results.json` (RTX 3050 6 GB Laptop GPU).

| Switch # | Organ | Slice | Decision | Final FG (px) | Latency (ms) | Switch (ms) | Alloc (MiB) | Peak (MiB) | Rollback |
|---:|---|---:|---|---|---:|---:|---:|---:|---|
| 1 | `cardiac` | 3 | `candidate_reported_no_m8_gate` | `LV:858, MYO:686, RV:866` | `1,031.74` | `0.00` | `361.07` | `1,581.70` | `true` |
| 2 | `prostate` | 24 | `accept` | `5,057` | `3,459.11` | `302.11` | `359.73` | `2,761.73` | `true` |
| 3 | `cardiac` | 3 | `candidate_reported_no_m8_gate` | `LV:858, MYO:686, RV:866` | `1,195.47` | `315.91` | `361.07` | `2,761.73` | `true` |
| 4 | `prostate` | 18 | `reject` | `5,156` | `3,111.24` | `261.43` | `359.73` | `2,761.73` | `true` |
| 5–19 (odd) | `cardiac` | 3 | `candidate_reported_no_m8_gate` | `LV:858, MYO:686, RV:866` | `1,213–1,615` | `312–451` | `361.07` | `2,761.73` | `true` |
| 6–18 (mod 4=2) | `prostate` | 24 | `accept` | `5,057` | `3,178–3,691` | `264–387` | `359.73` | `2,761.73` | `true` |
| 8–20 (mod 4=0) | `prostate` | 18 | `reject` | `5,156` | `3,261–3,586` | `265–299` | `359.73` | `2,761.73` | `true` |

- **Cardiac pixel drift across 10 calls:** **`0 px`** (`cardiac_zero_drift = true`).
- **Prostate pixel drift across 5 accepted + 5 rejected calls:** **`0 px`** (`prostate_zero_drift = true`).
- **Cross-organ / cross-patient contamination:** **`0` instances**.
- **Peak VRAM plateau:** Flat at **`2,761.73 MiB`** across all 20 switches (zero accumulation).
