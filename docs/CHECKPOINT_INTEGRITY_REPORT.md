# Checkpoint Integrity Report — SAFE-MedSAM

Before-and-after SHA-256 verification of all protected original checkpoints (full unredacted local manifest stored privately under gitignored `runtime/audit/ORIGINAL_CHECKPOINT_MANIFEST.json`).

| Asset Group | Files Verified | Pre-Integration Mismatches | Post-Integration Mismatches | Backup Verified |
|---|---:|---:|---:|---|
| Foundation (`medsam_vit_b.pth`, `375,049,145` B) | `1` | `0` | **`0`** | Official Apache-2.0 (`Zenodo 10689643`) |
| Cardiac M&Ms V1 (`fold_{A,B,C,D}_seed{42,123,2026}` best) | `60` | `0` | **`0`** | Verified in `BACKUP-V1` + archive tar |
| Prostate V1/V2 (`6` sites × adapter/locator/cal) | `18` | `0` | **`0`** | Verified local backup copy in `runtime/backups/` |
| Prostate V3 Experimental (`BIDMC`, `HK` audit-only) | `6` | `0` | **`0`** | Read-only untouched |
| **TOTAL** | **`85`** | **`0`** | **`0`** | **ALL PRESERVED** |

All SHA-256 digests remained bit-for-bit identical before and after full real-GPU testing.
