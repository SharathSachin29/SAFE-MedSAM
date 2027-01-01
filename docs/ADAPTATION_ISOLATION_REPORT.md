# Adaptation Isolation & Rollback Report

## Protections Enforced
1. **Frozen Foundation Backbone:** `MedSAM ViT-B` parameters have `requires_grad=False` and `eval()` asserted at load and before/after every switch.
2. **Episodic Snapshot & `try/finally` Restoration:**
   - **Cardiac (`backend/engines/cardiac/adaptation.py`):** Clones exact adapter `state_dict` before TTA, runs 1-step `Adam(lr=1e-4)` with disjoint RNG salts (`opt=1009`, `risk=7919`), restores in `finally:`, and verifies tensor-by-tensor `torch.equal`.
   - **Prostate (`backend/engines/prostate/inference.py`):** Clones exact adapter `state_dict` and optimizer state, runs 3-step `AdamW(lr=5e-4)`, restores in `finally:`, and verifies tensor-by-tensor `torch.equal`.
3. **Never Overwrites Disk Checkpoints:** No `torch.save` calls exist anywhere in the inference backend.
4. **Zero Cross-Organ Sharing of Adapters:** Cardiac and prostate hold independent adapter objects; switching calls `unload()` on the inactive organ before loading the active organ.

## Verified Test Results
- **Unit Exception Rollback (Cardiac):** Forced `RuntimeError` mid-TTA -> **PASS** (`torch.equal` exact restoration).
- **Unit Exception Rollback (Prostate):** Forced `RuntimeError` after parameter mutation -> **PASS** (`torch.equal` exact restoration).
- **Live GPU Alternating Switches (10 rounds):** `all_rollback_verified = True`; zero pixel drift across repeated cardiac and prostate runs.
