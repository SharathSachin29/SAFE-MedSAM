# P5 — Failure Case Analysis (Anonymized / Public SAML IDs Only)

## 1. Catastrophic Collapse — Prostate `I2CVB_Case14 z=24`
- **Original saved CSV:** `pre_dice = 0.6831` → `cand_dice = 0.0723` (**`Δ = -0.6108`**), `relative_fg_change = 0.9277` (`~92.8%` area collapse), `pre_post_dice = 0.1326`.
- **Outcome:** Caught by `B7` (`catastrophic_area_collapse < 0.15×pre`) even though `b8_risk = -1.320` was deeply negative (illustrating why `B7` MUST remain enabled alongside any risk score!).
- **Live probe check:** Under live encoding (`pre=1,035 → post=883 px`), collapse did not recur (`ratio=0.8531`, `b8_z=-0.9671`).

## 2. Boundary Drift Without Collapse — Prostate `BIDMC_Case00 z=21`
- **Original saved CSV:** `pre_dice = 0.6810` → `cand_dice = 0.5861` (`Δ = -0.0949`), `b8_risk = +1.4707` (rejected in saved CSV).
- **Live probe:** `fp32 b8_z = +0.6234` vs `fp16 b8_z = +0.6132` (`4` px diff, accepted in both!). Live geometric diagnostics revealed `centroid_disp = 9.059 px` and `cc_delta = -13` (fragment merging) — concrete evidence that scalar drift misses spatial/topological shifts while being overly sensitive to `0.005` L2 shift (`CV = 2.51%`).

## 3. False Rejection of Beneficial Update — Prostate `BIDMC_Case04 z=18`
- **Original saved CSV:** `pre_dice = 0.8732` → `cand_dice = 0.8762` (`Δ = +0.0031`), `b8_risk = +1.8245` (rejected).
- **Live GPU backend:** `b8_z = +1.7307` (`display_sigmoid = 0.8495`, **rejected**, exact `B1` fallback `5,156 px`) — confirming correct mathematical enforcement *and* illustrating `B8`'s poor harm-vs-benefit separation.

## 4. Annular Myocardium Zero-Shot Collapse — Cardiac `MYO`
- Even with **perfect tight GT bounding boxes**, zero-shot MedSAM ViT-B scores `MYO = 0.1901` (vs `LV = 0.9220`, `RV = 0.9147`) because a rectangular box encloses the circular blood pool (LV) rather than the thin annular ring. The `70K` adapter recovers `MYO` from `0.4857 → 0.7974` (`+0.3117` Dice).

## 5. External Blind Test Localization Failure — `prostate158_test_001` (`n=1`)
- Automatic `CoarseProstateUNet` detected `12/17` slices (`recall = 0.7059`, `precision = 1.0000`). Mid-gland `z=11` reached `0.951` (`B1`), while missed base `z=17` and clipped apex `z=5` drove overall 3D Dice down to `0.6735`.
