# P4 — Safety Policy Status Summary

| Organ | Default Mode | Implementation Status | Scientific Evidence Status | Notes |
|---|---|---|---|---|
| **Cardiac (`LV/MYO/RV`)** | `M5_TTA` (episodic, diagnostic signals reported; `M8` disabled) | **Validated** (100% rollback verified) | **Exploratory P2 negative result** | `M8` skipped `30/36` cells; `P2-A..F` lose to `M5`/`M9` in conservative regime; `param_drift` collapses to `0.20–0.30` in stress tests. |
| **Prostate (`whole_gland`)** | `B8` (P1-corrected linear z-score + full `B7` catastrophe guard) | **Validated** (`2,183/2,184` exact replay parity) | **Weak harm discrimination (`AUROC = 0.5153`)** | Preserves verified `B7` catastrophe protection; `b8_risk_display_sigmoid` clearly marked uncalibrated. |
| **Prostate `B7 + EntDelta`** | Research / offline audit only (NOT promoted to default) | **Research-only** | **Exploratory (`AUROC 0.5729`)** | Modest gain (`+0.001846` vs `+0.001382`), unstable on `BMC`/`RUNMC`, opposite sign to cardiac. |
