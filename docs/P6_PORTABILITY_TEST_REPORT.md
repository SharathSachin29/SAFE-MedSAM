# P6 — Portability Test Report

1. **Path-portability regex scan** across `backend/`, `configs/`, `scripts/`, `tests/`, `docs/`:
   - `0` hardcoded personal filesystem paths
   - `0` API keys / GitHub tokens
   - `0` private patient identifiers (`D0H9I4`, `A0S9V9`)
   - Only public GitHub URLs (`SharathSachin29`) and synthetic path-traversal unit-test literals matched.
2. **Launcher verification:**
   - Fixed `Start-SAFE-MedSAM-Backend.cmd` repo-root bug (`%SCRIPT_DIR%..` → `%SCRIPT_DIR%.`) and replaced fragile inline `wsl -e bash -lc` escaping with dedicated LF-normalized `scripts/win_launch_backend.sh`.
   - Verified `Stop-SAFE-MedSAM-Backend.cmd` validates PID cmdline contains `backend.main:app` before terminating.
3. **Fresh clean-clone verification:** Executed in **P7** against pushed GitHub commit (`docs/P7_CLEAN_CLONE_VERIFICATION.md`).
4. **Remaining portability limitation:** Prostate V1/V2 `.pth` weights require authorized local restoration (not publicly hosted on GitHub Releases yet).
