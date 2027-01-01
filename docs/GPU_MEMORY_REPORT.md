# GPU Memory Report — SAFE-MedSAM (RTX 3050 6 GB)

| Stage | Allocated VRAM (MiB) | Peak Allocated VRAM (MiB) | Notes |
|---|---:|---:|---|
| Startup (lazy loading, before first request) | `0.0` | `0.0` | Zero GPU allocation until first inference |
| Standalone Cardiac (`SAFE-MedSAM-MnMs` V1, FP16 autocast) | — | `1,580.08` | Cold start latency `9,346.3 ms` |
| Standalone Prostate (`V1/V2 B8`, FP32) | — | `2,761.73` | Cold start latency `6,708.0 ms` |
| Integrated Cardiac steady-state (after switch) | `361.07` | `2,761.73` | Warm latency `~1.21–1.31 s` (incl. switch) |
| Integrated Prostate steady-state (after switch) | `359.73` | `2,761.73` | Warm latency `~3.17–3.32 s` (incl. switch) |
| After `POST /api/models/unload` (`unload_foundation=true`) | **`0.0`** | — | Backbone & active organ cleanly released |

## Memory Safety Mechanisms
1. Single shared read-only frozen MedSAM ViT-B backbone (lazy-loaded once).
2. Inactive organ's adapters & locators explicitly dereferenced (`unload()`), followed by `gc.collect()`, `torch.cuda.synchronize()`, and `torch.cuda.empty_cache()`.
3. Single-flight bounded inference queue (`BoundedInferenceLock`) prevents concurrent VRAM spikes.
4. Pre-allocation free-VRAM guard (`SAFE_MEDSAM_MIN_FREE_VRAM_MIB`, default `400 MiB`).
5. Graceful CUDA OOM handler returns HTTP `503 gpu_oom` and clears cache without corrupting state.
