# Phase 6 Step 6.3 — Unified `ComplaintPulseEngine` Benchmark Summary (`val`)

- **Offline Lock:** `HF_HUB_OFFLINE=1` | **Artifacts:** `11/11` | **Warmup:** `19.21 ms`
- **Bundle Fingerprint:** `3ba7b83ba143b38e90d6cb8791e3b3f532d3fc04b22365bde9daa14c8d8ca193`
- **Sequential Cold (`n=150`):** `42.40 emails/s` (`p50=18.61 ms`, `p95=53.13 ms`, `p99=73.47 ms`)
- **Micro-Batch Cold (`batch=32`):** `56.16 emails/s` (`1.32x` speedup, `bit_identical=True`)
- **Warm-Cache Burst:** `214.78 emails/s` (`5.07x` speedup, `bit_identical=True`)
- **8-Thread Concurrency:** `True` (`80/80`) | **Single-Flight Stampede:** `calls=1/8`, `coalesced=7`
- **Hostile Armor:** `8/8` passed, `canary_leaks=0`
- **Memory (`tracemalloc`, 150 warm tickets):** `delta=0.0317 MB < 15.0 MB`
- **Figure:** `e7_step63_engine_perf_val.png` (`3989x1601 px`, `253.67 KB`)
