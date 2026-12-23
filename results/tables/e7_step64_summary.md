# Phase 6 Step 6.4 — SQLite WAL Scale, Keyset Cursor, DLQ & Observability Summary

- **24-Thread WAL Contention (`360` ops):** `errors=0`, writer `p50=0.977 ms / p95=140.338 ms`, reader `p50=5.726 ms / p95=23.987 ms`, backup_drill=`True`
- **Micro-Batch vs Per-Row (`n=150`):** `per_row=2957.36/s` vs `batch_32=3577.53/s` (**`1.21×`** speedup)
- **50K-Row Keyset vs OFFSET 45K:** `OFFSET=85.706 ms` vs `Keyset=0.962 ms` (**`89.09×`** speedup, `uses_index=True`)
- **DLQ Poison-Pill Proof:** `replayed=2/2`, `permanent_failure=1/1`
- **Zero-PII Rotating JSONL:** `files=6`, `lines=247`, `invalid=0`, `forged=0`, `leaks(log/ring/db)=0/0/0`
- **Figures:** `e7_step64_sqlite_scale_keyset_val.png` (`3989×1601` px), `e7_step64_wal_contention_batch_val.png` (`3989×1600` px)
