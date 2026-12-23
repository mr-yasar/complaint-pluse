# Phase 8, Step 8.1 — Load, Soak & SRE Reconciliation Summary

- **Generated UTC:** `2026-12-23T05:45:38.364642+00:00`
- **All SLOs Passed:** `True`
- **Bare Empty FastAPI `/health` 50-VU Baseline:** `140.55 req/s` (`p50=245.365 ms`, `p95=604.327 ms` — Windows pure-Python `h11` loopback floor)
- **3-Phase Load:** Warmup `67.44 req/s` (`p95=240.872 ms`) → Peak 50-VU `36.33 req/s` (`p95=3073.452 ms`) → Cooldown `69.0 req/s` (`p95=443.632 ms`)
- **Security Under Load:** `5xx=0`, `sqlite_locks=0`, `cross_dept_rbac_leaks=0`, `403_probes_verified=30`, `etag_304_hits=0`
- **500-Email Soak:** `36.99 emails/s` (`13.52s`), GC heap delta `+0.5075 MB`, slope `+0.1234 MB/100 emails`
- **WAL Reclamation:** `4120.03 KB` → `4.05 KB` (`TRUNCATE`)
- **Reconciliation:** `emails=400/400`, `complaints=282/282`, `orphans=0`, `integrity=ok`, `fk_violations=0`
- **Logs & Leaks:** `jsonl_lines=960` (`corrupt=0`), `active_conns=0`, `thread_delta=0`, `raw_pii=0`
- **Figure:** `results/figures/e8_load_50vu_latency_and_soak_val.png` (`4200×2760 px`, `551.33 KB`)
