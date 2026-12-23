# Phase 8, Step 8.1 — Load, Soak & SRE Reconciliation Summary

- **Generated UTC:** `2026-12-23T05:20:41.867453+00:00`
- **All SLOs Passed:** `True`
- **Bare Empty FastAPI `/health` 50-VU Baseline:** `152.21 req/s` (`p50=204.872 ms`, `p95=556.322 ms` — Windows pure-Python `h11` loopback floor)
- **3-Phase Load:** Warmup `65.56 req/s` (`p95=240.831 ms`) → Peak 50-VU `37.84 req/s` (`p95=2628.597 ms`) → Cooldown `72.02 req/s` (`p95=417.353 ms`)
- **Security Under Load:** `5xx=0`, `sqlite_locks=0`, `cross_dept_rbac_leaks=0`, `403_probes_verified=30`, `etag_304_hits=0`
- **500-Email Soak:** `35.86 emails/s` (`13.94s`), GC heap delta `+0.4965 MB`, slope `+0.1180 MB/100 emails`
- **WAL Reclamation:** `4212.57 KB` → `4.05 KB` (`TRUNCATE`)
- **Reconciliation:** `emails=400/400`, `complaints=282/282`, `orphans=0`, `integrity=ok`, `fk_violations=0`
- **Logs & Leaks:** `jsonl_lines=960` (`corrupt=0`), `active_conns=0`, `thread_delta=0`, `raw_pii=0`
- **Figure:** `results/figures/e8_load_50vu_latency_and_soak_val.png` (`4200×2760 px`, `563.92 KB`)
