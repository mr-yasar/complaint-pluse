# Phase 8 Final Nuclear Seal Summary

- **Generated UTC:** `2026-12-23T06:09:12.997243+00:00`
- **Master Verdict (`phase8_all_gates_passed`):** `True`
- **Fuzzer Corpus SHA-256:** `9db3996bfdebfe8166829b565da936a3860cd00694373db2969128e1fb94bda2`
- **Step 8.1 Load & 500-Email Soak:** `16/16 PASS`
- **Step 8.2 Chaos & 10-Way Atomic Races:** `11/11 PASS` (`8/8` chaos + `3/3` races)
- **Step 8.3 Adversarial API Fuzzer:** `120/120 PASS` (`0` HTTP `500`s, `0` tracebacks, `0` raw canary PII bytes)
- **20 KB ReDoS Direct Cleaner+PII Max:** `50.316 ms` (ceiling `< 250.0 ms`)
- **20 KB ReDoS HTTP Firewall Max (`C03-05..10`):** `64.725 ms` (ceiling `< 250.0 ms`)
- **20 KB Full Neural Intake Max (`C03-01..04`, 12k tokens):** `1104.111 ms` (ceiling `< 1500.0 ms`)
- **Collateral Isolation:** `322` legit calls, `0` errors, `p95=79.047 ms`, `0` RBAC leaks
- **Post-Attack Forensics:** `/ready=200`, `integrity=ok`, `fk_errors=0`, `corrupt_jsonl=0`, `conns=0`, `thread_delta=0`, `manifest=11/11`
- **Figure #2:** `results/figures/e8_chaos_8drill_and_fuzzer120_val.png` (`4200x2760 px`, `515.53 KB`)

## 12-Class Fuzzer Breakdown

| Class | Probes | Passed | Status Hist | Max (ms) | 5xx | Tracebacks | Raw PII |
|---|---:|---:|---|---:|---:|---:|---:|
| C1: Malformed JSON / Nest / NaN | 10 | 10 | `{"401": 1, "422": 9}` | 234.369 | 0 | 0 | 0 |
| C2: Type Confusion / Mass-Assign | 10 | 10 | `{"422": 10}` | 74.799 | 0 | 0 | 0 |
| C3: 20 KB ReDoS Bombs | 10 | 10 | `{"200": 4, "422": 6}` | 1104.111 | 0 | 0 | 0 |
| C4: SQLi / Path Traversal / NUL | 10 | 10 | `{"200": 1, "400": 4, "404": 5}` | 225.509 | 0 | 0 | 0 |
| C5: XSS / SSTI / CRLF / BiDi | 10 | 10 | `{"422": 10}` | 75.341 | 0 | 0 | 0 |
| C6: JWT & Auth Torture | 10 | 10 | `{"401": 10}` | 82.798 | 0 | 0 | 0 |
| C7: Host / CT / 413 / Headers | 10 | 10 | `{"200": 2, "400": 3, "409": 1, "413": 1, "415": 3}` | 67.664 | 0 | 0 | 0 |
| C8: Bounds / Cursors / Unicode | 10 | 10 | `{"200": 2, "400": 2, "404": 3, "422": 3}` | 209.621 | 0 | 0 | 0 |
| C9: Verbs / RBAC Escalation | 10 | 10 | `{"403": 4, "405": 6}` | 86.706 | 0 | 0 | 0 |
| C10: 6-Canary PII Leakage | 10 | 10 | `{"200": 2, "400": 1, "401": 1, "422": 6}` | 220.35 | 0 | 0 | 0 |
| C11: Stateful / IDOR / Sec-Hold | 10 | 10 | `{"403": 2, "409": 1, "422": 7}` | 68.581 | 0 | 0 | 0 |
| C12: Protocol / Concurrent Burst | 10 | 10 | `{"200": 4, "400": 3, "401": 1, "404": 1, "422": 1}` | 1213.414 | 0 | 0 | 0 |
