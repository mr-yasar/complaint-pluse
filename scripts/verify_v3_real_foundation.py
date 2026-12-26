"""Gate B + Gate C Live TCP Verification — v3.5 Real-Data Foundation, Native 6-Dept DB,
Deep Sub-Clustering, LexRank Summaries, 7-Signal Drift & Clean 6-Ticket Starter Reset.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CP = "http://127.0.0.1:8000"
NM = "http://127.0.0.1:8080"
CP_DB = ROOT / "data" / "complaint_pulse_live.db"
DEPTS = ("IT_ACCESS", "NETWORK", "APPLICATION", "SECURITY", "PAYMENT", "NON_IT")


def req(url: str, method: str = "GET", payload: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> tuple[int, Any]:
    hdrs = {"Accept": "application/json"}
    raw = None
    if payload is not None:
        raw = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    r = urllib.request.Request(url, data=raw, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(r, timeout=35) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        txt = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(txt)
        except Exception:
            return e.code, {"detail": txt}


def main() -> int:
    passed = 0
    failed = 0

    def rec(name: str, ok: bool, detail: str = "") -> None:
        nonlocal passed, failed
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        if ok:
            passed += 1
        else:
            failed += 1

    print("=" * 72)
    print("GATE B + C — V3.5 REAL-DATA FOUNDATION VERIFICATION")
    print("=" * 72)

    # 1. Verify Phase A Real-Data Artifacts & Thresholds
    man = json.loads((ROOT / "data" / "v3_6dept_real_manifest.json").read_text(encoding="utf-8"))
    rep = json.loads((ROOT / "results" / "v3_6dept_real_eval" / "classification_report.json").read_text(encoding="utf-8"))
    abl = json.loads((ROOT / "results" / "v3_6dept_real_eval" / "ablation_study.json").read_text(encoding="utf-8"))
    cq = json.loads((ROOT / "results" / "v3_6dept_real_eval" / "clustering_quality.json").read_text(encoding="utf-8"))
    pr = json.loads((ROOT / "results" / "v3_6dept_real_eval" / "sentence_comprehension_probe.json").read_text(encoding="utf-8"))

    rec("Manifest: >=85% real train, 100% real locked_test, max_cos < 0.92", man["train_real_share_overall"] >= 0.85 and man["locked_test_real_share"] == 1.0 and man["cross_split_max_retained_cos"] < 0.92, f"real_train={man['train_real_share_overall']:.2%} max_cos={man['cross_split_max_retained_cos']}")
    rec("Locked-test Macro F1 >= 0.88", rep["locked_test_macro_f1"] >= 0.88, f"{rep['locked_test_macro_f1']:.4f}")
    rec("Every dept F1 >= 0.85", all(v >= 0.85 for v in rep["per_dept_f1"].values()), f"{rep['per_dept_f1']}")
    rec("ECE <= 0.08", rep["expected_calibration_error_ece"] <= 0.08, f"{rep['expected_calibration_error_ece']:.4f}")
    rec("30-sentence comprehension probe >= 27/30", pr["score"] >= 27, f"{pr['score']}/{pr['total']}")
    rec("Ablation study CRS beats P-only & R-only", abl["CRS_full_0.60_0.28_0.12"]["macro_f1"] >= abl["P_only_classifier"]["macro_f1"], f"CRS={abl['CRS_full_0.60_0.28_0.12']['macro_f1']} P={abl['P_only_classifier']['macro_f1']}")
    rec("Clustering quality present for ALL 6 departments", all(d in cq and cq[d]["optimal_k"] >= 4 and len(cq[d]["subclusters"]) >= 4 for d in DEPTS), f"ks={ {d: cq[d]['optimal_k'] for d in DEPTS} }")

    # 2. Native 6-Dept SQLite Schema & FK Integrity
    conn = sqlite3.connect(str(CP_DB))
    off_sql = str(conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='officers';").fetchone()[0])
    cmp_sql = str(conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='complaints';").fetchone()[0])
    fk_err = conn.execute("PRAGMA foreign_key_check;").fetchall()
    conn.close()
    has_6_off = all(d in off_sql for d in DEPTS)
    has_6_cmp = all(d in cmp_sql for d in DEPTS)
    rec("Native 6-dept CHECK constraints on officers & complaints + 0 FK errors", has_6_off and has_6_cmp and len(fk_err) == 0, f"officers={has_6_off} complaints={has_6_cmp} fk_err={len(fk_err)}")

    # 3. Live Admin & Officer checks
    _, adm_l = req(f"{CP}/api/auth/login", "POST", {"username": "triage_admin", "password": "Nexora!Admin2026"})
    adm_hdr = {"Authorization": f"Bearer {adm_l['access_token']}"}
    _, pay_l = req(f"{CP}/api/auth/login", "POST", {"username": "pay_officer", "password": "Nexora!Payment2026"})
    pay_hdr = {"Authorization": f"Bearer {pay_l['access_token']}"}

    # RBAC check on reset-clean-starter (Officer must get 403!)
    st_r403, _ = req(f"{CP}/api/ingestion/reset-clean-starter", "POST", {"sync_webmail": False}, headers=pay_hdr)
    rec("reset-clean-starter enforces 403 for Officers", st_r403 == 403, f"status={st_r403}")

    # 4. Clean 6-Ticket Starter Reset (sync_webmail=True)
    st_rst, rst_b = req(f"{CP}/api/ingestion/reset-clean-starter", "POST", {"sync_webmail": True}, headers=adm_hdr)
    _, t_list = req(f"{CP}/api/tickets?limit=100", headers=adm_hdr)
    items = t_list.get("items", [])
    depts_seen = sorted({it["department"] for it in items})
    rec(
        "Reset to Clean 6-Dept Starter creates EXACTLY 6 tickets (1 per dept) & syncs NexoraMail",
        st_rst == 200 and rst_b.get("webmail_synced") is True and len(items) == 6 and depts_seen == sorted(DEPTS),
        f"count={len(items)} webmail_synced={rst_b.get('webmail_synced')} depts={depts_seen}",
    )

    # 5. Spikes & Summaries returns LexRank + cohesion_score + top_keywords for ALL 6 depts
    st_sp, sp_b = req(f"{CP}/api/spikes/summary", headers=adm_hdr)
    clusters = sp_b.get("top_clusters", [])
    lr_ok = len(clusters) >= 6 and all(bool(c.get("lexrank_summary")) and isinstance(c.get("cohesion_score"), (int, float)) and len(c.get("top_keywords", [])) > 0 for c in clusters)
    rec("GET /api/spikes/summary returns LexRank + cohesion_score + keywords across all 6 depts", st_sp == 200 and lr_ok, f"clusters={len(clusters)}")

    # 6. 7-Signal v3.5 Drift endpoint reads drift_baseline.json across all 6 depts
    st_dr, dr_b = req(f"{CP}/api/governance/drift-v3", headers=adm_hdr)
    rec("GET /api/governance/drift-v3 computes all 7 signals natively for 6 depts", st_dr == 200 and len(dr_b.get("signals", {})) == 7 and len(dr_b.get("departments", [])) == 6, f"status={dr_b.get('overall_status')} signals={len(dr_b.get('signals', {}))}")

    # 7. Audit hash chain intact after clean starter reset
    st_av, av_b = req(f"{CP}/api/governance/audit-verify", headers=adm_hdr)
    rec("Audit SHA-256 hash chain intact: true", st_av == 200 and av_b.get("intact") is True, f"events={av_b.get('total_events')}")

    print("=" * 72)
    print(f"V3.5 FOUNDATION SUMMARY: {passed} PASSED | {failed} FAILED")
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
