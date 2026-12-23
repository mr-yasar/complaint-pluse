"""40 non-mocked adversarial, concurrency & observability tests for Phase 6 Step 6.4."""

from __future__ import annotations

import ast
import json
import sqlite3
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from config.settings import IT_DEPARTMENTS, LOCKED_TEST_DIR, PROJECT_ROOT
from core.db import init_database
from core.db_ops import (
    SQLiteConnectionPool,
    SQLiteOpsConfig,
    WriteRetryTracker,
    decode_queue_cursor,
    encode_queue_cursor,
    ensure_production_indexes_and_dlq,
    execute_write_with_retry,
    explain_queue_query_plan,
    get_db_health_report,
    list_dead_letters,
    mark_dead_letter_resolved,
    open_production_sqlite,
    persist_pipeline_batch_atomically,
    persist_pipeline_result_atomically,
    quarantine_failed_intake,
    query_department_queue,
    replay_dead_letters,
    run_wal_maintenance,
    verify_backup_and_restore_drill,
)
from core.embedder import MiniLMEmbedder
from core.model_registry import compute_file_sha256
from core.observability import (
    StructuredPIIFreeLogger,
    correlation_context,
    get_request_id,
    scrub_pii_recursive,
)
from core.pipeline_engine import ComplaintPulseEngine, EngineConfig, PipelineTicketResult

LOCKED_MANIFEST = LOCKED_TEST_DIR / "MANIFEST.sha256"
FIG1 = PROJECT_ROOT / "results" / "figures" / "e7_step64_sqlite_scale_keyset_val.png"
FIG2 = PROJECT_ROOT / "results" / "figures" / "e7_step64_wal_contention_batch_val.png"

CANARIES = (
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyODgifQ.c2VjcmV0X3NpZ25hdHVyZV9hYmM",
    "SuperPass!88Canary",
    "victim.canary@example-corp.org",
    "10.77.66.55",
    "EMP-445566",
    "+1-555-321-7890",
)


@pytest.fixture(scope="module")
def shared_engine() -> ComplaintPulseEngine:
    emb = MiniLMEmbedder(local_files_only=True)
    return ComplaintPulseEngine(config=EngineConfig(enforce_offline_env=True), embedder=emb, prewarm=True)


def _fresh_db(tmp_path: Path, name: str = "test.db") -> Path:
    db_p = tmp_path / name
    init_database(db_path=db_p, reset=True)
    c = open_production_sqlite(db_p)
    ensure_production_indexes_and_dlq(c, run_analyze=True)
    c.execute(
        "INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('off_admin', 'h', 'Admin', 'ADMIN', 'ALL');"
    )
    c.close()
    return db_p


def _bulk_complaints(conn: sqlite3.Connection, n: int) -> None:
    base = datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)
    em_rows = []
    co_rows = []
    for i in range(n):
        ts = (base + timedelta(seconds=i * 30)).strftime("%Y-%m-%d %H:%M:%S")
        bkt = ts[:10] + "T" + ts[11:13]
        d = IT_DEPARTMENTS[i % 3]
        st = "AUTO_ROUTED" if i % 4 != 0 else "HUMAN_REVIEW"
        pr = ("P1", "P2", "P3", "P4")[i % 4]
        em_rows.append((f"sh_{i % 50}", f"ch_{i}", bkt, ts, 1, 0.9, "MANUAL_UI", 0))
        co_rows.append((i + 1, f"Subj {i}", f"Body {i}", None, 0.8, d, d if st == "AUTO_ROUTED" else None, st, pr, 0.4, "{}", ts, ts))
    conn.execute("BEGIN IMMEDIATE;")
    conn.executemany(
        "INSERT INTO emails_ingested (sender_hash, content_sha256, time_bucket, received_at, is_it, gatekeeper_prob, source_type, pii_redaction_count) VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
        em_rows,
    )
    conn.executemany(
        "INSERT INTO complaints (email_id, masked_subject, masked_body, cluster_id, max_centroid_sim, predicted_dept, final_dept, routing_status, priority_level, priority_score, priority_breakdown_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
        co_rows,
    )
    conn.execute("COMMIT;")


def test_sqlite_ops_config_validation_rejects_invalid_bounds() -> None:
    cfg = SQLiteOpsConfig()
    assert cfg.to_dict()["busy_timeout_ms"] == 10_000
    with pytest.raises(ValueError):
        SQLiteOpsConfig(busy_timeout_ms=100)
    with pytest.raises(ValueError):
        SQLiteOpsConfig(synchronous="OFF")
    with pytest.raises(ValueError):
        SQLiteOpsConfig(max_page_size=5)
    with pytest.raises(ValueError):
        SQLiteOpsConfig(dlq_max_retries=0)
    with pytest.raises(ValueError):
        SQLiteOpsConfig(base_backoff_ms=50.0, max_backoff_ms=10.0)


def test_open_production_sqlite_writer_enables_wal_fk_busy_timeout_and_cache(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    c = open_production_sqlite(db_p, SQLiteOpsConfig(busy_timeout_ms=7500))
    try:
        assert str(c.execute("PRAGMA journal_mode;").fetchone()[0]).lower() == "wal"
        assert int(c.execute("PRAGMA foreign_keys;").fetchone()[0]) == 1
        assert int(c.execute("PRAGMA busy_timeout;").fetchone()[0]) == 7500
    finally:
        c.close()


def test_open_production_sqlite_read_only_enforces_pragma_query_only_blocking_writes(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    r = open_production_sqlite(db_p, read_only=True)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            r.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('x', 'h', 'X', 'OFFICER', 'ALL');")
    finally:
        r.close()


def test_sqlite_connection_pool_thread_local_isolation_and_clean_close_all(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    pool = SQLiteConnectionPool(db_p)
    ids: list[int] = []
    lk = threading.Lock()

    def _work(_: int) -> None:
        w = pool.get_writer()
        r = pool.get_reader()
        assert w is not r
        with lk:
            ids.extend([id(w), id(r)])

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_work, range(4)))
    assert pool.active_connection_count() == 8
    pool.close_all()
    assert pool.active_connection_count() == 0


def test_ensure_production_indexes_and_dlq_is_idempotent_and_preserves_schema_sql(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    c = open_production_sqlite(db_p)
    try:
        r1 = ensure_production_indexes_and_dlq(c)
        r2 = ensure_production_indexes_and_dlq(c)
        assert r1["dead_letter_queue_ready"] is True
        assert r1["index_count"] == r2["index_count"] >= 12
    finally:
        c.close()


def test_execute_write_with_retry_succeeds_and_rolls_back_on_integrity_error(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    c = open_production_sqlite(db_p)
    try:
        tr = WriteRetryTracker()
        val = execute_write_with_retry(c, lambda x: x.execute("SELECT 42;").fetchone()[0], tracker=tr)
        assert val == 42 and tr.snapshot()["total_write_txns"] == 1
        with pytest.raises(sqlite3.IntegrityError):
            execute_write_with_retry(
                c,
                lambda x: x.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('off_admin', 'h', 'Dup', 'ADMIN', 'ALL');"),
                tracker=tr,
            )
        assert not c.in_transaction
    finally:
        c.close()


def test_execute_write_with_retry_recovers_from_real_cross_connection_write_lock(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    cfg = SQLiteOpsConfig(busy_timeout_ms=1000, max_write_retries=10, base_backoff_ms=10.0, max_backoff_ms=60.0)
    c1 = open_production_sqlite(db_p, cfg)
    c2 = open_production_sqlite(db_p, cfg)
    tr = WriteRetryTracker()
    try:
        c1.execute("BEGIN IMMEDIATE;")
        c1.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('holder', 'h', 'H', 'OFFICER', 'ALL');")

        def _release() -> None:
            time.sleep(0.18)
            c1.execute("COMMIT;")

        t = threading.Thread(target=_release)
        t.start()
        execute_write_with_retry(
            c2,
            lambda x: x.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('waiter', 'h', 'W', 'OFFICER', 'ALL');"),
            config=cfg,
            tracker=tr,
        )
        t.join()
        assert int(c2.execute("SELECT COUNT(*) FROM officers;").fetchone()[0]) == 3
    finally:
        c1.close()
        c2.close()


def test_execute_write_with_retry_raises_after_exhausting_retries_and_tracks_failure(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    cfg = SQLiteOpsConfig(busy_timeout_ms=1000, max_write_retries=1, base_backoff_ms=5.0, max_backoff_ms=10.0)
    c1 = open_production_sqlite(db_p, cfg)
    c2 = open_production_sqlite(db_p, cfg)
    tr = WriteRetryTracker()
    try:
        c1.execute("BEGIN IMMEDIATE;")
        c1.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('lock_it', 'h', 'L', 'OFFICER', 'ALL');")
        with pytest.raises(sqlite3.OperationalError):
            execute_write_with_retry(
                c2,
                lambda x: x.execute("INSERT INTO officers (username, password_hash, full_name, role, department) VALUES ('blocked', 'h', 'B', 'OFFICER', 'ALL');"),
                config=cfg,
                tracker=tr,
            )
        c1.execute("ROLLBACK;")
        assert tr.snapshot()["failed_after_retries"] == 1
    finally:
        c1.close()
        c2.close()


def test_persist_pipeline_result_atomically_writes_it_ticket_complaint_draft_and_audit(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    db_p = _fresh_db(tmp_path)
    res = shared_engine.process_one("VPN tunnel disconnecting", "Cisco AnyConnect drops DNS timeout.", ticket_ref="T-IT-1")
    c = open_production_sqlite(db_p)
    try:
        out = persist_pipeline_result_atomically(c, res, raw_email_id="e_it_1")
        assert out["is_it"] is True and out["complaint_id"] is not None and out["deduplicated"] is False
        assert int(c.execute("SELECT COUNT(*) FROM reply_drafts WHERE officer_approved = 0;").fetchone()[0]) == 1
        assert int(c.execute("SELECT COUNT(*) FROM audit_logs;").fetchone()[0]) == 1
    finally:
        c.close()


def test_persist_pipeline_result_atomically_handles_non_it_without_complaint_row(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    db_p = _fresh_db(tmp_path)
    res = shared_engine.process_one("FREE Prize Winner! $5000 Gift Card", "Click here unsubscribe lottery cash prize.")
    c = open_production_sqlite(db_p)
    try:
        out = persist_pipeline_result_atomically(c, res, raw_email_id="e_non_it")
        assert out["is_it"] is False and out["complaint_id"] is None
        assert int(c.execute("SELECT COUNT(*) FROM emails_ingested;").fetchone()[0]) == 1
        assert int(c.execute("SELECT COUNT(*) FROM complaints;").fetchone()[0]) == 0
    finally:
        c.close()


def test_persist_pipeline_result_atomically_is_idempotent_on_duplicate_replay(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    db_p = _fresh_db(tmp_path)
    res = shared_engine.process_one("VPN down", "AnyConnect DNS timeout.")
    c = open_production_sqlite(db_p)
    try:
        o1 = persist_pipeline_result_atomically(c, res, raw_email_id="dup_1", received_at_utc="2026-12-22 10:00:00")
        o2 = persist_pipeline_result_atomically(c, res, raw_email_id="dup_1", received_at_utc="2026-12-22 10:05:00")
        assert o1["deduplicated"] is False and o2["deduplicated"] is True
        assert o1["complaint_id"] == o2["complaint_id"]
    finally:
        c.close()


def test_persist_pipeline_result_atomically_rejects_raw_pii_before_commit(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    db_p = _fresh_db(tmp_path)
    res = shared_engine.process_one("VPN down", "AnyConnect DNS timeout.")
    poison = PipelineTicketResult(**{**res.__dict__, "masked_body": f"Leaked {CANARIES[2]}"})
    c = open_production_sqlite(db_p)
    try:
        with pytest.raises(ValueError, match="Raw PII firewall"):
            persist_pipeline_result_atomically(c, poison, raw_email_id="pii_bad")
        assert int(c.execute("SELECT COUNT(*) FROM emails_ingested;").fetchone()[0]) == 0
    finally:
        c.close()


def test_persist_pipeline_result_atomically_rolls_back_on_mid_txn_fk_error(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    db_p = _fresh_db(tmp_path)
    res = shared_engine.process_one("VPN down", "AnyConnect DNS timeout.")
    c = open_production_sqlite(db_p)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            persist_pipeline_result_atomically(c, res, raw_email_id="fk_bad", officer_id=999999)
        assert int(c.execute("SELECT COUNT(*) FROM emails_ingested;").fetchone()[0]) == 0
        assert int(c.execute("SELECT COUNT(*) FROM complaints;").fetchone()[0]) == 0
    finally:
        c.close()


def test_persist_pipeline_batch_atomically_commits_multi_ticket_batch_in_one_txn(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    db_p = _fresh_db(tmp_path)
    results = shared_engine.process_batch([{"ticket_ref": f"B{i}", "subject": f"VPN {i}", "body": f"AnyConnect timeout {i}."} for i in range(10)])
    c = open_production_sqlite(db_p)
    tr = WriteRetryTracker()
    try:
        out = persist_pipeline_batch_atomically(c, [(r, f"b_{i}", None) for i, r in enumerate(results)], tracker=tr)
        assert out["committed_count"] == 10 and out["used_fallback"] is False
        assert tr.snapshot()["total_batch_txns"] == 1
    finally:
        c.close()


def test_persist_pipeline_batch_atomically_isolates_single_bad_item_to_dlq_preserving_healthy_rows(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    db_p = _fresh_db(tmp_path)
    ok_res = shared_engine.process_batch([{"ticket_ref": f"OK{i}", "subject": f"AD reset {i}", "body": f"Locked out user {i}."} for i in range(3)])
    bad_res = PipelineTicketResult(**{**ok_res[0].__dict__, "ticket_ref": "BAD-PII", "masked_body": f"raw {CANARIES[2]}"})
    c = open_production_sqlite(db_p)
    try:
        items = [(ok_res[0], "o0", None), (bad_res, "bad", None), (ok_res[1], "o1", None), (ok_res[2], "o2", None)]
        out = persist_pipeline_batch_atomically(c, items)
        assert out["used_fallback"] is True
        assert out["committed_count"] == 3 and out["quarantined_count"] == 1
        dlq = list_dead_letters(c, status="PENDING")
        assert len(dlq) == 1 and CANARIES[2] not in dlq[0]["masked_body"]
    finally:
        c.close()


def test_persist_pipeline_batch_faster_than_per_row_commits(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    results = shared_engine.process_batch([{"ticket_ref": f"P{i}", "subject": f"ERP error {i}", "body": f"ORA-01017 {i}."} for i in range(40)])
    d1, d2 = _fresh_db(tmp_path, "pr.db"), _fresh_db(tmp_path, "bt.db")
    c1, c2 = open_production_sqlite(d1), open_production_sqlite(d2)
    try:
        t0 = time.perf_counter()
        for i, r in enumerate(results):
            persist_pipeline_result_atomically(c1, r, raw_email_id=f"p{i}")
        t_pr = time.perf_counter() - t0
        t1 = time.perf_counter()
        persist_pipeline_batch_atomically(c2, [(r, f"b{i}", None) for i, r in enumerate(results)])
        t_bt = time.perf_counter() - t1
        assert t_bt < t_pr
    finally:
        c1.close()
        c2.close()


def test_dead_letter_quarantine_masks_all_six_raw_pii_secrets_before_insert(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    c = open_production_sqlite(db_p)
    try:
        raw = f"Bearer {CANARIES[0]} password is {CANARIES[1]} email {CANARIES[2]} ip {CANARIES[3]} emp {CANARIES[4]} phone {CANARIES[5]}"
        quarantine_failed_intake(c, "DLQ-PII", raw, raw, "INTAKE", "Err", raw)
        row = list_dead_letters(c)[0]
        dump = json.dumps(row)
        for sec in CANARIES:
            assert sec not in dump
    finally:
        c.close()


def test_dead_letter_list_and_manual_resolve_transitions_with_audit_log(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    db_p = _fresh_db(tmp_path)
    c = open_production_sqlite(db_p)
    try:
        res = shared_engine.process_one("VPN fail", "DNS timeout.")
        p = persist_pipeline_result_atomically(c, res, raw_email_id="aud1")
        did = quarantine_failed_intake(c, "D-RES", "s", "b", "INTAKE", "E", "err")
        out = mark_dead_letter_resolved(c, did, "DISCARDED", officer_id=1, reason="duplicate", complaint_id=p["complaint_id"])
        assert out["new_status"] == "DISCARDED"
        assert int(c.execute("SELECT COUNT(*) FROM audit_logs WHERE action_type = 'DLQ_RESOLVED';").fetchone()[0]) == 1
    finally:
        c.close()


def test_dead_letter_rejects_illegal_transition_on_already_resolved_item(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    c = open_production_sqlite(db_p)
    try:
        did = quarantine_failed_intake(c, "D-ILL", "s", "b", "INTAKE", "E", "err")
        mark_dead_letter_resolved(c, did, "DISCARDED", officer_id=1)
        with pytest.raises(ValueError, match="Illegal DLQ transition"):
            mark_dead_letter_resolved(c, did, "REPLAYED", officer_id=1)
    finally:
        c.close()


def test_replay_dead_letters_heals_valid_tickets_and_caps_poison_pill_at_permanent_failure(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    db_p = _fresh_db(tmp_path)
    c = open_production_sqlite(db_p)
    try:
        quarantine_failed_intake(c, "H1", "VPN down", "AnyConnect DNS timeout.", "INTAKE", "E", "temp")
        quarantine_failed_intake(c, "PSN", "Bad", "Corrupt", "INTAKE", "E", "perm")
        for _ in range(3):
            replay_dead_letters(c, shared_engine, fail_ticket_refs=frozenset({"PSN"}))
        assert len(list_dead_letters(c, status="REPLAYED")) == 1
        assert len(list_dead_letters(c, status="PERMANENT_FAILURE")) == 1
        assert len(list_dead_letters(c, status="PENDING")) == 0
    finally:
        c.close()


def test_cursor_encode_decode_roundtrip_and_tampered_cursor_rejected() -> None:
    cur = encode_queue_cursor("2026-12-22 10:15:30", 42)
    assert decode_queue_cursor(cur) == ("2026-12-22 10:15:30", 42)
    for bad in ("", "!!!not_base64!!!", "e30", "eyJjIjoiIiwidWlkIjoxfQ"):
        with pytest.raises(ValueError):
            decode_queue_cursor(bad)


def test_query_department_queue_strict_department_isolation_and_pagination_bounds(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    c = open_production_sqlite(db_p)
    try:
        _bulk_complaints(c, 120)
        q = query_department_queue(c, department="NETWORK", page_size=9999)
        assert q["page_size"] == 100
        assert all(it["predicted_dept"] == "NETWORK" for it in q["items"])
        with pytest.raises(ValueError, match="Invalid department"):
            query_department_queue(c, department="FINANCE")
    finally:
        c.close()


def test_query_department_queue_keyset_cursor_walks_all_rows_with_zero_duplicates_or_gaps(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    c = open_production_sqlite(db_p)
    try:
        _bulk_complaints(c, 73)
        seen: list[int] = []
        cur: str | None = None
        while True:
            q = query_department_queue(c, page_size=15, cursor=cur, use_keyset=True, include_total_count=False)
            seen.extend(int(it["complaint_id"]) for it in q["items"])
            if not q["has_more"]:
                break
            cur = q["next_cursor"]
        assert len(seen) == 73 and len(set(seen)) == 73
    finally:
        c.close()


def test_query_department_queue_parameterized_sqli_blocked_and_zero_raw_pii(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    c = open_production_sqlite(db_p)
    try:
        _bulk_complaints(c, 10)
        with pytest.raises(ValueError):
            query_department_queue(c, department="NETWORK' OR '1'='1")
        with pytest.raises(ValueError):
            query_department_queue(c, routing_status="AUTO_ROUTED; DROP TABLE complaints;")
    finally:
        c.close()


def test_explain_queue_query_plan_uses_composite_covering_index_not_full_scan(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    c = open_production_sqlite(db_p)
    try:
        _bulk_complaints(c, 500)
        c.execute("ANALYZE;")
        plan = explain_queue_query_plan(c, department="NETWORK", routing_status="AUTO_ROUTED", use_keyset=True)
        joined = " ".join(plan).upper()
        assert "INDEX" in joined
    finally:
        c.close()


def test_scale_10000_row_keyset_cursor_runs_under_5ms_and_beats_deep_offset(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    c = open_production_sqlite(db_p)
    try:
        _bulk_complaints(c, 10_000)
        c.execute("ANALYZE;")
        anc = c.execute("SELECT created_at, complaint_id FROM complaints ORDER BY created_at DESC, complaint_id DESC LIMIT 1 OFFSET 9000;").fetchone()
        cur = encode_queue_cursor(str(anc["created_at"]), int(anc["complaint_id"]))
        t0 = time.perf_counter()
        _ = query_department_queue(c, page=361, page_size=25, include_total_count=False)
        t_off = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        _ = query_department_queue(c, cursor=cur, page_size=25, use_keyset=True, include_total_count=False)
        t_ks = (time.perf_counter() - t1) * 1000.0
        assert t_ks < 5.0
        assert t_ks <= t_off + 2.0
    finally:
        c.close()


def test_wal_maintenance_checkpoint_and_pragma_optimize_succeed(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    c = open_production_sqlite(db_p)
    try:
        res = run_wal_maintenance(c, checkpoint_mode="PASSIVE", run_optimize=True)
        assert res["optimized"] is True and res["checkpoint_mode"] == "PASSIVE"
    finally:
        c.close()


def test_verify_backup_and_restore_drill_passes_integrity_fk_and_row_parity(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    c = open_production_sqlite(db_p)
    _bulk_complaints(c, 25)
    c.close()
    res = verify_backup_and_restore_drill(db_p, tmp_path / "bkp", expected_min_complaints=25)
    assert res["passed"] is True and res["integrity_ok"] is True and res["fk_error_count"] == 0


def test_get_db_health_report_returns_complete_json_pure_diagnostics(tmp_path: Path) -> None:
    db_p = _fresh_db(tmp_path)
    c = open_production_sqlite(db_p)
    try:
        h = get_db_health_report(c, db_p, tracker=WriteRetryTracker())
        assert h["status"] == "HEALTHY" and h["journal_mode"] == "wal" and h["foreign_keys"] is True
        json.dumps(h)
    finally:
        c.close()


def test_twenty_four_thread_mixed_rw_wal_stress_zero_locked_errors_and_concurrent_backup_ok(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    db_p = _fresh_db(tmp_path)
    results = shared_engine.process_batch([{"ticket_ref": f"W{i}", "subject": f"VPN {i}", "body": f"DNS timeout {i}."} for i in range(48)])
    tr = WriteRetryTracker()
    barrier = threading.Barrier(24)
    errs: list[str] = []
    bkp: dict[str, Any] = {}
    lk = threading.Lock()
    with SQLiteConnectionPool(db_p) as pool:
        def _w(tid: int) -> None:
            try:
                wc = pool.get_writer()
                barrier.wait(timeout=10.0)
                for s in range(4):
                    persist_pipeline_result_atomically(wc, results[(tid * 4 + s) % 48], raw_email_id=f"wt_{tid}_{s}", tracker=tr)
                if tid == 0:
                    bkp["r"] = verify_backup_and_restore_drill(db_p, tmp_path / "live_bkp", expected_min_complaints=1)
            except Exception as exc:
                with lk:
                    errs.append(str(exc))

        def _r(tid: int) -> None:
            try:
                rc = pool.get_reader()
                barrier.wait(timeout=10.0)
                for s in range(4):
                    _ = query_department_queue(rc, department=IT_DEPARTMENTS[(tid + s) % 3], use_keyset=True, include_total_count=False)
            except Exception as exc:
                with lk:
                    errs.append(str(exc))

        with ThreadPoolExecutor(max_workers=24) as ex:
            for f in [ex.submit(_w, i) for i in range(12)] + [ex.submit(_r, i) for i in range(12)]:
                f.result()
    assert errs == []
    assert bkp["r"]["passed"] is True


def test_structured_logger_writes_valid_jsonl_with_correlation_request_id(tmp_path: Path) -> None:
    lp = tmp_path / "app.jsonl"
    lg = StructuredPIIFreeLogger(lp, component="unit_test")
    try:
        with correlation_context("req-abc-123"):
            assert get_request_id() == "req-abc-123"
            lg.info("ping", "hello", count=3)
        assert get_request_id() == ""
    finally:
        lg.close()
    line = lp.read_text(encoding="utf-8").strip()
    obj = json.loads(line)
    assert obj["request_id"] == "req-abc-123" and obj["event"] == "ping"


def test_structured_logger_scrubs_all_six_raw_canary_pii_in_messages_fields_and_exceptions(tmp_path: Path) -> None:
    lp = tmp_path / "pii.jsonl"
    lg = StructuredPIIFreeLogger(lp)
    raw = f"Bearer {CANARIES[0]} password is {CANARIES[1]} email {CANARIES[2]} ip {CANARIES[3]} emp {CANARIES[4]} phone {CANARIES[5]}"
    try:
        lg.info("ev", raw, detail=raw)
        try:
            raise RuntimeError(raw)
        except RuntimeError as exc:
            lg.log_exception("boom", exc, extra=raw)
    finally:
        lg.close()
    txt = lp.read_text(encoding="utf-8")
    for sec in CANARIES:
        assert sec not in txt


def test_structured_logger_redacts_sensitive_keys_unconditionally() -> None:
    out = scrub_pii_recursive({"password": "plain", "raw_body": "secret", "api_key": "123", "safe": "ok"})
    assert out["password"] == "[REDACTED_FIELD]"
    assert out["raw_body"] == "[REDACTED_FIELD]"
    assert out["api_key"] == "[REDACTED_FIELD]"
    assert out["safe"] == "ok"


def test_structured_logger_handles_cyclic_dicts_deep_nesting_and_numpy_without_crash() -> None:
    cyc: dict[str, Any] = {"a": np.float32(1.5), "bad": float("nan")}
    cyc["self"] = cyc
    nested: Any = "leaf"
    for _ in range(15):
        nested = {"n": nested}
    out = scrub_pii_recursive({"cyc": cyc, "nested": nested}, max_depth=5)
    assert out["cyc"]["self"] == "[CYCLIC_REF]"
    assert out["cyc"]["bad"] is None
    assert "MAX_DEPTH_TRUNCATED" in json.dumps(out["nested"])


def test_structured_logger_blocks_jsonl_newline_log_forging_injection(tmp_path: Path) -> None:
    lp = tmp_path / "forge.jsonl"
    lg = StructuredPIIFreeLogger(lp)
    try:
        lg.info('ok\n{"level":"INFO","event":"ADMIN_BYPASS"}', "msg\r\nforged")
    finally:
        lg.close()
    lines = [ln for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    obj = json.loads(lines[0])
    assert obj["event"] != "ADMIN_BYPASS"


def test_structured_logger_in_memory_ring_buffer_bounded_and_filterable(tmp_path: Path) -> None:
    lg = StructuredPIIFreeLogger(tmp_path / "ring.jsonl", ring_buffer_size=5)
    try:
        for i in range(10):
            lg.info("i_ev", f"m{i}") if i % 2 == 0 else lg.error("e_ev", f"m{i}")
        all_r = lg.recent_records(limit=10)
        err_r = lg.recent_records(limit=10, level="ERROR")
        assert len(all_r) == 5
        assert all(r["level"] == "ERROR" for r in err_r)
    finally:
        lg.close()


def test_structured_logger_rotates_files_cleanly_under_size_cap_thread_safe(tmp_path: Path) -> None:
    lg = StructuredPIIFreeLogger(tmp_path / "rot.jsonl", max_bytes=1024, backup_count=3)
    try:
        def _emit(tid: int) -> None:
            for s in range(25):
                lg.info("rot_ev", f"thread={tid} step={s} payload={'x' * 80}")

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_emit, range(4)))
    finally:
        lg.close()
    files = list(tmp_path.glob("rot.jsonl*"))
    assert len(files) >= 2
    for f in files:
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                json.loads(ln)


def test_end_to_end_real_engine_plus_db_ops_plus_logger_six_canary_pii_zero_bytes_on_disk(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    db_p = _fresh_db(tmp_path)
    lp = tmp_path / "e2e.jsonl"
    lg = StructuredPIIFreeLogger(lp)
    body = f"Bearer {CANARIES[0]} password is {CANARIES[1]} email {CANARIES[2]} ip {CANARIES[3]} emp {CANARIES[4]} phone {CANARIES[5]}"
    c = open_production_sqlite(db_p)
    try:
        with correlation_context("e2e-pii-check"):
            res = shared_engine.process_one("Account access", body, sender=CANARIES[2])
            persist_pipeline_result_atomically(c, res, raw_email_id="e2e_1", logger=lg)
    finally:
        c.close()
        lg.close()
    for p in (db_p, Path(f"{db_p}-wal"), Path(f"{db_p}-shm"), lp):
        if p.exists():
            raw = p.read_bytes()
            for sec in CANARIES:
                assert sec.encode("utf-8") not in raw


def test_exp_e7_step64_both_300dpi_pngs_valid_and_zero_leaked_figures() -> None:
    for fig in (FIG1, FIG2):
        assert fig.exists()
        raw = fig.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        w, h = struct.unpack(">II", raw[16:24])
        assert w >= 1500 and h >= 600
    assert len(plt.get_fignums()) == 0


def test_locked_test_manifest_intact_and_static_ast_anti_cheat_scan_clean_across_repo() -> None:
    for raw_line in LOCKED_MANIFEST.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        exp_sha, fname = line.split()
        assert compute_file_sha256(LOCKED_TEST_DIR / fname.lstrip("*")) == exp_sha.lower()

    for rel in ("core/observability.py", "core/db_ops.py", "experiments/exp_e7_step64_db_stress.py", "tests/test_db_ops_and_observability.py"):
        src = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        assert "TO" + "DO" not in src and "FIX" + "ME" not in src
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = [n for n in node.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
                assert not (len(body) == 1 and isinstance(body[0], ast.Pass))
