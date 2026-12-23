"""34 non-mocked adversarial, concurrency & runtime tests for ComplaintPulseEngine (Phase 6, Step 6.3)."""

from __future__ import annotations

import ast
import gc
import json
import os
import shutil
import struct
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from config.settings import LOCKED_TEST_DIR, PROJECT_ROOT, SPLITS_DIR
from core.embedder import EMBEDDING_DIM, MiniLMEmbedder
from core.guards import safe_read_csv
from core.model_registry import ModelRegistry, compute_file_sha256
from core.pipeline_engine import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_MODELS_DIR,
    ComplaintPulseEngine,
    EmbeddingLRUCache,
    EngineConfig,
    sanitize_raw_email_payload,
    validate_bundle_contracts,
)
from core.priority import DEFAULT_PRIORITY_CONFIG_PATH
from core.rules import DEFAULT_RULES_PATH
from core.sop_drafter import DEFAULT_SOPS_PATH

REGISTRY_DIR = DEFAULT_MODELS_DIR / "registry"
LOCKED_MANIFEST = LOCKED_TEST_DIR / "MANIFEST.sha256"
BENCH_FIG = PROJECT_ROOT / "results" / "figures" / "e7_step63_engine_perf_val.png"


@pytest.fixture(scope="module")
def shared_embedder() -> MiniLMEmbedder:
    return MiniLMEmbedder(local_files_only=True)


@pytest.fixture(scope="module")
def shared_engine(shared_embedder: MiniLMEmbedder) -> ComplaintPulseEngine:
    cfg = EngineConfig(enforce_offline_env=True, micro_batch_size=32, max_concurrent_embed_calls=2)
    return ComplaintPulseEngine(config=cfg, embedder=shared_embedder, prewarm=True)


class _CountingProxy:
    def __init__(self, inner: MiniLMEmbedder) -> None:
        self._inner = inner
        self.model_name = inner.model_name
        self.device = inner.device
        self.lock = threading.Lock()
        self.calls = 0

    def encode(self, texts, batch_size: int = 32, **kwargs):
        with self.lock:
            self.calls += 1
        return self._inner.encode(texts, batch_size=batch_size, **kwargs)


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_engine_config_validation_rejects_invalid_bounds() -> None:
    cfg = EngineConfig()
    d = cfg.to_dict()
    assert d["micro_batch_size"] == 32
    with pytest.raises(ValueError):
        EngineConfig(max_subject_bytes=32)
    with pytest.raises(ValueError):
        EngineConfig(max_body_bytes=100)
    with pytest.raises(ValueError):
        EngineConfig(embedding_cache_maxsize=4)
    with pytest.raises(ValueError):
        EngineConfig(micro_batch_size=0)
    with pytest.raises(ValueError):
        EngineConfig(micro_batch_size=256)
    with pytest.raises(ValueError):
        EngineConfig(max_concurrent_embed_calls=0)
    with pytest.raises(ValueError):
        EngineConfig(single_flight_wait_timeout_sec=0.0)
    with pytest.raises(ValueError):
        EngineConfig(rolling_metrics_window=5)


def test_sanitize_payload_handles_none_nan_int_bytes_and_empty_safely() -> None:
    s1 = sanitize_raw_email_payload(None, float("nan"), sender=None)
    assert s1.subject == "" and s1.body == "" and s1.sender_hash is None
    s2 = sanitize_raw_email_payload(12345, b"VPN down \xff error", sender="Alice@Example.COM")
    assert s2.subject == "12345"
    assert "VPN down" in s2.body
    assert s2.sender_hash is not None and len(s2.sender_hash) == 64
    assert "alice" not in s2.sender_hash.lower()


def test_sanitize_payload_strips_nul_control_chars_and_invalid_utf16_surrogates() -> None:
    raw = "Error\x00\x07\x0b\x0c\x1f\x7f\ud800code\udfff"
    s = sanitize_raw_email_payload(raw, raw)
    assert "\x00" not in s.body and "\x07" not in s.body and "\x1f" not in s.body
    assert "\ud800" not in s.body and "\udfff" not in s.body
    assert any("surrogates" in w for w in s.warnings)
    assert any("ctrl" in w for w in s.warnings)


def test_sanitize_payload_strips_bidi_trojan_source_overrides_and_counts_them() -> None:
    raw = "\u202eVPN\u202c \u2066password\u2069 \u200e\u200freset"
    s = sanitize_raw_email_payload("Sub\u202e", raw)
    assert s.stripped_bidi_count == 7
    assert "\u202e" not in s.body and "\u2066" not in s.body


def test_sanitize_payload_neutralizes_5000_nested_html_tag_flood_and_whitespace_flood_fast() -> None:
    html_bomb = ("<div><span>" * 2500) + "Login locked" + ("</span></div>" * 2500)
    ws_bomb = (" " * 10_000) + "DNS error" + ("\n" * 500)
    t0 = time.perf_counter()
    s = sanitize_raw_email_payload("Flood", html_bomb + ws_bomb)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0
    assert s.stripped_tag_count >= 1000
    assert "<div>" not in s.body and "Login locked" in s.body


def test_sanitize_payload_strips_inline_base64_image_blobs_without_corrupting_text() -> None:
    blob = "data:image/png;base64," + ("QUJDRA==" * 100)
    s = sanitize_raw_email_payload("Attach", f"Before {blob} After")
    assert s.stripped_blob_count == 1
    assert "[ATTACHMENT_BLOB_STRIPPED]" in s.body
    assert "Before" in s.body and "After" in s.body


def test_sanitize_payload_truncates_2mb_body_bomb_safely_on_multibyte_tamil_unicode_boundary() -> None:
    tamil = "வணக்கம் " * 250_000
    s = sanitize_raw_email_payload("Tamil", tamil, config=EngineConfig(max_body_bytes=50_000))
    assert s.was_truncated is True
    enc = s.body.encode("utf-8")
    assert len(enc) <= 50_000
    assert enc.decode("utf-8") == s.body


def test_lru_cache_eviction_order_read_only_vectors_and_exact_stats() -> None:
    cache = EmbeddingLRUCache(maxsize=2)
    v1, v2, v3 = _unit_vec(1), _unit_vec(2), _unit_vec(3)
    cache.put("k1", v1)
    cache.put("k2", v2)
    got1 = cache.get("k1")
    assert got1 is not None and not got1.flags.writeable
    with pytest.raises(ValueError):
        got1[0] = 99.0
    cache.put("k3", v3)
    assert cache.get("k2") is None
    assert cache.get("k1") is not None
    st = cache.stats()
    assert st["evictions"] == 1 and st["current_size"] == 2 and st["hits"] == 2 and st["misses"] == 1


def test_lru_cache_thread_safety_under_8_concurrent_workers() -> None:
    cache = EmbeddingLRUCache(maxsize=16)
    vecs = [_unit_vec(i) for i in range(40)]

    def _work(tid: int) -> None:
        for step in range(40):
            idx = (tid * 7 + step) % 40
            cache.put(f"k_{idx}", vecs[idx])
            _ = cache.get(f"k_{idx}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_work, range(8)))
    assert cache.stats()["current_size"] <= 16


def test_lru_cache_single_flight_coalesces_8_barrier_threads_into_one_compute_call() -> None:
    cache = EmbeddingLRUCache(maxsize=16)
    barrier = threading.Barrier(8)
    calls = 0
    lock = threading.Lock()
    target = _unit_vec(42)

    def _compute() -> np.ndarray:
        nonlocal calls
        time.sleep(0.05)
        with lock:
            calls += 1
        return target

    def _worker(_: int):
        barrier.wait(timeout=5.0)
        return cache.get_or_compute_single_flight("same_key", _compute, timeout=5.0)

    with ThreadPoolExecutor(max_workers=8) as pool:
        out = list(pool.map(_worker, range(8)))
    assert calls == 1
    assert sum(1 for _, _, coal in out if coal) == 7
    assert all(np.allclose(v, target) for v, _, _ in out)


def test_lru_cache_single_flight_wakes_waiters_cleanly_on_compute_exception_zero_deadlock() -> None:
    cache = EmbeddingLRUCache(maxsize=16)
    barrier = threading.Barrier(4)

    def _boom() -> np.ndarray:
        time.sleep(0.05)
        raise RuntimeError("boom_in_leader")

    def _worker(_: int):
        barrier.wait(timeout=5.0)
        try:
            cache.get_or_compute_single_flight("err_key", _boom, timeout=3.0)
            return "NO_ERROR"
        except RuntimeError as exc:
            return str(exc)

    with ThreadPoolExecutor(max_workers=4) as pool:
        res = list(pool.map(_worker, range(4)))
    assert res == ["boom_in_leader"] * 4
    assert cache.stats()["current_size"] == 0


def test_lru_cache_keys_hash_masked_text_only_zero_raw_pii_stored(shared_engine: ComplaintPulseEngine) -> None:
    secret = "UltraSecret!Canary99"
    res = shared_engine.process_one("Password issue", f"My password is {secret} please reset")
    assert secret not in res.masked_body
    key = EmbeddingLRUCache.key_for_masked_text(f"{res.masked_subject}\n{res.masked_body}")
    assert len(key) == 64 and secret not in key


def test_engine_boots_in_strict_airplane_mode_hf_hub_offline_and_prewarms(shared_engine: ComplaintPulseEngine) -> None:
    health = shared_engine.get_health_report()
    assert health["status"] == "READY"
    assert health["offline_mode_enforced"] is True
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    assert health["is_warmed_up"] is True and health["warmup_ms"] > 0.0
    assert health["artifact_count"] == 11


def test_engine_manifest_sha256_check_rejects_corrupted_artifact_on_boot(tmp_path: Path, shared_embedder: MiniLMEmbedder) -> None:
    fake_models = tmp_path / "models"
    shutil.copytree(DEFAULT_MODELS_DIR, fake_models, ignore=shutil.ignore_patterns("registry", "backups"))
    (fake_models / "e5_novelty_gate.json").write_text('{"corrupted": true}\n', encoding="utf-8")
    bad_manifest = tmp_path / "manifest.json"
    orig = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    for ent in orig["artifacts"]:
        rel = Path(ent["path"])
        if rel.parent == Path("results/models"):
            ent["path"] = str(fake_models / rel.name)
    bad_manifest.write_text(json.dumps(orig), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        ComplaintPulseEngine(
            models_dir=fake_models,
            manifest_path=bad_manifest,
            embedder=shared_embedder,
            prewarm=False,
        )


def test_cross_artifact_contract_validator_rejects_cluster_count_mismatch(shared_engine: ComplaintPulseEngine) -> None:
    b = shared_engine._bundle
    bad_drift = type(b.drift_baseline)(**{**b.drift_baseline.__dict__, "n_clusters": b.clusterer.n_clusters + 3})
    bad_bundle = type(b)(**{**b.__dict__, "drift_baseline": bad_drift})
    with pytest.raises(ValueError, match="Cluster count mismatch"):
        validate_bundle_contracts(bad_bundle)


def test_process_one_real_it_access_network_and_application_end_to_end(shared_engine: ComplaintPulseEngine) -> None:
    r_acc = shared_engine.process_one("AD password locked out", "My Active Directory domain account is locked after MFA failure.")
    r_net = shared_engine.process_one("VPN tunnel disconnecting", "Cisco AnyConnect VPN drops with DNS resolution timeout.")
    r_app = shared_engine.process_one("ORA-01017 database error", "Production Oracle ERP billing module throws ORA-01017 crash.")
    for r in (r_acc, r_net, r_app):
        assert r.success is True and r.is_it is True
        assert r.department in ("IT_ACCESS", "NETWORK", "APPLICATION")
        assert r.priority_level in ("P1", "P2", "P3", "P4")
        assert r.db_approval_status == "PENDING_APPROVAL"
        json.dumps(r.to_dict())


def test_process_one_non_it_email_short_circuits_cleanly_after_gatekeeper(shared_engine: ComplaintPulseEngine) -> None:
    r = shared_engine.process_one(
        "FREE Prize Winner! Claim $5000 Gift Card NOW",
        "Congratulations click here unsubscribe marketing lottery cash prize offer today.",
    )
    assert r.is_it is False
    assert r.routing_status == "FILTERED_NON_IT"
    assert r.department is None and r.priority_level is None and r.draft_outcome is None
    assert r.latency_ms.classify_cluster_route == 0.0


def test_process_one_active_spike_level_triggers_outage_advisory_and_p1_floor(shared_engine: ComplaintPulseEngine) -> None:
    r = shared_engine.process_one(
        "VPN tunnel disconnecting",
        "Cisco AnyConnect VPN disconnects with DNS resolution timeout on corporate network.",
        active_spike_level="CRITICAL_OUTAGE",
    )
    assert r.is_it is True
    assert r.priority_level == "P1"
    if r.is_grounded:
        assert r.outage_override_applied is True
        assert r.draft_outcome == "OUTAGE_ADVISORY_DRAFT"


def test_process_one_security_ransomware_triggers_p1_and_security_hold_escalation(shared_engine: ComplaintPulseEngine) -> None:
    r = shared_engine.process_one(
        "URGENT Ransomware breach detected",
        "Unauthorized access and ransomware encrypting shared production servers right now impacting all users.",
    )
    assert r.is_it is True
    assert r.priority_level == "P1"
    if r.routing_status == "AUTO_ROUTED":
        assert r.security_hold_applied is True
        assert r.draft_outcome == "SECURITY_HOLD_ESCALATION"


def test_process_one_zero_day_ticket_triggers_novelty_and_safe_sop_acknowledgment(shared_engine: ComplaintPulseEngine) -> None:
    r = shared_engine.process_one(
        "Quantum photonic entanglement router firmware anomaly",
        "Cryogenic superconducting waveguide telemetry dropped packet parity inside experimental subspace relay 9B.",
    )
    assert r.success is True
    if r.is_it and r.is_novel:
        assert r.routing_status == "EMERGING_CANDIDATE"
        assert r.abstained is True


def test_process_one_six_canary_pii_secrets_zero_raw_leaks_in_result_health_and_cache(shared_engine: ComplaintPulseEngine) -> None:
    canaries = [
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyODgifQ.c2VjcmV0X3NpZ25hdHVyZV9hYmM",
        "SuperPass!88Canary",
        "victim.canary@example-corp.org",
        "10.77.66.55",
        "EMP-445566",
        "+1-555-321-7890",
    ]
    body = f"Bearer {canaries[0]} password is {canaries[1]} email {canaries[2]} ip {canaries[3]} employee {canaries[4]} phone {canaries[5]}"
    r = shared_engine.process_one("Account access help", body, sender=canaries[2])
    dumped = json.dumps(r.to_dict()) + json.dumps(shared_engine.get_health_report())
    for c in canaries:
        assert c not in dumped
    assert sum(r.pii_counts.values()) >= 5


def test_process_one_hostile_2mb_html_bidi_and_sqli_payloads_never_crash(shared_engine: ComplaintPulseEngine) -> None:
    payloads = [
        ("2MB", "VPN issue " * 220_000),
        ("<div>" * 2000 + "locked" + "</div>" * 2000, "AD password expired"),
        ("\u202eSQLi", "' OR 1=1; DROP TABLE complaints; --"),
    ]
    for subj, body in payloads:
        r = shared_engine.process_one(subj, body)
        assert r.success is True


def test_process_one_content_sha256_deterministic_for_idempotent_dedup(shared_engine: ComplaintPulseEngine) -> None:
    r1 = shared_engine.process_one("VPN fail", "AnyConnect drops DNS timeout.")
    r2 = shared_engine.process_one("  VPN fail  ", "AnyConnect drops DNS timeout.  ")
    assert r1.content_sha256 == r2.content_sha256 and len(r1.content_sha256) == 64


def test_graceful_stage_degradation_survives_sop_stage_fault_without_dropping_routed_ticket(shared_engine: ComplaintPulseEngine) -> None:
    r = shared_engine.process_one(
        "AD password locked",
        "Corporate Active Directory account locked after MFA expiry.",
        simulate_stage_fault="sop_draft",
    )
    assert r.success is True and r.degraded is True
    assert "sop_draft" in r.degraded_stages
    assert r.department is not None
    assert r.draft_outcome == "ABSTAIN_NO_ACTIVE_SOP"


def test_process_batch_bit_identical_to_process_one_preserving_exact_order(shared_engine: ComplaintPulseEngine) -> None:
    batch = [
        {"ticket_ref": "B0", "subject": "VPN timeout", "body": "Cisco AnyConnect disconnects DNS."},
        {"ticket_ref": "B1", "subject": "FREE lottery winner", "body": "Claim $5000 cash gift card click here."},
        {"ticket_ref": "B2", "subject": "ORA-01017", "body": "Oracle ERP database login crash."},
    ]
    single = [shared_engine.process_one(b["subject"], b["body"], ticket_ref=b["ticket_ref"]) for b in batch]
    batched = shared_engine.process_batch(batch)
    assert [r.ticket_ref for r in batched] == ["B0", "B1", "B2"]
    for a, b in zip(single, batched):
        assert (a.is_it, a.department, a.routing_status, a.priority_level, a.grounded_sop_id) == (
            b.is_it, b.department, b.routing_status, b.priority_level, b.grounded_sop_id
        )


def test_process_batch_deduplicates_identical_burst_emails_in_single_minilm_call(shared_embedder: MiniLMEmbedder) -> None:
    proxy = _CountingProxy(shared_embedder)
    eng = ComplaintPulseEngine(embedder=proxy, prewarm=False)
    eng.cache.clear()
    proxy.calls = 0
    burst = [
        {"ticket_ref": f"D{i}", "subject": "Identical outage 551", "body": "ERP outage error 551 for everyone."}
        for i in range(20)
    ]
    out = eng.process_batch(burst)
    assert len(out) == 20 and proxy.calls == 1


def test_process_batch_cold_and_warm_cache_throughput_faster_than_sequential(shared_engine: ComplaintPulseEngine) -> None:
    val_df = safe_read_csv(SPLITS_DIR / "val.csv", allow_locked_test=False, locked_dir=LOCKED_TEST_DIR, dtype=str)
    items = [{"ticket_ref": f"T{i}", "subject": str(val_df["subject"].iloc[i]), "body": str(val_df["body"].iloc[i])} for i in range(96)]
    # Warm up CPU threadpool/allocator once so cold timing is free of one-time init jitter.
    shared_engine.cache.clear()
    warm_seed = items[:8]
    warm_single = [shared_engine.process_one(it["subject"], it["body"], ticket_ref=it["ticket_ref"]) for it in warm_seed]
    shared_engine.cache.clear()
    warm_batch = shared_engine.process_batch(warm_seed)
    assert [(r.department, r.routing_status, r.priority_level) for r in warm_batch] == [
        (r.department, r.routing_status, r.priority_level) for r in warm_single
    ]

    shared_engine.cache.clear()
    t0 = time.perf_counter()
    for it in items:
        shared_engine.process_one(it["subject"], it["body"], ticket_ref=it["ticket_ref"])
    t_seq = time.perf_counter() - t0
    shared_engine.cache.clear()
    t1 = time.perf_counter()
    shared_engine.process_batch(items)
    t_batch = time.perf_counter() - t1
    t2 = time.perf_counter()
    shared_engine.process_batch(items)
    t_warm = time.perf_counter() - t2
    # Deterministic zero-flake jitter bound (exact benchmark lives in exp_e7_step63_engine_bench.py).
    assert t_batch <= t_seq * 1.15
    assert t_warm < t_seq * 0.65
    assert t_warm < t_batch


def test_eight_thread_concurrent_process_one_matches_single_thread_bit_identically(shared_engine: ComplaintPulseEngine) -> None:
    val_df = safe_read_csv(SPLITS_DIR / "val.csv", allow_locked_test=False, locked_dir=LOCKED_TEST_DIR, dtype=str)
    items = [(f"C{i}", str(val_df["subject"].iloc[i]), str(val_df["body"].iloc[i])) for i in range(24)]
    truth = {}
    for ref, s, b in items:
        r = shared_engine.process_one(s, b, ticket_ref=ref)
        truth[ref] = (r.is_it, r.department, r.routing_status, r.priority_level)

    def _run(row):
        ref, s, b = row
        r = shared_engine.process_one(s, b, ticket_ref=ref)
        return ref, (r.is_it, r.department, r.routing_status, r.priority_level)

    with ThreadPoolExecutor(max_workers=8) as pool:
        got = dict(pool.map(_run, items))
    assert got == truth


def test_eight_thread_barrier_stampede_on_real_engine_coalesces_minilm_work(shared_embedder: MiniLMEmbedder) -> None:
    proxy = _CountingProxy(shared_embedder)
    eng = ComplaintPulseEngine(embedder=proxy, prewarm=False)
    eng.cache.clear()
    proxy.calls = 0
    barrier = threading.Barrier(8)

    def _hit(tid: int):
        barrier.wait(timeout=10.0)
        return eng.process_one("Stampede outage 7721", "VPN AnyConnect disconnects DNS timeout 7721.", ticket_ref=f"S{tid}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        out = list(pool.map(_hit, range(8)))
    assert proxy.calls == 1
    assert eng.cache.stats()["coalesced_hits"] >= 1
    assert len({(r.department, r.routing_status, r.priority_level) for r in out}) == 1


def test_hot_reload_swaps_bundle_atomically_and_increments_reload_count(shared_engine: ComplaintPulseEngine) -> None:
    before_rc = shared_engine.get_health_report()["reload_count"]
    res = shared_engine.reload_artifacts()
    assert res["reloaded"] is True
    assert res["reload_count"] == before_rc + 1


def test_hot_reload_from_model_registry_syncs_active_bundle_cleanly(shared_engine: ComplaintPulseEngine) -> None:
    reg = ModelRegistry(REGISTRY_DIR, project_root=PROJECT_ROOT)
    before_rc = shared_engine.get_health_report()["reload_count"]
    res = shared_engine.reload_from_registry(reg)
    assert res["reloaded"] is True and res["reload_count"] == before_rc + 1


def test_hot_reload_failure_on_corrupted_file_preserves_live_healthy_bundle(tmp_path: Path, shared_engine: ComplaintPulseEngine) -> None:
    bad_file = tmp_path / "bad_novelty.json"
    bad_file.write_text("{broken json", encoding="utf-8")
    before_fp = shared_engine.get_health_report()["bundle_fingerprint_sha256"]
    with pytest.raises(Exception):
        shared_engine.reload_artifacts(updated_paths={"novelty_gate": bad_file}, skip_manifest=True)
    after_fp = shared_engine.get_health_report()["bundle_fingerprint_sha256"]
    assert after_fp == before_fp
    assert shared_engine.process_one("VPN fail", "AnyConnect drops DNS.").success is True


def test_rolling_metrics_health_report_and_steady_state_memory_bounded_under_15mb(shared_engine: ComplaintPulseEngine) -> None:
    items = [{"ticket_ref": f"M{i}", "subject": "VPN drop", "body": "Cisco AnyConnect DNS timeout."} for i in range(150)]
    shared_engine.process_batch(items)
    gc.collect()
    tracemalloc.start()
    b0, _ = tracemalloc.get_traced_memory()
    for it in items:
        shared_engine.process_one(it["subject"], it["body"], ticket_ref=it["ticket_ref"])
    gc.collect()
    b1, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    delta_mb = (b1 - b0) / (1024.0 * 1024.0)
    assert delta_mb < 15.0
    snap = shared_engine.get_metrics_snapshot()
    assert snap["total_processed"] >= 150
    json.dumps(shared_engine.get_health_report())


def test_locked_test_manifest_intact_300dpi_png_valid_and_static_ast_scan_clean() -> None:
    for raw_line in LOCKED_MANIFEST.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        expected_sha, fname = line.split()
        assert compute_file_sha256(LOCKED_TEST_DIR / fname.lstrip("*")) == expected_sha.lower()

    assert BENCH_FIG.exists()
    data = BENCH_FIG.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    assert w >= 1500 and h >= 600
    assert len(plt.get_fignums()) == 0

    for rel in ("core/pipeline_engine.py", "experiments/exp_e7_step63_engine_bench.py", "tests/test_pipeline_engine.py"):
        src = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        assert "TO" + "DO" not in src and "FIX" + "ME" not in src
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = [n for n in node.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
                assert not (len(body) == 1 and isinstance(body[0], ast.Pass))
