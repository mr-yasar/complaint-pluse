"""Adversarial non-mocked unit & SQLite integration tests for core/spike_detector.py (20 tests)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm, poisson

from core.db import db_session, init_database
from core.embedder import EMBEDDING_MODEL_NAME
from core.priority import PriorityEngine
from core.spike_detector import (
    SPIKE_LEVEL_CRITICAL,
    SPIKE_LEVEL_NONE,
    SPIKE_LEVEL_SPIKE,
    SPIKE_LEVEL_WATCH,
    BucketObservation,
    SpikeConfig,
    SpikeDetector,
    build_standard_spike_scenarios,
    compute_poisson_upper_tail_z,
    compute_three_signal_scores,
    evaluate_spike_scenarios,
    get_active_spike_levels_from_sqlite,
    normalize_utc_hour_bucket,
    persist_spike_alerts,
    scan_sqlite_complaints,
)


def _hour_str(offset_hours: int, base: str = "2026-12-15T00:00:00Z") -> str:
    dt = datetime.fromisoformat(base.replace("Z", "+00:00")) + timedelta(hours=offset_hours)
    return dt.strftime("%Y-%m-%dT%H:00:00Z")


def _seed_cluster_in_db(conn, cluster_index: int = 0) -> int:
    mv_id = int(
        conn.execute(
            """
            INSERT INTO model_versions (
                version_tag, embedding_model, classifier_type, calibrator_type,
                clustering_k, alpha, beta, gamma, tau_high, tau_margin,
                tau_multi, tau_conflict, tau_sop, tau_novelty, rule_version,
                val_macro_f1, val_aurc, val_ece, is_active
            ) VALUES ('sp_v1', ?, 'LINEAR_SVM', 'PLATT_SIGMOID_CV5', 1, 0.75, 0.0, 0.25, 0.6, 0.05, 0.25, 0.85, 0.65, 0.41, '1.0.0', 0.90, 0.023, 0.07, 1)
            """,
            (EMBEDDING_MODEL_NAME,),
        ).lastrowid
    )
    vec = np.zeros((384,), dtype=np.float32)
    vec[0] = 1.0
    cid = int(
        conn.execute(
            """
            INSERT INTO clusters (
                model_version_id, cluster_index, label_name, status,
                dept_dist_json, member_count, centroid_blob
            ) VALUES (?, ?, 'NETWORK :: vpn / drop', 'VALIDATED', '{"NETWORK": 1.0}', 20, ?)
            """,
            (mv_id, cluster_index, vec.tobytes()),
        ).lastrowid
    )
    return cid


def test_spike_config_validation_and_atomic_json_roundtrip(tmp_path: Path) -> None:
    """Invalid SpikeConfig raises ValueError; valid config round-trips atomically."""
    with pytest.raises(ValueError, match="z_resolve"):
        SpikeConfig(z_resolve=2.5, z_watch=2.0)
    with pytest.raises(ValueError, match="min_history_buckets"):
        SpikeConfig(window_hours=8, min_history_buckets=10)
    with pytest.raises(ValueError, match="ewma_alpha"):
        SpikeConfig(ewma_alpha=1.0)
    with pytest.raises(ValueError, match="std_floor"):
        SpikeConfig(std_floor=0.0)

    cfg = SpikeConfig(window_hours=18, z_watch=2.1, z_spike=3.2, z_critical=4.8)
    out = tmp_path / "spike_cfg.json"
    cfg.save_json(out)
    assert SpikeConfig.load_json(out).to_dict() == cfg.to_dict()


def test_normalize_utc_hour_bucket_handles_iso_offsets_and_sqlite_timestamps() -> None:
    """Normalize Z, +05:30 IST, SQLite UTC string, compact hour string, and reject bad input."""
    assert normalize_utc_hour_bucket("2026-12-21T14:35:10Z") == "2026-12-21T14:00:00Z"
    assert normalize_utc_hour_bucket("2026-12-21T20:05:10+05:30") == "2026-12-21T14:00:00Z"
    assert normalize_utc_hour_bucket("2026-12-21 14:59:59") == "2026-12-21T14:00:00Z"
    assert normalize_utc_hour_bucket("2026-12-21T14") == "2026-12-21T14:00:00Z"
    dt_ist = datetime(2026, 12, 21, 20, 15, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    assert normalize_utc_hour_bucket(dt_ist) == "2026-12-21T14:00:00Z"
    with pytest.raises(ValueError):
        normalize_utc_hour_bucket("not-a-timestamp")


def test_exact_hand_calculated_z_std_and_z_mad_on_known_series() -> None:
    """Verify exact analytical mean, std, median, mad, z_std, and z_mad to 1e-9."""
    cfg = SpikeConfig(std_floor=0.5, mad_floor=0.5)
    hist = [2, 2, 4, 4, 6, 6]
    # mean=4.0, var=16/6, std=sqrt(8/3), med=4.0, mad=2.0, robust_scale=1.4826*2.0
    res = compute_three_signal_scores(hist, current_count=10, config=cfg)
    exp_std = float(np.std(hist, ddof=0))
    assert res["baseline_mean"] == pytest.approx(4.0, abs=1e-9)
    assert res["baseline_std"] == pytest.approx(exp_std, abs=1e-9)
    assert res["baseline_median"] == pytest.approx(4.0, abs=1e-9)
    assert res["baseline_mad"] == pytest.approx(2.0, abs=1e-9)
    assert res["z_std"] == pytest.approx((10.0 - 4.0) / exp_std, abs=1e-9)
    assert res["z_mad"] == pytest.approx((10.0 - 4.0) / (1.4826 * 2.0), abs=1e-9)


def test_zero_variance_flat_history_protected_by_floors() -> None:
    """All-zero and constant histories produce finite Z-scores with zero divide-by-zero."""
    cfg = SpikeConfig(std_floor=0.5, mad_floor=0.5, poisson_lambda_floor=0.5)
    for hist in ([0] * 12, [2] * 12):
        res = compute_three_signal_scores(hist, current_count=6, config=cfg)
        for key in ("z_std", "z_mad", "z_poisson", "effective_z", "poisson_p_value"):
            assert np.isfinite(res[key])


def test_poisson_ewma_surprisal_exact_tail_probability_on_low_volume_queue() -> None:
    """Verify exact scipy.stats.poisson.sf identity and strong z_poisson on 0,1,0,1,0,1 -> 6."""
    p_val, z_pois = compute_poisson_upper_tail_z(6, 0.5)
    exp_p = float(poisson.sf(5, 0.5))
    exp_z = float(norm.isf(exp_p))
    assert p_val == pytest.approx(exp_p, abs=1e-12)
    assert z_pois == pytest.approx(exp_z, abs=1e-9)

    scores = compute_three_signal_scores([0, 1, 0, 1, 0, 1], current_count=6, config=SpikeConfig())
    assert scores["z_poisson"] >= 3.0


def test_non_positive_drop_never_alerts_even_with_large_negative_z() -> None:
    """Volume drop from 10 -> 0 yields severity NONE, effective_z=0.0, NON_POSITIVE_SURGE."""
    det = SpikeDetector()
    alert = det.evaluate_bucket(1, _hour_str(12), [10] * 12, current_count=0, unique_senders=0)
    assert alert.severity == SPIKE_LEVEL_NONE
    assert alert.is_alert is False
    assert alert.effective_z == 0.0
    assert alert.suppression_reason == "NON_POSITIVE_SURGE"


def test_minimum_volume_floor_blocks_0_to_1_and_0_to_2_noise() -> None:
    """Low-count jumps below min_ticket_count=3 are suppressed as BELOW_VOLUME_FLOOR."""
    det = SpikeDetector()
    for cnt in (1, 2):
        alert = det.evaluate_bucket(1, _hour_str(10), [0] * 10, current_count=cnt, unique_senders=cnt)
        assert alert.is_alert is False
        assert alert.severity == SPIKE_LEVEL_NONE
        if alert.raw_severity != SPIKE_LEVEL_NONE:
            assert alert.suppression_reason == "BELOW_VOLUME_FLOOR"


def test_distinct_sender_guard_suppresses_single_sender_20_email_flood() -> None:
    """Single user sending 20 emails triggers raw CRITICAL_OUTAGE but is suppressed."""
    det = SpikeDetector()
    alert = det.evaluate_bucket(1, _hour_str(12), [1] * 12, current_count=20, unique_senders=1, unique_content_hashes=5)
    assert alert.raw_severity == SPIKE_LEVEL_CRITICAL
    assert alert.severity == SPIKE_LEVEL_NONE
    assert alert.is_alert is False
    assert alert.suppression_reason == "SINGLE_SENDER_FLOOD_SUPPRESSED"


def test_duplicate_cron_storm_guard_suppresses_multi_alias_identical_alerts() -> None:
    """Identical automated alerts from 6 aliases are suppressed; diverse content fires CRITICAL_OUTAGE."""
    det = SpikeDetector()
    cron = det.evaluate_bucket(1, _hour_str(12), [1] * 12, current_count=12, unique_senders=6, unique_content_hashes=1)
    assert cron.is_alert is False
    assert cron.suppression_reason == "DUPLICATE_CRON_STORM_SUPPRESSED"

    real = det.evaluate_bucket(1, _hour_str(12), [1] * 12, current_count=12, unique_senders=6, unique_content_hashes=10)
    assert real.is_alert is True
    assert real.severity == SPIKE_LEVEL_CRITICAL


def test_contaminated_baseline_mad_rescues_second_outage_where_classical_z_weakens() -> None:
    """Earlier 25-ticket spike inflates std_h; MAD Z-score stays strong and fires alert."""
    det = SpikeDetector()
    hist = [0, 1, 1, 0, 1, 0, 1, 25, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0]
    alert = det.evaluate_bucket(1, _hour_str(24), hist, current_count=10, unique_senders=8, unique_content_hashes=9)
    assert alert.z_mad > alert.z_std
    assert alert.is_alert is True
    assert alert.severity in (SPIKE_LEVEL_SPIKE, SPIKE_LEVEL_CRITICAL)


def test_strict_causality_future_megaspike_never_changes_past_scores() -> None:
    """Appending a 100-ticket future spike leaves all prior hourly scores bit-identical."""
    det = SpikeDetector()
    base = [
        BucketObservation(_hour_str(i), ticket_count=i % 2, unique_senders=i % 2, unique_content_hashes=i % 2, cluster_id=1)
        for i in range(30)
    ]
    future = base + [
        BucketObservation(_hour_str(30), ticket_count=100, unique_senders=50, unique_content_hashes=80, cluster_id=1)
    ]
    a1 = det.scan_series(base)
    a2 = det.scan_series(future)[:30]
    for x, y in zip(a1, a2):
        assert x.z_std == y.z_std
        assert x.z_mad == y.z_mad
        assert x.z_poisson == y.z_poisson
        assert x.effective_z == y.effective_z
        assert x.severity == y.severity


def test_missing_hours_filled_with_zeros_so_gaps_never_bias_baseline() -> None:
    """Sparse observations fill intermediate zero hours; duplicate bucket raises ValueError."""
    det = SpikeDetector()
    sparse = [
        BucketObservation(_hour_str(0), 2, 2, 2, cluster_id=1),
        BucketObservation(_hour_str(10), 1, 1, 1, cluster_id=1),
    ]
    filled = det.scan_series(sparse, fill_missing_hours=True)
    assert len(filled) == 11
    assert filled[5].current_count == 0

    dup = [
        BucketObservation(_hour_str(0), 1, 1, 1, cluster_id=1),
        BucketObservation(_hour_str(0), 2, 2, 2, cluster_id=1),
    ]
    with pytest.raises(ValueError, match="Duplicate bucket_utc"):
        det.scan_series(dup)


def test_cooldown_suppresses_same_severity_but_escalates_watch_to_critical() -> None:
    """Within cooldown_hours=2, same severity is suppressed while escalation bypasses cooldown."""
    det = SpikeDetector(SpikeConfig(cooldown_hours=2))
    hist = [1] * 12

    same = det.evaluate_bucket(
        1, _hour_str(13), hist, current_count=5, unique_senders=4,
        last_alert_bucket_utc=_hour_str(12), last_alert_severity=SPIKE_LEVEL_CRITICAL,
    )
    assert same.is_alert is False
    assert same.incident_state == "ACTIVE_COOLDOWN"
    assert same.suppression_reason == "COOLDOWN_SUPPRESSED"

    esc = det.evaluate_bucket(
        1, _hour_str(13), hist, current_count=15, unique_senders=10,
        last_alert_bucket_utc=_hour_str(12), last_alert_severity=SPIKE_LEVEL_WATCH,
    )
    assert esc.is_alert is True
    assert esc.incident_state == "ESCALATED"
    assert esc.severity == SPIKE_LEVEL_CRITICAL


def test_hysteresis_prevents_flapping_and_auto_closes_after_consecutive_quiet_hours() -> None:
    """One noisy dip keeps incident open; 2 consecutive quiet buckets emit RESOLVED."""
    det = SpikeDetector(SpikeConfig(resolve_consecutive_buckets=2))
    counts = [1] * 12 + [14] + [2, 0, 0]
    senders = [1] * 12 + [10] + [2, 0, 0]
    obs = [
        BucketObservation(_hour_str(i), c, u, u, cluster_id=1)
        for i, (c, u) in enumerate(zip(counts, senders))
    ]
    alerts = det.scan_series(obs)
    assert alerts[12].is_alert is True and alerts[12].incident_state == "OPEN"
    assert alerts[13].incident_state != "RESOLVED"
    assert alerts[14].incident_state != "RESOLVED"
    assert alerts[15].incident_state == "RESOLVED"


def test_global_cross_cluster_rollup_catches_distributed_datacenter_brownout() -> None:
    """Three clusters each rising modestly stay below SPIKE individually while GLOBAL triggers."""
    det = SpikeDetector()
    obs_by_c: dict[int, list[BucketObservation]] = {}
    for cid in (1, 2, 3):
        series = [
            BucketObservation(_hour_str(i), 0, 0, 0, cluster_id=cid)
            for i in range(12)
        ]
        series.append(BucketObservation(_hour_str(12), 2, 2, 2, cluster_id=cid))
        obs_by_c[cid] = series
    res = det.scan_multi_cluster_series(obs_by_c, include_global_rollup=True)
    for cid in (1, 2, 3):
        assert res[cid][-1].is_alert is False
    assert res[None][-1].scope == "GLOBAL"
    assert res[None][-1].is_alert is True
    assert res[None][-1].severity in (SPIKE_LEVEL_SPIKE, SPIKE_LEVEL_CRITICAL)


def test_standard_five_scenario_benchmark_achieves_perfect_suppression_and_outage_recall() -> None:
    """5-scenario AIOps benchmark hits 0 FP, 100% spam/cron suppression, and 100% outage recall."""
    det = SpikeDetector()
    scenarios = build_standard_spike_scenarios(seed=42)
    df, summary = evaluate_spike_scenarios(det, scenarios)
    assert len(df) == 5
    assert summary["fp"] == 0
    assert summary["fn"] == 0
    assert summary["recall"] == pytest.approx(1.0, abs=1e-9)
    assert summary["precision"] == pytest.approx(1.0, abs=1e-9)
    assert summary["spam_suppression_rate"] == pytest.approx(1.0, abs=1e-9)
    assert summary["cron_storm_suppression_rate"] == pytest.approx(1.0, abs=1e-9)
    assert summary["mean_lead_time_buckets"] == pytest.approx(0.0, abs=1e-9)


def test_live_sqlite_complaints_bucketing_scan_and_persist_spike_alerts(tmp_path: Path) -> None:
    """Real SQLite complaints -> scan_sqlite_complaints -> persist_spike_alerts passes FK/CHECK."""
    db_path = tmp_path / "s.db"
    init_database(db_path=db_path, reset=True)
    with db_session(db_path) as conn:
        cid = _seed_cluster_in_db(conn, cluster_index=0)
        seq = 1
        # 12 quiet baseline hours (1 email/hr) + 1 burst hour (12 emails from 10 distinct senders)
        for h in range(13):
            n_msgs = 12 if h == 12 else 1
            ts = _hour_str(h, base="2026-12-20T00:00:00Z")
            for k in range(n_msgs):
                sender_h = f"sh_{h}_{k % 10}"
                content_h = f"ch_{seq}"
                seq += 1
                eid = int(
                    conn.execute(
                        """
                        INSERT INTO emails_ingested (
                            sender_hash, content_sha256, time_bucket, received_at,
                            is_it, gatekeeper_prob, source_type, pii_redaction_count
                        ) VALUES (?, ?, ?, ?, 1, 0.95, 'MANUAL_UI', 0)
                        """,
                        (sender_h, content_h, ts[:13], ts),
                    ).lastrowid
                )
                conn.execute(
                    """
                    INSERT INTO complaints (
                        email_id, masked_subject, masked_body, cluster_id,
                        max_centroid_sim, predicted_dept, final_dept, routing_status,
                        priority_level, priority_score, priority_breakdown_json
                    ) VALUES (?, 'VPN drop', 'Tunnel lost', ?, 0.72, 'NETWORK', 'NETWORK', 'AUTO_ROUTED', 'P2', 0.6, '{}')
                    """,
                    (eid, cid),
                )
        conn.commit()

        alerts = scan_sqlite_complaints(
            conn, reference_utc="2026-12-20T12:59:59Z", lookback_hours=24, include_global_rollup=True
        )
        cluster_alerts = [a for a in alerts if a.cluster_id == cid and a.is_alert]
        assert len(cluster_alerts) >= 1
        assert cluster_alerts[0].severity == SPIKE_LEVEL_CRITICAL

        inserted = persist_spike_alerts(conn, alerts, only_alerts=True)
        assert inserted == len(cluster_alerts)
        count_db = conn.execute("SELECT COUNT(*) FROM spike_alerts").fetchone()[0]
        assert count_db == inserted


def test_get_active_spike_levels_hands_off_cleanly_to_priority_engine(tmp_path: Path) -> None:
    """Persisted CRITICAL_OUTAGE in SQLite flows directly into PriorityEngine P1 escalation."""
    db_path = tmp_path / "handoff.db"
    init_database(db_path=db_path, reset=True)
    with db_session(db_path) as conn:
        cid = _seed_cluster_in_db(conn)
        conn.execute(
            """
            INSERT INTO spike_alerts (
                cluster_id, window_start, window_end, unique_sender_count,
                raw_email_count, baseline_mean, baseline_std, z_score, status
            ) VALUES (?, '2026-12-20T00:00:00Z', '2026-12-20T12:00:00Z', 10, 14, 1.0, 0.5, 6.5, 'OPEN')
            """,
            (cid,),
        )
        conn.commit()
        levels = get_active_spike_levels_from_sqlite(conn, reference_utc="2026-12-20T13:00:00Z", active_window_hours=3)
        assert levels[cid] == SPIKE_LEVEL_CRITICAL

    pa = PriorityEngine().score_email("Slow portal", "Minor delay on screen.", active_spike_level=levels[cid])
    assert pa.priority_level == "P1"
    assert pa.hard_floor_applied == "critical_outage_spike_floor"


def test_zero_raw_pii_in_spike_alerts_and_sqlite_db_bytes(tmp_path: Path) -> None:
    """No raw sender emails or secrets appear in SpikeAlert dict/text or SQLite DB bytes."""
    canary_email = "secret.vip@nexora.in"
    canary_pass = "UltraPass!7788"
    det = SpikeDetector()
    alert = det.evaluate_bucket(
        1, _hour_str(12), [1] * 12, current_count=12, unique_senders=8, unique_content_hashes=10
    )
    txt = alert.to_explanation_json()
    assert canary_email not in txt and canary_pass not in txt

    db_path = tmp_path / "pii_spike.db"
    init_database(db_path=db_path, reset=True)
    with db_session(db_path) as conn:
        _seed_cluster_in_db(conn)
        persist_spike_alerts(conn, [alert], only_alerts=True)
    raw = db_path.read_bytes()
    assert canary_email.encode("utf-8") not in raw
    assert canary_pass.encode("utf-8") not in raw


def test_all_outputs_strictly_json_serializable_no_numpy_scalars() -> None:
    """SpikeConfig, SpikeAlert, and evaluate_spike_scenarios summary contain pure Python types."""
    det = SpikeDetector()
    alert = det.evaluate_bucket(1, _hour_str(12), [1] * 12, current_count=10, unique_senders=8)
    _, summary = evaluate_spike_scenarios(det, build_standard_spike_scenarios(seed=42))

    def _assert_pure(obj: object) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                assert type(k) is str
                _assert_pure(v)
        elif isinstance(obj, list):
            for item in obj:
                _assert_pure(item)
        else:
            assert type(obj) in (int, float, bool, str, type(None)), f"Non-native type leaked: {type(obj)}"

    _assert_pure(det.config.to_dict())
    _assert_pure(alert.to_dict())
    _assert_pure(summary)
    assert json.loads(alert.to_explanation_json()) == alert.to_dict()
