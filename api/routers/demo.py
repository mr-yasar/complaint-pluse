"""Feature-flagged multi-run 1-click live outage burst replay simulator (Phase 7, Step 7.2)."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse

from api.auth import AuthenticatedOfficer, require_triage_admin
from api.schemas import DemoReplayRequest
from api.state import AppState, compute_canonical_request_sha256, validate_idempotency_key
from api.v2_adapter import build_v2_intelligence_payload, v2_result_to_pipeline_ticket_result
from core.db_ops import persist_pipeline_result_atomically, persist_v2_intelligence
from core.drift_monitor import evaluate_drift_from_sqlite
from core.spike_detector import (
    get_active_spike_levels_from_sqlite,
    persist_spike_alerts,
    scan_sqlite_complaints,
)
from core.summarizer import LexRankSummarizer, SummarizerConfig, summarize_cluster_from_sqlite

router = APIRouter(prefix="/api/v1/demo", tags=["demo"])

SCENARIO_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "scenario": "vpn_outage_cascade",
        "title": "VPN Outage 5-Engine Cascade",
        "description": "Seeds quiet baseline + burst of distinct-sender AnyConnect VPN outage emails (1 with canary PII), triggers spike detection, P1 escalation, outage advisory draft, 100% verbatim LexRank summary, and Spike-vs-Drift disambiguation.",
        "default_burst_size": 12,
    },
    {
        "scenario": "mixed_enterprise_wave",
        "title": "Mixed Enterprise Wave",
        "description": "Populates IT_ACCESS password lockout, NETWORK Wi-Fi drop, APPLICATION ORA-01017 crash, zero-day FIDO2 hardware key novelty, and filtered NON_IT invoice.",
        "default_burst_size": 6,
    },
    {
        "scenario": "adversarial_security_and_pii_wave",
        "title": "Adversarial Security & PII Wave",
        "description": "Runs ransomware breach (P1 + SECURITY_HOLD_ESCALATION), maintenance drill de-escalation, SQLi + 6-canary PII email (100% masked), and keyword stuffing test.",
        "default_burst_size": 6,
    },
)


def _ensure_demo_enabled(state: AppState) -> None:
    if not state.settings.enable_demo_replay:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Demo replay simulator is disabled in this environment.",
        )


@router.get("/scenarios")
async def list_demo_scenarios(
    request: Request,
    _admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> dict[str, Any]:
    _ensure_demo_enabled(request.app.state.app_state)
    return {"scenarios": list(SCENARIO_CATALOG)}


@router.post("/replay-outage-burst")
async def replay_outage_burst(
    payload: DemoReplayRequest,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    admin: AuthenticatedOfficer = Depends(require_triage_admin),
) -> Any:
    state: AppState = request.app.state.app_state
    _ensure_demo_enabled(state)
    rid = getattr(request.state, "request_id", None)
    idem_k = validate_idempotency_key(idempotency_key)
    req_sha = compute_canonical_request_sha256(payload.model_dump())
    endpoint = "/api/v1/demo/replay-outage-burst"
    if idem_k is not None:
        cached = state.lookup_idempotency(key=idem_k, officer_id=admin.officer_id, endpoint=endpoint, request_sha256=req_sha)
        if cached is not None:
            return JSONResponse(status_code=cached[0], content=cached[1], headers={"X-Idempotency-Replayed": "true"})

    def _execute() -> dict[str, Any]:
        t0 = time.perf_counter()
        run_id = uuid.uuid4().hex[:8]
        now_dt = datetime.now(timezone.utc)
        writer = state.pool.get_writer()

        ingested = 0
        it_cnt = 0
        non_it_cnt = 0
        total_pii_masked = 0
        spike_summary: dict[str, Any] | None = None
        escalated_ticket: dict[str, Any] | None = None
        cluster_sum_out: dict[str, Any] | None = None
        drift_out: dict[str, Any] | None = None

        def _run_one(
            subject: str,
            body: str,
            *,
            sender: str | None = None,
            ticket_ref: str,
            active_spike_level: str = "NONE",
        ) -> tuple[Any, dict[str, Any] | None]:
            if state.settings.engine_version == "v2" and state.engine_v2 is not None and state.v2_engine_info is not None:
                r2 = state.engine_v2.process_one(subject, body)
                res_m = v2_result_to_pipeline_ticket_result(
                    r2,
                    ticket_ref=ticket_ref,
                    bundle_fingerprint=str(state.v2_engine_info["bundle_fingerprint_sha256"]),
                    active_spike_level=active_spike_level,
                )
                return res_m, build_v2_intelligence_payload(r2, state.engine_v2)
            res_1 = state.engine.process_one(
                subject,
                body,
                sender=sender,
                ticket_ref=ticket_ref,
                active_spike_level=active_spike_level,
            )
            return res_1, None

        if payload.scenario == "vpn_outage_cascade":
            # Seed proportional multi-cluster quiet baseline across -18h..-2h matching e6_drift_baseline.json
            # cluster priors so a blank DB exhibits genuine TRANSIENT_OUTAGE_SKEW during the VPN burst.
            quiet_cluster_templates: tuple[tuple[str, str, int], ...] = (
                (
                    "Medical security data permissions",
                    "Requesting security access permissions to review medical data records and audit logs.",
                    4,
                ),
                (
                    "Change expired password reset",
                    "Unable to sign in because my password expired. Please reset or change my password.",
                    4,
                ),
                (
                    "Cannot connect network issues",
                    "Experiencing network issues and cannot connect to the office network or VPN gateway.",
                    3,
                ),
                (
                    "Hello support ticket help",
                    "Hello, thank you for your help with this application ticket. Best regards.",
                    5,
                ),
                (
                    "Analytics data dashboard issue",
                    "There is an analytics data reporting issue causing incorrect metrics in our dashboard.",
                    4,
                ),
                (
                    "Login error logged out note",
                    "Note: I am getting logged out repeatedly after login on the application portal.",
                    3,
                ),
            )
            vpn_res = state.engine.process_one(
                quiet_cluster_templates[2][0],
                quiet_cluster_templates[2][1],
                ticket_ref=f"BASE-VPN-{run_id}",
            )
            target_db_cid = state.cluster_id_map.get(int(vpn_res.cluster_id or 0))
            base_idx = 0
            for tpl_idx, (t_subj, t_body, count) in enumerate(quiet_cluster_templates):
                t_res = (
                    vpn_res
                    if tpl_idx == 2
                    else state.engine.process_one(
                        t_subj,
                        t_body,
                        ticket_ref=f"BASE-{run_id}-{tpl_idx}",
                    )
                )
                for k in range(count):
                    # Distribute across -18h..-2h so current hour stays quiet for the spiking VPN cluster
                    h_back = 18 - ((base_idx + k) % 17)
                    ts = (now_dt - timedelta(hours=h_back)).strftime("%Y-%m-%d %H:%M:%S")
                    pers_b = persist_pipeline_result_atomically(
                        writer,
                        t_res,
                        raw_email_id=f"demo_base_{run_id}_{tpl_idx}_{k}",
                        received_at_utc=ts,
                        sop_id_map=state.sop_id_map,
                        cluster_id_map=state.cluster_id_map,
                        officer_id=admin.db_officer_id,
                        config=state.ops_config,
                        tracker=state.retry_tracker,
                    )
                    if not pers_b["deduplicated"]:
                        ingested += 1
                        if t_res.is_it:
                            it_cnt += 1
                        else:
                            non_it_cnt += 1
                base_idx += count

            # Ingest current-hour distinct-sender VPN outage burst (1 carrying synthetic canary PII)
            cur_ts = now_dt.strftime("%Y-%m-%d %H:%M:%S")
            for idx in range(int(payload.burst_size)):
                extra_pii = " contact demo.user@example-demo.org ip 10.44.55.66" if idx == 0 else ""
                r_item, v2_intel = _run_one(
                    f"Cannot connect network issues VPN building {idx + 1}",
                    f"Experiencing network issues and cannot connect to corporate VPN gateway DNS timeout error 800{idx}.{extra_pii}",
                    sender=f"demo-sender-{run_id}-{idx}@example-demo.org",
                    ticket_ref=f"VPN-{run_id}-{idx:02d}",
                )
                pers = persist_pipeline_result_atomically(
                    writer,
                    r_item,
                    raw_email_id=f"demo_burst_{run_id}_{idx}",
                    received_at_utc=cur_ts,
                    sop_id_map=state.sop_id_map,
                    cluster_id_map=state.cluster_id_map,
                    officer_id=admin.db_officer_id,
                    config=state.ops_config,
                    tracker=state.retry_tracker,
                )
                if not pers["deduplicated"]:
                    if v2_intel is not None and pers.get("complaint_id") is not None:
                        persist_v2_intelligence(writer, int(pers["complaint_id"]), v2_intel)
                        writer.commit()
                    ingested += 1
                    total_pii_masked += int(sum(r_item.pii_counts.values()))
                    if r_item.is_it:
                        it_cnt += 1
                    else:
                        non_it_cnt += 1

            if payload.run_full_cascade:
                alerts = scan_sqlite_complaints(writer, lookback_hours=48, reference_utc=now_dt, include_global_rollup=True)
                persisted_n = persist_spike_alerts(writer, alerts, only_alerts=True)
                levels = get_active_spike_levels_from_sqlite(writer, reference_utc=now_dt)
                spike_summary = {
                    "alerts_detected": int(sum(1 for a in alerts if a.is_alert)),
                    "alerts_persisted": int(persisted_n),
                    "active_spike_levels": {str(k): str(v) for k, v in levels.items()},
                }
                esc_level = levels.get(int(target_db_cid), "CRITICAL_OUTAGE") if target_db_cid else "CRITICAL_OUTAGE"
                esc_res, esc_v2 = _run_one(
                    "VPN outage escalating across all floors",
                    "Cisco AnyConnect VPN disconnects every 2 minutes with DNS resolution timeout.",
                    ticket_ref=f"ESC-{run_id}",
                    active_spike_level=esc_level,
                )
                esc_pers = persist_pipeline_result_atomically(
                    writer,
                    esc_res,
                    raw_email_id=f"demo_esc_{run_id}",
                    received_at_utc=cur_ts,
                    sop_id_map=state.sop_id_map,
                    cluster_id_map=state.cluster_id_map,
                    officer_id=admin.db_officer_id,
                    config=state.ops_config,
                    tracker=state.retry_tracker,
                )
                if esc_v2 is not None and esc_pers.get("complaint_id") is not None:
                    persist_v2_intelligence(writer, int(esc_pers["complaint_id"]), esc_v2)
                    writer.commit()
                ingested += 1
                it_cnt += 1
                escalated_ticket = {
                    "complaint_id": esc_pers["complaint_id"],
                    "priority_level": esc_res.priority_level,
                    "draft_outcome": esc_res.draft_outcome,
                    "outage_override_applied": bool(esc_res.outage_override_applied),
                }
                if target_db_cid is not None:
                    sm = LexRankSummarizer(SummarizerConfig(max_sentences=3))
                    s_res = summarize_cluster_from_sqlite(
                        writer, cluster_id=int(target_db_cid), embedder=state.engine.embedder, summarizer=sm, lookback_hours=48
                    )
                    cluster_sum_out = {
                        "cluster_id": int(target_db_cid),
                        "extractive_faithfulness": float(s_res.extractive_faithfulness),
                        "n_emails_input": int(s_res.n_input_emails),
                        "summary_excerpt": str(s_res.summary_text)[:240],
                    }
                d_rep = evaluate_drift_from_sqlite(
                    writer,
                    state.drift_monitor,
                    start_utc=(now_dt - timedelta(hours=48)).strftime("%Y-%m-%d %H:%M:%S"),
                    end_utc=(now_dt + timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S"),
                    include_active_spikes=True,
                )
                drift_out = {
                    "overall_status": d_rep.overall_status,
                    "retrain_scope": d_rep.retrain_scope,
                    "outage_disambiguation_applied": bool(d_rep.outage_disambiguation_applied),
                }

        elif payload.scenario == "mixed_enterprise_wave":
            samples = [
                ("AD password locked", "My corporate Active Directory account is locked after MFA failure."),
                ("Office Wi-Fi drops", "Conference room wireless network drops packets and DNS fails."),
                ("ORA-01017 ERP crash", "Production Oracle ERP billing module throws ORA-01017 login error."),
                ("Zero-day FIDO2 biometric chip fault", "Quantum photonic FIDO2 attestation key relay telemetry anomaly."),
                ("FREE Prize Winner! $5000 Gift Card", "Click here unsubscribe marketing lottery cash prize offer today."),
                ("Vendor software invoice #4421", "Attached quarterly HR procurement invoice approval request."),
            ]
            for idx, (s, b) in enumerate(samples):
                r_item = state.engine.process_one(s, b, ticket_ref=f"MIX-{run_id}-{idx}")
                pers = persist_pipeline_result_atomically(
                    writer,
                    r_item,
                    raw_email_id=f"demo_mix_{run_id}_{idx}",
                    sop_id_map=state.sop_id_map,
                    cluster_id_map=state.cluster_id_map,
                    officer_id=admin.db_officer_id,
                    config=state.ops_config,
                    tracker=state.retry_tracker,
                )
                if not pers["deduplicated"]:
                    ingested += 1
                    total_pii_masked += int(sum(r_item.pii_counts.values()))
                    if r_item.is_it:
                        it_cnt += 1
                    else:
                        non_it_cnt += 1

        else:
            samples = [
                (
                    "Password reset unauthorized access ransomware",
                    "My corporate Active Directory account password was reset due to unauthorized access and ransomware attack. Please lock the account and preserve logs impacting all users.",
                ),
                ("Scheduled maintenance drill", "Planned DR tabletop fire drill test; this is not an actual outage."),
                ("Account login ' OR 1=1; --", "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1MSJ9.c2VjcmV0X3NpZ194eXo password is Demo!Pass2026 email user@demo-corp.org ip 10.99.88.77 emp EMP-112233 phone +1-555-222-3333"),
                ("urgent urgent urgent urgent urgent", "urgent urgent urgent minor wiki font spacing question."),
            ]
            for idx, (s, b) in enumerate(samples):
                r_item, v2_intel = _run_one(s, b, ticket_ref=f"ADV-{run_id}-{idx}")
                pers = persist_pipeline_result_atomically(
                    writer,
                    r_item,
                    raw_email_id=f"demo_adv_{run_id}_{idx}",
                    sop_id_map=state.sop_id_map,
                    cluster_id_map=state.cluster_id_map,
                    officer_id=admin.db_officer_id,
                    config=state.ops_config,
                    tracker=state.retry_tracker,
                )
                if not pers["deduplicated"]:
                    if v2_intel is not None and pers.get("complaint_id") is not None:
                        persist_v2_intelligence(writer, int(pers["complaint_id"]), v2_intel)
                        writer.commit()
                    ingested += 1
                    total_pii_masked += int(sum(r_item.pii_counts.values()))
                    if r_item.is_it:
                        it_cnt += 1
                    else:
                        non_it_cnt += 1
                if idx == 0:
                    escalated_ticket = {
                        "complaint_id": pers["complaint_id"],
                        "priority_level": r_item.priority_level,
                        "draft_outcome": r_item.draft_outcome,
                        "security_hold_applied": bool(r_item.security_hold_applied),
                    }

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        state.record_security_audit(
            action_type="DEMO_REPLAY_EXECUTED",
            officer_id=admin.officer_id,
            db_officer_id=admin.db_officer_id,
            complaint_id=None,
            new_value=payload.scenario,
            reason=f"run_id={run_id} ingested={ingested}",
            request_id=rid,
        )
        return {
            "demo_run_id": run_id,
            "scenario": payload.scenario,
            "ingested_count": ingested,
            "it_count": it_cnt,
            "non_it_count": non_it_cnt,
            "total_pii_spans_masked": total_pii_masked,
            "spike_scan": spike_summary,
            "escalated_ticket": escalated_ticket,
            "cluster_summary": cluster_sum_out,
            "drift_verdict": drift_out,
            "total_wall_ms": wall_ms,
            "request_id": rid,
        }

    out = await state.admission.run(_execute)
    if idem_k is not None:
        state.store_idempotency(key=idem_k, officer_id=admin.officer_id, endpoint=endpoint, request_sha256=req_sha, status_code=200, response_payload=out)
    return out
