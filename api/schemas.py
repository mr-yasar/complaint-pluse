"""Strict Pydantic v2 request/response schemas (extra='forbid' on all inputs, zero raw PII outputs)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictBool


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=256)


class EmailIntakeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sender: str | None = Field(default=None, max_length=320)
    subject: str | None = Field(default="", max_length=1024)
    body: str | None = Field(default="", max_length=50_000)
    ticket_ref: str | None = Field(default=None, max_length=64)
    active_spike_level: str = Field(default="NONE", max_length=32)
    attachment_name: str | None = Field(default=None, max_length=256)
    attachment_notes: str | None = Field(default=None, max_length=2000)
    attachment_content_b64: str | None = Field(default=None, max_length=2_000_000)
    rfc_message_id: str | None = Field(default=None, max_length=256)
    tenant_id: str = Field(default="default", max_length=64)


class StageTimingsMs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pii_ms: float
    embed_ms: float
    route_ms: float
    cluster_ms: float
    sop_ms: float
    total_ms: float


class LiveIntakeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    complaint_id: int
    department: str
    routed_to: str
    department_label: str
    priority: str
    priority_level: str
    routing_confidence: float
    routing_mode: str
    routing_status: str
    cluster_id: int | str | None
    cluster_label: str
    sop_grounded: bool
    sop_id: str | None
    sop_citations: list[str]
    pii_spans_masked: int
    pii_redaction_count: int
    sender_masked: str
    attachment_name: str | None = None
    attachment_notes: str | None = None
    status: str
    received_at: str
    timings_ms: StageTimingsMs
    injection_flagged: bool = False
    quarantine_category: str = ""
    quarantine_reason: str = ""
    in_domain_prob: float = 1.0
    zone: str = ""
    normalizer_corrections: list[dict[str, Any]] = Field(default_factory=list)
    normalizations: list[dict[str, Any]] = Field(default_factory=list)
    normalization_latency_ms: float = 0.0
    winning_clause: str | None = None
    feedback_memory_match: bool = False
    feedback_memory_sim: float | None = None
    feedback_memory_dept: str | None = None
    ticket_ref: str | None = None
    email_id: int | None = None
    is_it: bool = True
    deduplicated: bool = False
    grounded_sop_id: str | None = None
    draft_outcome: str | None = None
    request_id: str | None = None
    is_split: bool = False
    duplicate: bool = False
    split_group_id: str | None = None
    child_ticket_ids: list[str] = Field(default_factory=list)
    child_complaint_ids: list[int] = Field(default_factory=list)
    split_telemetry: dict[str, Any] | None = None


class BatchIntakeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[EmailIntakeRequest] = Field(..., min_length=1, max_length=64)


class OfficerProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    officer_id: str
    db_officer_id: int
    username: str
    full_name: str
    role: str
    department: str | None


class TokenResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    access_token: str
    token_type: str = "bearer"
    expires_in_seconds: int
    officer: OfficerProfile


class IntakeEmailResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_ref: str
    email_id: int
    complaint_id: int | None
    content_sha256: str
    deduplicated: bool
    is_it: bool
    gatekeeper_prob_it: float
    department: str | None
    routing_status: str
    priority_level: str | None
    priority_score: float | None
    sla_target_minutes: int | None
    is_novel: bool | None
    draft_outcome: str | None
    grounded_sop_id: str | None
    db_approval_status: str | None
    pii_redaction_count: int
    degraded: bool
    degraded_stages: list[str]
    request_id: str | None


class BatchIntakeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_items: int
    committed_count: int
    deduplicated_count: int
    quarantined_count: int
    used_fallback: bool
    items: list[IntakeEmailResponse]
    request_id: str | None


class TicketSummaryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    complaint_id: int
    masked_subject: str
    predicted_dept: str
    final_dept: str | None
    routing_status: str
    priority_level: str
    priority_score: float
    ticket_status: str
    max_centroid_sim: float
    created_at: str


class TicketListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[TicketSummaryResponse]
    page_size: int
    has_more: bool
    next_cursor: str | None
    total_count: int | None
    pagination_mode: str
    query_ms: float
    department_scope: str


class DraftDetailResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    draft_id: int
    sop_id: int | None
    draft_mode: str
    draft_text: str
    similarity_score: float
    officer_approved: bool
    created_at: str


class AuditEntryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    log_id: int
    action_type: str
    old_value: str | None
    new_value: str | None
    reason: str
    timestamp: str


class V2IntelligenceOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine_version: str
    gate_decision: str
    p_it: float
    routing_status: str
    active_weights: dict[str, float] | None = None
    p_scores: dict[str, float] | None = None
    s_scores: dict[str, float] | None = None
    r_scores: dict[str, float] | None = None
    crs_scores: dict[str, float] | None = None
    matched_subcluster_id: str | None = None
    matched_subcluster_keywords: list[str] = Field(default_factory=list)
    nearest_centroid_cos: float | None = None
    ood_score: float | None = None
    novelty_flag: bool = False
    itil_impact: float | None = None
    itil_urgency: float | None = None
    hard_floor_applied: bool = False
    sop_id: str | None = None
    sop_version: str | None = None
    sop_decision: str | None = None
    sla_target_minutes: int | None = None
    sop_preconditions: list[str] = Field(default_factory=list)
    sop_verification_steps: list[str] = Field(default_factory=list)
    sop_rollback_steps: list[str] = Field(default_factory=list)
    sop_citations: list[str] = Field(default_factory=list)
    sop_grounding_verified: bool = False


class TicketDetailResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    complaint_id: int
    email_id: int
    masked_subject: str
    masked_body: str
    predicted_dept: str
    final_dept: str | None
    routing_status: str
    priority_level: str
    priority_score: float
    priority_breakdown: dict[str, Any]
    ticket_status: str
    max_centroid_sim: float
    created_at: str
    updated_at: str
    draft: DraftDetailResponse | None
    draft_etag: str | None = None
    audit_logs: list[AuditEntryResponse]
    v2_intelligence: V2IntelligenceOut | None = None


class QueueSummaryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    department_scope: str
    total_complaints: int
    by_routing_status: dict[str, int]
    by_priority_level: dict[str, int]
    pending_sop_drafts: int
    active_spike_alerts: int


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    service: str = "complaint-pulse"
    engine: str = "v3-6dept"
    db: str = "healthy"
    session_ttl_minutes: int = 240
    api_version: str
    uptime_seconds: float
    is_draining: bool
    request_id: str | None
    engine_version: str = "v1"
    embedding_backend: str = "onnx"


class ReadinessResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    is_draining: bool
    engine_status: str
    offline_mode_enforced: bool
    artifact_count: int
    db_journal_mode: str
    db_integrity_ok: bool
    admission: dict[str, int]
    request_id: str | None
    engine_version: str = "v1"
    embedding_backend: str = "onnx"


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error_code: str
    message: str
    request_id: str | None


# --- Step 7.2 Schemas (HITL Ops, Overrides, Spikes, Summaries, Governance, DLQ, Audit & Demo) ---

from typing import Literal  # noqa: E402


class DraftDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["APPROVE", "EDIT_AND_APPROVE", "REJECT"]
    edited_subject: str | None = Field(default=None, max_length=250)
    edited_body: str | None = Field(default=None, max_length=8000)
    reason: str = Field(..., min_length=3, max_length=500)
    acknowledge_security_hold: StrictBool = False
    expected_status: str | None = Field(default=None, max_length=40)


class DraftDecisionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    draft_id: int
    complaint_id: int
    action: str
    previous_status: str
    new_status: str
    officer_approved: bool
    security_hold_acknowledged: bool
    draft_text: str
    etag: str
    auto_send_attempted: bool = False
    request_id: str | None


class TicketOverrideRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_department: Literal["IT_ACCESS", "NETWORK", "APPLICATION", "SECURITY", "PAYMENT", "NON_IT"] | None = None
    new_priority_level: Literal["P1", "P2", "P3", "P4"] | None = None
    reason: str = Field(..., min_length=5, max_length=500)


class TicketOverrideResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    complaint_id: int
    old_department: str
    new_department: str
    old_priority_level: str
    new_priority_level: str
    etag: str
    request_id: str | None


class TicketResolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resolution_note: str = Field(..., min_length=3, max_length=500)


class TicketResolveResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    complaint_id: int
    previous_ticket_status: str
    new_ticket_status: str
    etag: str
    request_id: str | None


class SpikeAckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note: str = Field(..., min_length=3, max_length=500)
    mark_resolved: StrictBool = False


class DriftEvaluateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lookback_hours: int = Field(default=48, ge=1, le=720)
    persist: StrictBool = True
    include_active_spikes: StrictBool = True


class RetrainTriggerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_component: Literal["department_classifier", "priority_scorer"] = "department_classifier"
    dry_run: StrictBool = True
    force_ignore_drift_scope: StrictBool = False


class RegistryRollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_bundle_id: str | None = Field(default=None, max_length=128)
    reason: str = Field(..., min_length=5, max_length=300)
    confirm_rollback: StrictBool = False


class DLQResolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_status: Literal["REPLAYED", "DISCARDED", "PERMANENT_FAILURE"]
    reason: str = Field(default="manual_resolution", min_length=3, max_length=300)


class DLQReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=25, ge=1, le=100)


class DemoReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario: Literal[
        "vpn_outage_cascade",
        "mixed_enterprise_wave",
        "adversarial_security_and_pii_wave",
    ] = "vpn_outage_cascade"
    burst_size: int = Field(default=12, ge=6, le=24)
    run_full_cascade: StrictBool = True
