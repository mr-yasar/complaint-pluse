export type Department = 'IT_ACCESS' | 'NETWORK' | 'APPLICATION';
export type PriorityLevel = 'P1' | 'P2' | 'P3' | 'P4';
export type OfficerRole =
  | 'ROLE_IT_ACCESS'
  | 'ROLE_NETWORK'
  | 'ROLE_APPLICATION'
  | 'ROLE_TRIAGE_ADMIN';

export interface OfficerProfile {
  officer_id: string;
  db_officer_id: number;
  username: string;
  full_name: string;
  role: OfficerRole;
  department: Department | null;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in_seconds: number;
  officer: OfficerProfile;
}

export interface TicketSummary {
  complaint_id: number;
  masked_subject: string;
  predicted_dept: Department;
  final_dept: Department | null;
  routing_status: string;
  priority_level: PriorityLevel;
  priority_score: number;
  ticket_status: string;
  max_centroid_sim: number;
  created_at: string;
}

export interface TicketListResponse {
  items: TicketSummary[];
  page_size: number;
  has_more: boolean;
  next_cursor: string | null;
  total_count: number | null;
  pagination_mode: string;
  query_ms: number;
  department_scope: string;
}

export interface DraftDetail {
  draft_id: number;
  sop_id: number | null;
  draft_mode: string;
  draft_text: string;
  similarity_score: number;
  officer_approved: boolean;
  created_at: string;
}

export interface AuditEntry {
  log_id: number;
  action_type: string;
  old_value: string | null;
  new_value: string | null;
  reason: string;
  timestamp: string;
}

export interface TicketDetail {
  complaint_id: number;
  email_id: number;
  masked_subject: string;
  masked_body: string;
  predicted_dept: Department;
  final_dept: Department | null;
  routing_status: string;
  priority_level: PriorityLevel;
  priority_score: number;
  priority_breakdown: Record<string, unknown>;
  ticket_status: string;
  max_centroid_sim: number;
  created_at: string;
  updated_at: string;
  draft: DraftDetail | null;
  draft_etag?: string | null;
  audit_logs: AuditEntry[];
}

export interface QueueSummary {
  department_scope: string;
  total_complaints: number;
  by_routing_status: Record<string, number>;
  by_priority_level: Record<string, number>;
  pending_sop_drafts: number;
  active_spike_alerts: number;
}

export interface DraftDecisionRequest {
  action: 'APPROVE' | 'EDIT_AND_APPROVE' | 'REJECT';
  edited_subject?: string | null;
  edited_body?: string | null;
  reason: string;
  acknowledge_security_hold?: boolean;
  expected_status?: string | null;
}

export interface DraftDecisionResponse {
  draft_id: number;
  complaint_id: number;
  action: string;
  previous_status: string;
  new_status: string;
  officer_approved: boolean;
  security_hold_acknowledged: boolean;
  draft_text: string;
  etag: string;
  auto_send_attempted: boolean;
  request_id: string | null;
}

export interface TicketOverrideRequest {
  new_department?: Department | null;
  new_priority_level?: PriorityLevel | null;
  reason: string;
}

export interface TicketOverrideResponse {
  complaint_id: number;
  old_department: string;
  new_department: string;
  old_priority_level: string;
  new_priority_level: string;
  etag: string;
  request_id: string | null;
}

export interface TicketResolveRequest {
  resolution_note: string;
}

export interface TicketResolveResponse {
  complaint_id: number;
  previous_ticket_status: string;
  new_ticket_status: string;
  etag: string;
  request_id: string | null;
}

export interface SpikeAlert {
  alert_id: number;
  cluster_id: number;
  cluster_label: string;
  dominant_department: Department;
  window_start: string;
  window_end: string;
  unique_sender_count: number;
  raw_email_count: number;
  baseline_mean: number;
  baseline_std: number;
  z_score: number;
  status: string;
  created_at: string;
}

export interface SpikeListResponse {
  items: SpikeAlert[];
  count: number;
  department_scope: string;
}

export interface SpikeScanResponse {
  alerts_detected: number;
  alerts_persisted: number;
  active_spike_levels: Record<string, string>;
  alerts: Array<Record<string, unknown>>;
}

export interface ClusterSummary {
  cluster_id?: number;
  cluster_label: string;
  dominant_department: Department;
  summary_text: string;
  selected_sentences: string[];
  extractive_faithfulness: number;
  diagnostic_tokens_preserved?: string[];
  n_tickets_analyzed: number;
  n_input_emails?: number;
  latency_ms?: number;
}

export interface ActivityEvent {
  log_id: number;
  complaint_id: number;
  department: Department;
  action_type: string;
  old_value: string | null;
  new_value: string | null;
  reason: string;
  timestamp: string;
}

export interface ActivityFeedResponse {
  department_scope: string;
  items: ActivityEvent[];
  count: number;
}

export interface GovernancePosture {
  engine_status: string;
  offline_mode_enforced: boolean;
  bundle_fingerprint_sha256: string;
  registry_integrity_ok: boolean;
  registry_entry_count: number;
  db_status: string;
  db_integrity_ok: boolean;
  wal_size_bytes: number;
  latest_drift_status: string;
  latest_retrain_scope: string;
  active_spike_count: number;
  dlq_pending_count: number;
  dlq_permanent_failure_count: number;
  rbac_forbidden_events_24h: number;
  governance_mutation_in_progress: boolean;
  allow_live_retrain_promote: boolean;
  enable_demo_replay: boolean;
}

export interface DriftHistoryEntry {
  snapshot_id: number;
  model_version_id: number;
  window_end: string;
  sample_size: number;
  override_rate: number;
  mean_crs_confidence: number;
  novelty_rate: number;
  cluster_psi: number;
  drift_status: string;
  created_at: string;
}

export interface DriftHistoryResponse {
  baseline_sha256: string;
  model_version_tag: string;
  history: DriftHistoryEntry[];
}

export interface DriftReport {
  overall_status: string;
  retrain_scope: string;
  cluster_psi: number;
  dept_jsd: number;
  novelty_stats?: { novelty_rate?: number };
  override_stats?: { override_rate?: number };
  atc_stats?: { atc_acc_drop?: number | null };
  outage_disambiguation_applied: boolean;
  signal_statuses?: Record<string, string>;
  triggered_reasons?: string[];
  recommended_action?: string;
  snapshot_id?: number | null;
  request_id?: string | null;
}

export interface RegistryBundleEntry {
  bundle_id: string;
  bundle_name: string;
  parent_bundle_id: string | null;
  status: string;
  promoted_by: string;
  reason: string;
  created_utc: string;
  entry_sha256: string;
}

export interface RegistrySnapshot {
  integrity: {
    integrity_ok: boolean;
    entry_count: number;
    snapshots_checked: number;
    errors: string[];
  };
  live_bundle_fingerprint_sha256: string;
  bundles: Record<string, RegistryBundleEntry[]>;
}

export interface RetrainResponse {
  status: string;
  drift_status?: string;
  retrain_scope?: string;
  promoted: boolean;
  rejection_reasons?: string[];
  harvest?: Record<string, unknown>;
  request_id?: string | null;
}

export interface RollbackResponse {
  bundle_name: string;
  rolled_back_bundle_id: string;
  restored_bundle_id: string;
  db_backup_path: string | null;
  engine_reload_count: number;
  engine_ready_post_rollback: boolean;
  registry_integrity_ok: boolean;
  request_id?: string | null;
}

export interface DeadLetterItem {
  dlq_id: number;
  ticket_ref: string;
  content_sha256: string | null;
  masked_subject: string;
  masked_body: string;
  error_stage: string;
  error_code: string;
  error_detail_scrubbed: string;
  retry_count: number;
  max_retries: number;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface DeadLetterListResponse {
  items: DeadLetterItem[];
  count: number;
  status: string;
}

export interface DeadLetterReplayResponse {
  inspected: number;
  replayed_count: number;
  pending_retry_count: number;
  permanent_failure_count: number;
  request_id?: string | null;
}

export interface RecentLogRecord {
  utc_ts: string;
  level: string;
  component: string;
  event: string;
  request_id: string | null;
  message: string;
  fields: Record<string, unknown>;
}

export interface RecentLogsResponse {
  items: RecentLogRecord[];
  count: number;
}

export interface AuditLogItem {
  sec_log_id: number;
  officer_id: string | null;
  complaint_id: number | null;
  action_type: string;
  old_value: string | null;
  new_value: string | null;
  reason: string;
  request_id: string | null;
  timestamp: string;
}

export interface AuditLogResponse {
  items: AuditLogItem[];
  has_more: boolean;
  next_cursor: string | null;
  limit: number;
}

export interface DemoScenario {
  scenario: 'vpn_outage_cascade' | 'mixed_enterprise_wave' | 'adversarial_security_and_pii_wave';
  title: string;
  description: string;
  default_burst_size: number;
}

export interface DemoReplayResponse {
  demo_run_id: string;
  scenario: string;
  ingested_count: number;
  it_count: number;
  non_it_count: number;
  total_pii_spans_masked: number;
  spike_scan: {
    alerts_detected: number;
    alerts_persisted: number;
    active_spike_levels: Record<string, string>;
  } | null;
  escalated_ticket: {
    complaint_id: number | null;
    priority_level: string | null;
    draft_outcome: string | null;
    outage_override_applied?: boolean;
    security_hold_applied?: boolean;
  } | null;
  cluster_summary: {
    cluster_id: number;
    extractive_faithfulness: number;
    n_emails_input: number;
    summary_excerpt: string;
  } | null;
  drift_verdict: {
    overall_status: string;
    retrain_scope: string;
    outage_disambiguation_applied: boolean;
  } | null;
  total_wall_ms: number;
  request_id?: string | null;
}

export interface IntakeEmailRequest {
  sender?: string | null;
  subject: string;
  body: string;
  ticket_ref?: string | null;
  active_spike_level?: string;
}

export interface IntakeEmailResponse {
  ticket_ref: string;
  email_id: number;
  complaint_id: number | null;
  content_sha256: string;
  deduplicated: boolean;
  is_it: boolean;
  gatekeeper_prob_it: number;
  department: Department | null;
  routing_status: string;
  priority_level: PriorityLevel | null;
  priority_score: number | null;
  sla_target_minutes: number | null;
  is_novel: boolean | null;
  draft_outcome: string | null;
  grounded_sop_id: string | null;
  db_approval_status: string | null;
  pii_redaction_count: number;
  degraded: boolean;
  degraded_stages: string[];
  request_id: string | null;
}

export interface ReadyStatus {
  status: string;
  is_draining: boolean;
  engine_status: string;
  offline_mode_enforced: boolean;
  artifact_count: number;
  db_journal_mode: string;
  db_integrity_ok: boolean;
  admission: Record<string, number>;
  request_id: string | null;
}

export interface ApiErrorPayload {
  error_code: string;
  message: string;
  request_id: string | null;
}
