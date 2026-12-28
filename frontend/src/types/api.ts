export type Department =
  | 'IT_ACCESS'
  | 'NETWORK'
  | 'APPLICATION'
  | 'SECURITY'
  | 'PAYMENT'
  | 'NON_IT';
export type PriorityLevel = 'P1' | 'P2' | 'P3' | 'P4';
export type OfficerRole =
  | 'ROLE_IT_ACCESS'
  | 'ROLE_NETWORK'
  | 'ROLE_APPLICATION'
  | 'ROLE_SECURITY'
  | 'ROLE_PAYMENT'
  | 'ROLE_NON_IT'
  | 'ROLE_TRIAGE_ADMIN';

export const ENTERPRISE_DEPARTMENTS: Department[] = [
  'IT_ACCESS',
  'NETWORK',
  'APPLICATION',
  'SECURITY',
  'PAYMENT',
  'NON_IT',
];

export const DEPT_LABELS: Record<string, string> = {
  IT_ACCESS: 'IT Access & Identity',
  NETWORK: 'Network & Connectivity',
  APPLICATION: 'Application & Software',
  SECURITY: 'Security & InfoSec',
  PAYMENT: 'Payment & Billing',
  NON_IT: 'Non-IT (HR & Facilities)',
  UNASSIGNED: 'Needs Review (Out-of-Domain)',
};

export const DEPT_SHORT: Record<string, string> = {
  IT_ACCESS: 'IT Access',
  NETWORK: 'Network',
  APPLICATION: 'Application',
  SECURITY: 'Security',
  PAYMENT: 'Payment',
  NON_IT: 'Non-IT',
  UNASSIGNED: 'Out-of-Domain',
};

export const DEPT_BADGE_CLASSES: Record<string, string> = {
  IT_ACCESS: 'bg-[#F9FAFB] text-[#111827] border-[#E5E7EB]',
  NETWORK: 'bg-[#F9FAFB] text-[#111827] border-[#E5E7EB]',
  APPLICATION: 'bg-[#F9FAFB] text-[#111827] border-[#E5E7EB]',
  SECURITY: 'bg-[#F9FAFB] text-[#111827] border-[#E5E7EB]',
  PAYMENT: 'bg-[#F9FAFB] text-[#111827] border-[#E5E7EB]',
  NON_IT: 'bg-[#F9FAFB] text-[#111827] border-[#E5E7EB]',
  UNASSIGNED: 'bg-[#FFFBEB] text-[#92400E] border-[#FDE68A]',
};

export const DEPT_DOT_COLORS: Record<string, string> = {
  IT_ACCESS: '#1E3A8A',
  NETWORK: '#475569',
  APPLICATION: '#4338CA',
  SECURITY: '#DC2626',
  PAYMENT: '#059669',
  NON_IT: '#6B7280',
  UNASSIGNED: '#D97706',
};

export const PRIORITY_BADGE_CLASSES: Record<string, string> = {
  P1: 'bg-[#FEE2E2] text-[#B91C1C] border-[#FECACA]',
  P2: 'bg-[#FFEDD5] text-[#C2410C] border-[#FED7AA]',
  P3: 'bg-[#F3F4F6] text-[#4B5563] border-[#E5E7EB]',
  P4: 'bg-[#F3F4F6] text-[#4B5563] border-[#E5E7EB]',
};

export const PRIORITY_LABELS: Record<string, string> = {
  P1: 'P1 Critical',
  P2: 'P2 High',
  P3: 'P3 Medium',
  P4: 'P4 Low',
};

export const ROLE_DISPLAY_NAMES: Record<string, string> = {
  ROLE_TRIAGE_ADMIN: 'System Admin',
  ROLE_IT_ACCESS: 'IT Access Officer',
  ROLE_NETWORK: 'Network Officer',
  ROLE_APPLICATION: 'Application Officer',
  ROLE_SECURITY: 'Security Officer',
  ROLE_PAYMENT: 'Payment Officer',
  ROLE_NON_IT: 'Non-IT Officer',
};

export interface TokenNormalization {
  raw: string;
  fixed: string;
  layer: 'elongation' | 'shorthand' | 'compound' | 'skeleton' | 'qwerty' | 'phonetic' | 'context' | string;
  confidence: number;
  from?: string;
  to?: string;
  rule?: string;
}

export interface EnterpriseTicket {
  complaint_id: number;
  ticket_code: string;
  sender_masked: string;
  sender_original: string | null;
  sender_display_unmasked?: string | null;
  masked_subject: string;
  department: Department;
  department_label: string;
  department_short: string;
  predicted_dept: Department;
  final_dept: Department;
  routing_status: string;
  routing_confidence: number;
  routing_mode: 'Auto' | 'Review' | 'Override' | string;
  priority_level: PriorityLevel;
  priority_score: number;
  cluster_key: string;
  cluster_label: string;
  cluster_size: number;
  ticket_status: string;
  security_hold: boolean;
  max_centroid_sim: number;
  received_at: string;
  updated_at: string;
  created_at: string;
  latency_ms: number;
  source_channel: string;
  attachment_name?: string | null;
  attachment_notes?: string | null;
  approved_by?: string | null;
  approved_at?: string | null;
  resolved_by?: string | null;
  resolved_at?: string | null;
  resolution_note?: string | null;
  escalated_by?: string | null;
  escalation_note?: string | null;
  suggested_department?: string | null;
  delivery_status?: string | null;
  quarantine_category?: string;
  quarantine_reason?: string;
  in_domain_prob?: number;
  ood_signals?: Record<string, unknown>;
  normalizations?: TokenNormalization[];
  normalization_latency_ms?: number;
  sla_target_minutes?: number;
  sla_due_at?: string;
  sla_state?: 'HEALTHY' | 'AT_RISK' | 'BREACHED' | 'MET' | 'HELD' | string;
  split_group_id?: string | null;
  clause_index?: number | null;
  clause_total?: number | null;
  split_group?: TicketSplitGroupContext | null;
  linked_siblings?: SplitSiblingSummary[];
  xai_conformal?: XaiConformalPayload | null;
}

export interface InternalSopRunbook {
  sop_id: string | null;
  sop_version?: string | null;
  title?: string;
  sla_minutes?: number;
  security_hold?: boolean;
  citations: string[];
  preconditions: string[];
  verification: string[];
  rollback: string[];
}

export interface EmployeeGuidance {
  what_we_are_doing: string;
  employee_next_steps: string[];
  expected_sla_text: string;
  department_friendly_name: string;
  support_ref_code: string;
  sla_minutes: number;
}

export interface SopPlaybook {
  sop_id: string;
  version: string;
  department: Department;
  title: string;
  sla_minutes: number;
  security_hold?: boolean;
  keywords: string[];
  steps: Array<[string, string]>;
  preconditions: string[];
  verification: string[];
  rollback: string[];
}

export interface SopCatalogResponse {
  source: string;
  count: number;
  sops: SopPlaybook[];
}

export interface OutboundDlqItem {
  id: number;
  ticket_id: string;
  delivery_id: string;
  event_kind: string;
  target_url: string;
  attempts: number;
  last_error: string;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface OutboundDlqResponse {
  pending_count: number;
  delivered_count: number;
  perm_failed_count: number;
  items: OutboundDlqItem[];
}

export interface FeedbackMemoryItem {
  id: string;
  entry_id?: string;
  preview: string;
  target_department: Department;
  override_dept?: Department;
  previous_dept?: string;
  approved_by: string;
  actor?: string;
  source_ticket_id: string;
  active?: boolean;
  revoked_by?: string | null;
  revoked_at?: string | null;
  created_at: string;
  updated_at: string;
}

export interface FeedbackMemoryListResponse {
  items: FeedbackMemoryItem[];
  count: number;
  active_count?: number;
  revoked_count?: number;
}

export interface EmergingOutageSampleTicket {
  complaint_id: number;
  ticket_code: string;
  masked_subject: string;
  received_at: string;
}

export interface EmergingOutageCluster {
  cluster_id: string;
  label: string;
  ticket_count: number;
  ticket_ids: number[];
  ticket_codes: string[];
  mean_pairwise_cosine: number;
  min_centroid_cosine: number;
  top_terms: string[];
  first_seen_at: string;
  last_seen_at: string;
  window_minutes: number;
  sample_tickets: EmergingOutageSampleTicket[];
}

export interface EmergingOutageListResponse {
  clusters: EmergingOutageCluster[];
  count: number;
  window_minutes: number;
  scanned_unassigned: number;
  eligible_count: number;
  excluded_counts: Record<string, number>;
}

export interface PromoteEmergingOutageResponse {
  promoted: boolean;
  cluster_id: string;
  target_department: Department;
  promoted_count: number;
  ticket_ids: number[];
  ticket_codes: string[];
  audit_event_id: number;
}

export interface RevealSenderResponse {
  ticket_id: string;
  complaint_id: number;
  sender_raw: string;
  sender_masked: string;
  audited: boolean;
  revealed_at: string;
}

export interface EnterpriseQueueKPIs {
  total_live_emails: number;
  total_routed?: number;
  active_issue_clusters: number;
  needs_review_or_escalated: number;
  quarantined_count?: number;
  active_spike_alerts: number;
  resolved_or_approved_today: number;
}

export interface EnterpriseTicketListResponse {
  items: EnterpriseTicket[];
  total_count: number;
  total_all?: number;
  total_routed?: number;
  total_quarantined?: number;
  needs_review_count?: number;
  dept_counts?: Record<string, number>;
  unmasked?: boolean;
  query_ms: number;
  kpis: EnterpriseQueueKPIs;
  by_department: Record<string, number>;
}

export interface EnterpriseSpikeItem {
  spike_id: number;
  department: Department;
  department_label: string;
  cluster_key: string;
  cluster_label: string;
  ticket_count: number;
  window_minutes: number;
  severity: string;
  z_score: number;
  trigger_mode: string;
  detector_mode?: string;
  statistical_confidence?: number;
  p_value?: number | null;
  started_at: string;
  ticket_ids: number[];
  status: string;
}

export interface ClusterCardItem {
  cluster_key: string;
  department: Department;
  department_short: string;
  label: string;
  summary: string;
  lexrank_summary?: string;
  cohesion_score?: number;
  top_keywords?: string[];
  dominant_priority: PriorityLevel;
  keywords: string[];
  ticket_count: number;
  updated_at: string;
}

export interface DepartmentSummaryGroup {
  department: Department;
  display_name: string;
  short_name: string;
  total_tickets: number;
  clusters: ClusterCardItem[];
}

export interface SpikesSummaryResponse {
  active_spikes: EnterpriseSpikeItem[];
  active_spike_count: number;
  threshold_info: string;
  department_summaries: DepartmentSummaryGroup[];
  volume_by_department: Array<{ department: string; label: string; count: number }>;
  top_clusters: ClusterCardItem[];
}

export interface LoginEventItem {
  id: number;
  timestamp: string;
  username: string;
  actor_name: string;
  actor_role: string;
  department: string | null;
  outcome: string;
}

export interface GovernanceOverviewResponse {
  active_role_logins_24h: number;
  recent_logins: LoginEventItem[];
  rbac_blocked_24h: number;
  dlq_failed_count: number;
  dlq_pending_count: number;
  dlq_permanent_failure_count: number;
  overrides_and_rollbacks_24h: number;
  db_health: string;
  latest_drift_status: string;
}

export interface StructuredAuditEvent {
  id: number;
  timestamp: string;
  actor_name: string;
  actor_role: string;
  event_type: string;
  target_id: string | null;
  target_dept: string | null;
  outcome: 'SUCCESS' | 'BLOCKED' | 'FAILED' | string;
  summary: string;
  metadata: Record<string, unknown>;
  reversible: boolean;
  rolled_back: boolean;
}

export interface IngestionPreset {
  preset: string;
  title: string;
  department: Department;
  default_count: number;
}

export interface IngestionStatusResponse {
  feed_status: string;
  feed_label: string;
  embedding_model: string;
  engine_mode: string;
  ingested_today: number;
  total_active_tickets: number;
  avg_latency_ms: number;
  last_email_received_at: string | null;
  last_ticket_code: string | null;
  by_department: Record<string, number>;
  presets: IngestionPreset[];
}

export interface SimulateBurstResponse {
  run_id: string;
  preset: string;
  title: string;
  ingested_count: number;
  active_spikes_count: number;
  total_wall_ms: number;
}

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

export interface V2Intelligence {
  engine_version: string;
  gate_decision: string;
  p_it: number;
  routing_status: string;
  active_weights: { alpha: number; beta: number; gamma: number } | null;
  p_scores: Record<string, number> | null;
  s_scores: Record<string, number> | null;
  r_scores: Record<string, number> | null;
  crs_scores: Record<string, number> | null;
  matched_subcluster_id: string | null;
  matched_subcluster_keywords: string[];
  nearest_centroid_cos: number | null;
  ood_score: number | null;
  novelty_flag: boolean;
  itil_impact: number | null;
  itil_urgency: number | null;
  hard_floor_applied: boolean;
  sop_id: string | null;
  sop_version: string | null;
  sop_decision: string | null;
  sla_target_minutes: number | null;
  sop_preconditions: string[];
  sop_verification_steps: string[];
  sop_rollback_steps: string[];
  sop_citations: string[];
  sop_grounding_verified: boolean;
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
  v2_intelligence?: V2Intelligence | null;
  split_group?: TicketSplitGroupContext | null;
  linked_siblings?: SplitSiblingSummary[];
  xai_conformal?: XaiConformalPayload | null;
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

export interface StageTimingsMs {
  pii_ms: number;
  embed_ms: number;
  route_ms: number;
  cluster_ms: number;
  sop_ms: number;
  total_ms: number;
}

export interface AuditVerifyResponse {
  intact: boolean;
  total_events: number;
  broken_event_id: number | null;
  reason: string;
  latest_hash: string;
}

export interface IntakeEmailRequest {
  sender?: string | null;
  subject: string;
  body: string;
  ticket_ref?: string | null;
  active_spike_level?: string;
  attachment_name?: string | null;
  attachment_notes?: string | null;
}

export interface IntakeEmailResponse {
  ticket_id?: string;
  ticket_ref?: string | null;
  email_id?: number | null;
  complaint_id: number | null;
  content_sha256?: string;
  deduplicated?: boolean;
  is_it?: boolean;
  gatekeeper_prob_it?: number;
  department: Department | null;
  routed_to?: string;
  department_label?: string;
  routing_status: string;
  routing_confidence?: number;
  routing_mode?: string;
  priority?: PriorityLevel;
  priority_level: PriorityLevel | null;
  priority_score?: number | null;
  sla_target_minutes?: number | null;
  is_novel?: boolean | null;
  cluster_id?: string | number | null;
  cluster_label?: string;
  sop_grounded?: boolean;
  sop_id?: string | null;
  sop_citations?: string[];
  draft_outcome?: string | null;
  grounded_sop_id?: string | null;
  db_approval_status?: string | null;
  pii_spans_masked?: number;
  pii_redaction_count: number;
  sender_masked?: string;
  attachment_name?: string | null;
  attachment_notes?: string | null;
  status?: string;
  received_at?: string;
  timings_ms?: StageTimingsMs;
  injection_flagged?: boolean;
  degraded?: boolean;
  degraded_stages?: string[];
  request_id?: string | null;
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
  engine_version?: string;
  embedding_backend?: string;
}

export interface ApiErrorPayload {
  error_code: string;
  message: string;
  request_id: string | null;
}

export interface SecurityControlItem {
  id: string;
  title: string;
  passed: boolean;
  detail: string;
  meta?: Record<string, unknown>;
}

export interface EnterpriseSecurityPosture {
  controls_passed: number;
  controls_total: number;
  score_percent: number;
  compliance_grade: string;
  active_pii_kid: string;
  plaintext_pii_rows: number;
  encrypted_pii_rows: number;
  active_sessions_count: number;
  triggers_active: boolean;
  audit_latest_hash: string;
  controls: SecurityControlItem[];
  checked_at_utc: string;
}

export interface ConformalSetResult {
  method: string;
  epsilon: number;
  target_coverage: number;
  T_star: number;
  prediction_set: Department[];
  set_size: number;
  tier: 'SINGLETON_CERTIFIED_95' | 'DUAL_BORDERLINE' | 'HIGH_UNCERTAINTY' | string;
  empty_fallback: boolean;
  top_dept: Department;
  top_prob: number;
  calibrated_probs: Record<string, number>;
}

export interface ShapleySpanItem {
  span: string;
  phi_crs: number;
  phi_prob: number;
  phi_p: number;
  phi_s: number;
  phi_r: number;
  dominant_signal: 'P' | 'S' | 'R' | string;
  char_offsets: number[][];
}

export interface CounterfactualResult {
  flip_found: boolean;
  flip_type: 'CLASS_FLIP' | 'UNCERTAINTY_EXPANSION' | 'ROBUST_WITHIN_TOP5' | 'NONE' | string;
  min_k_to_flip: number | null;
  removed_spans: string[];
  original_dept: string;
  flipped_dept: string;
  original_prob: number;
  perturbed_prob: number;
  original_set: string[];
  perturbed_set: string[];
  verified_minimal: boolean;
  summary: string;
}

export interface XaiConformalPayload {
  mode: 'FULL_CRS_SHAPLEY_MONDRIAN' | 'SECURITY_HOLD_REDACTED' | string;
  threat_category?: string;
  conformal?: ConformalSetResult | null;
  shapley?: {
    target_dept: string;
    baseline_crs: number;
    full_crs: number;
    efficiency_residual: number;
    max_component_residual: number;
    n_unique_coalitions: number;
    top_supporting_spans: ShapleySpanItem[];
    top_contrasting_spans: ShapleySpanItem[];
    attribution_latency_ms: number;
  } | null;
  counterfactual?: CounterfactualResult | null;
}

export interface ConformalHealthResponse {
  target_coverage: number;
  window_size: number;
  n_evaluated: number;
  covered_count?: number;
  live_empirical_coverage: number | null;
  singleton_accuracy: number | null;
  avg_set_size: number | null;
  per_department_coverage: Record<string, number>;
  binomial_p_value: number | null;
  drift_alert: boolean;
  status: string;
}

export interface ClusterMapAnchor {
  department: string;
  display_name?: string;
  x: number;
  y: number;
  rx: number;
  ry: number;
  angle_deg: number;
  is_custom: boolean;
}

export interface ClusterMapDot {
  complaint_id: number;
  ticket_id: string;
  department: string;
  priority_level: string;
  ticket_status: string;
  routing_confidence: number;
  security_hold: boolean;
  is_ood: boolean;
  subject_preview: string;
  x_raw: number;
  y_raw: number;
  x_plot: number;
  y_plot: number;
  conformal_set_size: number;
  conformal_tier: string | null;
  split_group_id: string | null;
  local_stress: number;
  distortion_flag: boolean;
  received_at: string;
}

export interface ClusterMapEdge {
  source: string;
  target: string;
  cosine_384d: number;
}

export interface ClusterMapSplitArc {
  split_group_id: string;
  source: string;
  target: string;
}

export interface ClusterMapEmoHull {
  cluster_id: string;
  label: string;
  ticket_count: number;
  hull: number[][];
}

export interface ClusterMapDrift {
  department: string;
  n_live: number;
  baseline_xy: number[];
  live_xy: number[];
  drift_magnitude: number;
}

export interface ClusterMapResponse {
  tenant_id: string;
  scope: string;
  window_hours: number;
  knn_threshold: number;
  projector_method: string;
  manifold_metrics: { T10?: number; C10?: number; shepard_rho?: number };
  anchors: ClusterMapAnchor[];
  dots: ClusterMapDot[];
  knn_edges: ClusterMapEdge[];
  split_arcs: ClusterMapSplitArc[];
  emo_hulls: ClusterMapEmoHull[];
  temporal_drift: ClusterMapDrift[];
  build_latency_ms: number;
}

export interface ActiveSessionItem {
  jti: string;
  username: string;
  role: string;
  issued_at: string;
  last_seen_at: string;
  expires_at: string;
  ip_hash: string;
  ua_hash: string;
  idle_seconds: number;
  status: string;
}

export interface RotatePiiKeyResponse {
  old_kid: string;
  new_kid: string;
  rows_reencrypted: number;
  key_count: number;
  rotated_at: string;
}

export interface ResilienceSnapshot {
  circuit_breaker: {
    state: string;
    failure_threshold: number;
    cooldown_seconds: number;
    consecutive_failures: number;
    total_failures: number;
    total_short_circuits: number;
    cooldown_remaining_sec: number;
    last_error: string;
  };
  cache: {
    entries: number;
    max_entries: number;
    ttl_seconds: number;
    hits: number;
    misses: number;
    hit_rate_percent: number;
    invalidations: number;
    pii_cached: boolean;
  };
  dlq_pending: number;
  metrics: {
    total_requests: number;
    status_4xx: number;
    status_5xx: number;
    p50_ms: number;
    p95_ms: number;
    sample_window: number;
    uptime_sec: number;
  };
  checked_at_utc: string;
}

export interface SplitSiblingSummary {
  ticket_id: string;
  department: Department;
  status: string;
  clause_index: number;
  is_self: boolean;
}

export interface SplitGroupTelemetry {
  d_js: number;
  delta_h: number;
  dp_gain?: number;
  k_selected: number;
  latency_ms?: number;
}

export interface TicketSplitGroupContext {
  split_group_id: string;
  clause_index: number;
  clause_total: number;
  derived_status: 'OPEN' | 'PARTIALLY_RESOLVED' | 'RESOLVED' | 'REOPENED' | string;
  resolved_count: number;
  telemetry: SplitGroupTelemetry;
  linked_siblings: SplitSiblingSummary[];
}
