import type {
  ActiveSessionItem,
  ActivityFeedResponse,
  AuditLogResponse,
  AuditVerifyResponse,
  ClusterSummary,
  DeadLetterListResponse,
  DeadLetterReplayResponse,
  DemoReplayResponse,
  DemoScenario,
  DraftDecisionRequest,
  DraftDecisionResponse,
  DriftHistoryResponse,
  DriftReport,
  EnterpriseSecurityPosture,
  EnterpriseTicket,
  EnterpriseTicketListResponse,
  GovernanceOverviewResponse,
  GovernancePosture,
  IngestionStatusResponse,
  IntakeEmailRequest,
  IntakeEmailResponse,
  OfficerProfile,
  OutboundDlqResponse,
  QueueSummary,
  ReadyStatus,
  RecentLogsResponse,
  RegistrySnapshot,
  ResilienceSnapshot,
  RetrainResponse,
  RevealSenderResponse,
  RollbackResponse,
  RotatePiiKeyResponse,
  SimulateBurstResponse,
  SopCatalogResponse,
  SpikeListResponse,
  SpikeScanResponse,
  EmergingOutageListResponse,
  FeedbackMemoryListResponse,
  PromoteEmergingOutageResponse,
  SpikesSummaryResponse,
  StructuredAuditEvent,
  TicketDetail,
  TicketListResponse,
  TicketOverrideRequest,
  TicketOverrideResponse,
  TicketResolveRequest,
  TicketResolveResponse,
  TokenResponse,
} from '../types/api';

export class ApiError extends Error {
  readonly status: number;
  readonly errorCode: string;
  readonly requestId: string | null;
  readonly retryAfterSeconds: number | null;

  constructor(
    status: number,
    errorCode: string,
    message: string,
    requestId: string | null = null,
    retryAfterSeconds: number | null = null,
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.errorCode = errorCode;
    this.requestId = requestId;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

export interface CachedResponse<T> {
  data: T;
  etag: string | null;
  fromCache: boolean;
}

interface CacheEntry {
  etag: string;
  data: unknown;
}

const ETAG_CACHE_MAX = 200;
const REQUEST_TIMEOUT_MS = 30_000;

function makeRequestId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID().replace(/-/g, '').slice(0, 16);
  }
  return `${Date.now().toString(16)}${Math.random().toString(16).slice(2, 10)}`;
}

function makeIdempotencyKey(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `ik-${Date.now()}-${Math.random().toString(36).slice(2, 12)}`;
}

export class ComplaintPulseClient {
  private readonly baseUrl: string;
  private getToken: () => string | null;
  private getOfficerId: () => string | null;
  private onUnauthorized: () => void;
  private readonly etagCache = new Map<string, CacheEntry>();

  constructor(options?: {
    baseUrl?: string;
    getToken?: () => string | null;
    getOfficerId?: () => string | null;
    onUnauthorized?: () => void;
  }) {
    this.baseUrl = (options?.baseUrl ?? '').replace(/\/$/, '');
    this.getToken = options?.getToken ?? (() => null);
    this.getOfficerId = options?.getOfficerId ?? (() => null);
    this.onUnauthorized = options?.onUnauthorized ?? (() => undefined);
  }

  configureAuth(
    getToken: () => string | null,
    getOfficerId: () => string | null,
    onUnauthorized: () => void,
  ): void {
    this.getToken = getToken;
    this.getOfficerId = getOfficerId;
    this.onUnauthorized = onUnauthorized;
  }

  clearCache(): void {
    this.etagCache.clear();
  }

  invalidateOfficerCache(): void {
    const prefix = `${this.getOfficerId() ?? 'anon'}::`;
    for (const k of Array.from(this.etagCache.keys())) {
      if (k.startsWith(prefix)) {
        this.etagCache.delete(k);
      }
    }
  }

  cacheSize(): number {
    return this.etagCache.size;
  }

  private cacheKey(path: string): string {
    const oid = this.getOfficerId() ?? 'anon';
    return `${oid}::${path}`;
  }

  private setCached(key: string, etag: string, data: unknown): void {
    if (this.etagCache.has(key)) {
      this.etagCache.delete(key);
    } else if (this.etagCache.size >= ETAG_CACHE_MAX) {
      const oldest = this.etagCache.keys().next().value;
      if (oldest !== undefined) {
        this.etagCache.delete(oldest);
      }
    }
    this.etagCache.set(key, { etag, data });
  }

  private mergeSignal(external?: AbortSignal): { signal: AbortSignal; cleanup: () => void } {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(new DOMException('Request timeout', 'AbortError')), REQUEST_TIMEOUT_MS);
    const onAbort = () => controller.abort(external?.reason);
    if (external) {
      if (external.aborted) {
        controller.abort(external.reason);
      } else {
        external.addEventListener('abort', onAbort, { once: true });
      }
    }
    return {
      signal: controller.signal,
      cleanup: () => {
        window.clearTimeout(timer);
        if (external) {
          external.removeEventListener('abort', onAbort);
        }
      },
    };
  }

  private async parseError(res: Response): Promise<ApiError> {
    const retryRaw = res.headers.get('Retry-After');
    const retrySec = retryRaw && /^\d+$/.test(retryRaw.trim()) ? Number(retryRaw.trim()) : null;
    const reqId = res.headers.get('X-Request-ID');
    let code = `HTTP_${res.status}`;
    let message = res.statusText || 'Request failed';
    try {
      const body = (await res.json()) as {
        error_code?: string;
        message?: string;
        detail?: string;
        request_id?: string | null;
      };
      if (body.error_code) code = body.error_code;
      if (body.message) message = body.message;
      else if (body.detail) message = body.detail;
      return new ApiError(res.status, code, message, body.request_id ?? reqId, retrySec);
    } catch {
      return new ApiError(res.status, code, message, reqId, retrySec);
    }
  }

  private async requestJson<T>(
    method: string,
    path: string,
    opts?: {
      body?: unknown;
      signal?: AbortSignal;
      auth?: boolean;
      useEtag?: boolean;
      ifMatch?: string | null;
      idempotencyKey?: string | null;
      autoIdempotency?: boolean;
    },
  ): Promise<CachedResponse<T>> {
    const headers: Record<string, string> = {
      'X-Request-ID': makeRequestId(),
    };
    const needAuth = opts?.auth ?? true;
    if (needAuth) {
      const token = this.getToken();
      if (token) {
        headers.Authorization = `Bearer ${token}`;
      }
    }
    if (opts?.body !== undefined) {
      headers['Content-Type'] = 'application/json';
    }
    if (opts?.ifMatch) {
      headers['If-Match'] = opts.ifMatch;
    }
    if (opts?.idempotencyKey) {
      headers['Idempotency-Key'] = opts.idempotencyKey;
      headers['X-Idempotency-Key'] = opts.idempotencyKey;
    } else if (opts?.autoIdempotency) {
      const ik = makeIdempotencyKey();
      headers['Idempotency-Key'] = ik;
      headers['X-Idempotency-Key'] = ik;
    }

    const cKey = this.cacheKey(path);
    const cached = method === 'GET' && opts?.useEtag ? this.etagCache.get(cKey) : undefined;
    if (cached) {
      headers['If-None-Match'] = cached.etag;
    }

    const { signal, cleanup } = this.mergeSignal(opts?.signal);
    try {
      const res = await fetch(`${this.baseUrl}${path}`, {
        method,
        headers,
        body: opts?.body !== undefined ? JSON.stringify(opts.body) : undefined,
        signal,
      });

      if (res.status === 304 && cached) {
        return { data: cached.data as T, etag: cached.etag, fromCache: true };
      }

      if (!res.ok) {
        const err = await this.parseError(res);
        if (err.status === 401 && needAuth) {
          this.clearCache();
          this.onUnauthorized();
        }
        throw err;
      }

      const data = (await res.json()) as T;
      const etag = res.headers.get('ETag');
      if (method === 'GET' && opts?.useEtag && etag) {
        this.setCached(cKey, etag, data);
      } else if (method !== 'GET' && !path.startsWith('/api/v1/auth/')) {
        // Bust active officer's cached GET ETags after any successful state-mutating request.
        this.invalidateOfficerCache();
      }
      return { data, etag, fromCache: false };
    } finally {
      cleanup();
    }
  }

  getReady(signal?: AbortSignal): Promise<CachedResponse<ReadyStatus>> {
    return this.requestJson<ReadyStatus>('GET', '/ready', { auth: false, signal });
  }

  login(username: string, password: string): Promise<CachedResponse<TokenResponse>> {
    return this.requestJson<TokenResponse>('POST', '/api/v1/auth/login', {
      auth: false,
      body: { username, password },
    });
  }

  getMe(signal?: AbortSignal): Promise<CachedResponse<OfficerProfile>> {
    return this.requestJson<OfficerProfile>('GET', '/api/v1/auth/me', { signal });
  }

  logout(): Promise<CachedResponse<{ logged_out: boolean }>> {
    return this.requestJson<{ logged_out: boolean }>('POST', '/api/v1/auth/logout');
  }

  getQueueSummary(
    department?: string | null,
    signal?: AbortSignal,
  ): Promise<CachedResponse<QueueSummary>> {
    const qs = department ? `?department=${encodeURIComponent(department)}` : '';
    return this.requestJson<QueueSummary>('GET', `/api/v1/queue/summary${qs}`, {
      useEtag: true,
      signal,
    });
  }

  listTickets(
    params: {
      department?: string | null;
      routing_status?: string | null;
      priority_level?: string | null;
      cursor?: string | null;
      page_size?: number;
    },
    signal?: AbortSignal,
  ): Promise<CachedResponse<TicketListResponse>> {
    const sp = new URLSearchParams();
    if (params.department) sp.set('department', params.department);
    if (params.routing_status) sp.set('routing_status', params.routing_status);
    if (params.priority_level) sp.set('priority_level', params.priority_level);
    if (params.cursor) sp.set('cursor', params.cursor);
    sp.set('page_size', String(params.page_size ?? 25));
    return this.requestJson<TicketListResponse>('GET', `/api/v1/tickets?${sp.toString()}`, {
      signal,
    });
  }

  getTicketDetail(complaintId: number, signal?: AbortSignal): Promise<CachedResponse<TicketDetail>> {
    return this.requestJson<TicketDetail>('GET', `/api/v1/tickets/${complaintId}`, {
      useEtag: true,
      signal,
    });
  }

  submitDraftDecision(
    draftId: number,
    payload: DraftDecisionRequest,
    ifMatch?: string | null,
  ): Promise<CachedResponse<DraftDecisionResponse>> {
    return this.requestJson<DraftDecisionResponse>('POST', `/api/v1/drafts/${draftId}/decision`, {
      body: payload,
      ifMatch,
    });
  }

  overrideTicket(
    complaintId: number,
    payload: TicketOverrideRequest,
    ifMatch?: string | null,
  ): Promise<CachedResponse<TicketOverrideResponse>> {
    return this.requestJson<TicketOverrideResponse>(
      'POST',
      `/api/v1/tickets/${complaintId}/override`,
      { body: payload, ifMatch },
    );
  }

  resolveTicket(
    complaintId: number,
    payload: TicketResolveRequest,
    ifMatch?: string | null,
  ): Promise<CachedResponse<TicketResolveResponse>> {
    return this.requestJson<TicketResolveResponse>(
      'POST',
      `/api/v1/tickets/${complaintId}/resolve`,
      { body: payload, ifMatch },
    );
  }

  listSpikes(
    params?: { department?: string | null; active_only?: boolean; limit?: number },
    signal?: AbortSignal,
  ): Promise<CachedResponse<SpikeListResponse>> {
    const sp = new URLSearchParams();
    if (params?.department) sp.set('department', params.department);
    if (params?.active_only !== undefined) sp.set('active_only', String(params.active_only));
    if (params?.limit !== undefined) sp.set('limit', String(params.limit));
    const qs = sp.toString();
    return this.requestJson<SpikeListResponse>('GET', `/api/v1/spikes${qs ? `?${qs}` : ''}`, {
      useEtag: true,
      signal,
    });
  }

  scanSpikes(lookbackHours = 48): Promise<CachedResponse<SpikeScanResponse>> {
    return this.requestJson<SpikeScanResponse>(
      'POST',
      `/api/v1/spikes/scan?lookback_hours=${lookbackHours}`,
    );
  }

  acknowledgeSpike(
    alertId: number,
    note: string,
    markResolved = false,
  ): Promise<CachedResponse<{ alert_id: number; old_status: string; new_status: string }>> {
    return this.requestJson('POST', `/api/v1/spikes/${alertId}/acknowledge`, {
      body: { note, mark_resolved: markResolved },
    });
  }

  getClusterSummary(
    clusterId: number,
    lookbackHours = 48,
    maxSentences = 4,
    signal?: AbortSignal,
  ): Promise<CachedResponse<ClusterSummary>> {
    return this.requestJson<ClusterSummary>(
      'GET',
      `/api/v1/clusters/${clusterId}/summary?lookback_hours=${lookbackHours}&max_sentences=${maxSentences}`,
      { useEtag: true, signal },
    );
  }

  getActivityFeed(
    params?: { department?: string | null; limit?: number },
    signal?: AbortSignal,
  ): Promise<CachedResponse<ActivityFeedResponse>> {
    const sp = new URLSearchParams();
    if (params?.department) sp.set('department', params.department);
    sp.set('limit', String(params?.limit ?? 30));
    return this.requestJson<ActivityFeedResponse>(
      'GET',
      `/api/v1/ops/activity-feed?${sp.toString()}`,
      { useEtag: true, signal },
    );
  }

  getGovernancePosture(signal?: AbortSignal): Promise<CachedResponse<GovernancePosture>> {
    return this.requestJson<GovernancePosture>('GET', '/api/v1/governance/posture', {
      useEtag: true,
      signal,
    });
  }

  getDriftHistory(limit = 20, signal?: AbortSignal): Promise<CachedResponse<DriftHistoryResponse>> {
    return this.requestJson<DriftHistoryResponse>('GET', `/api/v1/governance/drift?limit=${limit}`, {
      signal,
    });
  }

  evaluateDrift(
    lookbackHours = 48,
    persist = true,
    idempotencyKey?: string,
  ): Promise<CachedResponse<DriftReport>> {
    return this.requestJson<DriftReport>('POST', '/api/v1/governance/drift/evaluate', {
      body: { lookback_hours: lookbackHours, persist, include_active_spikes: true },
      idempotencyKey,
      autoIdempotency: true,
    });
  }

  getRegistry(signal?: AbortSignal): Promise<CachedResponse<RegistrySnapshot>> {
    return this.requestJson<RegistrySnapshot>('GET', '/api/v1/governance/registry', { signal });
  }

  triggerRetrain(
    targetComponent: 'department_classifier' | 'priority_scorer',
    dryRun = true,
    forceIgnoreDriftScope = false,
  ): Promise<CachedResponse<RetrainResponse>> {
    return this.requestJson<RetrainResponse>('POST', '/api/v1/governance/retrain/trigger', {
      body: {
        target_component: targetComponent,
        dry_run: dryRun,
        force_ignore_drift_scope: forceIgnoreDriftScope,
      },
      autoIdempotency: true,
    });
  }

  rollbackBundle(
    bundleName: string,
    reason: string,
    confirmRollback: boolean,
    targetBundleId?: string | null,
  ): Promise<CachedResponse<RollbackResponse>> {
    return this.requestJson<RollbackResponse>(
      'POST',
      `/api/v1/governance/registry/${encodeURIComponent(bundleName)}/rollback`,
      {
        body: {
          target_bundle_id: targetBundleId ?? null,
          reason,
          confirm_rollback: confirmRollback,
        },
        autoIdempotency: true,
      },
    );
  }

  listDlq(
    statusFilter = 'PENDING',
    limit = 50,
    signal?: AbortSignal,
  ): Promise<CachedResponse<DeadLetterListResponse>> {
    return this.requestJson<DeadLetterListResponse>(
      'GET',
      `/api/v1/admin/dlq?status=${encodeURIComponent(statusFilter)}&limit=${limit}`,
      { signal },
    );
  }

  replayDlq(limit = 25): Promise<CachedResponse<DeadLetterReplayResponse>> {
    return this.requestJson<DeadLetterReplayResponse>('POST', '/api/v1/admin/dlq/replay', {
      body: { limit },
      autoIdempotency: true,
    });
  }

  resolveDlq(
    dlqId: number,
    newStatus: 'REPLAYED' | 'DISCARDED' | 'PERMANENT_FAILURE',
    reason: string,
  ): Promise<CachedResponse<{ dlq_id: number; old_status: string; new_status: string }>> {
    return this.requestJson('POST', `/api/v1/admin/dlq/${dlqId}/resolve`, {
      body: { new_status: newStatus, reason },
    });
  }

  getRecentLogs(
    level?: string | null,
    limit = 50,
    signal?: AbortSignal,
  ): Promise<CachedResponse<RecentLogsResponse>> {
    const sp = new URLSearchParams();
    sp.set('limit', String(limit));
    if (level) sp.set('level', level);
    return this.requestJson<RecentLogsResponse>('GET', `/api/v1/admin/logs/recent?${sp.toString()}`, {
      signal,
    });
  }

  getAuditLog(
    params?: { action?: string | null; officer_id?: string | null; cursor?: string | null; limit?: number },
    signal?: AbortSignal,
  ): Promise<CachedResponse<AuditLogResponse>> {
    const sp = new URLSearchParams();
    if (params?.action) sp.set('action', params.action);
    if (params?.officer_id) sp.set('officer_id', params.officer_id);
    if (params?.cursor) sp.set('cursor', params.cursor);
    sp.set('limit', String(params?.limit ?? 50));
    return this.requestJson<AuditLogResponse>('GET', `/api/v1/admin/audit?${sp.toString()}`, {
      signal,
    });
  }

  listDemoScenarios(signal?: AbortSignal): Promise<CachedResponse<{ scenarios: DemoScenario[] }>> {
    return this.requestJson<{ scenarios: DemoScenario[] }>('GET', '/api/v1/demo/scenarios', {
      signal,
    });
  }

  replayOutageBurst(
    scenario: DemoScenario['scenario'],
    burstSize = 12,
    runFullCascade = true,
  ): Promise<CachedResponse<DemoReplayResponse>> {
    return this.requestJson<DemoReplayResponse>('POST', '/api/v1/demo/replay-outage-burst', {
      body: { scenario, burst_size: burstSize, run_full_cascade: runFullCascade },
      autoIdempotency: true,
    });
  }

  intakeEmail(
    payload: IntakeEmailRequest,
    idempotencyKey?: string,
  ): Promise<CachedResponse<IntakeEmailResponse>> {
    return this.requestJson<IntakeEmailResponse>('POST', '/api/v1/intake/email', {
      body: payload,
      idempotencyKey,
      autoIdempotency: true,
    });
  }

  // --- Phase 1 Production Upgrade Enterprise APIs ---

  listEnterpriseTickets(
    params: {
      department?: string | null;
      priority_level?: string | null;
      status?: string | null;
      search?: string | null;
      ticket_ids?: number[] | null;
      unmask?: boolean;
      manual_toggle?: boolean;
      include_original_sender?: boolean;
      limit?: number;
    },
    signal?: AbortSignal,
  ): Promise<CachedResponse<EnterpriseTicketListResponse>> {
    const sp = new URLSearchParams();
    if (params.department && params.department !== 'ALL') sp.set('department', params.department);
    if (params.priority_level && params.priority_level !== 'ALL') sp.set('priority_level', params.priority_level);
    if (params.status && params.status !== 'ALL') sp.set('status', params.status);
    if (params.search && params.search.trim()) sp.set('search', params.search.trim());
    if (params.ticket_ids && params.ticket_ids.length > 0) sp.set('ticket_ids', params.ticket_ids.join(','));
    if (params.unmask || params.include_original_sender) sp.set('unmask', 'true');
    if (params.manual_toggle) sp.set('manual_toggle', 'true');
    sp.set('limit', String(params.limit ?? 150));
    return this.requestJson<EnterpriseTicketListResponse>('GET', `/api/tickets?${sp.toString()}`, { signal });
  }

  getEnterpriseTicketMeta(
    ticketId: number,
    includeOriginalSender = false,
    signal?: AbortSignal,
  ): Promise<CachedResponse<EnterpriseTicket & { masked_body?: string; audit_events?: StructuredAuditEvent[]; internal_sop_runbook?: Record<string, unknown>; employee_guidance?: Record<string, unknown> }>> {
    const qs = includeOriginalSender ? '?include_original_sender=true' : '';
    return this.requestJson('GET', `/api/tickets/${ticketId}${qs}`, { signal });
  }

  deleteEnterpriseTicket(
    ticketId: number,
  ): Promise<CachedResponse<{ deleted: boolean; complaint_id: number; ticket_code: string; total_active_tickets: number }>> {
    return this.requestJson('DELETE', `/api/tickets/${ticketId}`);
  }

  overrideEnterpriseTicket(
    ticketId: number,
    payload: { new_department?: string | null; new_priority_level?: string | null; reason: string },
  ): Promise<CachedResponse<{ audit_event_id: number; ticket_code: string; old_department: string; new_department: string; old_priority_level: string; new_priority_level: string; routing_mode?: string; sop_id?: string | null; sop_grounded?: boolean; cluster_label?: string; promoted_from_quarantine?: boolean }>> {
    return this.requestJson('POST', `/api/tickets/${ticketId}/override`, { body: payload });
  }

  rollbackAuditEvent(
    auditEventId: number,
  ): Promise<CachedResponse<{ rollback_event_id: number; reverted_event_id: number; ticket_code: string; restored_department: string }>> {
    return this.requestJson('POST', `/api/governance/rollback/${auditEventId}`);
  }

  getSpikesSummary(signal?: AbortSignal): Promise<CachedResponse<SpikesSummaryResponse>> {
    return this.requestJson<SpikesSummaryResponse>('GET', '/api/spikes/summary', { signal });
  }

  getGovernanceOverview(signal?: AbortSignal): Promise<CachedResponse<GovernanceOverviewResponse>> {
    return this.requestJson<GovernanceOverviewResponse>('GET', '/api/governance/overview', { signal });
  }

  getAuditEvents(
    params?: { event_type?: string | null; outcome?: string | null; search?: string | null; limit?: number },
    signal?: AbortSignal,
  ): Promise<CachedResponse<{ items: StructuredAuditEvent[]; count: number }>> {
    const sp = new URLSearchParams();
    if (params?.event_type && params.event_type !== 'ALL') sp.set('event_type', params.event_type);
    if (params?.outcome && params.outcome !== 'ALL') sp.set('outcome', params.outcome);
    if (params?.search && params.search.trim()) sp.set('search', params.search.trim());
    sp.set('limit', String(params?.limit ?? 120));
    return this.requestJson('GET', `/api/governance/audit-events?${sp.toString()}`, { signal });
  }

  verifyAuditChain(signal?: AbortSignal): Promise<CachedResponse<AuditVerifyResponse>> {
    return this.requestJson<AuditVerifyResponse>('GET', '/api/governance/audit-verify', { signal });
  }

  revealTicketSender(ticketId: number, reason = 'Admin triage verification'): Promise<CachedResponse<RevealSenderResponse>> {
    return this.requestJson<RevealSenderResponse>('POST', `/api/tickets/${ticketId}/reveal-sender`, {
      body: { reason },
    });
  }

  approveAndSendReply(
    ticketId: number,
    replyBody: string,
    securityAck = false,
  ): Promise<CachedResponse<{ ticket_id: string; status: string; delivery_status: string; delivery_error: string | null }>> {
    return this.requestJson('POST', `/api/tickets/${ticketId}/approve-reply`, {
      body: { reply_body: replyBody, security_ack: securityAck },
    });
  }

  resolveEnterpriseTicket(
    ticketId: number,
    resolutionNote: string,
    securityAck = false,
  ): Promise<CachedResponse<{ ticket_id: string; status: string; delivery_status: string; resolved_by: string }>> {
    return this.requestJson('POST', `/api/tickets/${ticketId}/resolve`, {
      body: { resolution_note: resolutionNote, security_ack: securityAck },
    });
  }

  escalateEnterpriseTicket(
    ticketId: number,
    suggestedDepartment: string,
    reason: string,
  ): Promise<CachedResponse<{ ticket_id: string; status: string; suggested_department: string; escalated_by: string }>> {
    return this.requestJson('POST', `/api/tickets/${ticketId}/escalate`, {
      body: { suggested_department: suggestedDepartment, reason },
    });
  }

  listSops(department?: string | null, signal?: AbortSignal): Promise<CachedResponse<SopCatalogResponse>> {
    const qs = department && department !== 'ALL' ? `?department=${encodeURIComponent(department)}` : '';
    return this.requestJson<SopCatalogResponse>('GET', `/api/sops${qs}`, { signal });
  }

  getOutboundDlq(signal?: AbortSignal): Promise<CachedResponse<OutboundDlqResponse>> {
    return this.requestJson<OutboundDlqResponse>('GET', '/api/governance/dlq', { signal });
  }

  retryOutboundDlq(
    dlqId: number,
  ): Promise<CachedResponse<{ dlq_id: number; ticket_id: string; status: string; attempts: number; last_error: string }>> {
    return this.requestJson('POST', `/api/governance/dlq/${dlqId}/retry`);
  }

  async downloadAuditExport(format: 'csv' | 'json' = 'csv'): Promise<void> {
    const token = this.getToken();
    const res = await fetch(`${this.baseUrl}/api/governance/audit-export?format=${format}`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    if (!res.ok) throw await this.parseError(res);
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `complaint_pulse_audit.${format}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  getIngestionStatus(signal?: AbortSignal): Promise<CachedResponse<IngestionStatusResponse>> {
    return this.requestJson<IngestionStatusResponse>('GET', '/api/ingestion/status', { signal });
  }

  simulateBurst(preset: string, count = 3): Promise<CachedResponse<SimulateBurstResponse>> {
    return this.requestJson<SimulateBurstResponse>('POST', '/api/ingestion/simulate-burst', {
      body: { preset, count },
    });
  }

  resetCleanStarter(
    syncWebmail = true,
  ): Promise<CachedResponse<{ reset: boolean; ticket_count: number; webmail_synced: boolean; tickets: Array<{ ticket_code: string; department: string; priority: string; subject: string }> }>> {
    return this.requestJson('POST', '/api/ingestion/reset-clean-starter', {
      body: { sync_webmail: syncWebmail },
    });
  }

  getV3Drift(signal?: AbortSignal): Promise<CachedResponse<Record<string, unknown>>> {
    return this.requestJson('GET', '/api/governance/drift-v3', { signal });
  }

  getEmergingOutages(
    windowMinutes?: number,
    signal?: AbortSignal,
  ): Promise<CachedResponse<EmergingOutageListResponse>> {
    const qs = windowMinutes ? `?window_minutes=${encodeURIComponent(String(windowMinutes))}` : '';
    return this.requestJson<EmergingOutageListResponse>('GET', `/api/governance/emerging-outages${qs}`, { signal });
  }

  promoteEmergingOutage(
    clusterId: string,
    body: { target_department: string; ticket_ids: number[]; reason?: string },
    idempotencyKey?: string,
  ): Promise<CachedResponse<PromoteEmergingOutageResponse>> {
    return this.requestJson<PromoteEmergingOutageResponse>(
      'POST',
      `/api/governance/emerging-outages/${encodeURIComponent(clusterId)}/promote`,
      {
        body,
        idempotencyKey,
        autoIdempotency: !idempotencyKey,
      },
    );
  }

  getFeedbackMemory(
    signal?: AbortSignal,
  ): Promise<CachedResponse<FeedbackMemoryListResponse>> {
    return this.requestJson<FeedbackMemoryListResponse>('GET', '/api/governance/feedback-memory', { signal });
  }

  revokeFeedbackMemory(
    memoryId: string,
    idempotencyKey?: string,
  ): Promise<CachedResponse<{ revoked: boolean; id: string; active?: boolean; target_department: string; remaining_entries: number }>> {
    return this.requestJson(
      'POST',
      `/api/governance/feedback-memory/${encodeURIComponent(memoryId)}/revoke`,
      {
        idempotencyKey,
        autoIdempotency: !idempotencyKey,
      },
    );
  }

  getSecurityPosture(signal?: AbortSignal): Promise<CachedResponse<EnterpriseSecurityPosture>> {
    return this.requestJson<EnterpriseSecurityPosture>('GET', '/api/governance/security-posture', { signal });
  }

  rotatePiiKey(): Promise<CachedResponse<RotatePiiKeyResponse>> {
    return this.requestJson<RotatePiiKeyResponse>('POST', '/api/governance/rotate-pii-key');
  }

  listActiveSessions(signal?: AbortSignal): Promise<CachedResponse<{ items: ActiveSessionItem[]; count: number }>> {
    return this.requestJson<{ items: ActiveSessionItem[]; count: number }>('GET', '/api/governance/sessions', { signal });
  }

  revokeSession(jti: string): Promise<CachedResponse<{ revoked: boolean; jti: string; revoked_at: string }>> {
    return this.requestJson<{ revoked: boolean; jti: string; revoked_at: string }>(
      'DELETE',
      `/api/governance/sessions/${encodeURIComponent(jti)}`,
    );
  }

  async downloadSecurityReport(): Promise<void> {
    const token = this.getToken();
    const res = await fetch(`${this.baseUrl}/api/governance/security-report`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    if (!res.ok) throw await this.parseError(res);
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'complaint_pulse_security_compliance.json';
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  getResilience(signal?: AbortSignal): Promise<CachedResponse<ResilienceSnapshot>> {
    return this.requestJson<ResilienceSnapshot>('GET', '/api/governance/resilience', { signal });
  }

  getConformalHealth(window = 100, signal?: AbortSignal): Promise<CachedResponse<import('../types/api').ConformalHealthResponse>> {
    return this.requestJson<import('../types/api').ConformalHealthResponse>(
      'GET',
      `/api/governance/conformal-health?window=${encodeURIComponent(String(window))}`,
      { signal },
    );
  }

  getClusterMap(
    params?: { window_hours?: number; limit?: number; knn_threshold?: number },
    signal?: AbortSignal,
  ): Promise<CachedResponse<import('../types/api').ClusterMapResponse>> {
    const sp = new URLSearchParams();
    if (params?.window_hours) sp.set('window_hours', String(params.window_hours));
    if (params?.limit) sp.set('limit', String(params.limit));
    if (typeof params?.knn_threshold === 'number') sp.set('knn_threshold', String(params.knn_threshold));
    const qs = sp.toString();
    return this.requestJson<import('../types/api').ClusterMapResponse>(
      'GET',
      `/api/clusters/map${qs ? `?${qs}` : ''}`,
      { signal },
    );
  }

  flushCache(): Promise<CachedResponse<{ flushed: boolean; cleared_entries: number }>> {
    return this.requestJson<{ flushed: boolean; cleared_entries: number }>('POST', '/api/governance/cache/flush');
  }

  getAccessToken(): string | null {
    return this.getToken();
  }
}

export const apiClient = new ComplaintPulseClient();
