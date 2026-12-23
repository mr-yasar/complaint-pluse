import type {
  ActivityFeedResponse,
  AuditLogResponse,
  ClusterSummary,
  DeadLetterListResponse,
  DeadLetterReplayResponse,
  DemoReplayResponse,
  DemoScenario,
  DraftDecisionRequest,
  DraftDecisionResponse,
  DriftHistoryResponse,
  DriftReport,
  GovernancePosture,
  IntakeEmailRequest,
  IntakeEmailResponse,
  OfficerProfile,
  QueueSummary,
  ReadyStatus,
  RecentLogsResponse,
  RegistrySnapshot,
  RetrainResponse,
  RollbackResponse,
  SpikeListResponse,
  SpikeScanResponse,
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
    } else if (opts?.autoIdempotency) {
      headers['Idempotency-Key'] = makeIdempotencyKey();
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
}

export const apiClient = new ComplaintPulseClient();
