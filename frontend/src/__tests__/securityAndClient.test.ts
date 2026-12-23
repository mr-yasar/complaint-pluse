import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, ComplaintPulseClient } from '../api/client';
import { computeLineDiff, lintOfficerText } from '../utils/securityLint';

function jsonRes(body: unknown, status = 200, headers?: Record<string, string>): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', ...(headers ?? {}) },
  });
}

describe('securityLint and computeLineDiff', () => {
  it('passes clean operational reply text', () => {
    const res = lintOfficerText('Please clear your DNS cache and reconnect Cisco AnyConnect.');
    expect(res.safe).toBe(true);
    expect(res.findings).toHaveLength(0);
  });

  it('allows @nexora.internal alias when allowInternalAlias is true', () => {
    const allowed = lintOfficerText('Escalate to soc@nexora.internal immediately.', {
      allowInternalAlias: true,
    });
    const blocked = lintOfficerText('Escalate to alice@externalcorp.com immediately.', {
      allowInternalAlias: true,
    });
    expect(allowed.safe).toBe(true);
    expect(blocked.findings.some((f) => f.code === 'RAW_EMAIL')).toBe(true);
  });

  it('detects raw JWT/API tokens, passwords, phone numbers, and employee IDs', () => {
    const res = lintOfficerText(
      'pwd: Secret123! EMP-10421 phone 555-234-5678 token eyJhbGciOiJIUzI1.eyJzdWIiOiIxIn0.abcdef12',
    );
    const codes = res.findings.map((f) => f.code);
    expect(codes).toContain('RAW_PASSWORD');
    expect(codes).toContain('RAW_EMP_ID');
    expect(codes).toContain('RAW_PHONE');
    expect(codes).toContain('RAW_AUTH_TOKEN');
  });

  it('flags raw IPv4 while ignoring software version numbers', () => {
    expect(lintOfficerText('Client version 10.2.3.4 upgraded.').safe).toBe(true);
    const bad = lintOfficerText('Connect to host 192.168.10.24 directly.');
    expect(bad.findings.some((f) => f.code === 'RAW_IPV4')).toBe(true);
  });

  it('blocks CRLF injection, XSS markup, template delimiters, and BiDi overrides', () => {
    const res = lintOfficerText('Hello\r\n<script>alert(1)</script> {{user}} \u202E', {
      allowNewlines: false,
    });
    const codes = res.findings.map((f) => f.code);
    expect(codes).toContain('CRLF_INJECTION');
    expect(codes).toContain('XSS_PATTERN');
    expect(codes).toContain('TEMPLATE_INJECTION');
    expect(codes).toContain('BIDI_OVERRIDE');
  });

  it('computes accurate line diff additions and removals', () => {
    const diff = computeLineDiff('line1\nold\nline3', 'line1\nnew\nline3');
    expect(diff).toEqual([
      { type: 'same', text: 'line1' },
      { type: 'removed', text: 'old' },
      { type: 'added', text: 'new' },
      { type: 'same', text: 'line3' },
    ]);
  });
});

describe('ComplaintPulseClient HTTP & caching semantics', () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal('fetch', fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('caches ETag and serves cached payload on 304 Not Modified', async () => {
    const client = new ComplaintPulseClient({
      getToken: () => 'tok-1',
      getOfficerId: () => 'off-1',
    });
    const payload = {
      department_scope: 'NETWORK',
      total_complaints: 4,
      by_routing_status: {},
      by_priority_level: {},
      pending_sop_drafts: 1,
      active_spike_alerts: 0,
    };
    fetchMock
      .mockResolvedValueOnce(jsonRes(payload, 200, { ETag: '"etag-abc"' }))
      .mockResolvedValueOnce(new Response(null, { status: 304 }));

    const first = await client.getQueueSummary();
    const second = await client.getQueueSummary();

    expect(first.fromCache).toBe(false);
    expect(second.fromCache).toBe(true);
    expect(second.data).toEqual(payload);
    const secondHeaders = fetchMock.mock.calls[1][1]?.headers as Record<string, string>;
    expect(secondHeaders['If-None-Match']).toBe('"etag-abc"');
  });

  it('isolates ETag cache per officer_id and wipes cleanly on clearCache()', async () => {
    let oid = 'officer-a';
    const client = new ComplaintPulseClient({
      getToken: () => 'tok',
      getOfficerId: () => oid,
    });
    fetchMock
      .mockResolvedValueOnce(jsonRes({ total_complaints: 1 }, 200, { ETag: '"a1"' }))
      .mockResolvedValueOnce(jsonRes({ total_complaints: 9 }, 200, { ETag: '"b1"' }));

    await client.getQueueSummary();
    oid = 'officer-b';
    const resB = await client.getQueueSummary();
    const bHeaders = fetchMock.mock.calls[1][1]?.headers as Record<string, string>;
    expect(bHeaders['If-None-Match']).toBeUndefined();
    expect(resB.data.total_complaints).toBe(9);
    expect(client.cacheSize()).toBe(2);
    client.clearCache();
    expect(client.cacheSize()).toBe(0);
  });

  it('invokes onUnauthorized and clears cache on 401 response', async () => {
    const onUnauthorized = vi.fn();
    const client = new ComplaintPulseClient({
      getToken: () => 'expired',
      getOfficerId: () => 'off-1',
      onUnauthorized,
    });
    fetchMock
      .mockResolvedValueOnce(jsonRes({ total_complaints: 2 }, 200, { ETag: '"e1"' }))
      .mockResolvedValueOnce(
        jsonRes({ error_code: 'TOKEN_REVOKED', message: 'Session revoked' }, 401),
      );

    await client.getQueueSummary();
    await expect(client.getQueueSummary()).rejects.toMatchObject({ status: 401 });
    expect(onUnauthorized).toHaveBeenCalledTimes(1);
    expect(client.cacheSize()).toBe(0);
  });

  it('parses Retry-After header on 423 lockout responses', async () => {
    const client = new ComplaintPulseClient();
    fetchMock.mockResolvedValueOnce(
      jsonRes(
        { error_code: 'ACCOUNT_LOCKED', message: 'Too many attempts' },
        423,
        { 'Retry-After': '45' },
      ),
    );
    await expect(client.login('bad', 'pw')).rejects.toEqual(
      expect.objectContaining<Partial<ApiError>>({
        status: 423,
        errorCode: 'ACCOUNT_LOCKED',
        retryAfterSeconds: 45,
      }),
    );
  });

  it('sends If-Match header on draft decisions and overrides', async () => {
    const client = new ComplaintPulseClient({ getToken: () => 'tok' });
    fetchMock.mockResolvedValueOnce(jsonRes({ draft_id: 7, action: 'APPROVE', etag: '"v2"' }));
    await client.submitDraftDecision(7, { action: 'APPROVE', reason: 'Looks good' }, '"v1"');
    const headers = fetchMock.mock.calls[0][1]?.headers as Record<string, string>;
    expect(headers['If-Match']).toBe('"v1"');
    expect(headers['X-Request-ID']).toBeTruthy();
  });

  it('attaches automatic Idempotency-Key on governance mutations', async () => {
    const client = new ComplaintPulseClient({ getToken: () => 'tok' });
    fetchMock.mockResolvedValueOnce(
      jsonRes({ overall_status: 'HEALTHY', retrain_scope: 'NONE', cluster_psi: 0.01, dept_jsd: 0.01, outage_disambiguation_applied: false }),
    );
    await client.evaluateDrift(48, true);
    const headers = fetchMock.mock.calls[0][1]?.headers as Record<string, string>;
    expect(headers['Idempotency-Key']).toBeTruthy();
  });
});
