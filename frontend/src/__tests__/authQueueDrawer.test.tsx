import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { App } from '../App';
import { TicketDetailDrawer } from '../components/TicketDetailDrawer';
import { ToastProvider } from '../components/ToastProvider';
import { apiClient } from '../api/client';
import type { TicketDetail } from '../types/api';

function jsonRes(body: unknown, status = 200, headers?: Record<string, string>): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', ...(headers ?? {}) },
  });
}

const READY = {
  status: 'READY',
  is_draining: false,
  engine_status: 'READY',
  offline_mode_enforced: true,
  artifact_count: 10,
  db_journal_mode: 'wal',
  db_integrity_ok: true,
  admission: {},
  request_id: 'r1',
};

const QUEUE_SUMMARY = {
  department_scope: 'NETWORK',
  total_complaints: 12,
  by_routing_status: { AUTO_ROUTED: 10 },
  by_priority_level: { P1: 2, P2: 4, P3: 6 },
  pending_sop_drafts: 3,
  active_spike_alerts: 1,
};

const SAMPLE_DETAIL: TicketDetail = {
  complaint_id: 42,
  email_id: 100,
  masked_subject: 'VPN timeout with DNS failure',
  masked_body: 'AnyConnect drops after MFA prompt for user [EMAIL].',
  predicted_dept: 'NETWORK',
  final_dept: 'NETWORK',
  routing_status: 'AUTO_ROUTED',
  priority_level: 'P1',
  priority_score: 88.4,
  priority_breakdown: {
    crs_scores: { IT_ACCESS: 0.12, NETWORK: 0.79, APPLICATION: 0.09 },
    margin: 0.67,
    entropy: 0.42,
    sla_target_minutes: 30,
  },
  ticket_status: 'OPEN',
  max_centroid_sim: 0.84,
  created_at: '2026-12-23T08:00:00Z',
  updated_at: '2026-12-23T08:05:00Z',
  draft: {
    draft_id: 99,
    sop_id: 5,
    draft_mode: 'STANDARD_SOP_GROUNDED',
    draft_text: 'Step 1: Flush DNS cache.\nStep 2: Reconnect AnyConnect.',
    similarity_score: 0.82,
    officer_approved: false,
    created_at: '2026-12-23T08:01:00Z',
  },
  audit_logs: [
    {
      log_id: 1,
      action_type: 'ROUTED',
      old_value: null,
      new_value: 'NETWORK',
      reason: 'CRS auto-route',
      timestamp: '2026-12-23T08:00:01Z',
    },
  ],
};

function urlOf(input: RequestInfo | URL): string {
  return typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
}

describe('Auth, RBAC isolation, QueuePage & TicketDetailDrawer', () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    apiClient.clearCache();
    fetchMock.mockReset();
    vi.stubGlobal('fetch', fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('displays 423 lockout countdown banner on login rate-limit', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/ready')) return jsonRes(READY);
      if (url.includes('/auth/login')) {
        return jsonRes(
          { error_code: 'ACCOUNT_LOCKED', message: 'Locked for brute force' },
          423,
          { 'Retry-After': '30' },
        );
      }
      return jsonRes({}, 404);
    });

    render(<App />);
    await user.type(screen.getByLabelText(/Username/i), 'acc_officer');
    await user.type(screen.getByLabelText(/Password/i), 'wrong');
    await user.click(screen.getByRole('button', { name: /^Sign In$/i }));

    expect(await screen.findByText(/Account Temporarily Locked \(423\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Retry permitted in 30s/i)).toBeInTheDocument();
  });

  it('isolates department officer from admin navigation tabs and locks scope badge', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/ready')) return jsonRes(READY);
      if (url.includes('/auth/login')) {
        return jsonRes({
          access_token: 'jwt-net',
          token_type: 'bearer',
          expires_in_seconds: 1800,
          officer: {
            officer_id: 'net-1',
            db_officer_id: 2,
            username: 'net_officer',
            full_name: 'Net Officer',
            role: 'ROLE_NETWORK',
            department: 'NETWORK',
          },
        });
      }
      if (url.includes('/queue/summary')) return jsonRes(QUEUE_SUMMARY);
      if (url.includes('/tickets?')) {
        return jsonRes({
          items: [],
          page_size: 20,
          has_more: false,
          next_cursor: null,
          total_count: 0,
          pagination_mode: 'KEYSET',
          query_ms: 0.7,
          department_scope: 'NETWORK',
        });
      }
      if (url.includes('/ops/activity-feed')) {
        return jsonRes({ department_scope: 'NETWORK', items: [], count: 0 });
      }
      return jsonRes({}, 200);
    });

    render(<App />);
    await user.click(screen.getByRole('button', { name: /Network Officer/i }));

    expect(await screen.findByText(/Locked Scope: NETWORK/i)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Governance & Rollback/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Intake & Outage Replay/i })).not.toBeInTheDocument();
  });

  it('exposes admin tabs for TRIAGE_ADMIN and wipes cache on logout', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/ready')) return jsonRes(READY);
      if (url.includes('/auth/login')) {
        return jsonRes({
          access_token: 'jwt-admin',
          token_type: 'bearer',
          expires_in_seconds: 1800,
          officer: {
            officer_id: 'adm-1',
            db_officer_id: 4,
            username: 'triage_admin',
            full_name: 'Admin',
            role: 'ROLE_TRIAGE_ADMIN',
            department: null,
          },
        });
      }
      if (url.includes('/queue/summary')) {
        return jsonRes(QUEUE_SUMMARY, 200, { ETag: '"qs-1"' });
      }
      if (url.includes('/tickets?')) {
        return jsonRes({
          items: [],
          page_size: 20,
          has_more: false,
          next_cursor: null,
          total_count: 0,
          pagination_mode: 'KEYSET',
          query_ms: 0.4,
          department_scope: 'ALL',
        });
      }
      if (url.includes('/ops/activity-feed')) {
        return jsonRes({ department_scope: 'ALL', items: [], count: 0 });
      }
      if (url.includes('/auth/logout')) return jsonRes({ logged_out: true });
      return jsonRes({}, 200);
    });

    render(<App />);
    await user.click(screen.getByRole('button', { name: /Triage Command Admin/i }));

    expect(await screen.findByRole('button', { name: /Governance & Rollback/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Intake & Outage Replay/i })).toBeInTheDocument();
    await waitFor(() => expect(apiClient.cacheSize()).toBeGreaterThan(0));

    await user.click(screen.getByRole('button', { name: /Logout/i }));
    expect(await screen.findByText(/Officer Sign-In/i)).toBeInTheDocument();
    expect(apiClient.cacheSize()).toBe(0);
  });

  it('supports keyset Next/Prev pagination on QueuePage', async () => {
    const user = userEvent.setup();
    const seenCursors: Array<string | null> = [];
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/ready')) return jsonRes(READY);
      if (url.includes('/auth/login')) {
        return jsonRes({
          access_token: 'jwt-net',
          token_type: 'bearer',
          expires_in_seconds: 1800,
          officer: {
            officer_id: 'net-1',
            db_officer_id: 2,
            username: 'net_officer',
            full_name: 'Net Officer',
            role: 'ROLE_NETWORK',
            department: 'NETWORK',
          },
        });
      }
      if (url.includes('/queue/summary')) return jsonRes(QUEUE_SUMMARY);
      if (url.includes('/tickets?')) {
        const u = new URL(url, 'http://localhost');
        const c = u.searchParams.get('cursor');
        seenCursors.push(c);
        return jsonRes({
          items: [
            {
              complaint_id: c ? 10 : 20,
              masked_subject: c ? 'Page 2 Ticket' : 'Page 1 Ticket',
              predicted_dept: 'NETWORK',
              final_dept: 'NETWORK',
              routing_status: 'AUTO_ROUTED',
              priority_level: 'P2',
              priority_score: 62,
              ticket_status: 'OPEN',
              max_centroid_sim: 0.77,
              created_at: '2026-12-23T08:00:00Z',
            },
          ],
          page_size: 20,
          has_more: !c,
          next_cursor: c ? null : 'cur-page-2',
          total_count: null,
          pagination_mode: 'KEYSET',
          query_ms: 0.9,
          department_scope: 'NETWORK',
        });
      }
      if (url.includes('/ops/activity-feed')) {
        return jsonRes({ department_scope: 'NETWORK', items: [], count: 0 });
      }
      return jsonRes({}, 200);
    });

    render(<App />);
    await user.click(screen.getByRole('button', { name: /Network Officer/i }));
    expect(await screen.findByText('Page 1 Ticket')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Next/i }));
    expect(await screen.findByText('Page 2 Ticket')).toBeInTheDocument();
    expect(seenCursors).toContain('cur-page-2');

    await user.click(screen.getByRole('button', { name: /Prev/i }));
    expect(await screen.findByText('Page 1 Ticket')).toBeInTheDocument();
  });

  it('toggles Live/Paused polling state cleanly in QueuePage', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/ready')) return jsonRes(READY);
      if (url.includes('/auth/login')) {
        return jsonRes({
          access_token: 'jwt-net',
          token_type: 'bearer',
          expires_in_seconds: 1800,
          officer: {
            officer_id: 'net-1',
            db_officer_id: 2,
            username: 'net_officer',
            full_name: 'Net Officer',
            role: 'ROLE_NETWORK',
            department: 'NETWORK',
          },
        });
      }
      if (url.includes('/queue/summary')) return jsonRes(QUEUE_SUMMARY);
      if (url.includes('/tickets?')) {
        return jsonRes({
          items: [],
          page_size: 20,
          has_more: false,
          next_cursor: null,
          total_count: 0,
          pagination_mode: 'KEYSET',
          query_ms: 0.4,
          department_scope: 'NETWORK',
        });
      }
      if (url.includes('/ops/activity-feed')) {
        return jsonRes({ department_scope: 'NETWORK', items: [], count: 0 });
      }
      return jsonRes({}, 200);
    });

    render(<App />);
    await user.click(screen.getByRole('button', { name: /Network Officer/i }));
    const liveBtn = await screen.findByRole('button', { name: /Live/i });
    await user.click(liveBtn);
    expect(await screen.findByRole('button', { name: /Paused/i })).toBeInTheDocument();
  });

  it('renders pure SVG CRS chart and Priority gauge inside TicketDetailDrawer', async () => {
    fetchMock.mockResolvedValueOnce(jsonRes(SAMPLE_DETAIL, 200, { ETag: '"t-42"' }));
    render(
      <ToastProvider>
        <TicketDetailDrawer complaintId={42} onClose={vi.fn()} onTicketUpdated={vi.fn()} />
      </ToastProvider>,
    );
    expect(
      await screen.findByRole('img', { name: /Composite Routing Score probabilities/i }),
    ).toBeInTheDocument();
    expect(screen.getByRole('img', { name: /Priority severity gauge/i })).toBeInTheDocument();
    expect(screen.getByText(/Zero auto-send enabled/i)).toBeInTheDocument();
  });

  it('enforces mandatory SECURITY_HOLD_ESCALATION checkbox gate', async () => {
    const user = userEvent.setup();
    const holdDetail: TicketDetail = {
      ...SAMPLE_DETAIL,
      draft: {
        ...SAMPLE_DETAIL.draft!,
        draft_mode: 'SECURITY_HOLD_ESCALATION',
      },
    };
    fetchMock.mockResolvedValueOnce(jsonRes(holdDetail, 200, { ETag: '"t-hold"' }));
    render(
      <ToastProvider>
        <TicketDetailDrawer complaintId={42} onClose={vi.fn()} onTicketUpdated={vi.fn()} />
      </ToastProvider>,
    );

    const approveBtn = await screen.findByRole('button', { name: /Approve Draft/i });
    expect(approveBtn).toBeDisabled();

    await user.click(screen.getByRole('checkbox', { name: /I acknowledge the SECURITY_HOLD_ESCALATION/i }));
    expect(approveBtn).toBeEnabled();
  });

  it('blocks Edit & Approve when pre-flight linter detects raw PII or XSS', async () => {
    const user = userEvent.setup();
    fetchMock.mockResolvedValueOnce(jsonRes(SAMPLE_DETAIL, 200, { ETag: '"t-42"' }));
    render(
      <ToastProvider>
        <TicketDetailDrawer complaintId={42} onClose={vi.fn()} onTicketUpdated={vi.fn()} />
      </ToastProvider>,
    );

    await user.click(await screen.findByRole('button', { name: /Edit Draft/i }));
    const bodyBox = screen.getByLabelText(/Edited Draft Body/i);
    await user.type(bodyBox, ' Contact victim@external.com <script>bad</script>');

    expect(await screen.findByText(/RAW_EMAIL/i)).toBeInTheDocument();
    expect(screen.getByText(/XSS_PATTERN/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Edit & Approve/i })).toBeDisabled();
  });

  it('renders original-vs-edited diff preview cleanly', async () => {
    const user = userEvent.setup();
    fetchMock.mockResolvedValueOnce(jsonRes(SAMPLE_DETAIL, 200, { ETag: '"t-42"' }));
    render(
      <ToastProvider>
        <TicketDetailDrawer complaintId={42} onClose={vi.fn()} onTicketUpdated={vi.fn()} />
      </ToastProvider>,
    );

    await user.click(await screen.findByRole('button', { name: /Edit Draft/i }));
    const bodyBox = screen.getByLabelText(/Edited Draft Body/i);
    await user.clear(bodyBox);
    await user.type(bodyBox, 'Clean updated step.');
    await user.click(screen.getByRole('button', { name: /Diff Preview/i }));

    expect(await screen.findByText(/Original vs Edited Diff/i)).toBeInTheDocument();
    expect(screen.getByText(/\+ Clean updated step\./i)).toBeInTheDocument();
  });

  it('shows 409 conflict recovery banner and reloads latest ticket state', async () => {
    const user = userEvent.setup();
    fetchMock
      .mockResolvedValueOnce(jsonRes(SAMPLE_DETAIL, 200, { ETag: '"v1"' }))
      .mockResolvedValueOnce(
        jsonRes({ error_code: 'STALE_ETAG', message: 'Ticket updated elsewhere' }, 409),
      )
      .mockResolvedValueOnce(jsonRes({ ...SAMPLE_DETAIL, ticket_status: 'IN_PROGRESS' }, 200, { ETag: '"v2"' }));

    render(
      <ToastProvider>
        <TicketDetailDrawer complaintId={42} onClose={vi.fn()} onTicketUpdated={vi.fn()} />
      </ToastProvider>,
    );

    await user.click(await screen.findByRole('button', { name: /Approve Draft/i }));
    expect(await screen.findByText(/Conflict \(409 STALE_ETAG\)/i)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Reload Latest/i }));
    expect(await screen.findByText('IN_PROGRESS')).toBeInTheDocument();
  });

  it('guards unsaved edits when pressing Escape and closes after Discard', async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    fetchMock.mockResolvedValueOnce(jsonRes(SAMPLE_DETAIL, 200, { ETag: '"v1"' }));

    render(
      <ToastProvider>
        <TicketDetailDrawer complaintId={42} onClose={onClose} onTicketUpdated={vi.fn()} />
      </ToastProvider>,
    );

    await user.click(await screen.findByRole('button', { name: /Edit Draft/i }));
    await user.type(screen.getByLabelText(/Edited Draft Body/i), ' modified');
    await user.keyboard('{Escape}');

    expect(await screen.findByText(/You have unsaved edits/i)).toBeInTheDocument();
    expect(onClose).not.toHaveBeenCalled();

    await user.click(screen.getByRole('button', { name: /Discard & Close/i }));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('submits ticket override with If-Match header and refreshes timeline', async () => {
    const user = userEvent.setup();
    const onUpdated = vi.fn();
    fetchMock
      .mockResolvedValueOnce(jsonRes(SAMPLE_DETAIL, 200, { ETag: '"v1"' }))
      .mockResolvedValueOnce(
        jsonRes({
          complaint_id: 42,
          old_department: 'NETWORK',
          new_department: 'IT_ACCESS',
          old_priority_level: 'P1',
          new_priority_level: 'P2',
          etag: '"v2"',
          request_id: 'req-ovr',
        }),
      )
      .mockResolvedValueOnce(
        jsonRes({ ...SAMPLE_DETAIL, final_dept: 'IT_ACCESS', priority_level: 'P2' }, 200, {
          ETag: '"v2"',
        }),
      );

    render(
      <ToastProvider>
        <TicketDetailDrawer complaintId={42} onClose={vi.fn()} onTicketUpdated={onUpdated} />
      </ToastProvider>,
    );

    await user.type(await screen.findByLabelText(/Override reason/i), 'AD lock root cause');
    await user.click(screen.getByRole('button', { name: /Submit Override/i }));

    await waitFor(() => expect(onUpdated).toHaveBeenCalledTimes(1));
    const overrideHeaders = fetchMock.mock.calls[1][1]?.headers as Record<string, string>;
    expect(overrideHeaders['If-Match']).toBe('"v1"');
  });

  it('sends detail.draft_etag on draft decisions distinct from ticket ETag header', async () => {
    const user = userEvent.setup();
    const withDraftEtag: TicketDetail = {
      ...SAMPLE_DETAIL,
      draft_etag: '"draft-only-etag"',
    };
    fetchMock
      .mockResolvedValueOnce(jsonRes(withDraftEtag, 200, { ETag: '"ticket-only-etag"' }))
      .mockResolvedValueOnce(
        jsonRes(
          {
            draft_id: 99,
            complaint_id: 42,
            action: 'APPROVE',
            previous_status: 'PENDING_APPROVAL',
            new_status: 'APPROVED',
            officer_approved: true,
            security_hold_acknowledged: false,
            draft_text: 'Step 1',
            etag: '"draft-etag-v2"',
            auto_send_attempted: false,
            request_id: 'r-d1',
          },
          200,
          { ETag: '"draft-etag-v2"' },
        ),
      )
      .mockResolvedValueOnce(
        jsonRes({ ...withDraftEtag, draft: { ...withDraftEtag.draft!, officer_approved: true } }, 200, {
          ETag: '"ticket-etag-v2"',
        }),
      );

    render(
      <ToastProvider>
        <TicketDetailDrawer complaintId={42} onClose={vi.fn()} onTicketUpdated={vi.fn()} />
      </ToastProvider>,
    );

    await user.click(await screen.findByRole('button', { name: /Approve Draft/i }));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(3));
    const decisionHeaders = fetchMock.mock.calls[1][1]?.headers as Record<string, string>;
    expect(decisionHeaders['If-Match']).toBe('"draft-only-etag"');
    const decisionBody = JSON.parse(String(fetchMock.mock.calls[1][1]?.body)) as { expected_status?: string };
    expect(decisionBody.expected_status).toBe('PENDING_APPROVAL');
  });

  it('invalidates officer GET ETag cache after draft approval so reload sends no stale If-None-Match', async () => {
    const user = userEvent.setup();
    const withDraftEtag: TicketDetail = {
      ...SAMPLE_DETAIL,
      draft_etag: '"draft-e1"',
    };
    fetchMock
      .mockResolvedValueOnce(jsonRes(withDraftEtag, 200, { ETag: '"ticket-e1"' }))
      .mockResolvedValueOnce(
        jsonRes(
          {
            draft_id: 99,
            complaint_id: 42,
            action: 'APPROVE',
            previous_status: 'PENDING_APPROVAL',
            new_status: 'APPROVED',
            officer_approved: true,
            security_hold_acknowledged: false,
            draft_text: 'Step 1',
            etag: '"draft-e2"',
            auto_send_attempted: false,
            request_id: 'r-d2',
          },
          200,
          { ETag: '"draft-e2"' },
        ),
      )
      .mockResolvedValueOnce(
        jsonRes({ ...withDraftEtag, draft: { ...withDraftEtag.draft!, officer_approved: true } }, 200, {
          ETag: '"ticket-e2"',
        }),
      );

    render(
      <ToastProvider>
        <TicketDetailDrawer complaintId={42} onClose={vi.fn()} onTicketUpdated={vi.fn()} />
      </ToastProvider>,
    );

    await user.click(await screen.findByRole('button', { name: /Approve Draft/i }));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(3));
    const reloadHeaders = fetchMock.mock.calls[2][1]?.headers as Record<string, string>;
    expect(reloadHeaders['If-None-Match']).toBeUndefined();
    expect(apiClient.cacheSize()).toBe(1);
  });
});
