import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { App } from '../App';
import { TicketDetailDrawer } from '../components/TicketDetailDrawer';
import { ToastProvider } from '../components/ToastProvider';
import { AuthProvider } from '../context/AuthContext';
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
  engine_version: 'v2',
};

const EMPTY_ENT_QUEUE = {
  items: [],
  total_count: 0,
  query_ms: 0.4,
  kpis: {
    total_live_emails: 0,
    active_issue_clusters: 0,
    needs_review_or_escalated: 0,
    active_spike_alerts: 0,
    resolved_or_approved_today: 0,
  },
  by_department: { IT_ACCESS: 0, NETWORK: 0, APPLICATION: 0, SECURITY: 0, PAYMENT: 0, NON_IT: 0 },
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

function renderDrawer(detail: TicketDetail) {
  return render(
    <AuthProvider>
      <ToastProvider>
        <TicketDetailDrawer complaintId={detail.complaint_id} onClose={vi.fn()} onTicketUpdated={vi.fn()} />
      </ToastProvider>
    </AuthProvider>,
  );
}

describe('7-Role Auth, RBAC isolation, QueuePage & TicketDetailDrawer', () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    apiClient.clearCache();
    fetchMock.mockReset();
    vi.stubGlobal('fetch', fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('displays lockout countdown banner on 429 ACCOUNT_LOCKED login response', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/ready')) return jsonRes(READY);
      if (url.includes('/auth/login')) {
        return jsonRes(
          { code: 'ACCOUNT_LOCKED', message: 'Locked for brute force' },
          429,
          { 'Retry-After': '300' },
        );
      }
      return jsonRes({}, 404);
    });

    render(<App />);
    await user.type(screen.getByLabelText(/Username/i), 'pay_officer');
    await user.type(screen.getByLabelText(/Password/i), 'wrong');
    await user.click(screen.getByRole('button', { name: /^Sign In$/i }));

    expect(await screen.findByText(/Account Temporarily Locked/i)).toBeInTheDocument();
    expect(screen.getByText(/Retry permitted in 300s/i)).toBeInTheDocument();
  });

  it('renders all 7 quick-access role buttons on LoginScreen', async () => {
    fetchMock.mockResolvedValueOnce(jsonRes(READY));
    render(<App />);
    expect(await screen.findByRole('button', { name: /System Admin/i })).toBeInTheDocument();
    for (const label of ['IT Access', 'Network', 'Application', 'Security', 'Payment', 'Non-IT']) {
      expect(screen.getByRole('button', { name: new RegExp(label, 'i') })).toBeInTheDocument();
    }
  });

  it('isolates department officer from admin navigation tabs and exposes SOP Playbooks', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/ready')) return jsonRes(READY);
      if (url.includes('/auth/login')) {
        return jsonRes({
          access_token: 'jwt-pay',
          token_type: 'bearer',
          expires_in_seconds: 14400,
          officer: {
            officer_id: 'pay-1',
            db_officer_id: 5,
            username: 'pay_officer',
            full_name: 'Payment Officer',
            role: 'ROLE_PAYMENT',
            department: 'PAYMENT',
          },
        });
      }
      return jsonRes(EMPTY_ENT_QUEUE);
    });

    render(<App />);
    await user.click(screen.getByRole('button', { name: /Payment/i }));

    expect(await screen.findByRole('button', { name: /SOP Playbooks/i })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Governance & Audit/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Live Ingestion/i })).not.toBeInTheDocument();
  });

  it('exposes admin tabs for System Admin and logs out cleanly', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/ready')) return jsonRes(READY);
      if (url.includes('/auth/login')) {
        return jsonRes({
          access_token: 'jwt-admin',
          token_type: 'bearer',
          expires_in_seconds: 14400,
          officer: {
            officer_id: 'adm-1',
            db_officer_id: 4,
            username: 'triage_admin',
            full_name: 'System Admin',
            role: 'ROLE_TRIAGE_ADMIN',
            department: null,
          },
        });
      }
      if (url.includes('/auth/logout')) return jsonRes({ logged_out: true });
      return jsonRes(EMPTY_ENT_QUEUE);
    });

    render(<App />);
    await user.click(screen.getByRole('button', { name: /System Admin/i }));

    expect(await screen.findByRole('button', { name: /Governance & Audit/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Live Ingestion & Diagnostics/i })).toBeInTheDocument();

    // Open profile dropdown and logout
    await user.click(screen.getByRole('button', { name: /Admin • All Departments/i }));
    await user.click(await screen.findByRole('menuitem', { name: /Logout/i }));
    await waitFor(() => expect(screen.getByText(/Officer Sign-In/i)).toBeInTheDocument());
  });

  it('renders pure SVG CRS chart and Priority gauge inside TicketDetailDrawer', async () => {
    fetchMock
      .mockResolvedValueOnce(jsonRes(SAMPLE_DETAIL, 200, { ETag: '"t-42"' }))
      .mockResolvedValueOnce(jsonRes({ sender_masked: 'u***@nexora.example', department: 'NETWORK' }));
    renderDrawer(SAMPLE_DETAIL);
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
    fetchMock
      .mockResolvedValueOnce(jsonRes(holdDetail, 200, { ETag: '"t-hold"' }))
      .mockResolvedValueOnce(jsonRes({ sender_masked: 'u***@nexora.example', department: 'SECURITY' }));
    renderDrawer(holdDetail);

    const approveBtn = await screen.findByRole('button', { name: /Approve & Send Reply/i });
    expect(approveBtn).toBeDisabled();

    await user.click(screen.getByRole('checkbox', { name: /I acknowledge the SECURITY_HOLD_ESCALATION/i }));
    expect(approveBtn).toBeEnabled();
  });

  it('blocks Save Draft Only when pre-flight linter detects raw PII or XSS', async () => {
    const user = userEvent.setup();
    fetchMock
      .mockResolvedValueOnce(jsonRes(SAMPLE_DETAIL, 200, { ETag: '"t-42"' }))
      .mockResolvedValueOnce(jsonRes({ sender_masked: 'u***@nexora.example', department: 'NETWORK' }));
    renderDrawer(SAMPLE_DETAIL);

    await user.click(await screen.findByRole('button', { name: /Edit Draft/i }));
    const bodyBox = screen.getByLabelText(/Edited Draft Body/i);
    await user.type(bodyBox, ' Contact victim@external.com <script>bad</script>');

    expect(await screen.findByText(/RAW_EMAIL/i)).toBeInTheDocument();
    expect(screen.getByText(/XSS_PATTERN/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Save Draft Only/i })).toBeDisabled();
  });

  it('renders original-vs-edited diff preview cleanly', async () => {
    const user = userEvent.setup();
    fetchMock
      .mockResolvedValueOnce(jsonRes(SAMPLE_DETAIL, 200, { ETag: '"t-42"' }))
      .mockResolvedValueOnce(jsonRes({ sender_masked: 'u***@nexora.example', department: 'NETWORK' }));
    renderDrawer(SAMPLE_DETAIL);

    await user.click(await screen.findByRole('button', { name: /Edit Draft/i }));
    await user.click(screen.getByRole('button', { name: /Diff Preview/i }));
    expect(await screen.findByText(/Original vs Edited Diff/i)).toBeInTheDocument();
  });
});
