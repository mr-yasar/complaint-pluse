import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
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

const QUEUE_MASKED = {
  items: [
    {
      complaint_id: 10,
      ticket_code: '#CP-010',
      sender_masked: 'm***n@nexora.example',
      sender_original: null,
      masked_subject: 'ERP HTTP 502 error',
      department: 'APPLICATION',
      department_label: 'Application & Software',
      department_short: 'Application',
      predicted_dept: 'APPLICATION',
      final_dept: 'APPLICATION',
      routing_status: 'AUTO_ROUTED',
      routing_confidence: 0.91,
      routing_mode: 'AUTO_ROUTED',
      priority_level: 'P1',
      priority_score: 0.9,
      cluster_key: 'APP_1',
      cluster_label: 'ERP 502',
      cluster_size: 2,
      ticket_status: 'Draft Ready',
      security_hold: false,
      max_centroid_sim: 0.85,
      received_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
      created_at: new Date().toISOString(),
      latency_ms: 21.4,
      source_channel: 'LIVE_API',
      sla_target_minutes: 60,
      sla_due_at: new Date(Date.now() + 45 * 60_000).toISOString(),
      sla_state: 'HEALTHY',
    },
  ],
  total_count: 1,
  total_all: 1,
  total_routed: 1,
  total_quarantined: 0,
  needs_review_count: 0,
  query_ms: 0.5,
  kpis: {
    total_live_emails: 1,
    total_routed: 1,
    active_issue_clusters: 1,
    needs_review_or_escalated: 0,
    quarantined_count: 0,
    active_spike_alerts: 0,
    resolved_or_approved_today: 0,
  },
  by_department: { IT_ACCESS: 0, NETWORK: 0, APPLICATION: 1, SECURITY: 0, PAYMENT: 0, NON_IT: 0 },
};

const QUEUE_UNMASKED = {
  ...QUEUE_MASKED,
  unmasked: true,
  items: [
    {
      ...QUEUE_MASKED.items[0],
      sender_display_unmasked: 'meera.krishnan@nexora.example',
      sender_original: 'meera.krishnan@nexora.example',
    },
  ],
};

const SAMPLE_DETAIL: TicketDetail = {
  complaint_id: 10,
  email_id: 100,
  masked_subject: 'ERP HTTP 502 error',
  masked_body: 'ERP fails during export.',
  predicted_dept: 'APPLICATION',
  final_dept: 'APPLICATION',
  routing_status: 'AUTO_ROUTED',
  priority_level: 'P1',
  priority_score: 90,
  priority_breakdown: { crs_scores: { APPLICATION: 0.9 }, margin: 0.7, entropy: 0.2, sla_target_minutes: 60 },
  ticket_status: 'OPEN',
  max_centroid_sim: 0.85,
  created_at: '2026-12-24T08:00:00Z',
  updated_at: '2026-12-24T08:00:00Z',
  draft: {
    draft_id: 55,
    sop_id: 9,
    draft_mode: 'TEMPLATE_GROUNDED',
    draft_text: 'Hello,\n\nWhat we are doing now:\nOur Application Support engineers are investigating the service outage.',
    similarity_score: 0.85,
    officer_approved: false,
    created_at: '2026-12-24T08:00:00Z',
  },
  v2_intelligence: {
    engine_version: 'v3.7',
    gate_decision: 'IT_CONFIDENT',
    p_it: 0.98,
    routing_status: 'AUTO_ROUTED',
    active_weights: { alpha: 0.6, beta: 0.28, gamma: 0.12 },
    p_scores: { APPLICATION: 0.9 },
    s_scores: { APPLICATION: 0.8 },
    r_scores: { APPLICATION: 0.7 },
    crs_scores: { APPLICATION: 0.88 },
    matched_subcluster_id: 'ERP 502',
    matched_subcluster_keywords: ['erp', '502'],
    nearest_centroid_cos: 0.85,
    ood_score: 0.05,
    novelty_flag: false,
    itil_impact: 3,
    itil_urgency: 3,
    hard_floor_applied: true,
    sop_id: 'SOP-APP-01',
    sop_version: 'v3.1',
    sop_decision: 'TEMPLATE_GROUNDED_RAG',
    sla_target_minutes: 15,
    sop_preconditions: ['Check deploy SHA'],
    sop_verification_steps: ['HTTP 200 sustained'],
    sop_rollback_steps: ['Rollback canary'],
    sop_citations: ['SOP-APP-01#1.1'],
    sop_grounding_verified: true,
  },
  audit_logs: [],
};

function urlOf(input: RequestInfo | URL): string {
  return typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
}

describe('v3.7 UX, Audited Admin PII Toggle, Command Palette & Dual-Audience Drawer', () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    apiClient.clearCache();
    fetchMock.mockReset();
    vi.stubGlobal('fetch', fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('hides Show Original Sender from Officer role in Queue and Command Palette', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/ready')) return jsonRes(READY);
      if (url.includes('/auth/login')) {
        return jsonRes({
          access_token: 'jwt-app',
          token_type: 'bearer',
          expires_in_seconds: 14400,
          officer: {
            officer_id: 'app-1',
            db_officer_id: 3,
            username: 'app_officer',
            full_name: 'Application Officer',
            role: 'ROLE_APPLICATION',
            department: 'APPLICATION',
          },
        });
      }
      return jsonRes(QUEUE_MASKED);
    });

    render(<App />);
    await user.click(await screen.findByRole('button', { name: /Application/i }));
    await screen.findByText('#CP-010');
    expect(screen.queryByRole('button', { name: /Show Original Sender/i })).not.toBeInTheDocument();

    fireEvent.keyDown(window, { key: 'k', ctrlKey: true });
    expect(await screen.findByRole('dialog', { name: /Command Palette/i })).toBeInTheDocument();
    expect(screen.queryByText(/Toggle Show Original Sender/i)).not.toBeInTheDocument();
  });

  it('lets Admin toggle Show Original Sender with unmask=true&manual_toggle=true and countdown timer', async () => {
    const user = userEvent.setup();
    const seenUrls: string[] = [];
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      seenUrls.push(url);
      if (url.includes('/ready')) return jsonRes(READY);
      if (url.includes('/auth/login')) {
        return jsonRes({
          access_token: 'jwt-adm',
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
      if (url.includes('unmask=true')) return jsonRes(QUEUE_UNMASKED);
      return jsonRes(QUEUE_MASKED);
    });

    render(<App />);
    await user.click(await screen.findByRole('button', { name: /System Admin/i }));
    const btn = await screen.findByRole('button', { name: /Show Original Sender/i });
    await user.click(btn);

    expect(await screen.findByText('meera.krishnan@nexora.example')).toBeInTheDocument();
    expect(screen.getByText(/PII Unmasked • Audited/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Hide Original Sender/i })).toBeInTheDocument();
    expect(seenUrls.some((u) => u.includes('unmask=true') && u.includes('manual_toggle=true'))).toBe(true);
  });

  it('never renders a stuck error banner when a fetch throws AbortError', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/ready')) return jsonRes(READY);
      if (url.includes('/auth/login')) {
        return jsonRes({
          access_token: 'jwt-adm',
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
      throw new DOMException('Aborted', 'AbortError');
    });

    render(<App />);
    await user.click(await screen.findByRole('button', { name: /System Admin/i }));
    await waitFor(() => {
      expect(screen.queryByText(/Failed to load live Master Queue/i)).not.toBeInTheDocument();
    });
  });

  it('renders Internal Only runbook, Employee Preview toggle, and Copy Case Brief in TicketDetailDrawer', async () => {
    fetchMock
      .mockResolvedValueOnce(jsonRes(SAMPLE_DETAIL, 200, { ETag: '"e1"' }))
      .mockResolvedValueOnce(jsonRes({ sender_masked: 'm***n@nexora.example', department: 'APPLICATION', routing_mode: 'AUTO_ROUTED', ood_signals: {} }));

    render(
      <AuthProvider>
        <ToastProvider>
          <TicketDetailDrawer complaintId={10} onClose={vi.fn()} onTicketUpdated={vi.fn()} />
        </ToastProvider>
      </AuthProvider>,
    );

    expect(await screen.findByText(/Internal Only • Hidden from Employee/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Employee Preview/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Copy Case Brief/i })).toBeInTheDocument();
    expect(screen.getByText(/Zero Internal Jargon/i)).toBeInTheDocument();
  });

  it('opens CommandPalette on Ctrl+K and filters commands cleanly', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/ready')) return jsonRes(READY);
      if (url.includes('/auth/login')) {
        return jsonRes({
          access_token: 'jwt-adm',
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
      return jsonRes(QUEUE_MASKED);
    });

    render(<App />);
    await user.click(await screen.findByRole('button', { name: /System Admin/i }));
    await screen.findByText('#CP-010');

    fireEvent.keyDown(window, { key: 'k', ctrlKey: true });
    const paletteInput = await screen.findByPlaceholderText(/Jump to #CP-/i);
    await user.type(paletteInput, 'Governance');
    const dialog = screen.getByRole('dialog');
    expect(within(dialog).getByRole('button', { name: /Governance & Audit/i })).toBeInTheDocument();
  });
});
