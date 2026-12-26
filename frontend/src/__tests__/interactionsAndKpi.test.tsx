import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { App } from '../App';
import { apiClient } from '../api/client';

function jsonRes(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function urlOf(input: RequestInfo | URL): string {
  return typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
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

const NOW_ISO = new Date().toISOString();

const TICKET_APP = {
  complaint_id: 1051,
  ticket_code: '#CP-1051',
  sender_masked: 'm***n@nexora.example',
  sender_original: null,
  masked_subject: 'ERP HTTP 502 error',
  department: 'APPLICATION',
  department_label: 'Application & Software',
  department_short: 'Application',
  predicted_dept: 'APPLICATION',
  final_dept: 'APPLICATION',
  routing_status: 'AUTO_ROUTED',
  routing_confidence: 0.93,
  routing_mode: 'AUTO_ROUTED',
  priority_level: 'P2',
  priority_score: 0.72,
  cluster_key: 'APP_1',
  cluster_label: 'ERP Gateway',
  cluster_size: 2,
  ticket_status: 'Draft Ready',
  security_hold: false,
  max_centroid_sim: 0.86,
  received_at: NOW_ISO,
  updated_at: NOW_ISO,
  created_at: NOW_ISO,
  latency_ms: 14.2,
  source_channel: 'NEXORAMAIL_LIVE',
  sla_target_minutes: 60,
  sla_due_at: new Date(Date.now() + 45 * 60_000).toISOString(),
  sla_state: 'HEALTHY',
};

const TICKET_SEC_HOLD = {
  ...TICKET_APP,
  complaint_id: 1053,
  ticket_code: '#CP-1053',
  sender_masked: 'p***n@nexora.example',
  masked_subject: 'Ransomware note on shared drive',
  department: 'SECURITY',
  department_label: 'Security & InfoSec',
  department_short: 'Security',
  predicted_dept: 'SECURITY',
  final_dept: 'SECURITY',
  routing_status: 'SECURITY_HOLD',
  routing_confidence: 0.99,
  routing_mode: 'SECURITY_HOLD_ESCALATION',
  priority_level: 'P1',
  priority_score: 0.98,
  cluster_key: 'SEC_1',
  cluster_label: 'Ransomware Alert',
  cluster_size: 1,
  ticket_status: 'Security Hold',
  security_hold: true,
};

const TICKET_RESOLVED_TODAY = {
  ...TICKET_APP,
  complaint_id: 1054,
  ticket_code: '#CP-1054',
  sender_masked: 'd***r@nexora.example',
  masked_subject: 'Invoice reimbursement approved',
  department: 'PAYMENT',
  department_label: 'Payment & Billing',
  department_short: 'Payment',
  predicted_dept: 'PAYMENT',
  final_dept: 'PAYMENT',
  ticket_status: 'Resolved',
  sla_state: 'MET',
};

const ALL_TICKETS = [TICKET_APP, TICKET_SEC_HOLD, TICKET_RESOLVED_TODAY];

function buildQueuePayload(items = ALL_TICKETS) {
  return {
    items,
    total_count: items.length,
    total_all: ALL_TICKETS.length,
    total_routed: ALL_TICKETS.length,
    total_quarantined: 0,
    needs_review_count: 1,
    query_ms: 0.8,
    kpis: {
      total_live_emails: ALL_TICKETS.length,
      total_routed: ALL_TICKETS.length,
      active_issue_clusters: 3,
      needs_review_or_escalated: 1,
      quarantined_count: 0,
      active_spike_alerts: 1,
      resolved_or_approved_today: 1,
    },
    by_department: {
      IT_ACCESS: 0,
      NETWORK: 0,
      APPLICATION: 1,
      SECURITY: 1,
      PAYMENT: 1,
      NON_IT: 0,
    },
  };
}

const SPIKES_SUMMARY = {
  active_spikes: [],
  active_spike_count: 0,
  threshold_info: '3+ burst or Z >= 2.0',
  department_summaries: [],
  volume_by_department: [],
  top_clusters: [],
};

describe('CommandPalette Navigation & Interactive KPI Cards', () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    apiClient.clearCache();
    fetchMock.mockReset();
    vi.stubGlobal('fetch', fetchMock);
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
      if (url.includes('/spikes/summary')) return jsonRes(SPIKES_SUMMARY);
      if (url.includes('/api/tickets')) {
        const parsed = new URL(url, 'http://localhost');
        const dept = parsed.searchParams.get('department');
        const filtered =
          dept && dept !== 'ALL' ? ALL_TICKETS.filter((t) => t.department === dept) : ALL_TICKETS;
        return jsonRes(buildQueuePayload(filtered));
      }
      return jsonRes({});
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('CommandPalette: clicking Master Queue resets active filters and closes; Enter key executes and closes; department filter routes and filters', async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole('button', { name: /System Admin/i }));
    await screen.findByText('#CP-1051');

    // Open Command Palette via Ctrl+K and click "Filter: Security"
    fireEvent.keyDown(window, { key: 'k', ctrlKey: true });
    const dlg1 = await screen.findByRole('dialog', { name: /Command Palette/i });
    const secOption = within(dlg1).getByRole('button', { name: /Filter: Security/i });
    fireEvent.mouseDown(secOption);
    await user.click(secOption);

    // Palette closes immediately and filters to Security (#CP-1053 only)
    await waitFor(() => {
      expect(screen.queryByRole('dialog', { name: /Command Palette/i })).not.toBeInTheDocument();
    });
    await waitFor(() => {
      expect(screen.getByText('#CP-1053')).toBeInTheDocument();
      expect(screen.queryByText('#CP-1051')).not.toBeInTheDocument();
    });

    // Open Command Palette again while ALREADY on Master Queue and click "Master Queue" -> resets filters & closes
    fireEvent.keyDown(window, { key: 'k', ctrlKey: true });
    const dlg2 = await screen.findByRole('dialog', { name: /Command Palette/i });
    const masterQueueOption = within(dlg2).getByRole('button', { name: /Master Queue/i });
    await user.click(masterQueueOption);

    await waitFor(() => {
      expect(screen.queryByRole('dialog', { name: /Command Palette/i })).not.toBeInTheDocument();
    });
    await waitFor(() => {
      expect(screen.getByText('#CP-1051')).toBeInTheDocument();
      expect(screen.getByText('#CP-1053')).toBeInTheDocument();
      expect(screen.getByText('#CP-1054')).toBeInTheDocument();
    });

    // Open Command Palette, type "Spikes", press Enter -> navigates to Spikes & Summaries and closes
    fireEvent.keyDown(window, { key: 'k', ctrlKey: true });
    const dlg3 = await screen.findByRole('dialog', { name: /Command Palette/i });
    const input = within(dlg3).getByRole('textbox');
    await user.type(input, 'Spikes');
    await user.keyboard('{Enter}');

    await waitFor(() => {
      expect(screen.queryByRole('dialog', { name: /Command Palette/i })).not.toBeInTheDocument();
    });
    expect(await screen.findByText(/Dual-Mode Burst Detection/i)).toBeInTheDocument();
  });

  it('KPI Cards: Needs Review filters to exact Security Hold row and toggles off; Clusters & Spikes navigate to Spikes; Total Live Emails resets filters', async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole('button', { name: /System Admin/i }));
    await screen.findByText('#CP-1051');

    // Click NEEDS REVIEW / ESCALATED -> shows exact 1 Security Hold ticket (#CP-1053) + active chip
    const needsReviewBtn = screen.getByRole('button', { name: /Needs Review \/ Escalated/i });
    await user.click(needsReviewBtn);

    expect(screen.getByTestId('active-kpi-filter-chip')).toHaveTextContent('Needs Review / Escalated');
    expect(screen.getByText('#CP-1053')).toBeInTheDocument();
    expect(screen.queryByText('#CP-1051')).not.toBeInTheDocument();
    expect(screen.queryByText('#CP-1054')).not.toBeInTheDocument();

    // Second click toggles back to all rows
    await user.click(needsReviewBtn);
    expect(screen.queryByTestId('active-kpi-filter-chip')).not.toBeInTheDocument();
    expect(screen.getByText('#CP-1051')).toBeInTheDocument();

    // Click RESOLVED / APPROVED TODAY -> shows #CP-1054 only, then Total Live Emails clears all filters
    await user.click(screen.getByRole('button', { name: /Resolved \/ Approved Today/i }));
    expect(screen.getByTestId('active-kpi-filter-chip')).toHaveTextContent('Resolved / Approved Today');
    expect(screen.getByText('#CP-1054')).toBeInTheDocument();
    expect(screen.queryByText('#CP-1051')).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Total Live Emails/i }));
    expect(screen.queryByTestId('active-kpi-filter-chip')).not.toBeInTheDocument();
    expect(screen.getByText('#CP-1051')).toBeInTheDocument();
    expect(screen.getByText('#CP-1053')).toBeInTheDocument();

    // Click ACTIVE ISSUE CLUSTERS -> navigates to Spikes & Summaries
    await user.click(screen.getByRole('button', { name: /Active Issue Clusters/i }));
    expect(await screen.findByText(/Dual-Mode Burst Detection/i)).toBeInTheDocument();

    // Return to Master Queue and click ACTIVE SPIKE ALERTS -> navigates to Spikes & Summaries
    await user.click(screen.getByRole('button', { name: /Master Queue/i }));
    await screen.findByText('#CP-1051');
    await user.click(screen.getByRole('button', { name: /Active Spike Alerts/i }));
    expect(await screen.findByText(/Dual-Mode Burst Detection/i)).toBeInTheDocument();
  });

  it('Officer Portal Parity: pay_officer sees only scoped KPIs and strict RBAC CommandPalette items', async () => {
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
      if (url.includes('/spikes/summary')) return jsonRes(SPIKES_SUMMARY);
      if (url.includes('/sops')) return jsonRes({ source: 'v3_6dept', count: 0, sops: [] });
      if (url.includes('/api/tickets')) {
        return jsonRes(buildQueuePayload([TICKET_RESOLVED_TODAY]));
      }
      return jsonRes({});
    });

    render(<App />);
    await user.click(await screen.findByRole('button', { name: /Payment/i }));
    await screen.findByText('#CP-1054');
    expect(screen.getByText(/Scoped to Payment/i)).toBeInTheDocument();

    // Officer KPI cards work without leaking cross-department tickets
    await user.click(screen.getByRole('button', { name: /Resolved \/ Approved Today/i }));
    expect(screen.getByText('#CP-1054')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Total Live Emails/i }));
    expect(screen.queryByTestId('active-kpi-filter-chip')).not.toBeInTheDocument();

    // Ctrl+K Command Palette exposes ONLY permitted Officer routes & own department
    fireEvent.keyDown(window, { key: 'k', ctrlKey: true });
    const dlg = await screen.findByRole('dialog', { name: /Command Palette/i });
    expect(within(dlg).getByRole('button', { name: /My Department Queue/i })).toBeInTheDocument();
    expect(within(dlg).getByRole('button', { name: /Department Clusters & Spikes/i })).toBeInTheDocument();
    expect(within(dlg).getByRole('button', { name: /SOP Playbooks/i })).toBeInTheDocument();
    expect(within(dlg).getByRole('button', { name: /Filter: Payment/i })).toBeInTheDocument();

    // Zero Admin routes, zero PII unmask, zero other departments
    expect(within(dlg).queryByText(/Governance & Audit/i)).not.toBeInTheDocument();
    expect(within(dlg).queryByText(/Live Ingestion & Diagnostics/i)).not.toBeInTheDocument();
    expect(within(dlg).queryByText(/Toggle Show Original Sender/i)).not.toBeInTheDocument();
    expect(within(dlg).queryByText(/Filter: Security/i)).not.toBeInTheDocument();
    expect(within(dlg).queryByText(/Quarantined \/ OOD/i)).not.toBeInTheDocument();

    // Selecting SOP Playbooks navigates cleanly and closes palette
    await user.click(within(dlg).getByRole('button', { name: /SOP Playbooks/i }));
    await waitFor(() => {
      expect(screen.queryByRole('dialog', { name: /Command Palette/i })).not.toBeInTheDocument();
    });
  });
});
