import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { SpikesPage } from '../pages/SpikesPage';
import { GovernancePage } from '../pages/GovernancePage';
import { ReplayAndIntakePage } from '../pages/ReplayAndIntakePage';
import { SopKnowledgeBasePage } from '../pages/SopKnowledgeBasePage';
import { ErrorBoundary } from '../components/ErrorBoundary';
import { ToastProvider } from '../components/ToastProvider';
import { AuthProvider } from '../context/AuthContext';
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

const SPIKES_SUMMARY = {
  active_spikes: [
    {
      spike_id: 1,
      department: 'PAYMENT',
      department_label: 'Payment & Billing',
      cluster_key: 'PAYMENT_abc',
      cluster_label: 'Payment Gateway Failure',
      ticket_count: 4,
      window_minutes: 60,
      severity: 'HIGH',
      z_score: 3.4,
      trigger_mode: 'BURST',
      started_at: '2026-12-24 10:00:00',
      ticket_ids: [10, 11, 12, 13],
      status: 'ACTIVE',
    },
  ],
  active_spike_count: 1,
  threshold_info: '3+ similar emails / 60 min OR Z-Score >= 2.0',
  department_summaries: [
    {
      department: 'PAYMENT',
      display_name: 'Payment & Billing',
      short_name: 'Payment',
      total_tickets: 4,
      clusters: [
        {
          cluster_key: 'PAYMENT_abc',
          department: 'PAYMENT',
          department_short: 'Payment',
          label: 'Payment Gateway Failure',
          summary: '4 semantically grouped Payment reports.',
          dominant_priority: 'P1',
          keywords: ['gateway', 'checkout', 'refund'],
          ticket_count: 4,
          updated_at: '2026-12-24 10:05:00',
        },
      ],
    },
  ],
  volume_by_department: [
    { department: 'PAYMENT', label: 'Payment', count: 4 },
    { department: 'NETWORK', label: 'Network', count: 2 },
  ],
  top_clusters: [
    {
      cluster_key: 'PAYMENT_abc',
      department: 'PAYMENT',
      department_short: 'Payment',
      label: 'Payment Gateway Failure',
      summary: '4 reports',
      dominant_priority: 'P1',
      keywords: ['gateway'],
      ticket_count: 4,
      updated_at: '2026-12-24 10:05:00',
    },
  ],
};

function Boom(): JSX.Element {
  throw new Error('Simulated render crash');
}

describe('SpikesPage, GovernancePage, ReplayAndIntakePage, SopKnowledgeBasePage & ErrorBoundary', () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    apiClient.clearCache();
    fetchMock.mockReset();
    vi.stubGlobal('fetch', fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders live 6-dept spikes, cluster cards, and view affected tickets callback', async () => {
    const user = userEvent.setup();
    const onView = vi.fn();
    fetchMock.mockResolvedValueOnce(jsonRes(SPIKES_SUMMARY));

    render(
      <AuthProvider>
        <ToastProvider>
          <SpikesPage refreshSignal={0} onViewAffectedTickets={onView} />
        </ToastProvider>
      </AuthProvider>,
    );

    expect(await screen.findAllByText('Payment Gateway Failure')).not.toHaveLength(0);
    await user.click(screen.getByRole('button', { name: /View Affected Tickets \(4\)/i }));
    expect(onView).toHaveBeenCalledWith([10, 11, 12, 13]);
  });

  it('renders healthy spike banner when zero active spikes', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonRes({ ...SPIKES_SUMMARY, active_spikes: [], active_spike_count: 0 }),
    );
    render(
      <AuthProvider>
        <ToastProvider>
          <SpikesPage refreshSignal={0} />
        </ToastProvider>
      </AuthProvider>,
    );
    expect(await screen.findByText(/All Systems Normal — Live Spike Detection Active/i)).toBeInTheDocument();
  });

  it('renders GovernancePage KPIs, hash-chain badge, and zero OFFLINE branding', async () => {
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/governance/overview')) {
        return jsonRes({
          active_role_logins_24h: 7,
          recent_logins: [{ id: 1, timestamp: '2026-12-24 10:00:00', username: 'triage_admin', actor_name: 'System Admin', actor_role: 'System Admin', department: null, outcome: 'SUCCESS' }],
          rbac_blocked_24h: 2,
          dlq_failed_count: 0,
          dlq_pending_count: 0,
          dlq_permanent_failure_count: 0,
          overrides_and_rollbacks_24h: 1,
          db_health: 'HEALTHY',
          latest_drift_status: 'HEALTHY',
        });
      }
      if (url.includes('/governance/audit-events')) {
        return jsonRes({ items: [{ id: 1, timestamp: '2026-12-24 10:00:00', actor_name: 'System Admin', actor_role: 'System Admin', event_type: 'LOGIN_SUCCESS', target_id: 'triage_admin', target_dept: 'ALL', outcome: 'SUCCESS', summary: 'System Admin signed in successfully', metadata: {}, reversible: false, rolled_back: false }], count: 1 });
      }
      if (url.includes('/governance/audit-verify')) {
        return jsonRes({ intact: true, total_events: 12, broken_event_id: null, reason: 'ok', latest_hash: 'abc' });
      }
      if (url.includes('/governance/dlq')) {
        return jsonRes({ pending_count: 0, delivered_count: 0, perm_failed_count: 0, items: [] });
      }
      if (url.includes('/admin/dlq')) return jsonRes({ items: [], count: 0, status: 'PENDING' });
      if (url.includes('/governance/registry')) return jsonRes({ integrity: { integrity_ok: true, entry_count: 1, snapshots_checked: 1, errors: [] }, live_bundle_fingerprint_sha256: 'fp', bundles: {} });
      if (url.includes('/governance/drift/evaluate')) return jsonRes({ overall_status: 'HEALTHY', retrain_scope: 'NONE', cluster_psi: 0.01, dept_jsd: 0.01, signal_statuses: { PSI: 'OK' } });
      if (url.includes('/governance/drift')) return jsonRes({ baseline_sha256: 'a', model_version_tag: 'v3', history: [] });
      return jsonRes({}, 200);
    });

    render(
      <ToastProvider>
        <GovernancePage refreshSignal={0} />
      </ToastProvider>,
    );

    expect(await screen.findByText(/Audit Chain: SHA-256 Verified \(12 events\)/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Export Audit CSV/i })).toBeInTheDocument();
    expect(screen.queryByText(/OFFLINE/i)).not.toBeInTheDocument();
  });

  it('renders outbound DLQ pending entry and triggers Retry Delivery button', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/governance/dlq/5/retry')) {
        return jsonRes({ dlq_id: 5, ticket_id: '#CP-012', status: 'DELIVERED', attempts: 3, last_error: '' });
      }
      if (url.includes('/governance/dlq')) {
        return jsonRes({
          pending_count: 1,
          delivered_count: 0,
          perm_failed_count: 0,
          items: [{ id: 5, ticket_id: '#CP-012', delivery_id: 'd-5', event_kind: 'REPLY', target_url: 'http://127.0.0.1:8080/api/mail/deliver-reply', attempts: 2, last_error: 'Timeout', status: 'PENDING', created_at: '2026-12-24 10:00:00', updated_at: '2026-12-24 10:00:00' }],
        });
      }
      if (url.includes('/governance/overview')) {
        return jsonRes({ active_role_logins_24h: 1, recent_logins: [], rbac_blocked_24h: 0, dlq_failed_count: 1, dlq_pending_count: 1, dlq_permanent_failure_count: 0, overrides_and_rollbacks_24h: 0, db_health: 'HEALTHY', latest_drift_status: 'HEALTHY' });
      }
      if (url.includes('/governance/audit-events')) return jsonRes({ items: [], count: 0 });
      if (url.includes('/governance/audit-verify')) return jsonRes({ intact: true, total_events: 0, broken_event_id: null, reason: 'ok', latest_hash: 'GENESIS' });
      if (url.includes('/admin/dlq')) return jsonRes({ items: [], count: 0, status: 'PENDING' });
      if (url.includes('/governance/registry')) return jsonRes({ integrity: { integrity_ok: true, entry_count: 0, snapshots_checked: 0, errors: [] }, live_bundle_fingerprint_sha256: 'fp', bundles: {} });
      if (url.includes('/governance/drift/evaluate')) return jsonRes({ overall_status: 'HEALTHY', retrain_scope: 'NONE', cluster_psi: 0.0, dept_jsd: 0.0 });
      if (url.includes('/governance/drift')) return jsonRes({ baseline_sha256: 'a', model_version_tag: 'v3', history: [] });
      return jsonRes({}, 200);
    });

    render(
      <ToastProvider>
        <GovernancePage refreshSignal={0} />
      </ToastProvider>,
    );

    await user.click(await screen.findByRole('button', { name: /Failed Emails \(DLQ\)/i }));
    expect(await screen.findByText(/#CP-012/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Retry Delivery/i }));
    await waitFor(() => expect(screen.getByText(/Delivery Succeeded/i)).toBeInTheDocument());
  });

  it('renders ReplayAndIntakePage live feed monitor with real avg latency', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonRes({
        feed_status: 'CONNECTED',
        feed_label: 'CONNECTED • RECEIVING LIVE',
        embedding_model: 'all-MiniLM-L6-v2 • CPU',
        engine_mode: 'v3_6dept Hybrid',
        ingested_today: 18,
        total_active_tickets: 42,
        avg_latency_ms: 18.4,
        last_email_received_at: '2026-12-24 10:12:00',
        last_ticket_code: '#CP-042',
        by_department: { IT_ACCESS: 7, NETWORK: 7, APPLICATION: 7, SECURITY: 7, PAYMENT: 7, NON_IT: 7 },
        presets: [],
      }),
    );

    render(
      <ToastProvider>
        <ReplayAndIntakePage />
      </ToastProvider>,
    );

    expect(await screen.findByText(/CONNECTED • RECEIVING LIVE/i)).toBeInTheDocument();
    expect(screen.getByText('18.4 ms')).toBeInTheDocument();
    expect(screen.getByText(/#CP-042/)).toBeInTheDocument();
  });

  it('renders searchable SopKnowledgeBasePage playbooks and citation pills', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonRes({
        source: 'sop_kb_v3_6dept.json',
        count: 1,
        sops: [
          {
            sop_id: 'SOP-PAY-02',
            version: 'v3.1',
            department: 'PAYMENT',
            title: 'Payment Gateway Failure, Double Charge & Refund',
            sla_minutes: 15,
            keywords: ['payment gateway', 'refund'],
            steps: [['2.1', 'Check settlement logs']],
            preconditions: ['Verify state'],
            verification: ['Refund SUCCEEDED'],
            rollback: ['Fail over acquirer'],
          },
        ],
      }),
    );

    render(
      <AuthProvider>
        <SopKnowledgeBasePage />
      </AuthProvider>,
    );

    expect(await screen.findByText('SOP-PAY-02')).toBeInTheDocument();
    expect(screen.getByText('[CIT: SOP-PAY-02#2.1]')).toBeInTheDocument();
  });

  it('catches rendering crashes inside ErrorBoundary and offers recovery', () => {
    const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    render(
      <ErrorBoundary label="Test Panel">
        <Boom />
      </ErrorBoundary>,
    );
    expect(screen.getByText(/Test Panel encountered an error/i)).toBeInTheDocument();
    spy.mockRestore();
  });
});
