import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { SpikesPage } from '../pages/SpikesPage';
import { GovernancePage } from '../pages/GovernancePage';
import { ReplayAndIntakePage } from '../pages/ReplayAndIntakePage';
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

const SPIKE_ALERT = {
  alert_id: 7,
  cluster_id: 3,
  cluster_label: 'VPN Gateway Drop',
  dominant_department: 'NETWORK',
  window_start: '2026-12-23T07:00:00Z',
  window_end: '2026-12-23T08:00:00Z',
  unique_sender_count: 18,
  raw_email_count: 25,
  baseline_mean: 2.0,
  baseline_std: 1.0,
  z_score: 6.5,
  status: 'ACTIVE',
  created_at: '2026-12-23T08:01:00Z',
};

const POSTURE = {
  engine_status: 'READY',
  offline_mode_enforced: true,
  bundle_fingerprint_sha256: 'abc123',
  registry_integrity_ok: true,
  registry_entry_count: 4,
  db_status: 'OK',
  db_integrity_ok: true,
  wal_size_bytes: 4096,
  latest_drift_status: 'HEALTHY',
  latest_retrain_scope: 'NONE',
  active_spike_count: 1,
  dlq_pending_count: 1,
  dlq_permanent_failure_count: 0,
  rbac_forbidden_events_24h: 2,
  governance_mutation_in_progress: false,
  allow_live_retrain_promote: false,
  enable_demo_replay: true,
};

function Boom(): JSX.Element {
  throw new Error('Simulated render crash');
}

describe('SpikesPage, GovernancePage, ReplayAndIntakePage & ErrorBoundary', () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    apiClient.clearCache();
    fetchMock.mockReset();
    vi.stubGlobal('fetch', fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders spike alerts and opens verbatim LexRank cluster summary drawer', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/spikes')) return jsonRes({ items: [SPIKE_ALERT], count: 1, department_scope: 'NETWORK' });
      if (url.includes('/clusters/3/summary')) {
        return jsonRes({
          cluster_id: 3,
          cluster_label: 'VPN Gateway Drop',
          dominant_department: 'NETWORK',
          summary_text: 'AnyConnect drops with DNS timeout.',
          selected_sentences: ['AnyConnect drops with DNS timeout.'],
          extractive_faithfulness: 1.0,
          diagnostic_tokens_preserved: ['DNS', 'AnyConnect'],
          n_tickets_analyzed: 12,
        });
      }
      return jsonRes({}, 200);
    });

    render(
      <AuthProvider>
        <ToastProvider>
          <SpikesPage refreshSignal={0} />
        </ToastProvider>
      </AuthProvider>,
    );

    expect(await screen.findByText('VPN Gateway Drop')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Run Live Spike Scan/i })).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /LexRank Summary/i }));
    expect(await screen.findByText(/100% Verbatim Extractive Faithfulness/i)).toBeInTheDocument();
    expect(screen.getByText('DNS')).toBeInTheDocument();
  });

  it('validates PII linting inside Spike Ack/Resolve modal', async () => {
    const user = userEvent.setup();
    fetchMock.mockResolvedValueOnce(
      jsonRes({ items: [SPIKE_ALERT], count: 1, department_scope: 'NETWORK' }),
    );
    render(
      <AuthProvider>
        <ToastProvider>
          <SpikesPage refreshSignal={0} />
        </ToastProvider>
      </AuthProvider>,
    );

    await user.click(await screen.findByRole('button', { name: /Ack \/ Resolve/i }));
    await user.type(screen.getByLabelText(/Acknowledgement note/i), 'Call 555-123-4567 now');

    expect(await screen.findByText(/Raw phone number detected/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /^Confirm$/i })).toBeDisabled();
  });

  it('submits clean Spike resolution note successfully', async () => {
    const user = userEvent.setup();
    fetchMock
      .mockResolvedValueOnce(jsonRes({ items: [SPIKE_ALERT], count: 1, department_scope: 'NETWORK' }))
      .mockResolvedValueOnce(jsonRes({ alert_id: 7, old_status: 'ACTIVE', new_status: 'RESOLVED' }))
      .mockResolvedValueOnce(jsonRes({ items: [], count: 0, department_scope: 'NETWORK' }));

    render(
      <AuthProvider>
        <ToastProvider>
          <SpikesPage refreshSignal={0} />
        </ToastProvider>
      </AuthProvider>,
    );

    await user.click(await screen.findByRole('button', { name: /Ack \/ Resolve/i }));
    await user.type(screen.getByLabelText(/Acknowledgement note/i), 'Gateway failover completed cleanly');
    await user.click(screen.getByRole('checkbox', { name: /Mark alert as RESOLVED/i }));
    await user.click(screen.getByRole('button', { name: /^Confirm$/i }));

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(3));
  });

  it('renders GovernancePage posture strip and evaluates live drift', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/governance/posture')) return jsonRes(POSTURE);
      if (url.includes('/governance/drift/evaluate')) {
        return jsonRes({
          overall_status: 'WARN',
          retrain_scope: 'CLASSIFIER_ONLY',
          cluster_psi: 0.1421,
          dept_jsd: 0.0312,
          outage_disambiguation_applied: true,
          triggered_reasons: ['Cluster PSI elevated'],
        });
      }
      if (url.includes('/governance/drift')) {
        return jsonRes({ baseline_sha256: 'abc', model_version_tag: 'v1', history: [] });
      }
      return jsonRes({}, 200);
    });

    render(
      <ToastProvider>
        <GovernancePage refreshSignal={0} />
      </ToastProvider>,
    );

    expect(await screen.findByText(/OFFLINE • WAL OK/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Evaluate Live Drift/i }));
    expect(await screen.findByText(/Status: WARN/i)).toBeInTheDocument();
    expect(screen.getByText(/PSI=0.1421/i)).toBeInTheDocument();
  });

  it('enforces confirmation checkbox & reason on Atomic Rollback modal', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/governance/posture')) return jsonRes(POSTURE);
      if (url.includes('/governance/drift')) return jsonRes({ baseline_sha256: 'a', model_version_tag: 'v1', history: [] });
      if (url.includes('/governance/registry') && !url.includes('/rollback')) {
        return jsonRes({
          integrity: { integrity_ok: true, entry_count: 2, snapshots_checked: 2, errors: [] },
          live_bundle_fingerprint_sha256: 'fp',
          bundles: {
            core_bundle: [
              {
                bundle_id: 'b-2',
                bundle_name: 'core_bundle',
                parent_bundle_id: 'b-1',
                status: 'ACTIVE',
                promoted_by: 'admin',
                reason: 'Latest',
                created_utc: '2026-12-23T08:00:00Z',
                entry_sha256: 'sha2',
              },
            ],
          },
        });
      }
      if (url.includes('/rollback')) {
        return jsonRes({
          bundle_name: 'core_bundle',
          rolled_back_bundle_id: 'b-2',
          restored_bundle_id: 'b-1',
          db_backup_path: null,
          engine_reload_count: 2,
          engine_ready_post_rollback: true,
          registry_integrity_ok: true,
        });
      }
      return jsonRes({}, 200);
    });

    render(
      <ToastProvider>
        <GovernancePage refreshSignal={0} />
      </ToastProvider>,
    );

    await user.click(await screen.findByRole('button', { name: /Registry & Rollback/i }));
    await user.click(await screen.findByRole('button', { name: /Rollback Bundle/i }));

    const execBtn = screen.getByRole('button', { name: /Execute Rollback/i });
    expect(execBtn).toBeDisabled();

    await user.type(screen.getByLabelText(/Rollback reason/i), 'Latency regression detected');
    await user.click(screen.getByRole('checkbox', { name: /I confirm restoring/i }));
    expect(execBtn).toBeEnabled();

    await user.click(execBtn);
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
  });

  it('runs shadow retrain dry-run and displays rejection reasons', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/governance/posture')) return jsonRes(POSTURE);
      if (url.includes('/governance/drift')) return jsonRes({ baseline_sha256: 'a', model_version_tag: 'v1', history: [] });
      if (url.includes('/governance/registry')) {
        return jsonRes({
          integrity: { integrity_ok: true, entry_count: 1, snapshots_checked: 1, errors: [] },
          live_bundle_fingerprint_sha256: 'fp',
          bundles: {},
        });
      }
      if (url.includes('/governance/retrain/trigger')) {
        return jsonRes({
          status: 'REJECTED_GATE',
          promoted: false,
          rejection_reasons: ['Insufficient verified feedback rows'],
        });
      }
      return jsonRes({}, 200);
    });

    render(
      <ToastProvider>
        <GovernancePage refreshSignal={0} />
      </ToastProvider>,
    );

    await user.click(await screen.findByRole('button', { name: /Registry & Rollback/i }));
    await user.click(await screen.findByRole('button', { name: /Shadow Retrain Dept/i }));
    expect(await screen.findByText(/Insufficient verified feedback rows/i)).toBeInTheDocument();
  });

  it('renders DLQ items and executes replay batch', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/governance/posture')) return jsonRes(POSTURE);
      if (url.includes('/governance/drift')) return jsonRes({ baseline_sha256: 'a', model_version_tag: 'v1', history: [] });
      if (url.includes('/admin/dlq/replay')) {
        return jsonRes({
          inspected: 1,
          replayed_count: 1,
          pending_retry_count: 0,
          permanent_failure_count: 0,
        });
      }
      if (url.includes('/admin/dlq')) {
        return jsonRes({
          items: [
            {
              dlq_id: 5,
              ticket_ref: 'ref-5',
              content_sha256: 'sha',
              masked_subject: 'Locked DB write',
              masked_body: 'body',
              error_stage: 'PERSIST',
              error_code: 'SQLITE_BUSY',
              error_detail_scrubbed: 'OperationalError',
              retry_count: 1,
              max_retries: 3,
              status: 'PENDING',
              created_at: '2026-12-23T08:00:00Z',
              updated_at: '2026-12-23T08:00:00Z',
            },
          ],
          count: 1,
          status: 'PENDING',
        });
      }
      return jsonRes({}, 200);
    });

    render(
      <ToastProvider>
        <GovernancePage refreshSignal={0} />
      </ToastProvider>,
    );

    await user.click(await screen.findByRole('button', { name: /Dead-Letter Queue/i }));
    expect(await screen.findByText(/Locked DB write/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Replay Pending Batch/i }));
    expect(await screen.findByText(/DLQ Replay Complete/i)).toBeInTheDocument();
  });

  it('shows 403 kill-switch banner when demo replay is disabled', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonRes({ error_code: 'DEMO_DISABLED', message: 'Disabled' }, 403),
    );
    render(
      <ToastProvider>
        <ReplayAndIntakePage />
      </ToastProvider>,
    );
    expect(
      await screen.findByText(/Demo replay endpoints are disabled by the server feature flag/i),
    ).toBeInTheDocument();
  });

  it('launches outage cascade replay and renders 5-stage proof timeline', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = urlOf(input);
      if (url.includes('/demo/scenarios')) {
        return jsonRes({
          scenarios: [
            {
              scenario: 'vpn_outage_cascade',
              title: 'VPN Outage Cascade',
              description: 'Simulates sudden VPN gateway failure.',
              default_burst_size: 12,
            },
          ],
        });
      }
      if (url.includes('/demo/replay-outage-burst')) {
        return jsonRes({
          demo_run_id: 'run-99',
          scenario: 'vpn_outage_cascade',
          ingested_count: 12,
          it_count: 12,
          non_it_count: 0,
          total_pii_spans_masked: 4,
          spike_scan: { alerts_detected: 1, alerts_persisted: 1, active_spike_levels: { '3': 'CRITICAL_OUTAGE' } },
          escalated_ticket: { complaint_id: 50, priority_level: 'P1', draft_outcome: 'OUTAGE_ADVISORY_DRAFT' },
          cluster_summary: { cluster_id: 3, extractive_faithfulness: 1.0, n_emails_input: 12, summary_excerpt: 'VPN down' },
          drift_verdict: { overall_status: 'HEALTHY', retrain_scope: 'NONE', outage_disambiguation_applied: true },
          total_wall_ms: 145.3,
        });
      }
      return jsonRes({}, 200);
    });

    render(
      <ToastProvider>
        <ReplayAndIntakePage />
      </ToastProvider>,
    );

    await user.click(await screen.findByRole('button', { name: /Launch Live Cascade/i }));
    expect(await screen.findByText(/Run run-99/i)).toBeInTheDocument();
    expect(screen.getByText(/100% verbatim/i)).toBeInTheDocument();
    expect(screen.getByText(/12 emails • 4 masked/i)).toBeInTheDocument();
  });

  it('catches rendering crashes inside ErrorBoundary and offers recovery', () => {
    const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    render(
      <ErrorBoundary label="Test Panel">
        <Boom />
      </ErrorBoundary>,
    );
    expect(screen.getByRole('alert')).toHaveTextContent('Test Panel encountered an error');
    expect(screen.getByRole('button', { name: /Recover Workspace/i })).toBeInTheDocument();
    spy.mockRestore();
  });
});
