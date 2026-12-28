import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { App } from '../App';
import { TicketDetailDrawer } from '../components/TicketDetailDrawer';
import { ToastProvider } from '../components/ToastProvider';
import { AuthProvider } from '../context/AuthContext';
import { apiClient } from '../api/client';
import type { TicketDetail, V2Intelligence } from '../types/api';

function jsonRes(body: unknown, status = 200, headers?: Record<string, string>): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', ...(headers ?? {}) },
  });
}

const V2_INTEL_FIXTURE: V2Intelligence = {
  engine_version: 'v2.1',
  gate_decision: 'IT_CONFIDENT',
  p_it: 0.94,
  routing_status: 'EMERGING_CANDIDATE',
  active_weights: { alpha: 0.6, beta: 0.2, gamma: 0.2 },
  p_scores: { IT_ACCESS: 0.1, NETWORK: 0.8, APPLICATION: 0.1 },
  s_scores: { IT_ACCESS: 0.15, NETWORK: 0.72, APPLICATION: 0.13 },
  r_scores: { IT_ACCESS: 0.05, NETWORK: 0.9, APPLICATION: 0.05 },
  crs_scores: { IT_ACCESS: 0.1, NETWORK: 0.804, APPLICATION: 0.096 },
  matched_subcluster_id: 'NETWORK_C2',
  matched_subcluster_keywords: ['anyconnect', 'vpn_gateway', 'dns_timeout'],
  nearest_centroid_cos: 0.612,
  ood_score: 0.74,
  novelty_flag: true,
  itil_impact: 3.0,
  itil_urgency: 2.7,
  hard_floor_applied: true,
  sop_id: 'SOP-NET-101',
  sop_version: '2.1',
  sop_decision: 'TEMPLATE_GROUNDED_RAG',
  sla_target_minutes: 30,
  sop_preconditions: ['Verify VPN concentrator reachability.'],
  sop_verification_steps: ['Confirm tunnel stays stable for 5 minutes.'],
  sop_rollback_steps: ['Revert gateway DNS policy to last known good.'],
  sop_citations: ['SOP-NET-101#S1', 'SOP-NET-101#S2'],
  sop_grounding_verified: true,
};

function makeDetail(v2Intel: V2Intelligence | null | undefined): TicketDetail {
  return {
    complaint_id: 77,
    email_id: 101,
    masked_subject: 'AnyConnect VPN outage',
    masked_body: 'VPN drops with DNS timeout for [EMAIL].',
    predicted_dept: 'NETWORK',
    final_dept: 'NETWORK',
    routing_status: v2Intel?.routing_status ?? 'AUTO_ROUTED',
    priority_level: 'P1',
    priority_score: 90.0,
    priority_breakdown: {
      crs_scores: { IT_ACCESS: 0.1, NETWORK: 0.8, APPLICATION: 0.1 },
      margin: 0.7,
      entropy: 0.35,
      sla_target_minutes: 30,
    },
    ticket_status: 'OPEN',
    max_centroid_sim: 0.612,
    created_at: '2026-12-23T08:00:00Z',
    updated_at: '2026-12-23T08:05:00Z',
    draft: {
      draft_id: 12,
      sop_id: 1,
      draft_mode: 'TEMPLATE_GROUNDED',
      draft_text: 'Resolution step [CIT: SOP-NET-101#S1]',
      similarity_score: 0.82,
      officer_approved: false,
      created_at: '2026-12-23T08:01:00Z',
    },
    audit_logs: [],
    v2_intelligence: v2Intel,
  };
}

function renderDrawer(detail: TicketDetail) {
  return render(
    <AuthProvider>
      <ToastProvider>
        <TicketDetailDrawer complaintId={detail.complaint_id} onClose={() => undefined} onTicketUpdated={() => undefined} />
      </ToastProvider>
    </AuthProvider>,
  );
}

describe('v2.1 Intelligence UI & Live Engine Badge', () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    apiClient.clearCache();
    fetchMock.mockReset();
    vi.stubGlobal('fetch', fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders v2.1 active sub-cluster keywords, beta=0.20, and OOD alert badge', async () => {
    fetchMock
      .mockResolvedValueOnce(jsonRes(makeDetail(V2_INTEL_FIXTURE), 200, { ETag: '"e1"' }))
      .mockResolvedValueOnce(jsonRes({ sender_masked: 'u***@nexora.example', department: 'NETWORK' }));
    renderDrawer(makeDetail(V2_INTEL_FIXTURE));

    expect(await screen.findByTestId('v2-intelligence-panel')).toBeInTheDocument();
    expect(screen.getByText(/NETWORK_C2/)).toBeInTheDocument();
    expect(screen.getByText('anyconnect')).toBeInTheDocument();
    expect(screen.getByText('dns_timeout')).toBeInTheDocument();
    expect(screen.getByText(/β=0\.20/)).toBeInTheDocument();
    expect(screen.getByText('EMERGING_CANDIDATE')).toBeInTheDocument();
    expect(screen.getByText(/OOD=0\.74/)).toBeInTheDocument();
  });

  it('renders [CIT: SOP-XXX#S1] pills, 100% Citation Grounded badge, SLA target, preconditions and rollback', async () => {
    fetchMock
      .mockResolvedValueOnce(jsonRes(makeDetail(V2_INTEL_FIXTURE), 200, { ETag: '"e2"' }))
      .mockResolvedValueOnce(jsonRes({ sender_masked: 'u***@nexora.example', department: 'NETWORK' }));
    renderDrawer(makeDetail(V2_INTEL_FIXTURE));

    expect(await screen.findByText(/100% Citation Grounded/)).toBeInTheDocument();
    expect(screen.getByText('[CIT: SOP-NET-101#S1]')).toBeInTheDocument();
    expect(screen.getByText('[CIT: SOP-NET-101#S2]')).toBeInTheDocument();
    expect(screen.getByText(/SLA Target: 30 min/)).toBeInTheDocument();
    expect(screen.getByText('Verify VPN concentrator reachability.')).toBeInTheDocument();
    expect(screen.getByText('Revert gateway DNS policy to last known good.')).toBeInTheDocument();
  });

  it('renders ITIL dual-axis impact/urgency and Hard Floor badge cleanly', async () => {
    fetchMock
      .mockResolvedValueOnce(jsonRes(makeDetail(V2_INTEL_FIXTURE), 200, { ETag: '"e3"' }))
      .mockResolvedValueOnce(jsonRes({ sender_masked: 'u***@nexora.example', department: 'NETWORK' }));
    renderDrawer(makeDetail(V2_INTEL_FIXTURE));

    expect(await screen.findByText('ITIL Dual-Axis Priority')).toBeInTheDocument();
    expect(screen.getByText('Hard Floor Applied')).toBeInTheDocument();
    expect(screen.getByText(/3\.00 \/ 3\.00/)).toBeInTheDocument();
    expect(screen.getByText(/2\.70 \/ 3\.00/)).toBeInTheDocument();
  });

  it('falls back cleanly with zero errors when v2_intelligence is absent (v1 payload)', async () => {
    fetchMock
      .mockResolvedValueOnce(jsonRes(makeDetail(null), 200, { ETag: '"e4"' }))
      .mockResolvedValueOnce(jsonRes({ sender_masked: 'u***@nexora.example', department: 'NETWORK' }));
    renderDrawer(makeDetail(null));

    expect(await screen.findByText(/AnyConnect VPN outage/)).toBeInTheDocument();
    expect(screen.queryByTestId('v2-intelligence-panel')).not.toBeInTheDocument();
  });

  it('renders live 6-Dept engine badge from /ready endpoint', async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes('/ready')) {
        return jsonRes({
          status: 'READY',
          is_draining: false,
          engine_status: 'READY',
          offline_mode_enforced: true,
          artifact_count: 4,
          db_journal_mode: 'wal',
          db_integrity_ok: true,
          admission: {},
          request_id: 'r-v2',
          engine_version: 'v2',
        });
      }
      if (url.includes('/auth/login')) {
        return jsonRes({
          access_token: 'jwt-v2',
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
      return jsonRes({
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
        by_department: {},
      });
    });

    render(<App />);
    await user.click(screen.getByRole('button', { name: /System Admin/i }));
    const badge = await screen.findByTestId('engine-version-badge');
    expect(badge).toHaveTextContent(/v5\.1 • 6 Dept/i);
    const embBadge = await screen.findByTestId('embedder-backend-badge');
    expect(embBadge).toHaveTextContent(/ONNX INT8 • CPU/i);
  });

  it('neutralizes adversarial XSS payloads inside keywords and citations safely', async () => {
    const xssIntel: V2Intelligence = {
      ...V2_INTEL_FIXTURE,
      matched_subcluster_keywords: ['<script>window.__xss=1</script>'],
      sop_citations: ['<img src=x onerror=window.__xss=2>'],
      sop_preconditions: ['<svg onload=window.__xss=3>'],
    };
    fetchMock
      .mockResolvedValueOnce(jsonRes(makeDetail(xssIntel), 200, { ETag: '"e5"' }))
      .mockResolvedValueOnce(jsonRes({ sender_masked: 'u***@nexora.example', department: 'NETWORK' }));
    const { container } = renderDrawer(makeDetail(xssIntel));

    expect(await screen.findByText('<script>window.__xss=1</script>')).toBeInTheDocument();
    expect(container.querySelector('script')).toBeNull();
    expect(container.querySelector('img[onerror]')).toBeNull();
    expect(container.querySelector('svg[onload]')).toBeNull();
  });
});
