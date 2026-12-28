import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import { TicketDetailDrawer } from '../components/TicketDetailDrawer';
import { ToastProvider } from '../components/ToastProvider';
import { apiClient } from '../api/client';

let mockIsAdmin = true;

vi.mock('../context/AuthContext', () => ({
  useAuth: () => ({
    isAdmin: mockIsAdmin,
    officer: {
      officer_id: mockIsAdmin ? 'adm-1' : 'pay-1',
      db_officer_id: mockIsAdmin ? 4 : 5,
      username: mockIsAdmin ? 'triage_admin' : 'pay_officer',
      full_name: mockIsAdmin ? 'System Admin' : 'Payment Officer',
      role: mockIsAdmin ? 'ROLE_TRIAGE_ADMIN' : 'ROLE_PAYMENT',
      department: mockIsAdmin ? null : 'PAYMENT',
    },
  }),
}));

function renderDrawer(complaintId: number | null) {
  return render(
    <ToastProvider>
      <TicketDetailDrawer
        complaintId={complaintId}
        onClose={vi.fn()}
        onTicketUpdated={vi.fn()}
      />
    </ToastProvider>,
  );
}

function makeTicket(id: number, overrides: Record<string, unknown> = {}) {
  return {
    complaint_id: id,
    ticket_code: `#CP-${id}`,
    masked_subject: `Ticket ${id} subject`,
    masked_body: `Ticket ${id} masked body content`,
    predicted_dept: 'PAYMENT',
    final_dept: 'PAYMENT',
    routing_status: 'AUTO_ROUTED',
    priority_level: 'P2',
    priority_score: 68,
    max_centroid_sim: 0.87,
    ticket_status: 'Draft Ready',
    created_at: new Date().toISOString(),
    audit_logs: [],
    priority_breakdown: {},
    draft: null,
    draft_etag: `"d-${id}"`,
    ...overrides,
  };
}

function deferred<T>() {
  let resolve!: (val: T) => void;
  let reject!: (err: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

describe('TicketDetailDrawer Resilience & Async Race Hardening', () => {
  beforeEach(() => {
    mockIsAdmin = true;
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('1. Partial/undefined async payload hitting line-1107 max_centroid_sim renders cleanly with zero throw', async () => {
    vi.spyOn(apiClient, 'getTicketDetail').mockResolvedValue({
      data: makeTicket(2001, {
        max_centroid_sim: undefined,
        routing_status: undefined,
        masked_body: undefined,
        audit_logs: undefined,
        draft: {
          draft_id: 77,
          draft_mode: undefined,
          similarity_score: undefined,
          draft_text: 'Draft text safe fallback',
          officer_approved: false,
        },
        v2_intelligence: {
          gate_decision: undefined,
          p_it: undefined,
          ood_score: undefined,
          novelty_flag: false,
          matched_subcluster_id: 'PAY_01',
          nearest_centroid_cos: undefined,
          matched_subcluster_keywords: undefined,
          active_weights: { alpha: undefined, beta: 0.2, gamma: undefined },
          itil_impact: undefined,
          itil_urgency: undefined,
          sla_target_minutes: undefined,
          sop_grounding_verified: true,
          sop_id: 'SOP-PAY-01',
          sop_citations: undefined,
          sop_preconditions: undefined,
          sop_verification_steps: undefined,
          sop_rollback_steps: undefined,
        },
        split_group: {
          split_group_id: 'SG-PARTIAL',
          clause_index: 1,
          clause_total: 2,
          derived_status: 'OPEN',
          resolved_count: 0,
          telemetry: undefined,
          linked_siblings: undefined,
        },
        xai_conformal: {
          mode: 'FULL_CRS_SHAPLEY_MONDRIAN',
          conformal: { tier: 'SINGLETON_CERTIFIED_95', prediction_set: undefined, method: undefined },
          shapley: { top_supporting_spans: [{ span: 'payroll', phi_crs: undefined, dominant_signal: undefined }] },
          counterfactual: { summary: 'Minimal flip proof' },
        },
      }) as never,
      etag: '"e-2001"',
      fromCache: false,
    });
    vi.spyOn(apiClient, 'getEnterpriseTicketMeta').mockResolvedValue({
      data: {
        sender_masked: 'a***@nexora.example',
        department: 'PAYMENT',
        ood_signals: {},
      },
      etag: null,
    } as never);

    renderDrawer(2001);
    expect(await screen.findByText(/sim=— • UNKNOWN/i)).toBeInTheDocument();
    expect(screen.getByTestId('xai-conformal-card')).toBeInTheDocument();
    expect(screen.getByTestId('counterfactual-callout')).toHaveTextContent('Minimal flip proof');
    expect(screen.getByText(/Immutable Audit Timeline \(0\)/i)).toBeInTheDocument();
  });

  it('2. Rapid T1 -> T2 switch where T1 resolves AFTER T2 aborts T1 and keeps T2 rendered', async () => {
    const d1 = deferred<{ data: never; etag: string }>();
    const d2 = deferred<{ data: never; etag: string }>();
    const seenSignals: Record<number, AbortSignal | undefined> = {};

    vi.spyOn(apiClient, 'getTicketDetail').mockImplementation((id, signal) => {
      seenSignals[id] = signal;
      return (id === 101 ? d1.promise : d2.promise) as never;
    });
    vi.spyOn(apiClient, 'getEnterpriseTicketMeta').mockResolvedValue({
      data: { sender_masked: 'u***@nexora.example', department: 'PAYMENT', ood_signals: {} },
      etag: null,
    } as never);

    const { rerender } = renderDrawer(101);
    rerender(
      <ToastProvider>
        <TicketDetailDrawer complaintId={202} onClose={vi.fn()} onTicketUpdated={vi.fn()} />
      </ToastProvider>,
    );

    expect(seenSignals[101]?.aborted).toBe(true);
    expect(seenSignals[202]?.aborted).toBe(false);

    // T2 resolves first
    d2.resolve({ data: makeTicket(202, { masked_body: 'FRESH_TICKET_202_BODY' }) as never, etag: '"e-202"' });
    expect(await screen.findByText('FRESH_TICKET_202_BODY')).toBeInTheDocument();

    // Stale T1 resolves later — must be ignored!
    d1.resolve({ data: makeTicket(101, { masked_body: 'STALE_TICKET_101_BODY' }) as never, etag: '"e-101"' });
    await waitFor(() => {
      expect(screen.getByText('FRESH_TICKET_202_BODY')).toBeInTheDocument();
      expect(screen.queryByText('STALE_TICKET_101_BODY')).not.toBeInTheDocument();
    });
  });

  it('3. Unmount mid-fetch aborts cleanly with zero console errors or warnings', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const pending = deferred<{ data: never; etag: string }>();
    let capturedSignal: AbortSignal | undefined;

    vi.spyOn(apiClient, 'getTicketDetail').mockImplementation((_id, signal) => {
      capturedSignal = signal;
      return pending.promise as never;
    });
    vi.spyOn(apiClient, 'getEnterpriseTicketMeta').mockResolvedValue({
      data: { sender_masked: 'u***@nexora.example', department: 'PAYMENT', ood_signals: {} },
      etag: null,
    } as never);

    const { unmount } = renderDrawer(303);
    unmount();
    expect(capturedSignal?.aborted).toBe(true);

    pending.resolve({ data: makeTicket(303, { masked_body: 'AFTER_UNMOUNT_BODY' }) as never, etag: '"e-303"' });
    await new Promise((r) => setTimeout(r, 25));
    expect(errSpy).not.toHaveBeenCalled();
  });

  it('4. SECURITY_HOLD_REDACTED payload renders redaction banner and zero raw XAI text', async () => {
    vi.spyOn(apiClient, 'getTicketDetail').mockResolvedValue({
      data: makeTicket(404, {
        final_dept: 'SECURITY',
        predicted_dept: 'SECURITY',
        masked_body: 'Potential compromise isolated safely.',
        xai_conformal: {
          mode: 'SECURITY_HOLD_REDACTED',
          threat_category: 'PROMPT_INJECTION',
          shapley: {
            target_dept: 'SECURITY',
            top_supporting_spans: [{ span: 'SECRET_RULE_TOKEN_LEAK', phi_crs: 0.99, dominant_signal: 'R' }],
          },
        },
      }) as never,
      etag: '"e-404"',
      fromCache: false,
    });
    vi.spyOn(apiClient, 'getEnterpriseTicketMeta').mockResolvedValue({
      data: { sender_masked: 's***@nexora.example', department: 'SECURITY', ood_signals: { stage1_security: 'HOLD' } },
      etag: null,
    } as never);

    renderDrawer(404);
    expect(await screen.findByTestId('xai-security-redacted')).toHaveTextContent('PROMPT_INJECTION');
    expect(screen.getByTestId('header-mondrian-pill')).toHaveTextContent(/Security Redacted/i);
    expect(screen.queryByText('SECRET_RULE_TOKEN_LEAK')).not.toBeInTheDocument();
  });

  it('5. CUSTOM_DEPT_CENTROID_ONLY payload renders graceful custom-dept note with zero crash', async () => {
    vi.spyOn(apiClient, 'getTicketDetail').mockResolvedValue({
      data: makeTicket(505, {
        final_dept: 'FACILITIES_HVAC',
        predicted_dept: 'FACILITIES_HVAC',
        masked_body: 'HVAC unit leaking on floor 2.',
        xai_conformal: {
          mode: 'CUSTOM_DEPT_CENTROID_ONLY',
        },
      }) as never,
      etag: '"e-505"',
      fromCache: false,
    });
    vi.spyOn(apiClient, 'getEnterpriseTicketMeta').mockResolvedValue({
      data: { sender_masked: 'h***@nexora.example', department: 'FACILITIES_HVAC', ood_signals: {} },
      etag: null,
    } as never);

    renderDrawer(505);
    expect(await screen.findByTestId('xai-custom-dept-note')).toHaveTextContent(
      /Custom Department Centroid Routing/i,
    );
  });

  it('6. Phase 1 split-child + Phase 3 Mondrian-LAC + counterfactual full happy path', async () => {
    vi.spyOn(apiClient, 'getTicketDetail').mockResolvedValue({
      data: makeTicket(606, {
        final_dept: 'PAYMENT',
        predicted_dept: 'PAYMENT',
        max_centroid_sim: 0.912,
        masked_body: 'Salary not credited for April payroll run.',
        split_group: {
          split_group_id: 'SG-HAPPY',
          clause_index: 2,
          clause_total: 2,
          derived_status: 'PARTIALLY_RESOLVED',
          resolved_count: 1,
          telemetry: { d_js: 0.642, delta_h: 0.318, k_selected: 2 },
          linked_siblings: [
            { ticket_id: '#CP-605', department: 'NETWORK', status: 'RESOLVED', is_self: false },
            { ticket_id: '#CP-606', department: 'PAYMENT', status: 'OPEN', is_self: true },
          ],
        },
        xai_conformal: {
          mode: 'FULL_CRS_SHAPLEY_MONDRIAN',
          conformal: {
            method: 'MONDRIAN_LAC',
            tier: 'SINGLETON_CERTIFIED_95',
            prediction_set: ['PAYMENT'],
          },
          shapley: {
            target_dept: 'PAYMENT',
            top_supporting_spans: [
              { span: 'salary', phi_crs: 0.214, dominant_signal: 'P' },
              { span: 'payroll', phi_crs: 0.188, dominant_signal: 'S' },
            ],
          },
          counterfactual: {
            summary: 'Removing [salary, payroll] flips routing to APPLICATION.',
          },
        },
      }) as never,
      etag: '"e-606"',
      fromCache: false,
    });
    vi.spyOn(apiClient, 'getEnterpriseTicketMeta').mockResolvedValue({
      data: { sender_masked: 'p***@nexora.example', department: 'PAYMENT', ood_signals: {} },
      etag: null,
    } as never);

    renderDrawer(606);
    expect(await screen.findByTestId('split-group-card')).toHaveTextContent('Split Sub-Ticket (2 of 2)');
    expect(screen.getByTestId('header-mondrian-pill')).toHaveTextContent('Mondrian 95%: [PAYMENT] · Certified');
    expect(screen.getByTestId('split-group-telemetry')).toHaveTextContent('D_JS=0.642 • ΔH=0.318');
    expect(screen.getByTestId('mondrian-guarantee-pill')).toHaveTextContent('Certified Auto-Safe [PAYMENT]');
    expect(screen.getByTestId('shapley-evidence-strip')).toHaveTextContent('salary');
    expect(screen.getByTestId('counterfactual-callout')).toHaveTextContent(
      'Removing [salary, payroll] flips routing to APPLICATION.',
    );
  });
});
