import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import { TicketDetailDrawer } from '../components/TicketDetailDrawer';
import { ToastProvider } from '../components/ToastProvider';
import { AuthProvider } from '../context/AuthContext';
import { apiClient } from '../api/client';
import type { TicketDetail, XaiConformalPayload } from '../types/api';

const FULL_XAI: XaiConformalPayload = {
  mode: 'FULL_CRS_SHAPLEY_MONDRIAN',
  conformal: {
    method: 'MONDRIAN_LAC',
    epsilon: 0.05,
    target_coverage: 0.95,
    T_star: 0.1259,
    prediction_set: ['PAYMENT'],
    set_size: 1,
    tier: 'SINGLETON_CERTIFIED_95',
    empty_fallback: false,
    top_dept: 'PAYMENT',
    top_prob: 0.962,
    calibrated_probs: { PAYMENT: 0.962, APPLICATION: 0.02, IT_ACCESS: 0.008, NETWORK: 0.004, SECURITY: 0.003, NON_IT: 0.003 },
  },
  shapley: {
    target_dept: 'PAYMENT',
    baseline_crs: 0.16,
    full_crs: 0.89,
    efficiency_residual: 0.000001,
    max_component_residual: 0.0,
    n_unique_coalitions: 24,
    top_supporting_spans: [
      { span: 'salary', phi_crs: 0.312, phi_prob: 0.28, phi_p: 0.35, phi_s: 0.25, phi_r: 0.27, dominant_signal: 'P', char_offsets: [[3, 9]] },
      { span: 'tds', phi_crs: 0.185, phi_prob: 0.15, phi_p: 0.18, phi_s: 0.12, phi_r: 0.36, dominant_signal: 'R', char_offsets: [[14, 17]] },
    ],
    top_contrasting_spans: [],
    attribution_latency_ms: 42.1,
  },
  counterfactual: {
    flip_found: true,
    flip_type: 'CLASS_FLIP',
    min_k_to_flip: 2,
    removed_spans: ['salary', 'tds'],
    original_dept: 'PAYMENT',
    flipped_dept: 'APPLICATION',
    original_prob: 0.962,
    perturbed_prob: 0.51,
    original_set: ['PAYMENT'],
    perturbed_set: ['APPLICATION', 'PAYMENT'],
    verified_minimal: true,
    summary: "Minimal Flip (k=2): Removing 'salary', 'tds' flips PAYMENT -> APPLICATION",
  },
};

function makeDetail(xai: XaiConformalPayload): TicketDetail {
  return {
    complaint_id: 301,
    email_id: 401,
    masked_subject: 'May salary TDS mismatch',
    masked_body: 'My salary and TDS deduction look incorrect.',
    predicted_dept: xai.mode === 'SECURITY_HOLD_REDACTED' ? 'SECURITY' : 'PAYMENT',
    final_dept: xai.mode === 'SECURITY_HOLD_REDACTED' ? 'SECURITY' : 'PAYMENT',
    routing_status: xai.mode === 'SECURITY_HOLD_REDACTED' ? 'SECURITY_HOLD_ESCALATION' : 'AUTO_ROUTED',
    priority_level: xai.mode === 'SECURITY_HOLD_REDACTED' ? 'P1' : 'P3',
    priority_score: 65,
    priority_breakdown: {},
    ticket_status: 'OPEN',
    max_centroid_sim: 0.81,
    created_at: '2026-12-27T10:00:00Z',
    updated_at: '2026-12-27T10:05:00Z',
    draft: null,
    audit_logs: [],
    xai_conformal: xai,
  };
}

describe('TicketDetailDrawer XAI & Mondrian-RAPS Conformal UI', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders Mondrian Singleton Guarantee Pill, P/S/R Shapley chips, and minimal counterfactual callout', async () => {
    vi.spyOn(apiClient, 'getTicketDetail').mockResolvedValue({ data: makeDetail(FULL_XAI), etag: '"v1"', fromCache: false });
    vi.spyOn(apiClient, 'getEnterpriseTicketMeta').mockRejectedValue(new Error('skip'));

    render(
      <AuthProvider>
        <ToastProvider>
          <TicketDetailDrawer complaintId={301} onClose={() => undefined} onTicketUpdated={() => undefined} />
        </ToastProvider>
      </AuthProvider>,
    );

    expect(await screen.findByTestId('xai-conformal-card')).toBeInTheDocument();
    expect(screen.getByTestId('mondrian-guarantee-pill').textContent).toContain('Certified Auto-Safe [PAYMENT]');
    expect(screen.getByTestId('shapley-evidence-strip').textContent).toContain('salary');
    expect(screen.getByTestId('shapley-evidence-strip').textContent).toContain('tds');
    expect(screen.getByTestId('counterfactual-callout').textContent).toContain('Minimal Flip (k=2)');
  });

  it('redacts internal rule signals for SECURITY_HOLD tickets', async () => {
    vi.spyOn(apiClient, 'getTicketDetail').mockResolvedValue({
      data: makeDetail({ mode: 'SECURITY_HOLD_REDACTED', threat_category: 'PROMPT_INJECTION' }),
      etag: '"v1"',
      fromCache: false,
    });
    vi.spyOn(apiClient, 'getEnterpriseTicketMeta').mockRejectedValue(new Error('skip'));

    render(
      <AuthProvider>
        <ToastProvider>
          <TicketDetailDrawer complaintId={301} onClose={() => undefined} onTicketUpdated={() => undefined} />
        </ToastProvider>
      </AuthProvider>,
    );

    expect(await screen.findByTestId('xai-security-redacted')).toBeInTheDocument();
    expect(screen.getByText(/PROMPT_INJECTION/)).toBeInTheDocument();
    expect(screen.queryByTestId('shapley-evidence-strip')).not.toBeInTheDocument();
  });
});
