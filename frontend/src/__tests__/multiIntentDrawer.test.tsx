import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import { TicketDetailDrawer } from '../components/TicketDetailDrawer';
import { ToastProvider } from '../components/ToastProvider';
import { AuthProvider } from '../context/AuthContext';
import { apiClient } from '../api/client';
import type { TicketDetail, TicketSplitGroupContext } from '../types/api';

const SPLIT_CTX: TicketSplitGroupContext = {
  split_group_id: 'SG-ABC1234567',
  clause_index: 1,
  clause_total: 2,
  derived_status: 'PARTIALLY_RESOLVED',
  resolved_count: 1,
  telemetry: {
    d_js: 0.412,
    delta_h: 0.228,
    k_selected: 2,
    latency_ms: 48.5,
  },
  linked_siblings: [
    { ticket_id: 'CP-101', department: 'IT_ACCESS', status: 'OPEN', clause_index: 1, is_self: true },
    { ticket_id: 'CP-102', department: 'PAYMENT', status: 'RESOLVED', clause_index: 2, is_self: false },
  ],
};

function makeSplitDetail(): TicketDetail {
  return {
    complaint_id: 101,
    email_id: 201,
    masked_subject: 'MFA locked [Part 1/2]',
    masked_body: 'My Okta authenticator is locked after phone upgrade.',
    predicted_dept: 'IT_ACCESS',
    final_dept: 'IT_ACCESS',
    routing_status: 'AUTO_ROUTED',
    priority_level: 'P2',
    priority_score: 72.0,
    priority_breakdown: {},
    ticket_status: 'OPEN',
    max_centroid_sim: 0.84,
    created_at: '2026-12-27T10:00:00Z',
    updated_at: '2026-12-27T10:05:00Z',
    draft: null,
    audit_logs: [],
    split_group: SPLIT_CTX,
    linked_siblings: SPLIT_CTX.linked_siblings,
  };
}

describe('TicketDetailDrawer multi-intent split group UI', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders Split Sub-Ticket badge and sanitized sibling status pills without Admin telemetry for Officers', async () => {
    vi.spyOn(apiClient, 'getTicketDetail').mockResolvedValue({
      data: makeSplitDetail(),
      etag: '"v1"',
      fromCache: false,
    });
    vi.spyOn(apiClient, 'getEnterpriseTicketMeta').mockResolvedValue({
      data: {
        complaint_id: 101,
        ticket_code: 'CP-101',
        sender_masked: 'm***@nexora.example',
        sender_original: null,
        masked_subject: 'MFA locked [Part 1/2]',
        department: 'IT_ACCESS',
        department_label: 'IT Access & Identity',
        department_short: 'IT Access',
        predicted_dept: 'IT_ACCESS',
        final_dept: 'IT_ACCESS',
        routing_status: 'AUTO_ROUTED',
        routing_confidence: 0.91,
        routing_mode: 'Auto',
        priority_level: 'P2',
        priority_score: 72.0,
        cluster_key: 'IT_ACCESS_C1',
        cluster_label: 'MFA Lockout',
        cluster_size: 2,
        ticket_status: 'OPEN',
        security_hold: false,
        max_centroid_sim: 0.84,
        received_at: '2026-12-27T10:00:00Z',
        updated_at: '2026-12-27T10:05:00Z',
        created_at: '2026-12-27T10:00:00Z',
        latency_ms: 42,
        source_channel: 'LIVE_API',
        split_group: SPLIT_CTX,
      },
      etag: '"v1"',
      fromCache: false,
    });

    render(
      <AuthProvider>
        <ToastProvider>
          <TicketDetailDrawer complaintId={101} onClose={() => undefined} onTicketUpdated={() => undefined} />
        </ToastProvider>
      </AuthProvider>,
    );

    expect(await screen.findByTestId('split-group-card')).toBeInTheDocument();
    expect(screen.getByText('Split Sub-Ticket (1 of 2)')).toBeInTheDocument();
    expect(screen.getByTestId('split-sibling-CP-101')).toBeInTheDocument();
    const sib2 = screen.getByTestId('split-sibling-CP-102');
    expect(sib2).toBeInTheDocument();
    expect(sib2.textContent).toContain('Payment');
    expect(sib2.textContent).toContain('RESOLVED');
    // Non-admin view must NOT show internal D_JS / ΔH telemetry or global rollup
    expect(screen.queryByTestId('split-group-rollup')).not.toBeInTheDocument();
    expect(screen.queryByTestId('split-group-telemetry')).not.toBeInTheDocument();
  });
});
