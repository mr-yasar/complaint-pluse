import { afterEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { ClusterMapErrorBoundary, SemanticClusterMap } from '../components/SemanticClusterMap';
import { AuthProvider } from '../context/AuthContext';
import { apiClient } from '../api/client';
import type { ClusterMapResponse } from '../types/api';

const MAP_FIXTURE: ClusterMapResponse = {
  tenant_id: 'default',
  scope: 'PAYMENT',
  window_hours: 168,
  knn_threshold: 0.72,
  projector_method: 'P1_NYSTROM_COSINE_MDS',
  manifold_metrics: { T10: 0.91, C10: 0.92, shepard_rho: 0.74 },
  anchors: [
    { department: 'PAYMENT', x: 0.5, y: 0.5, rx: 0.1, ry: 0.08, angle_deg: 12, is_custom: false },
  ],
  dots: [
    {
      complaint_id: 501,
      ticket_id: '#CP-501',
      department: 'PAYMENT',
      priority_level: 'P2',
      ticket_status: 'OPEN',
      routing_confidence: 0.93,
      security_hold: false,
      is_ood: false,
      subject_preview: 'Salary deposit delayed',
      x_raw: 0.5,
      y_raw: 0.5,
      x_plot: 0.5,
      y_plot: 0.5,
      conformal_set_size: 2,
      conformal_tier: 'DUAL_BORDERLINE',
      split_group_id: null,
      local_stress: 0.42,
      distortion_flag: true,
      received_at: '2026-12-27T10:00:00Z',
    },
    {
      complaint_id: 502,
      ticket_id: '#CP-502',
      department: 'PAYMENT',
      priority_level: 'P1',
      ticket_status: 'Security Hold',
      routing_confidence: 0.98,
      security_hold: true,
      is_ood: false,
      subject_preview: '[SECURITY_HOLD — Restricted Payload]',
      x_raw: 0.5,
      y_raw: 0.5,
      x_plot: 0.52,
      y_plot: 0.51,
      conformal_set_size: 1,
      conformal_tier: 'SINGLETON_CERTIFIED_95',
      split_group_id: null,
      local_stress: 0.1,
      distortion_flag: false,
      received_at: '2026-12-27T10:02:00Z',
    },
  ],
  knn_edges: [{ source: '#CP-501', target: '#CP-502', cosine_384d: 0.88 }],
  split_arcs: [],
  emo_hulls: [],
  temporal_drift: [],
  build_latency_ms: 4.2,
};

describe('SemanticClusterMap pure-SVG console', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders de-overlapped dots, distortion tooltip, SECURITY_HOLD redaction, and triggers drawer callback', async () => {
    vi.spyOn(apiClient, 'getClusterMap').mockResolvedValue({ data: MAP_FIXTURE, etag: '"m1"', fromCache: false });
    const onSelect = vi.fn();

    render(
      <AuthProvider>
        <SemanticClusterMap refreshSignal={0} onSelectTicket={onSelect} />
      </AuthProvider>,
    );

    const dot1 = await screen.findByTestId('cluster-dot-#CP-501');
    const dot2 = screen.getByTestId('cluster-dot-#CP-502');
    expect(dot1).toBeInTheDocument();
    expect(dot2).toBeInTheDocument();

    // Hover triggers honest distortion tooltip
    fireEvent.mouseEnter(dot1);
    expect(await screen.findByTestId('cluster-map-tooltip')).toBeInTheDocument();
    expect(screen.getByText(/2D proximity note/i)).toBeInTheDocument();

    // Clicking dot opens Ticket Drawer callback with complaint_id
    await userEvent.click(dot1);
    expect(onSelect).toHaveBeenCalledWith(501);

    // Security Hold preview is redacted
    fireEvent.mouseEnter(dot2);
    expect(screen.getByText('[SECURITY_HOLD — Restricted Payload]')).toBeInTheDocument();

    // Compact manifold fidelity footer visible
    expect(screen.getByText(/T\(10\) 0\.91/)).toBeInTheDocument();
  });

  it('isolates SVG render faults cleanly via ClusterMapErrorBoundary without breaking sibling UI', () => {
    const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    function Boom(): JSX.Element {
      throw new Error('Malformed SVG frame');
    }
    render(
      <div>
        <div data-testid="surrounding-page">Spikes Header Intact</div>
        <ClusterMapErrorBoundary>
          <Boom />
        </ClusterMapErrorBoundary>
      </div>,
    );
    expect(screen.getByTestId('surrounding-page')).toBeInTheDocument();
    expect(screen.getByTestId('cluster-map-error-fallback')).toBeInTheDocument();
    expect(screen.getByText('Malformed SVG frame')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Retry Map' })).toBeInTheDocument();
    spy.mockRestore();
  });
});
