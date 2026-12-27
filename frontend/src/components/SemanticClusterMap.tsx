import { Component, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ErrorInfo, ReactNode } from 'react';
import { RefreshCw, ZoomIn, ZoomOut, RotateCcw } from 'lucide-react';
import { apiClient } from '../api/client';
import { useAuth } from '../context/AuthContext';
import { useSecureEventStream } from '../hooks/useSecureEventStream';
import { DEPT_DOT_COLORS, DEPT_SHORT } from '../types/api';
import type { ClusterMapDot, ClusterMapResponse } from '../types/api';

interface SemanticClusterMapProps {
  refreshSignal: number;
  onSelectTicket?: (complaintId: number) => void;
  onFocusEmergingCluster?: (clusterId: string) => void;
}

const VIEW_W = 860;
const VIEW_H = 420;
const PAD = 28;

function toSvgX(x: number): number {
  return PAD + x * (VIEW_W - 2 * PAD);
}
function toSvgY(y: number): number {
  return PAD + (1 - y) * (VIEW_H - 2 * PAD);
}

export class ClusterMapErrorBoundary extends Component<
  { children: ReactNode },
  { hasError: boolean; message: string }
> {
  constructor(props: { children: ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error): { hasError: boolean; message: string } {
    return { hasError: true, message: error?.message || 'Unable to render cluster map.' };
  }

  componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Isolated strictly to the map card without breaking SpikesPage
  }

  render(): ReactNode {
    if (this.state.hasError) {
      return (
        <section
          data-testid="cluster-map-error-fallback"
          className="rounded-xl border border-[#FECACA] bg-[#FEF2F2] p-5 text-xs text-[#991B1B]"
        >
          <p className="font-semibold">2D Semantic Cluster Map temporarily unavailable</p>
          <p className="mt-1 text-[#7F1D1D]">{this.state.message}</p>
          <button
            type="button"
            onClick={() => this.setState({ hasError: false, message: '' })}
            className="mt-3 rounded-md border border-[#FCA5A5] bg-white px-3 py-1 font-semibold text-[#991B1B] hover:bg-[#FEE2E2]"
          >
            Retry Map
          </button>
        </section>
      );
    }
    return this.props.children;
  }
}

export function SemanticClusterMap(props: SemanticClusterMapProps) {
  return (
    <ClusterMapErrorBoundary>
      <SemanticClusterMapInner {...props} />
    </ClusterMapErrorBoundary>
  );
}

function SemanticClusterMapInner({
  refreshSignal,
  onSelectTicket,
  onFocusEmergingCluster,
}: SemanticClusterMapProps) {
  const { isAdmin } = useAuth();
  const [data, setData] = useState<ClusterMapResponse | null>(null);
  const [windowHours, setWindowHours] = useState<number>(168);
  const [deptFilter, setDeptFilter] = useState<string>('ALL');
  const [showKnn, setShowKnn] = useState(true);
  const [showHalos, setShowHalos] = useState(true);
  const [showArcs, setShowArcs] = useState(true);
  const [showDrift, setShowDrift] = useState(true);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [hoveredDot, setHoveredDot] = useState<ClusterMapDot | null>(null);
  const [loading, setLoading] = useState(false);
  const debounceRef = useRef<number | null>(null);

  const loadMap = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    try {
      const res = await apiClient.getClusterMap({ window_hours: windowHours, limit: 250, knn_threshold: 0.72 }, signal);
      if (res.data && Array.isArray(res.data.dots)) {
        setData(res.data);
      }
    } catch {
      // Keep last valid map state on transient errors
    } finally {
      setLoading(false);
    }
  }, [windowHours]);

  useEffect(() => {
    const ctrl = new AbortController();
    void loadMap(ctrl.signal);
    return () => ctrl.abort();
  }, [loadMap, refreshSignal]);

  const scheduleDebouncedRefresh = useCallback(() => {
    if (debounceRef.current !== null) window.clearTimeout(debounceRef.current);
    debounceRef.current = window.setTimeout(() => {
      void loadMap();
    }, 600);
  }, [loadMap]);

  useEffect(() => {
    return () => {
      if (debounceRef.current !== null) window.clearTimeout(debounceRef.current);
    };
  }, []);

  useSecureEventStream(
    () => apiClient.getAccessToken(),
    (evt) => {
      if (evt.event === 'ticket.created' || evt.event === 'ticket.updated' || evt.event === 'outage.emerging') {
        scheduleDebouncedRefresh();
      }
    },
    () => void loadMap(),
    true,
  );

  const dotById = useMemo(() => {
    const m = new Map<string, ClusterMapDot>();
    for (const d of data?.dots ?? []) m.set(d.ticket_id, d);
    return m;
  }, [data]);

  const visibleDots = useMemo(() => {
    const all = data?.dots ?? [];
    if (deptFilter === 'ALL') return all;
    return all.filter((d) => d.department === deptFilter);
  }, [data, deptFilter]);

  const visibleEdges = useMemo(() => {
    if (!showKnn || !data) return [];
    const vis = new Set(visibleDots.map((d) => d.ticket_id));
    return (data.knn_edges ?? []).filter((e) => {
      if (!vis.has(e.source) || !vis.has(e.target)) return false;
      if (hoveredDot) return e.source === hoveredDot.ticket_id || e.target === hoveredDot.ticket_id;
      return true;
    });
  }, [showKnn, data, visibleDots, hoveredDot]);

  const metrics = data?.manifold_metrics ?? {};
  const t10 = typeof metrics.T10 === 'number' ? metrics.T10.toFixed(2) : '—';
  const c10 = typeof metrics.C10 === 'number' ? metrics.C10.toFixed(2) : '—';
  const rho = typeof metrics.shepard_rho === 'number' ? metrics.shepard_rho.toFixed(2) : '—';

  const vbW = VIEW_W / zoom;
  const vbH = VIEW_H / zoom;
  const vbX = (VIEW_W - vbW) / 2 + pan.x;
  const vbY = (VIEW_H - vbH) / 2 + pan.y;

  return (
    <section
      data-testid="semantic-cluster-map"
      className="rounded-xl border border-[#E5E7EB] bg-white p-4 shadow-sm"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-[#111827]">2D Semantic Cluster Map</h2>
          <p className="text-[11px] text-[#6B7280]">
            Frozen ONNX 384-d manifold • Spiral de-overlapped • Live SSE
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {[
            { label: '24h', hrs: 24 },
            { label: '7d', hrs: 168 },
            { label: '30d', hrs: 720 },
          ].map((opt) => (
            <button
              key={opt.label}
              type="button"
              onClick={() => setWindowHours(opt.hrs)}
              className={`rounded-md border px-2.5 py-1 text-[11px] font-semibold transition-colors ${
                windowHours === opt.hrs
                  ? 'border-[#1E3A8A] bg-[#1E3A8A] text-white'
                  : 'border-[#E5E7EB] bg-white text-[#4B5563] hover:bg-[#F9FAFB]'
              }`}
            >
              {opt.label}
            </button>
          ))}
          <button
            type="button"
            aria-label="Zoom in"
            onClick={() => setZoom((z) => Math.min(3.5, z + 0.4))}
            className="rounded-md border border-[#E5E7EB] bg-white p-1 text-[#4B5563] hover:bg-[#F9FAFB]"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            aria-label="Zoom out"
            onClick={() => setZoom((z) => Math.max(1, z - 0.4))}
            className="rounded-md border border-[#E5E7EB] bg-white p-1 text-[#4B5563] hover:bg-[#F9FAFB]"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            aria-label="Reset zoom"
            onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); }}
            className="rounded-md border border-[#E5E7EB] bg-white p-1 text-[#4B5563] hover:bg-[#F9FAFB]"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            aria-label="Refresh cluster map"
            onClick={() => void loadMap()}
            className="rounded-md border border-[#E5E7EB] bg-white p-1 text-[#4B5563] hover:bg-[#F9FAFB]"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {/* Overlay Toggles + 1-Click Dept Filter */}
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setDeptFilter('ALL')}
            className={`rounded-full border px-2 py-0.5 font-semibold ${
              deptFilter === 'ALL' ? 'border-[#1E3A8A] bg-[#EFF6FF] text-[#1E3A8A]' : 'border-[#E5E7EB] text-[#4B5563]'
            }`}
          >
            All
          </button>
          {(data?.anchors ?? []).map((a) => (
            <button
              key={a.department}
              type="button"
              onClick={() => setDeptFilter((cur) => (cur === a.department ? 'ALL' : a.department))}
              className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-medium ${
                deptFilter === a.department ? 'border-[#1E3A8A] bg-[#EFF6FF] text-[#1E3A8A]' : 'border-[#E5E7EB] text-[#4B5563]'
              }`}
            >
              <span
                aria-hidden="true"
                className="h-1.5 w-1.5 rounded-full"
                style={{ backgroundColor: DEPT_DOT_COLORS[a.department] ?? '#64748B' }}
              />
              {a.display_name ?? DEPT_SHORT[a.department] ?? a.department}
            </button>
          ))}
        </div>
        <div className="flex flex-wrap items-center gap-2 text-[#4B5563]">
          <label className="inline-flex cursor-pointer items-center gap-1">
            <input type="checkbox" checked={showKnn} onChange={(e) => setShowKnn(e.target.checked)} />
            <span>384-D k-NN</span>
          </label>
          <label className="inline-flex cursor-pointer items-center gap-1">
            <input type="checkbox" checked={showHalos} onChange={(e) => setShowHalos(e.target.checked)} />
            <span>Conformal Halos</span>
          </label>
          {isAdmin && (
            <label className="inline-flex cursor-pointer items-center gap-1">
              <input type="checkbox" checked={showArcs} onChange={(e) => setShowArcs(e.target.checked)} />
              <span>Multi-Intent Arcs</span>
            </label>
          )}
          <label className="inline-flex cursor-pointer items-center gap-1">
            <input type="checkbox" checked={showDrift} onChange={(e) => setShowDrift(e.target.checked)} />
            <span>Drift</span>
          </label>
        </div>
      </div>

      {/* Pure Zero-Dependency SVG Canvas */}
      <div className="relative overflow-hidden rounded-lg border border-[#E5E7EB] bg-[#F8FAFC]">
        <svg
          role="img"
          aria-label="2D Semantic Cluster Map of support tickets"
          viewBox={`${vbX} ${vbY} ${vbW} ${vbH}`}
          className="h-[340px] w-full select-none"
        >
          {/* Frozen 1.5-sigma covariance ellipses */}
          {(data?.anchors ?? []).map((a) => {
            const cx = toSvgX(a.x);
            const cy = toSvgY(a.y);
            const rx = Math.max(16, a.rx * (VIEW_W - 2 * PAD));
            const ry = Math.max(14, a.ry * (VIEW_H - 2 * PAD));
            const col = DEPT_DOT_COLORS[a.department] ?? '#64748B';
            return (
              <g key={`anc-${a.department}`}>
                <ellipse
                  cx={cx}
                  cy={cy}
                  rx={rx}
                  ry={ry}
                  transform={`rotate(${-a.angle_deg} ${cx} ${cy})`}
                  fill={col}
                  fillOpacity={0.05}
                  stroke={col}
                  strokeOpacity={0.25}
                  strokeDasharray="4 4"
                />
                <text
                  x={cx}
                  y={cy - ry - 4}
                  textAnchor="middle"
                  className="fill-[#475569] text-[10px] font-semibold"
                >
                  {a.display_name ?? DEPT_SHORT[a.department] ?? a.department}
                </text>
              </g>
            );
          })}

          {/* Admin-only EMO-* padded convex hulls */}
          {isAdmin && (data?.emo_hulls ?? []).map((h) => {
            const ptsStr = h.hull.map(([hx, hy]) => `${toSvgX(hx)},${toSvgY(hy)}`).join(' ');
            return (
              <polygon
                key={h.cluster_id}
                data-testid={`emo-hull-${h.cluster_id}`}
                points={ptsStr}
                fill="#F59E0B"
                fillOpacity={0.14}
                stroke="#D97706"
                strokeWidth={1.5}
                strokeDasharray="5 3"
                className="cursor-pointer transition-opacity hover:fill-opacity-25"
                role="button"
                tabIndex={0}
                aria-label={`Emerging outage ${h.cluster_id} (${h.ticket_count} tickets)`}
                onClick={() => onFocusEmergingCluster?.(h.cluster_id)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onFocusEmergingCluster?.(h.cluster_id);
                  }
                }}
              />
            );
          })}

          {/* True 384-D k-NN edges */}
          {visibleEdges.map((e) => {
            const s = dotById.get(e.source);
            const t = dotById.get(e.target);
            if (!s || !t) return null;
            return (
              <line
                key={`${e.source}-${e.target}`}
                x1={toSvgX(s.x_plot)}
                y1={toSvgY(s.y_plot)}
                x2={toSvgX(t.x_plot)}
                y2={toSvgY(t.y_plot)}
                stroke={hoveredDot ? '#1E3A8A' : '#94A3B8'}
                strokeOpacity={hoveredDot ? 0.55 : 0.25}
                strokeWidth={hoveredDot ? 1.5 : 0.9}
              />
            );
          })}

          {/* Admin-only Phase 1 Multi-Intent sibling arcs */}
          {isAdmin && showArcs && (data?.split_arcs ?? []).map((arc) => {
            const s = dotById.get(arc.source);
            const t = dotById.get(arc.target);
            if (!s || !t) return null;
            const x1 = toSvgX(s.x_plot); const y1 = toSvgY(s.y_plot);
            const x2 = toSvgX(t.x_plot); const y2 = toSvgY(t.y_plot);
            const mx = (x1 + x2) / 2;
            const my = (y1 + y2) / 2 - 22;
            return (
              <path
                key={`${arc.split_group_id}-${arc.source}-${arc.target}`}
                d={`M ${x1} ${y1} Q ${mx} ${my} ${x2} ${y2}`}
                fill="none"
                stroke="#1E3A8A"
                strokeOpacity={0.5}
                strokeWidth={1.3}
                strokeDasharray="3 3"
              />
            );
          })}

          {/* Temporal drift vectors */}
          {showDrift && (data?.temporal_drift ?? []).map((dr) => {
            if (dr.drift_magnitude < 0.008) return null;
            return (
              <line
                key={`drift-${dr.department}`}
                x1={toSvgX(dr.baseline_xy[0])}
                y1={toSvgY(dr.baseline_xy[1])}
                x2={toSvgX(dr.live_xy[0])}
                y2={toSvgY(dr.live_xy[1])}
                stroke="#DC2626"
                strokeWidth={1.6}
                strokeOpacity={0.65}
              />
            );
          })}

          {/* Ticket dots */}
          {visibleDots.map((d) => {
            const cx = toSvgX(d.x_plot);
            const cy = toSvgY(d.y_plot);
            const col = d.security_hold ? '#DC2626' : (DEPT_DOT_COLORS[d.department] ?? '#64748B');
            const isBorderline = d.conformal_set_size >= 2;
            return (
              <g
                key={d.ticket_id}
                data-testid={`cluster-dot-${d.ticket_id}`}
                role="button"
                tabIndex={0}
                aria-label={`${d.ticket_id} ${d.department} ${d.subject_preview}`}
                className="cursor-pointer outline-none"
                onMouseEnter={() => setHoveredDot(d)}
                onMouseLeave={() => setHoveredDot(null)}
                onFocus={() => setHoveredDot(d)}
                onBlur={() => setHoveredDot(null)}
                onClick={() => onSelectTicket?.(d.complaint_id)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onSelectTicket?.(d.complaint_id);
                  }
                }}
              >
                {showHalos && isBorderline && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={9.5}
                    fill="none"
                    stroke="#D97706"
                    strokeWidth={1.5}
                    strokeDasharray="2 2"
                  />
                )}
                <circle
                  cx={cx}
                  cy={cy}
                  r={d.priority_level === 'P1' ? 6 : 4.8}
                  fill={col}
                  stroke="#FFFFFF"
                  strokeWidth={1.2}
                />
              </g>
            );
          })}
        </svg>

        {hoveredDot && (
          <div
            data-testid="cluster-map-tooltip"
            className="pointer-events-none absolute left-3 top-3 max-w-xs rounded-lg border border-[#E5E7EB] bg-white/95 p-2.5 text-[11px] shadow-md"
          >
            <div className="flex items-center justify-between gap-2 font-semibold text-[#111827]">
              <span className="font-mono">{hoveredDot.ticket_id}</span>
              <span className="text-[#475569]">{DEPT_SHORT[hoveredDot.department] ?? hoveredDot.department}</span>
            </div>
            <p className="mt-1 break-words text-[#374151]">{hoveredDot.subject_preview}</p>
            <div className="mt-1 font-mono text-[10px] tabular-nums text-[#6B7280]">
              conf={(hoveredDot.routing_confidence * 100).toFixed(0)}% • {hoveredDot.conformal_tier ?? 'CERTIFIED'}
            </div>
            {hoveredDot.distortion_flag && (
              <div className="mt-1 text-[10px] text-[#92400E]">
                2D proximity note — hover highlights true 384-D semantic links.
              </div>
            )}
          </div>
        )}
      </div>

      {/* Compact Manifold Fidelity Footer */}
      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] tabular-nums text-[#6B7280]">
        <span>
          {data?.projector_method ?? 'Nyström Cosine MDS'} · T(10) {t10} · C(10) {c10} · ρ {rho} · Live SSE
        </span>
        <span>
          {visibleDots.length} tickets • {visibleEdges.length} semantic links • {data?.build_latency_ms?.toFixed(1) ?? '0.0'} ms
        </span>
      </div>
    </section>
  );
}
