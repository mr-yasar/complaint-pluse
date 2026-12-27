import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Flame,
  Layers,
  Radar,
  RefreshCw,
} from 'lucide-react';
import { ApiError, apiClient } from '../api/client';
import { useAuth } from '../context/AuthContext';
import { useToast } from '../components/ToastProvider';
import {
  DepartmentVolumeBarChart,
  TopClustersHorizontalBarChart,
} from '../components/SvgCharts';
import { SemanticClusterMap } from '../components/SemanticClusterMap';
import {
  DEPT_BADGE_CLASSES,
  DEPT_DOT_COLORS,
  DEPT_SHORT,
  PRIORITY_BADGE_CLASSES,
  PRIORITY_LABELS,
} from '../types/api';
import type { EmergingOutageCluster, SpikesSummaryResponse } from '../types/api';
import { formatIstTimestamp } from '../utils/time';

const PROMOTE_DEPTS = ['IT_ACCESS', 'NETWORK', 'APPLICATION', 'SECURITY', 'PAYMENT', 'NON_IT'] as const;

interface SpikesPageProps {
  refreshSignal: number;
  onViewAffectedTickets?: (ticketIds: number[]) => void;
  onSelectTicket?: (complaintId: number) => void;
}

export function SpikesPage({ refreshSignal, onViewAffectedTickets, onSelectTicket }: SpikesPageProps) {
  const { isAdmin } = useAuth();
  const { pushToast } = useToast();
  const [data, setData] = useState<SpikesSummaryResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [emerging, setEmerging] = useState<EmergingOutageCluster[]>([]);
  const [emergingMeta, setEmergingMeta] = useState<{ scanned: number; eligible: number; windowMin: number } | null>(null);
  const [targetDepts, setTargetDepts] = useState<Record<string, string>>({});
  const [promoteBusyId, setPromoteBusyId] = useState<string | null>(null);

  const loadEmerging = useCallback(async (signal?: AbortSignal) => {
    if (!isAdmin) return;
    try {
      const res = await apiClient.getEmergingOutages(undefined, signal);
      setEmerging(Array.isArray(res.data?.clusters) ? res.data.clusters : []);
      setEmergingMeta({
        scanned: Number(res.data?.scanned_unassigned ?? 0),
        eligible: Number(res.data?.eligible_count ?? 0),
        windowMin: Number(res.data?.window_minutes ?? 60),
      });
    } catch {
      // Non-blocking for Admin panel; never invoked for Officers.
    }
  }, [isAdmin]);

  const loadSummary = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await apiClient.getSpikesSummary(signal);
      setData(res.data);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      if (err instanceof ApiError) setErrorMsg(`${err.errorCode}: ${err.message}`);
      else setErrorMsg('Failed to load spikes & cluster summaries.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    void loadSummary(ctrl.signal);
    if (isAdmin) {
      void loadEmerging(ctrl.signal);
    }
    return () => ctrl.abort();
  }, [loadSummary, loadEmerging, refreshSignal, isAdmin]);

  const handlePromoteEmerging = async (cl: EmergingOutageCluster) => {
    const target = targetDepts[cl.cluster_id] ?? 'APPLICATION';
    setPromoteBusyId(cl.cluster_id);
    try {
      const res = await apiClient.promoteEmergingOutage(cl.cluster_id, {
        target_department: target,
        ticket_ids: cl.ticket_ids,
        reason: `Admin promoted emerging outage ${cl.cluster_id} to ${target}`,
      });
      pushToast(
        'success',
        'Outage Promoted',
        `Moved ${res.data.promoted_count} tickets from ${cl.cluster_id} to ${DEPT_SHORT[target] ?? target}.`,
      );
      await Promise.all([loadSummary(), loadEmerging()]);
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
      else pushToast('error', 'PROMOTE_FAILED', 'Unable to promote emerging outage cluster.');
    } finally {
      setPromoteBusyId(null);
    }
  };

  const activeSpikes = data?.active_spikes ?? [];
  const deptGroups = (data?.department_summaries ?? []).filter((g) => g.clusters.length > 0);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-[-0.015em] text-[#111827]">Spikes &amp; Cluster Summaries</h1>
          <p className="text-xs text-[#6B7280]">
            Dual-mode burst detector (3+ similar / 60 min OR Z-Score &gt;= 2.0) • Semantic cluster intelligence
          </p>
        </div>
        <button
          type="button"
          disabled={loading}
          onClick={() => void loadSummary()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-[#E5E7EB] bg-white px-3.5 py-2 text-xs font-semibold text-[#111827] transition-all duration-200 hover:border-[#D1D5DB] hover:bg-[#F9FAFB] disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 text-[#6B7280] ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
          Recheck Live Spikes
        </button>
      </div>

      {errorMsg && (
        <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs font-medium text-rose-800">
          {errorMsg}
        </div>
      )}

      <SemanticClusterMap
        refreshSignal={refreshSignal}
        onSelectTicket={onSelectTicket}
        onFocusEmergingCluster={(clusterId) => {
          const el = document.querySelector(`[data-cluster-id="${clusterId}"]`);
          if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }}
      />

      {/* Section 1: Live Spike Monitor Banner & Active Cards */}
      <section className="space-y-3">
        {activeSpikes.length === 0 ? (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-200 bg-emerald-50 px-5 py-4 text-emerald-900 shadow-sm">
            <div className="flex items-center gap-3">
              <CheckCircle2 className="h-5 w-5 text-emerald-600" aria-hidden="true" />
              <div>
                <div className="text-sm font-bold">
                  All Systems Normal — Live Spike Detection Active
                </div>
                <div className="text-xs text-emerald-700">
                  Threshold: {data?.threshold_info ?? '3+ similar emails / 60 min OR Z-Score >= 2.0'}
                </div>
              </div>
            </div>
            <span className="rounded-full border border-emerald-300 bg-white px-3 py-1 text-xs font-bold tabular-nums text-emerald-800">
              Active Spikes: 0
            </span>
          </div>
        ) : (
          <div className="grid gap-4 md:grid-cols-2">
            {activeSpikes.map((spk) => (
              <article
                key={spk.spike_id}
                className="space-y-3 rounded-xl border border-rose-200 bg-rose-50/70 p-4 shadow-sm"
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <Flame className="h-4 w-4 text-rose-600" aria-hidden="true" />
                      <h2 className="text-sm font-bold text-slate-900">{spk.cluster_label}</h2>
                    </div>
                    <p className="mt-1 text-xs text-slate-600">
                      <span
                        className={`mr-1.5 inline-flex rounded-full border px-2 py-0.5 text-[10px] font-bold ${DEPT_BADGE_CLASSES[spk.department] ?? 'bg-slate-100 text-slate-700'}`}
                      >
                        {spk.department_label}
                      </span>
                      Started {formatIstTimestamp(spk.started_at)}
                    </p>
                  </div>
                  <span className="rounded-full bg-rose-600 px-2.5 py-0.5 text-[10px] font-bold uppercase text-white">
                    {spk.severity}
                  </span>
                </div>

                <div className="grid grid-cols-3 gap-2 rounded-lg bg-white p-2.5 text-center text-xs">
                  <div>
                    <div className="text-[10px] font-semibold uppercase text-slate-400">Burst Count</div>
                    <div className="font-mono text-sm font-bold tabular-nums text-rose-600">
                      {spk.ticket_count} / {spk.window_minutes}m
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] font-semibold uppercase text-slate-400">Z-Score</div>
                    <div className="font-mono text-sm font-bold tabular-nums text-slate-900">
                      {spk.z_score.toFixed(2)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] font-semibold uppercase text-slate-400">Detector</div>
                    <div className="flex flex-col items-center gap-0.5">
                      <span
                        className="rounded border border-[#BFDBFE] bg-[#EFF6FF] px-1.5 py-0.5 font-mono text-[9px] font-semibold text-[#1E3A8A]"
                        data-testid={`detector-mode-${spk.spike_id}`}
                      >
                        {spk.detector_mode ?? spk.trigger_mode}
                      </span>
                      {typeof spk.statistical_confidence === 'number' && spk.statistical_confidence > 0 && (
                        <span className="font-mono text-[9px] tabular-nums text-slate-500">
                          conf {(spk.statistical_confidence * 100).toFixed(1)}%
                        </span>
                      )}
                    </div>
                  </div>
                </div>

                <button
                  type="button"
                  onClick={() => onViewAffectedTickets?.(spk.ticket_ids)}
                  className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-rose-700 px-3 py-2 text-xs font-semibold text-white hover:bg-rose-800"
                >
                  <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
                  View Affected Tickets ({spk.ticket_ids.length})
                  <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </article>
            ))}
          </div>
        )}
      </section>

      {/* Admin-Only Emerging Unmapped Outage Watch (ZERO mount / API call for Officers) */}
      {isAdmin && (
        <section
          aria-label="Emerging Unmapped Outage Watch"
          className="cp-card overflow-hidden"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E5E7EB] bg-[#F9FAFB] px-5 py-3.5">
            <div className="flex items-center gap-2.5">
              <Radar className="h-4 w-4 text-[#1E3A8A]" aria-hidden="true" />
              <div>
                <h2 className="text-xs font-semibold uppercase tracking-[0.06em] text-[#111827]">
                  Emerging Unmapped Outage Watch (Admin-Only)
                </h2>
                <p className="text-[11px] text-[#6B7280]">
                  Anti-chained semantic clustering of clean UNASSIGNED tickets
                  {emergingMeta ? ` • ${emergingMeta.eligible}/${emergingMeta.scanned} eligible in ${emergingMeta.windowMin}m` : ''}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => void loadEmerging()}
              className="rounded-lg border border-[#E5E7EB] bg-white px-2.5 py-1 text-[11px] font-semibold text-[#111827] hover:bg-[#F3F4F6]"
            >
              Scan Unmapped
            </button>
          </div>
          <div className="p-4">
            {emerging.length === 0 ? (
              <div className="rounded-lg border border-[#E5E7EB] bg-[#F7F8FA] px-4 py-4 text-xs text-[#6B7280]">
                0 emerging unmapped outage clusters detected. Spam, gibberish, and security-held messages are hard-excluded.
              </div>
            ) : (
              <div className="grid gap-3 md:grid-cols-2">
                {emerging.map((cl) => (
                  <article
                    key={cl.cluster_id}
                    className="space-y-3 rounded-xl border border-[#BFDBFE] bg-[#EFF6FF]/40 p-4"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="font-mono text-[10px] font-semibold text-[#1E3A8A]">{cl.cluster_id}</div>
                        <h3 className="text-sm font-semibold text-[#111827]">{cl.label}</h3>
                      </div>
                      <span className="rounded-full bg-[#1E3A8A] px-2.5 py-0.5 font-mono text-[11px] font-semibold tabular-nums text-white">
                        {cl.ticket_count} tickets
                      </span>
                    </div>
                    <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono tabular-nums text-[#374151]">
                      <span className="rounded border border-[#A7F3D0] bg-[#ECFDF5] px-2 py-0.5 text-[#065F46]">
                        coh {cl.mean_pairwise_cosine.toFixed(2)}
                      </span>
                      <span className="rounded border border-[#E5E7EB] bg-white px-2 py-0.5">
                        cent ≥ {cl.min_centroid_cosine.toFixed(2)}
                      </span>
                    </div>
                    {cl.top_terms.length > 0 && (
                      <div className="flex flex-wrap gap-1.5">
                        {cl.top_terms.map((t) => (
                          <span key={t} className="rounded-md border border-[#E5E7EB] bg-white px-2 py-0.5 font-mono text-[10px] text-[#374151]">
                            {t}
                          </span>
                        ))}
                      </div>
                    )}
                    <div className="flex items-center gap-2 pt-1">
                      <select
                        aria-label={`Target department for ${cl.cluster_id}`}
                        value={targetDepts[cl.cluster_id] ?? 'APPLICATION'}
                        onChange={(e) =>
                          setTargetDepts((prev) => ({ ...prev, [cl.cluster_id]: e.target.value }))
                        }
                        className="flex-1 rounded-lg border border-[#E5E7EB] bg-white px-2.5 py-1.5 text-xs font-medium text-[#111827]"
                      >
                        {PROMOTE_DEPTS.map((d) => (
                          <option key={d} value={d}>
                            {DEPT_SHORT[d] ?? d}
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        disabled={promoteBusyId === cl.cluster_id}
                        onClick={() => void handlePromoteEmerging(cl)}
                        className="rounded-lg bg-[#1E3A8A] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
                      >
                        {promoteBusyId === cl.cluster_id ? 'Promoting…' : 'Promote'}
                      </button>
                    </div>
                  </article>
                ))}
              </div>
            )}
          </div>
        </section>
      )}

      {/* Section 2: Live Analytics Charts */}
      {data && (
        <section className="grid gap-4 xl:grid-cols-2">
          <DepartmentVolumeBarChart data={data.volume_by_department} />
          <TopClustersHorizontalBarChart clusters={data.top_clusters} />
        </section>
      )}

      {/* Section 3: Department-Wise Cluster Summaries Grid */}
      <section className="space-y-4">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-[#1E3A8A]" aria-hidden="true" />
          <h2 className="text-sm font-semibold tracking-[-0.01em] text-[#111827]">
            Department-Wise Semantic Cluster Summaries
          </h2>
        </div>

        {deptGroups.length === 0 ? (
          <div className="cp-card p-10 text-center text-sm text-[#6B7280]">
            No semantic clusters yet — ingest live emails via NexoraMail or QA Simulator to generate clusters.
          </div>
        ) : (
          <div className="space-y-6">
            {deptGroups.map((group) => (
              <div key={group.department} className="space-y-3">
                <div className="flex items-center gap-2">
                  <span
                    className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-0.5 text-xs font-semibold ${DEPT_BADGE_CLASSES[group.department] ?? 'border-[#E5E7EB] bg-[#F9FAFB] text-[#111827]'}`}
                  >
                    <span
                      className="h-1.5 w-1.5 shrink-0 rounded-full"
                      style={{ backgroundColor: DEPT_DOT_COLORS[group.department] ?? '#6B7280' }}
                      aria-hidden="true"
                    />
                    {group.display_name}
                  </span>
                  <span className="text-xs font-medium tabular-nums text-[#6B7280]">
                    {group.total_tickets} tickets • {group.clusters.length} clusters
                  </span>
                </div>
                <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
                  {group.clusters.map((cl) => (
                    <article
                      key={cl.cluster_key}
                      className="cp-card flex flex-col justify-between p-5 transition-colors duration-200"
                    >
                      <div>
                        <div className="flex items-start justify-between gap-2">
                          <h3 className="text-sm font-semibold text-[#111827]">{cl.label}</h3>
                          <div className="flex shrink-0 items-center gap-1.5">
                            {typeof cl.cohesion_score === 'number' && (
                              <span className="rounded-full border border-[#A7F3D0] bg-[#ECFDF5] px-2 py-0.5 font-mono text-[10px] font-semibold tabular-nums text-[#065F46]">
                                coh {cl.cohesion_score.toFixed(2)}
                              </span>
                            )}
                            <span className="rounded-full bg-[#1E3A8A] px-2 py-0.5 font-mono text-[11px] font-semibold tabular-nums text-white">
                              {cl.ticket_count}
                            </span>
                          </div>
                        </div>
                        <blockquote className="mt-3 rounded-lg border-l-2 border-[#1E3A8A] bg-[#F9FAFB] px-3 py-2 text-xs leading-relaxed text-[#374151]">
                          {cl.lexrank_summary || cl.summary}
                        </blockquote>
                        {cl.keywords.length > 0 && (
                          <div className="mt-3 flex flex-wrap gap-1.5">
                            {cl.keywords.map((kw) => (
                              <span
                                key={kw}
                                className="rounded-md border border-[#E5E7EB] bg-[#F9FAFB] px-2 py-0.5 font-mono text-[10px] font-medium text-[#374151]"
                              >
                                {kw}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                      <div className="mt-4 flex items-center justify-between border-t border-[#F3F4F6] pt-3 text-[11px]">
                        <span
                          className={`rounded-md border px-2 py-0.5 font-semibold ${PRIORITY_BADGE_CLASSES[cl.dominant_priority] ?? 'border-[#E5E7EB] bg-[#F3F4F6] text-[#4B5563]'}`}
                        >
                          {PRIORITY_LABELS[cl.dominant_priority] ?? cl.dominant_priority}
                        </span>
                        <span className="tabular-nums text-[#9CA3AF]">
                          {formatIstTimestamp(cl.updated_at)}
                        </span>
                      </div>
                    </article>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
