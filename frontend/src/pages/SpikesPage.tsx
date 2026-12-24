import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Flame,
  Layers,
  RefreshCw,
} from 'lucide-react';
import { ApiError, apiClient } from '../api/client';
import {
  DepartmentVolumeBarChart,
  TopClustersHorizontalBarChart,
} from '../components/SvgCharts';
import {
  DEPT_BADGE_CLASSES,
  PRIORITY_BADGE_CLASSES,
  PRIORITY_LABELS,
} from '../types/api';
import type { SpikesSummaryResponse } from '../types/api';
import { formatIstTimestamp } from '../utils/time';

interface SpikesPageProps {
  refreshSignal: number;
  onViewAffectedTickets?: (ticketIds: number[]) => void;
}

export function SpikesPage({ refreshSignal, onViewAffectedTickets }: SpikesPageProps) {
  const [data, setData] = useState<SpikesSummaryResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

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
    return () => ctrl.abort();
  }, [loadSummary, refreshSignal]);

  const activeSpikes = data?.active_spikes ?? [];
  const deptGroups = (data?.department_summaries ?? []).filter((g) => g.clusters.length > 0);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-bold text-slate-900">Spikes &amp; Cluster Summaries</h1>
          <p className="text-xs text-slate-500">
            Dual-mode burst detector (3+ similar / 60 min OR Z-Score &gt;= 2.0) • Semantic cluster intelligence
          </p>
        </div>
        <button
          type="button"
          disabled={loading}
          onClick={() => void loadSummary()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
          Recheck Live Spikes
        </button>
      </div>

      {errorMsg && (
        <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs font-medium text-rose-800">
          {errorMsg}
        </div>
      )}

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
                    <div className="text-[10px] font-semibold uppercase text-slate-400">Trigger</div>
                    <div className="font-mono text-xs font-bold text-slate-700">{spk.trigger_mode}</div>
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
          <Layers className="h-4 w-4 text-sky-600" aria-hidden="true" />
          <h2 className="text-sm font-bold text-slate-900">
            Department-Wise Semantic Cluster Summaries
          </h2>
        </div>

        {deptGroups.length === 0 ? (
          <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
            No semantic clusters yet — ingest live emails via NexoraMail or QA Simulator to generate clusters.
          </div>
        ) : (
          <div className="space-y-5">
            {deptGroups.map((group) => (
              <div key={group.department} className="space-y-2.5">
                <div className="flex items-center gap-2">
                  <span
                    className={`rounded-full border px-2.5 py-0.5 text-xs font-bold ${DEPT_BADGE_CLASSES[group.department] ?? 'bg-slate-100 text-slate-700'}`}
                  >
                    {group.display_name}
                  </span>
                  <span className="text-xs font-semibold tabular-nums text-slate-500">
                    {group.total_tickets} tickets • {group.clusters.length} clusters
                  </span>
                </div>
                <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
                  {group.clusters.map((cl) => (
                    <article
                      key={cl.cluster_key}
                      className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-4 shadow-sm"
                    >
                      <div>
                        <div className="flex items-start justify-between gap-2">
                          <h3 className="text-sm font-bold text-slate-900">{cl.label}</h3>
                          <div className="flex shrink-0 items-center gap-1.5">
                            {typeof cl.cohesion_score === 'number' && (
                              <span className="rounded-full border border-emerald-200 bg-emerald-50 px-2 py-0.5 font-mono text-[10px] font-bold tabular-nums text-emerald-800">
                                coh {cl.cohesion_score.toFixed(2)}
                              </span>
                            )}
                            <span className="rounded-full bg-slate-900 px-2 py-0.5 font-mono text-[11px] font-bold tabular-nums text-white">
                              {cl.ticket_count}
                            </span>
                          </div>
                        </div>
                        <blockquote className="mt-2 rounded-lg border-l-2 border-sky-400 bg-slate-50 px-2.5 py-2 text-xs leading-relaxed text-slate-700">
                          {cl.lexrank_summary || cl.summary}
                        </blockquote>
                        {cl.keywords.length > 0 && (
                          <div className="mt-2.5 flex flex-wrap gap-1">
                            {cl.keywords.map((kw) => (
                              <span
                                key={kw}
                                className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-[10px] font-medium text-slate-700"
                              >
                                {kw}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                      <div className="mt-3 flex items-center justify-between border-t border-slate-100 pt-2.5 text-[11px]">
                        <span
                          className={`rounded border px-1.5 py-0.5 font-semibold ${PRIORITY_BADGE_CLASSES[cl.dominant_priority] ?? 'bg-slate-100 text-slate-700'}`}
                        >
                          {PRIORITY_LABELS[cl.dominant_priority] ?? cl.dominant_priority}
                        </span>
                        <span className="tabular-nums text-slate-400">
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
