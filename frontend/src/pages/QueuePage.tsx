import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Lock,
  Pause,
  Play,
  RefreshCw,
} from 'lucide-react';
import { ApiError, apiClient } from '../api/client';
import { useAuth } from '../context/AuthContext';
import { useVisibilityPolling } from '../hooks/useVisibilityPolling';
import type {
  ActivityEvent,
  Department,
  PriorityLevel,
  QueueSummary,
  TicketSummary,
} from '../types/api';

interface QueuePageProps {
  refreshSignal: number;
  onSelectTicket: (complaintId: number) => void;
}

const DEPARTMENTS: Department[] = ['IT_ACCESS', 'NETWORK', 'APPLICATION'];
const PRIORITIES: PriorityLevel[] = ['P1', 'P2', 'P3', 'P4'];
const ROUTING_STATUSES = [
  'AUTO_ROUTED',
  'HUMAN_REVIEW_LOW_CONF',
  'HUMAN_REVIEW_AMBIGUOUS',
  'HUMAN_REVIEW_NOVEL',
  'OVERRIDDEN',
];

function priorityBadge(p: PriorityLevel): string {
  if (p === 'P1') return 'bg-rose-100 text-rose-800 border-rose-300';
  if (p === 'P2') return 'bg-amber-100 text-amber-800 border-amber-300';
  if (p === 'P3') return 'bg-indigo-100 text-indigo-800 border-indigo-300';
  return 'bg-slate-100 text-slate-700 border-slate-300';
}

export function QueuePage({ refreshSignal, onSelectTicket }: QueuePageProps) {
  const { officer, isAdmin } = useAuth();
  const [deptFilter, setDeptFilter] = useState<string>('');
  const [statusFilter, setStatusFilter] = useState<string>('');
  const [prioFilter, setPrioFilter] = useState<string>('');

  const [summary, setSummary] = useState<QueueSummary | null>(null);
  const [tickets, setTickets] = useState<TicketSummary[]>([]);
  const [cursorStack, setCursorStack] = useState<Array<string | null>>([null]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [hasMore, setHasMore] = useState(false);
  const [queryMs, setQueryMs] = useState<number>(0);

  const [feed, setFeed] = useState<ActivityEvent[]>([]);
  const [livePolling, setLivePolling] = useState(true);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const currentCursor = cursorStack[cursorStack.length - 1] ?? null;
  const activeDeptParam = isAdmin ? deptFilter || null : null;
  const filterAbortRef = useRef<AbortController | null>(null);

  const fetchAll = useCallback(
    async (cursorValue: string | null, signal?: AbortSignal) => {
      setLoading(true);
      setErrorMsg(null);
      try {
        const [sumRes, listRes, feedRes] = await Promise.all([
          apiClient.getQueueSummary(activeDeptParam, signal),
          apiClient.listTickets(
            {
              department: activeDeptParam,
              routing_status: statusFilter || null,
              priority_level: prioFilter || null,
              cursor: cursorValue,
              page_size: 20,
            },
            signal,
          ),
          apiClient.getActivityFeed({ department: activeDeptParam, limit: 15 }, signal),
        ]);
        setSummary(sumRes.data);
        setTickets(listRes.data.items);
        setNextCursor(listRes.data.next_cursor);
        setHasMore(listRes.data.has_more);
        setQueryMs(listRes.data.query_ms);
        setFeed(feedRes.data.items);
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        if (err instanceof ApiError) {
          setErrorMsg(`${err.errorCode}: ${err.message}`);
        } else {
          setErrorMsg('Failed to load queue data.');
        }
      } finally {
        setLoading(false);
      }
    },
    [activeDeptParam, statusFilter, prioFilter],
  );

  useEffect(() => {
    if (filterAbortRef.current) filterAbortRef.current.abort();
    const ctrl = new AbortController();
    filterAbortRef.current = ctrl;
    void fetchAll(currentCursor, ctrl.signal);
    return () => ctrl.abort();
  }, [fetchAll, currentCursor, refreshSignal]);

  const pollFeed = useCallback(
    async (signal: AbortSignal) => {
      try {
        const res = await apiClient.getActivityFeed(
          { department: activeDeptParam, limit: 15 },
          signal,
        );
        setFeed(res.data.items);
      } catch {
        // Polling failures are silent unless user refreshes manually.
      }
    },
    [activeDeptParam],
  );

  useVisibilityPolling(pollFeed, 15_000, livePolling);

  const resetAndFilter = (updater: () => void) => {
    updater();
    setCursorStack([null]);
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-slate-900">
            {isAdmin ? 'All-Department Triage Queue' : `${officer?.department ?? ''} Department Queue`}
          </h1>
          <p className="text-xs text-slate-600">
            Keyset cursor pagination • Masked PII payloads • Query time {queryMs.toFixed(2)} ms
          </p>
        </div>

        <button
          type="button"
          onClick={() => void fetchAll(currentCursor)}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
        >
          <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
          Sync Queue
        </button>
      </div>

      {summary && (
        <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
              Scoped Complaints
            </p>
            <p className="mt-1 font-mono text-2xl font-bold text-slate-900">
              {summary.total_complaints}
            </p>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
              Pending SOP Drafts
            </p>
            <p className="mt-1 font-mono text-2xl font-bold text-sky-700">
              {summary.pending_sop_drafts}
            </p>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
              Active Spike Alerts
            </p>
            <p className="mt-1 font-mono text-2xl font-bold text-rose-700">
              {summary.active_spike_alerts}
            </p>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <p className="text-xs font-medium uppercase tracking-wide text-slate-500">P1 Critical</p>
            <p className="mt-1 font-mono text-2xl font-bold text-amber-700">
              {summary.by_priority_level?.P1 ?? 0}
            </p>
          </div>
        </section>
      )}

      <section className="flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 bg-white p-3.5 shadow-sm">
        {isAdmin ? (
          <label className="text-xs font-medium text-slate-600">
            Department
            <select
              aria-label="Filter by department"
              value={deptFilter}
              onChange={(e) => resetAndFilter(() => setDeptFilter(e.target.value))}
              className="ml-2 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
            >
              <option value="">ALL</option>
              {DEPARTMENTS.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </label>
        ) : (
          <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-300 bg-sky-50 px-3 py-1 font-mono text-xs font-semibold text-sky-900">
            <Lock className="h-3.5 w-3.5" aria-hidden="true" />
            Locked Scope: {officer?.department}
          </span>
        )}

        <label className="text-xs font-medium text-slate-600">
          Routing Status
          <select
            aria-label="Filter by routing status"
            value={statusFilter}
            onChange={(e) => resetAndFilter(() => setStatusFilter(e.target.value))}
            className="ml-2 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
          >
            <option value="">ALL</option>
            {ROUTING_STATUSES.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </label>

        <label className="text-xs font-medium text-slate-600">
          Priority
          <select
            aria-label="Filter by priority"
            value={prioFilter}
            onChange={(e) => resetAndFilter(() => setPrioFilter(e.target.value))}
            className="ml-2 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
          >
            <option value="">ALL</option>
            {PRIORITIES.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
        </label>
      </section>

      {errorMsg && (
        <div role="alert" className="rounded-lg border border-rose-300 bg-rose-50 p-3 text-sm text-rose-900">
          {errorMsg}
        </div>
      )}

      <div className="grid gap-5 xl:grid-cols-3">
        <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm xl:col-span-2">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase tracking-wide text-slate-600">
                <tr>
                  <th className="px-4 py-2.5">ID</th>
                  <th className="px-4 py-2.5">Masked Subject</th>
                  <th className="px-4 py-2.5">Dept</th>
                  <th className="px-4 py-2.5">Priority</th>
                  <th className="px-4 py-2.5">Routing</th>
                  <th className="px-4 py-2.5">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {loading && tickets.length === 0 ? (
                  <tr>
                    <td colSpan={6} className="px-4 py-8 text-center text-slate-500">
                      Loading tickets…
                    </td>
                  </tr>
                ) : tickets.length === 0 ? (
                  <tr>
                    <td colSpan={6} className="px-4 py-8 text-center text-slate-500">
                      No tickets match the current scoped filters.
                    </td>
                  </tr>
                ) : (
                  tickets.map((t) => (
                    <tr
                      key={t.complaint_id}
                      tabIndex={0}
                      role="button"
                      onClick={() => onSelectTicket(t.complaint_id)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          onSelectTicket(t.complaint_id);
                        }
                      }}
                      className="cursor-pointer transition-colors hover:bg-sky-50 focus:bg-sky-50 focus:outline-none"
                    >
                      <td className="px-4 py-2.5 font-mono font-semibold text-slate-900">
                        #{t.complaint_id}
                      </td>
                      <td className="max-w-xs truncate px-4 py-2.5 text-slate-800">
                        {t.masked_subject}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-slate-700">
                        {t.final_dept ?? t.predicted_dept}
                      </td>
                      <td className="px-4 py-2.5">
                        <span
                          className={`inline-block rounded border px-1.5 py-0.5 font-mono text-[11px] font-semibold ${priorityBadge(t.priority_level)}`}
                        >
                          {t.priority_level}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[11px] text-slate-600">
                        {t.routing_status}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[11px] text-slate-600">
                        {t.ticket_status}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>

          <div className="flex items-center justify-between border-t border-slate-200 bg-slate-50 px-4 py-2.5 text-xs">
            <span className="font-mono text-slate-600">Page {cursorStack.length} (Keyset Seek)</span>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={cursorStack.length <= 1 || loading}
                onClick={() => setCursorStack((s) => s.slice(0, -1))}
                className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
                Prev
              </button>
              <button
                type="button"
                disabled={!hasMore || !nextCursor || loading}
                onClick={() => {
                  if (nextCursor) setCursorStack((s) => [...s, nextCursor]);
                }}
                className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-40"
              >
                Next
                <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          </div>
        </section>

        <aside className="flex flex-col rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900">
              <Activity className="h-4 w-4 text-sky-600" aria-hidden="true" />
              Live Activity Feed
            </h2>
            <button
              type="button"
              onClick={() => setLivePolling((p) => !p)}
              className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                livePolling
                  ? 'bg-emerald-100 text-emerald-800'
                  : 'bg-slate-200 text-slate-700'
              }`}
            >
              {livePolling ? (
                <>
                  <Pause className="h-3 w-3" aria-hidden="true" /> Live
                </>
              ) : (
                <>
                  <Play className="h-3 w-3" aria-hidden="true" /> Paused
                </>
              )}
            </button>
          </div>

          <ul className="space-y-2.5 overflow-y-auto text-xs">
            {feed.length === 0 ? (
              <li className="text-slate-500">No recent audit events in scope.</li>
            ) : (
              feed.map((ev) => (
                <li
                  key={ev.log_id}
                  className="rounded-lg border border-slate-100 bg-slate-50 p-2.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono font-semibold text-slate-800">{ev.action_type}</span>
                    <button
                      type="button"
                      onClick={() => onSelectTicket(ev.complaint_id)}
                      className="font-mono text-sky-700 hover:underline"
                    >
                      #{ev.complaint_id}
                    </button>
                  </div>
                  <p className="mt-0.5 text-slate-600">{ev.reason}</p>
                  <p className="mt-1 font-mono text-[10px] text-slate-400">
                    {ev.department} • {ev.timestamp}
                  </p>
                </li>
              ))
            )}
          </ul>
        </aside>
      </div>
    </div>
  );
}
