import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRightLeft,
  Eye,
  EyeOff,
  Search,
  Trash2,
  X,
} from 'lucide-react';
import { ApiError, apiClient } from '../api/client';
import { useAuth } from '../context/AuthContext';
import { useToast } from '../components/ToastProvider';
import {
  DEPT_BADGE_CLASSES,
  DEPT_LABELS,
  DEPT_SHORT,
  ENTERPRISE_DEPARTMENTS,
  PRIORITY_BADGE_CLASSES,
  PRIORITY_LABELS,
} from '../types/api';
import type {
  Department,
  EnterpriseQueueKPIs,
  EnterpriseTicket,
  PriorityLevel,
} from '../types/api';
import { formatIstTimestamp, formatRelativeTime } from '../utils/time';

interface QueuePageProps {
  refreshSignal: number;
  onSelectTicket: (complaintId: number) => void;
  filterTicketIds?: number[] | null;
  onClearTicketIdsFilter?: () => void;
}

const PRIORITIES: PriorityLevel[] = ['P1', 'P2', 'P3', 'P4'];
const STATUSES = ['New', 'Needs Review', 'Clustered', 'Draft Ready', 'Approved', 'Resolved', 'Security Hold'];

function statusBadge(st: string): string {
  const low = st.toLowerCase();
  if (low.includes('security')) return 'bg-rose-100 text-rose-800 border-rose-300';
  if (low.includes('needs review')) return 'bg-amber-100 text-amber-900 border-amber-400';
  if (low.includes('approved') || low.includes('resolved')) return 'bg-emerald-50 text-emerald-700 border-emerald-200';
  if (low.includes('draft')) return 'bg-sky-50 text-sky-700 border-sky-200';
  if (low.includes('cluster')) return 'bg-indigo-50 text-indigo-700 border-indigo-200';
  return 'bg-slate-100 text-slate-700 border-slate-200';
}

function modeBadge(mode: string): string {
  if (mode === 'OOD_QUARANTINED') return 'bg-amber-100 text-amber-900 border-amber-400';
  if (mode === 'Override' || mode === 'ADMIN_OVERRIDDEN') return 'bg-purple-50 text-purple-700 border-purple-200';
  if (mode === 'Review') return 'bg-amber-50 text-amber-800 border-amber-200';
  return 'bg-emerald-50 text-emerald-700 border-emerald-200';
}

export function QueuePage({
  refreshSignal,
  onSelectTicket,
  filterTicketIds = null,
  onClearTicketIdsFilter,
}: QueuePageProps) {
  const { officer, isAdmin } = useAuth();
  const { pushToast } = useToast();

  const [deptFilter, setDeptFilter] = useState<string>('ALL');
  const [prioFilter, setPrioFilter] = useState<string>('ALL');
  const [statusFilter, setStatusFilter] = useState<string>('ALL');
  const [searchText, setSearchText] = useState<string>('');
  const [showOriginalSender, setShowOriginalSender] = useState<boolean>(false);

  const [tickets, setTickets] = useState<EnterpriseTicket[]>([]);
  const [kpis, setKpis] = useState<EnterpriseQueueKPIs>({
    total_live_emails: 0,
    active_issue_clusters: 0,
    needs_review_or_escalated: 0,
    active_spike_alerts: 0,
    resolved_or_approved_today: 0,
  });
  const [byDept, setByDept] = useState<Record<string, number>>({});
  const [queryMs, setQueryMs] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [reassignTarget, setReassignTarget] = useState<EnterpriseTicket | null>(null);
  const [reassignDept, setReassignDept] = useState<Department>('IT_ACCESS');
  const [reassignReason, setReassignReason] = useState<string>('');
  const [deleteTarget, setDeleteTarget] = useState<EnterpriseTicket | null>(null);
  const [mutating, setMutating] = useState<boolean>(false);
  const seenIdsRef = useRef<Set<number> | null>(null);
  const [highlightIds, setHighlightIds] = useState<Set<number>>(() => new Set());

  const abortRef = useRef<AbortController | null>(null);

  const fetchQueue = useCallback(
    async (signal?: AbortSignal) => {
      setLoading(true);
      setErrorMsg(null);
      try {
        const res = await apiClient.listEnterpriseTickets(
          {
            department: isAdmin ? deptFilter : officer?.department ?? 'ALL',
            priority_level: prioFilter,
            status: statusFilter,
            search: searchText,
            ticket_ids: filterTicketIds,
            include_original_sender: isAdmin && showOriginalSender,
            limit: 150,
          },
          signal,
        );
        const nextItems = res.data.items;
        // Detect newly arrived tickets on live polls -> toast + 4s highlight pulse
        const nextIds = new Set(nextItems.map((it) => it.complaint_id));
        if (seenIdsRef.current !== null && seenIdsRef.current.size > 0) {
          const fresh = nextItems.filter((it) => !seenIdsRef.current!.has(it.complaint_id));
          if (fresh.length > 0 && fresh.length <= 5) {
            fresh.forEach((ft) => {
              pushToast('info', `New ${ft.department_short} ticket ${ft.ticket_code} arrived`, ft.masked_subject.slice(0, 70));
            });
            setHighlightIds(new Set(fresh.map((ft) => ft.complaint_id)));
            window.setTimeout(() => setHighlightIds(new Set()), 4000);
          }
        }
        seenIdsRef.current = nextIds;
        setTickets(nextItems);
        setKpis(res.data.kpis);
        setByDept(res.data.by_department);
        setQueryMs(res.data.query_ms);
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        if (err instanceof ApiError) setErrorMsg(`${err.errorCode}: ${err.message}`);
        else setErrorMsg('Failed to load live Master Queue.');
      } finally {
        setLoading(false);
      }
    },
    [isAdmin, officer?.department, deptFilter, prioFilter, statusFilter, searchText, filterTicketIds, showOriginalSender],
  );

  useEffect(() => {
    if (abortRef.current) abortRef.current.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    void fetchQueue(ctrl.signal);
    return () => ctrl.abort();
  }, [fetchQueue, refreshSignal]);

  const handleReassignSubmit = async () => {
    if (!reassignTarget) return;
    if (reassignDept === reassignTarget.department) {
      pushToast('warning', 'No Change', 'Choose a different destination department.');
      return;
    }
    setMutating(true);
    try {
      await apiClient.overrideEnterpriseTicket(reassignTarget.complaint_id, {
        new_department: reassignDept,
        reason: reassignReason.trim() || 'Admin manual reassignment',
      });
      pushToast(
        'success',
        'Department Reassigned',
        `${reassignTarget.ticket_code} moved to ${DEPT_SHORT[reassignDept] ?? reassignDept}`,
      );
      setReassignTarget(null);
      setReassignReason('');
      await fetchQueue();
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
      else pushToast('error', 'Reassign Failed', 'Could not update ticket department.');
    } finally {
      setMutating(false);
    }
  };

  const handleDeleteConfirm = async () => {
    if (!deleteTarget) return;
    setMutating(true);
    try {
      await apiClient.deleteEnterpriseTicket(deleteTarget.complaint_id);
      pushToast('success', 'Ticket Deleted', `${deleteTarget.ticket_code} removed from active queue`);
      setDeleteTarget(null);
      await fetchQueue();
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
      else pushToast('error', 'Delete Failed', 'Could not delete ticket.');
    } finally {
      setMutating(false);
    }
  };

  const totalAllDepts = Object.values(byDept).reduce((a, b) => a + b, 0);

  return (
    <div className="space-y-5">
      {/* Top 5 KPI Strip */}
      <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
            Total Live Emails
          </p>
          <p className="mt-1.5 text-2xl font-bold tabular-nums text-slate-900">
            {kpis.total_live_emails}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-500">Across all 6 departments</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
            Active Issue Clusters
          </p>
          <p className="mt-1.5 text-2xl font-bold tabular-nums text-sky-700">
            {kpis.active_issue_clusters}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-500">Semantic MiniLM groups</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
            Needs Review / Escalated
          </p>
          <p className="mt-1.5 text-2xl font-bold tabular-nums text-amber-600">
            {kpis.needs_review_or_escalated}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-500">Review or Security Hold</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
            Active Spike Alerts
          </p>
          <p className="mt-1.5 text-2xl font-bold tabular-nums text-rose-600">
            {kpis.active_spike_alerts}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-500">3+ burst or Z &gt;= 2.0</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
            Resolved / Approved Today
          </p>
          <p className="mt-1.5 text-2xl font-bold tabular-nums text-emerald-600">
            {kpis.resolved_or_approved_today}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-500">Human-verified actions</p>
        </div>
      </section>

      {/* Active Spike Jump Banner */}
      {filterTicketIds && filterTicketIds.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-900">
          <span className="inline-flex items-center gap-2 font-semibold">
            <AlertTriangle className="h-4 w-4 text-rose-600" aria-hidden="true" />
            Showing {filterTicketIds.length} spike-affected tickets
          </span>
          {onClearTicketIdsFilter && (
            <button
              type="button"
              onClick={onClearTicketIdsFilter}
              className="rounded-lg border border-rose-300 bg-white px-2.5 py-1 text-xs font-semibold text-rose-800 hover:bg-rose-100"
            >
              Show All Tickets
            </button>
          )}
        </div>
      )}

      {/* Filter Bar */}
      <section className="space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        {isAdmin && (
          <div className="flex flex-wrap items-center gap-1.5 border-b border-slate-100 pb-3">
            <button
              type="button"
              onClick={() => setDeptFilter('ALL')}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                deptFilter === 'ALL'
                  ? 'bg-slate-900 text-white'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
              }`}
            >
              All ({totalAllDepts})
            </button>
            {ENTERPRISE_DEPARTMENTS.map((d) => (
              <button
                key={d}
                type="button"
                onClick={() => setDeptFilter(d)}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                  deptFilter === d
                    ? 'bg-sky-600 text-white'
                    : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                }`}
              >
                {DEPT_SHORT[d]} ({byDept[d] ?? 0})
              </button>
            ))}
            <button
              type="button"
              onClick={() => setDeptFilter('UNASSIGNED')}
              className={`rounded-lg border px-3 py-1.5 text-xs font-semibold transition-colors ${
                deptFilter === 'UNASSIGNED'
                  ? 'border-amber-600 bg-amber-600 text-white'
                  : 'border-amber-300 bg-amber-50 text-amber-900 hover:bg-amber-100'
              }`}
            >
              Quarantined / OOD ({kpis.quarantined_count ?? 0})
            </button>
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="relative">
              <Search
                className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400"
                aria-hidden="true"
              />
              <input
                type="text"
                aria-label="Search tickets"
                value={searchText}
                onChange={(e) => setSearchText(e.target.value)}
                placeholder="Search Ticket ID, Sender, Subject, Cluster…"
                className="w-64 rounded-lg border border-slate-200 bg-slate-50 py-1.5 pl-8 pr-3 text-xs focus:border-sky-500 focus:bg-white focus:outline-none sm:w-72"
              />
            </div>

            <select
              aria-label="Filter by priority"
              value={prioFilter}
              onChange={(e) => setPrioFilter(e.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700"
            >
              <option value="ALL">All Priorities</option>
              {PRIORITIES.map((p) => (
                <option key={p} value={p}>
                  {PRIORITY_LABELS[p]}
                </option>
              ))}
            </select>

            <select
              aria-label="Filter by status"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700"
            >
              <option value="ALL">All Statuses</option>
              {STATUSES.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-3 text-xs">
            {isAdmin && (
              <button
                type="button"
                onClick={() => setShowOriginalSender((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition-colors ${
                  showOriginalSender
                    ? 'border-amber-300 bg-amber-50 text-amber-800'
                    : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                }`}
              >
                {showOriginalSender ? (
                  <>
                    <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                    Show Masked
                  </>
                ) : (
                  <>
                    <EyeOff className="h-3.5 w-3.5" aria-hidden="true" />
                    Show Original Sender
                  </>
                )}
              </button>
            )}
            <span className="font-mono text-[11px] tabular-nums text-slate-500">
              {tickets.length} rows • {queryMs.toFixed(1)} ms
            </span>
          </div>
        </div>
      </section>

      {errorMsg && (
        <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs font-medium text-rose-800">
          {errorMsg}
        </div>
      )}

      {/* Mandatory 10-Column Master Queue Table */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[1120px] text-left text-xs">
            <thead className="sticky top-0 border-b border-slate-200 bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
              <tr>
                <th className="px-3.5 py-3">Ticket ID</th>
                <th className="px-3.5 py-3">Sender (From)</th>
                <th className="px-3.5 py-3">Routed To</th>
                <th className="px-3.5 py-3">Subject</th>
                <th className="px-3.5 py-3">Cluster / Issue Group</th>
                <th className="px-3.5 py-3">Priority</th>
                <th className="px-3.5 py-3">Routing Conf.</th>
                <th className="px-3.5 py-3">Status</th>
                <th className="px-3.5 py-3">Received</th>
                <th className="px-3.5 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {loading && tickets.length === 0 ? (
                Array.from({ length: 5 }).map((_, i) => (
                  <tr key={i} className="animate-pulse">
                    <td colSpan={10} className="px-4 py-4">
                      <div className="h-4 rounded bg-slate-100" />
                    </td>
                  </tr>
                ))
              ) : tickets.length === 0 ? (
                <tr>
                  <td colSpan={10} className="px-4 py-12 text-center text-sm text-slate-500">
                    No live tickets match the selected filters.
                  </td>
                </tr>
              ) : (
                tickets.map((t) => (
                  <tr
                    key={t.complaint_id}
                    className={`transition-colors hover:bg-sky-50/50 ${
                      highlightIds.has(t.complaint_id) ? 'bg-emerald-50/90 animate-pulse' : ''
                    }`}
                  >
                    <td className="px-3.5 py-3">
                      <button
                        type="button"
                        onClick={() => onSelectTicket(t.complaint_id)}
                        className="font-mono font-bold text-sky-700 hover:underline"
                      >
                        {t.ticket_code}
                      </button>
                    </td>
                    <td className="max-w-[175px] truncate px-3.5 py-3 text-slate-700" title={showOriginalSender && t.sender_original ? t.sender_original : t.sender_masked}>
                      {showOriginalSender && t.sender_original ? t.sender_original : t.sender_masked}
                    </td>
                    <td className="px-3.5 py-3">
                      <span
                        className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-semibold ${DEPT_BADGE_CLASSES[t.department] ?? 'bg-slate-100 text-slate-700 border-slate-200'}`}
                        title={DEPT_LABELS[t.department] ?? t.department}
                      >
                        {t.department_short}
                      </span>
                    </td>
                    <td className="max-w-[240px] min-w-0 break-words [overflow-wrap:anywhere] px-3.5 py-3 font-medium text-slate-900" title={t.masked_subject}>
                      {t.masked_subject}
                    </td>
                    <td className="px-3.5 py-3">
                      <span className="inline-flex items-center gap-1.5 text-slate-700">
                        <span className="max-w-[165px] truncate" title={t.cluster_label}>
                          {t.cluster_label}
                        </span>
                        <span className="rounded-md bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] font-bold tabular-nums text-slate-600">
                          {t.cluster_size}
                        </span>
                      </span>
                    </td>
                    <td className="px-3.5 py-3">
                      <span
                        className={`inline-flex rounded-md border px-2 py-0.5 text-[11px] font-bold ${PRIORITY_BADGE_CLASSES[t.priority_level] ?? 'bg-slate-100 text-slate-700'}`}
                      >
                        {PRIORITY_LABELS[t.priority_level] ?? t.priority_level}
                      </span>
                    </td>
                    <td className="px-3.5 py-3">
                      <div className="flex items-center gap-1.5">
                        <span className="font-mono font-semibold tabular-nums text-slate-800">
                          {Math.round(t.routing_confidence * 100)}%
                        </span>
                        <span className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${modeBadge(t.routing_mode)}`}>
                          {t.routing_mode}
                        </span>
                      </div>
                    </td>
                    <td className="px-3.5 py-3">
                      <span className={`inline-flex rounded-full border px-2 py-0.5 text-[11px] font-semibold ${statusBadge(t.ticket_status)}`}>
                        {t.ticket_status}
                      </span>
                    </td>
                    <td
                      className="whitespace-nowrap px-3.5 py-3 text-[11px] tabular-nums text-slate-500"
                      title={formatIstTimestamp(t.received_at)}
                    >
                      {formatRelativeTime(t.received_at)}
                    </td>
                    <td className="px-3.5 py-3">
                      <div className="flex items-center justify-end gap-1">
                        <button
                          type="button"
                          title="Inspect Ticket Drawer"
                          aria-label={`Inspect ${t.ticket_code}`}
                          onClick={() => onSelectTicket(t.complaint_id)}
                          className="rounded-lg border border-slate-200 bg-white p-1.5 text-slate-600 hover:bg-sky-50 hover:text-sky-700"
                        >
                          <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                        </button>
                        {isAdmin && (
                          <>
                            <button
                              type="button"
                              title="Reassign Department"
                              aria-label={`Reassign ${t.ticket_code}`}
                              onClick={() => {
                                setReassignTarget(t);
                                setReassignDept(t.department);
                                setReassignReason('');
                              }}
                              className="rounded-lg border border-slate-200 bg-white p-1.5 text-slate-600 hover:bg-indigo-50 hover:text-indigo-700"
                            >
                              <ArrowRightLeft className="h-3.5 w-3.5" aria-hidden="true" />
                            </button>
                            <button
                              type="button"
                              title="Delete Ticket"
                              aria-label={`Delete ${t.ticket_code}`}
                              onClick={() => setDeleteTarget(t)}
                              className="rounded-lg border border-slate-200 bg-white p-1.5 text-slate-600 hover:bg-rose-50 hover:text-rose-700"
                            >
                              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                            </button>
                          </>
                        )}
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Reassign Department Modal */}
      {reassignTarget && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4">
          <div role="dialog" aria-modal="true" className="w-full max-w-md space-y-4 rounded-2xl bg-white p-5 shadow-2xl">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-slate-900">
                Reassign {reassignTarget.ticket_code}
              </h3>
              <button type="button" onClick={() => setReassignTarget(null)}>
                <X className="h-4 w-4 text-slate-500" />
              </button>
            </div>
            <p className="text-xs text-slate-600">
              Current department: <strong>{DEPT_LABELS[reassignTarget.department]}</strong>. Changes are logged as reversible audit events.
            </p>
            <label className="block text-xs font-semibold text-slate-700">
              New Department
              <select
                value={reassignDept}
                onChange={(e) => setReassignDept(e.target.value as Department)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
              >
                {ENTERPRISE_DEPARTMENTS.map((d) => (
                  <option key={d} value={d}>
                    {DEPT_LABELS[d]}
                  </option>
                ))}
              </select>
            </label>
            <label className="block text-xs font-semibold text-slate-700">
              Reason
              <input
                type="text"
                value={reassignReason}
                onChange={(e) => setReassignReason(e.target.value)}
                placeholder="Explain why this ticket is being reassigned…"
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
              />
            </label>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setReassignTarget(null)}
                className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-700"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={mutating}
                onClick={() => void handleReassignSubmit()}
                className="rounded-lg bg-sky-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-sky-700 disabled:opacity-50"
              >
                {mutating ? 'Saving…' : 'Confirm Reassign'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Delete Ticket Confirmation Modal */}
      {deleteTarget && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4">
          <div role="dialog" aria-modal="true" className="w-full max-w-md space-y-4 rounded-2xl bg-white p-5 shadow-2xl">
            <h3 className="text-sm font-bold text-rose-700">
              Delete Ticket {deleteTarget.ticket_code}?
            </h3>
            <p className="text-xs text-slate-600">
              Removes <strong>&ldquo;{deleteTarget.masked_subject}&rdquo;</strong> from the active Master Queue, recalculates cluster counts and active spikes, and writes a permanent audit event.
            </p>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setDeleteTarget(null)}
                className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-700"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={mutating}
                onClick={() => void handleDeleteConfirm()}
                className="rounded-lg bg-rose-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
              >
                {mutating ? 'Deleting…' : 'Confirm Delete'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
