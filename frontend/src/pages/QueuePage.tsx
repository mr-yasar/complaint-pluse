import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRightLeft,
  Clock,
  Eye,
  EyeOff,
  RefreshCw,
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
  externalFilter?: { dept?: string; prio?: string; status?: string; seq: number } | null;
  externalUnmaskToggleSeq?: number;
  onTicketsLoaded?: (items: EnterpriseTicket[]) => void;
}

const PRIORITIES: PriorityLevel[] = ['P1', 'P2', 'P3', 'P4'];
const STATUSES = ['New', 'Needs Review', 'Clustered', 'Draft Ready', 'Approved', 'Resolved', 'Security Hold'];
const UNMASK_DURATION_SEC = 300; // 5-minute auto-remask timer

function useCountUp(target: number, durationMs = 280): number {
  const [display, setDisplay] = useState(target);
  const prevRef = useRef(target);
  useEffect(() => {
    const start = prevRef.current;
    prevRef.current = target;
    if (start === target || typeof window === 'undefined' || !window.requestAnimationFrame) {
      setDisplay(target);
      return;
    }
    const t0 = performance.now();
    let raf = 0;
    const step = (now: number) => {
      const p = Math.min(1, (now - t0) / durationMs);
      const eased = 1 - Math.pow(1 - p, 3);
      setDisplay(Math.round(start + (target - start) * eased));
      if (p < 1) raf = window.requestAnimationFrame(step);
    };
    raf = window.requestAnimationFrame(step);
    return () => window.cancelAnimationFrame(raf);
  }, [target, durationMs]);
  return display;
}

function formatCountdown(sec: number): string {
  const m = Math.floor(Math.max(0, sec) / 60);
  const s = Math.max(0, sec) % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

function renderSlaChip(t: EnterpriseTicket, nowMs: number) {
  const st = String(t.sla_state ?? '').toUpperCase();
  if (st === 'HELD' || String(t.department) === 'UNASSIGNED') {
    return (
      <span className="inline-flex items-center gap-1 whitespace-nowrap rounded-md border border-amber-300 bg-amber-50 px-2 py-0.5 text-[10px] font-bold text-amber-800">
        Held
      </span>
    );
  }
  if (st === 'MET' || t.ticket_status.toUpperCase().includes('RESOLVED')) {
    return (
      <span className="inline-flex items-center gap-1 whitespace-nowrap rounded-md border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[10px] font-bold text-emerald-700">
        Met ✓
      </span>
    );
  }
  if (!t.sla_due_at) {
    return <span className="text-[10px] text-slate-400">—</span>;
  }
  const dueMs = new Date(t.sla_due_at).getTime();
  const remMin = Math.round((dueMs - nowMs) / 60_000);
  const target = Math.max(1, Number(t.sla_target_minutes ?? 240));
  if (remMin <= 0 || st === 'BREACHED') {
    return (
      <span className="anim-sla-breach inline-flex items-center gap-1 whitespace-nowrap rounded-md border border-rose-300 bg-rose-50 px-2 py-0.5 text-[10px] font-bold text-rose-700">
        <Clock className="h-2.5 w-2.5" aria-hidden="true" />
        Breached
      </span>
    );
  }
  const label = remMin >= 120 ? `${Math.round(remMin / 60)}h left` : `${remMin}m left`;
  if (remMin <= target * 0.25 || st === 'AT_RISK') {
    return (
      <span className="inline-flex items-center gap-1 whitespace-nowrap rounded-md border border-amber-300 bg-amber-50 px-2 py-0.5 text-[10px] font-bold text-amber-800">
        <Clock className="h-2.5 w-2.5" aria-hidden="true" />
        {label}
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 whitespace-nowrap rounded-md border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[10px] font-bold text-emerald-700">
      <Clock className="h-2.5 w-2.5" aria-hidden="true" />
      {label}
    </span>
  );
}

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
  if (mode === 'Review' || mode === 'NEEDS_REVIEW') return 'bg-amber-50 text-amber-800 border-amber-200';
  return 'bg-emerald-50 text-emerald-700 border-emerald-200';
}

function isAbortLikeError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const name = (err as { name?: string }).name ?? '';
  return name === 'AbortError' || name === 'CanceledError';
}

export function QueuePage({
  refreshSignal,
  onSelectTicket,
  filterTicketIds = null,
  onClearTicketIdsFilter,
  externalFilter = null,
  externalUnmaskToggleSeq = 0,
  onTicketsLoaded,
}: QueuePageProps) {
  const { officer, isAdmin } = useAuth();
  const { pushToast } = useToast();

  const [deptFilter, setDeptFilter] = useState<string>('ALL');
  const [prioFilter, setPrioFilter] = useState<string>('ALL');
  const [statusFilter, setStatusFilter] = useState<string>('ALL');
  const [searchText, setSearchText] = useState<string>('');

  // Admin-only in-memory PII unmask state (ZERO localStorage/sessionStorage persistence!)
  const [unmasked, setUnmasked] = useState<boolean>(false);
  const [unmaskRemainingSec, setUnmaskRemainingSec] = useState<number>(0);
  const manualToggleFlagRef = useRef<boolean>(false);

  const [tickets, setTickets] = useState<EnterpriseTicket[]>([]);
  const [totalAll, setTotalAll] = useState<number>(0);
  const [totalRouted, setTotalRouted] = useState<number>(0);
  const [totalQuarantined, setTotalQuarantined] = useState<number>(0);
  const [kpis, setKpis] = useState<EnterpriseQueueKPIs>({
    total_live_emails: 0,
    active_issue_clusters: 0,
    needs_review_or_escalated: 0,
    active_spike_alerts: 0,
    resolved_or_approved_today: 0,
  });
  const [byDept, setByDept] = useState<Record<string, number>>({});
  const [queryMs, setQueryMs] = useState<number>(0);
  const [initialLoading, setInitialLoading] = useState<boolean>(true);
  const [syncing, setSyncing] = useState<boolean>(false);
  const [reconnecting, setReconnecting] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [newArrivalCount, setNewArrivalCount] = useState<number>(0);
  const [selectedRowIdx, setSelectedRowIdx] = useState<number>(-1);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  const [reassignTarget, setReassignTarget] = useState<EnterpriseTicket | null>(null);
  const [reassignDept, setReassignDept] = useState<Department>('IT_ACCESS');
  const [reassignReason, setReassignReason] = useState<string>('');
  const [deleteTarget, setDeleteTarget] = useState<EnterpriseTicket | null>(null);
  const [mutating, setMutating] = useState<boolean>(false);

  const seenIdsRef = useRef<Set<number> | null>(null);
  const [highlightIds, setHighlightIds] = useState<Set<number>>(() => new Set());
  const abortRef = useRef<AbortController | null>(null);
  const reqSeqRef = useRef<number>(0);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const hasLoadedOnceRef = useRef<boolean>(false);

  // Live SLA clock tick (every 30s)
  useEffect(() => {
    const t = window.setInterval(() => setNowMs(Date.now()), 30_000);
    return () => window.clearInterval(t);
  }, []);

  // Wipe unmasked PII on unmount or role downgrade
  useEffect(() => {
    if (!isAdmin) {
      setUnmasked(false);
      setUnmaskRemainingSec(0);
    }
    return () => {
      setUnmasked(false);
      setUnmaskRemainingSec(0);
    };
  }, [isAdmin]);

  // 5-minute auto-remask countdown timer
  useEffect(() => {
    if (!unmasked) return;
    const t = window.setInterval(() => {
      setUnmaskRemainingSec((prev) => {
        if (prev <= 1) {
          setUnmasked(false);
          pushToast('info', 'PII Auto-Remasked', 'Sender addresses were automatically re-masked after 5 minutes.');
          return 0;
        }
        return prev - 1;
      });
    }, 1000);
    return () => window.clearInterval(t);
  }, [unmasked, pushToast]);

  const toggleAdminUnmask = useCallback(() => {
    if (!isAdmin) return;
    setUnmasked((prev) => {
      const next = !prev;
      if (next) {
        manualToggleFlagRef.current = true;
        setUnmaskRemainingSec(UNMASK_DURATION_SEC);
      } else {
        setUnmaskRemainingSec(0);
      }
      return next;
    });
  }, [isAdmin]);

  // External triggers from CommandPalette
  useEffect(() => {
    if (!externalFilter) return;
    if (externalFilter.dept !== undefined) setDeptFilter(externalFilter.dept);
    if (externalFilter.prio !== undefined) setPrioFilter(externalFilter.prio);
    if (externalFilter.status !== undefined) setStatusFilter(externalFilter.status);
  }, [externalFilter]);

  useEffect(() => {
    if (externalUnmaskToggleSeq > 0 && isAdmin) {
      toggleAdminUnmask();
    }
  }, [externalUnmaskToggleSeq, isAdmin, toggleAdminUnmask]);

  const fetchQueue = useCallback(
    async (opts?: { isBackground?: boolean }) => {
      if (abortRef.current) abortRef.current.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      const mySeq = ++reqSeqRef.current;
      const isManualUnmask = manualToggleFlagRef.current;
      manualToggleFlagRef.current = false;

      if (!hasLoadedOnceRef.current) setInitialLoading(true);
      else setSyncing(true);

      const attempt = async () =>
        apiClient.listEnterpriseTickets(
          {
            department: isAdmin ? deptFilter : officer?.department ?? 'ALL',
            priority_level: prioFilter,
            status: statusFilter,
            search: searchText,
            ticket_ids: filterTicketIds,
            unmask: isAdmin && unmasked,
            manual_toggle: isAdmin && unmasked && isManualUnmask,
            limit: 150,
          },
          ctrl.signal,
        );

      try {
        let res;
        try {
          res = await attempt();
        } catch (firstErr) {
          if (isAbortLikeError(firstErr) || ctrl.signal.aborted) return;
          if (opts?.isBackground && hasLoadedOnceRef.current) {
            // Silent single retry on background poll blips
            res = await attempt();
          } else {
            throw firstErr;
          }
        }
        if (mySeq !== reqSeqRef.current || ctrl.signal.aborted) return;

        const nextItems = res.data.items;
        const nextIds = new Set(nextItems.map((it) => it.complaint_id));
        if (seenIdsRef.current !== null && seenIdsRef.current.size > 0) {
          const fresh = nextItems.filter((it) => !seenIdsRef.current!.has(it.complaint_id));
          if (fresh.length > 0 && fresh.length <= 5) {
            fresh.forEach((ft) => {
              pushToast('info', `New ${ft.department_short} ticket ${ft.ticket_code} arrived`, ft.masked_subject.slice(0, 70));
            });
            setHighlightIds(new Set(fresh.map((ft) => ft.complaint_id)));
            setNewArrivalCount((c) => c + fresh.length);
            window.setTimeout(() => setHighlightIds(new Set()), 3600);
          }
        }
        seenIdsRef.current = nextIds;
        hasLoadedOnceRef.current = true;
        setTickets(nextItems);
        onTicketsLoaded?.(nextItems);
        setKpis(res.data.kpis);
        const qCnt = res.data.total_quarantined ?? res.data.kpis.quarantined_count ?? 0;
        const rCnt = res.data.total_routed ?? Object.values(res.data.by_department ?? {}).reduce((a, b) => a + b, 0);
        const tAll = res.data.total_all ?? res.data.kpis.total_live_emails ?? rCnt + qCnt;
        setTotalQuarantined(qCnt);
        setTotalRouted(rCnt);
        setTotalAll(tAll);
        setByDept(res.data.by_department);
        setQueryMs(res.data.query_ms);
        setErrorMsg(null);
        setReconnecting(false);
      } catch (err) {
        if (isAbortLikeError(err) || ctrl.signal.aborted || mySeq !== reqSeqRef.current) return;
        if (hasLoadedOnceRef.current && opts?.isBackground) {
          setReconnecting(true);
        } else {
          if (err instanceof ApiError) setErrorMsg(`${err.errorCode}: ${err.message}`);
          else setErrorMsg('Unable to reach live queue service.');
        }
      } finally {
        if (mySeq === reqSeqRef.current) {
          setInitialLoading(false);
          setSyncing(false);
        }
      }
    },
    [isAdmin, officer?.department, deptFilter, prioFilter, statusFilter, searchText, filterTicketIds, unmasked, pushToast, onTicketsLoaded],
  );

  useEffect(() => {
    const isBg = hasLoadedOnceRef.current && refreshSignal > 0;
    void fetchQueue({ isBackground: isBg });
    return () => {
      if (abortRef.current) abortRef.current.abort();
    };
  }, [fetchQueue, refreshSignal]);

  // Keyboard triage: J / K / Enter / / / R
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = ((e.target as HTMLElement | null)?.tagName ?? '').toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select' || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === '/') {
        e.preventDefault();
        searchInputRef.current?.focus();
      } else if (e.key === 'r' || e.key === 'R') {
        e.preventDefault();
        void fetchQueue();
      } else if (e.key === 'j' || e.key === 'J') {
        e.preventDefault();
        setSelectedRowIdx((i) => Math.min(tickets.length - 1, i + 1));
      } else if (e.key === 'k' || e.key === 'K') {
        e.preventDefault();
        setSelectedRowIdx((i) => Math.max(0, i - 1));
      } else if (e.key === 'Enter' && selectedRowIdx >= 0 && tickets[selectedRowIdx]) {
        e.preventDefault();
        onSelectTicket(tickets[selectedRowIdx].complaint_id);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [tickets, selectedRowIdx, fetchQueue, onSelectTicket]);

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
      pushToast('success', 'Department Reassigned', `${reassignTarget.ticket_code} moved to ${DEPT_SHORT[reassignDept] ?? reassignDept}`);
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

  const animTotalLive = useCountUp(totalAll);
  const animClusters = useCountUp(kpis.active_issue_clusters);
  const animReview = useCountUp(kpis.needs_review_or_escalated);
  const animSpikes = useCountUp(kpis.active_spike_alerts);
  const animResolved = useCountUp(kpis.resolved_or_approved_today);

  return (
    <div className="space-y-5">
      {/* Top 5 KPI Strip with subtle lift & count-up */}
      <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-transform duration-150 hover:-translate-y-0.5">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">Total Live Emails</p>
          <p className="mt-1.5 text-2xl font-bold tabular-nums text-slate-900">{animTotalLive}</p>
          <p className="mt-0.5 text-[11px] text-slate-500">
            {totalQuarantined > 0 ? `${totalRouted} routed • ${totalQuarantined} quarantined` : 'Across all 6 departments'}
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-transform duration-150 hover:-translate-y-0.5">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">Active Issue Clusters</p>
          <p className="mt-1.5 text-2xl font-bold tabular-nums text-sky-700">{animClusters}</p>
          <p className="mt-0.5 text-[11px] text-slate-500">Semantic MiniLM groups</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-transform duration-150 hover:-translate-y-0.5">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">Needs Review / Escalated</p>
          <p className="mt-1.5 text-2xl font-bold tabular-nums text-amber-600">{animReview}</p>
          <p className="mt-0.5 text-[11px] text-slate-500">Review, OOD or Security Hold</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-transform duration-150 hover:-translate-y-0.5">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">Active Spike Alerts</p>
          <p className="mt-1.5 text-2xl font-bold tabular-nums text-rose-600">{animSpikes}</p>
          <p className="mt-0.5 text-[11px] text-slate-500">3+ burst or Z &gt;= 2.0</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm transition-transform duration-150 hover:-translate-y-0.5">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">Resolved / Approved Today</p>
          <p className="mt-1.5 text-2xl font-bold tabular-nums text-emerald-600">{animResolved}</p>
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
              className={`whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                deptFilter === 'ALL' ? 'bg-slate-900 text-white' : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
              }`}
            >
              All ({totalAll})
            </button>
            {ENTERPRISE_DEPARTMENTS.map((d) => (
              <button
                key={d}
                type="button"
                onClick={() => setDeptFilter(d)}
                className={`whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                  deptFilter === d ? 'bg-sky-600 text-white' : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                }`}
              >
                {DEPT_SHORT[d]} ({byDept[d] ?? 0})
              </button>
            ))}
            <button
              type="button"
              onClick={() => setDeptFilter('UNASSIGNED')}
              className={`whitespace-nowrap rounded-lg border px-3 py-1.5 text-xs font-semibold transition-colors ${
                deptFilter === 'UNASSIGNED'
                  ? 'border-amber-600 bg-amber-600 text-white'
                  : 'border-amber-300 bg-amber-50 text-amber-900 hover:bg-amber-100'
              }`}
            >
              Quarantined / OOD ({totalQuarantined})
            </button>
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
              <input
                ref={searchInputRef}
                type="text"
                aria-label="Search tickets"
                value={searchText}
                onChange={(e) => setSearchText(e.target.value)}
                placeholder="Search Ticket ID, Sender, Subject… (/)"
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

          <div className="flex flex-wrap items-center gap-2.5 text-xs">
            {newArrivalCount > 0 && (
              <button
                type="button"
                onClick={() => setNewArrivalCount(0)}
                className="whitespace-nowrap rounded-full border border-emerald-300 bg-emerald-50 px-2.5 py-1 text-[11px] font-bold text-emerald-700 hover:bg-emerald-100"
              >
                +{newArrivalCount} New Mail
              </button>
            )}

            {(syncing || reconnecting) && (
              <span className="inline-flex items-center gap-1 whitespace-nowrap rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 text-[10px] font-semibold text-slate-600">
                <RefreshCw className={`h-3 w-3 ${syncing ? 'animate-spin' : ''}`} aria-hidden="true" />
                {reconnecting ? 'Reconnecting' : 'Syncing…'}
              </span>
            )}

            {isAdmin && unmasked && (
              <span className="whitespace-nowrap rounded-full border border-amber-400 bg-amber-100 px-2.5 py-0.5 text-[10px] font-bold text-amber-900">
                PII Unmasked • Audited
              </span>
            )}

            {isAdmin && (
              <button
                type="button"
                onClick={toggleAdminUnmask}
                className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition-colors ${
                  unmasked
                    ? 'border-amber-400 bg-amber-50 text-amber-900 hover:bg-amber-100'
                    : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                }`}
              >
                {unmasked ? (
                  <>
                    <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                    Hide Original Sender ({formatCountdown(unmaskRemainingSec)})
                  </>
                ) : (
                  <>
                    <EyeOff className="h-3.5 w-3.5" aria-hidden="true" />
                    Show Original Sender
                  </>
                )}
              </button>
            )}

            <span className="whitespace-nowrap font-mono text-[11px] tabular-nums text-slate-500">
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

      {/* Single-Line Crisp Master Queue Table */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[1180px] text-left text-xs">
            <thead className="sticky top-0 border-b border-slate-200 bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
              <tr>
                <th className="whitespace-nowrap px-3 py-3">Ticket ID</th>
                <th className="whitespace-nowrap px-3 py-3">Sender (From)</th>
                <th className="whitespace-nowrap px-3 py-3">Routed To</th>
                <th className="px-3 py-3">Subject</th>
                <th className="whitespace-nowrap px-3 py-3">Cluster</th>
                <th className="whitespace-nowrap px-3 py-3">Priority</th>
                <th className="whitespace-nowrap px-3 py-3">SLA</th>
                <th className="whitespace-nowrap px-3 py-3">Routing Conf.</th>
                <th className="whitespace-nowrap px-3 py-3">Status</th>
                <th className="whitespace-nowrap px-3 py-3">Received</th>
                <th className="whitespace-nowrap px-3 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {initialLoading && tickets.length === 0 ? (
                Array.from({ length: 5 }).map((_, i) => (
                  <tr key={i} className="animate-pulse">
                    <td colSpan={11} className="px-4 py-4">
                      <div className="h-4 rounded bg-slate-100" />
                    </td>
                  </tr>
                ))
              ) : tickets.length === 0 ? (
                <tr>
                  <td colSpan={11} className="px-4 py-12 text-center text-sm text-slate-500">
                    No live tickets match the selected filters.
                  </td>
                </tr>
              ) : (
                tickets.map((t, rowIdx) => {
                  const senderDisp =
                    isAdmin && unmasked && t.sender_display_unmasked
                      ? t.sender_display_unmasked
                      : t.sender_masked;
                  const isKbdSel = rowIdx === selectedRowIdx;
                  return (
                    <tr
                      key={t.complaint_id}
                      className={`h-[54px] transition-colors hover:bg-sky-50/50 ${
                        highlightIds.has(t.complaint_id) ? 'anim-row-arrive' : ''
                      } ${isKbdSel ? 'ring-2 ring-inset ring-sky-500 bg-sky-50/40' : ''}`}
                    >
                      <td className="whitespace-nowrap px-3 py-2.5">
                        <button
                          type="button"
                          onClick={() => onSelectTicket(t.complaint_id)}
                          className="font-mono font-bold text-sky-700 hover:underline"
                        >
                          {t.ticket_code}
                        </button>
                      </td>
                      <td className="max-w-[185px] truncate px-3 py-2.5 text-slate-700" title={senderDisp}>
                        {senderDisp}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5">
                        <span
                          className={`inline-flex items-center whitespace-nowrap rounded-full border px-2 py-0.5 text-[11px] font-semibold ${DEPT_BADGE_CLASSES[t.department] ?? 'bg-slate-100 text-slate-700 border-slate-200'}`}
                          title={DEPT_LABELS[t.department] ?? t.department}
                        >
                          {t.department_short}
                        </span>
                      </td>
                      <td className="max-w-[260px] truncate px-3 py-2.5 font-medium text-slate-900" title={t.masked_subject}>
                        {t.masked_subject}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5">
                        <span className="inline-flex items-center gap-1.5 text-slate-700">
                          <span className="max-w-[140px] truncate" title={t.cluster_label}>
                            {t.cluster_label}
                          </span>
                          <span className="rounded-md bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] font-bold tabular-nums text-slate-600">
                            {t.cluster_size}
                          </span>
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5">
                        <span className={`inline-flex whitespace-nowrap rounded-md border px-2 py-0.5 text-[11px] font-bold ${PRIORITY_BADGE_CLASSES[t.priority_level] ?? 'bg-slate-100 text-slate-700'}`}>
                          {PRIORITY_LABELS[t.priority_level] ?? t.priority_level}
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5">{renderSlaChip(t, nowMs)}</td>
                      <td className="whitespace-nowrap px-3 py-2.5">
                        <div className="flex items-center gap-1.5">
                          <span className="font-mono font-semibold tabular-nums text-slate-800">
                            {Math.round(t.routing_confidence * 100)}%
                          </span>
                          <span className={`whitespace-nowrap rounded border px-1.5 py-0.5 text-[10px] font-semibold ${modeBadge(t.routing_mode)}`}>
                            {t.routing_mode}
                          </span>
                        </div>
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5">
                        <span className={`inline-flex whitespace-nowrap rounded-full border px-2 py-0.5 text-[11px] font-semibold ${statusBadge(t.ticket_status)}`}>
                          {t.ticket_status}
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5 text-[11px] tabular-nums text-slate-500" title={formatIstTimestamp(t.received_at)}>
                        {formatRelativeTime(t.received_at)}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2.5">
                        <div className="flex items-center justify-end gap-1">
                          <button
                            type="button"
                            title="Inspect"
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
                                title="Override Dept"
                                aria-label={`Reassign ${t.ticket_code}`}
                                onClick={() => {
                                  setReassignTarget(t);
                                  setReassignDept(String(t.department) === 'UNASSIGNED' ? 'IT_ACCESS' : t.department);
                                  setReassignReason('');
                                }}
                                className="rounded-lg border border-slate-200 bg-white p-1.5 text-slate-600 hover:bg-indigo-50 hover:text-indigo-700"
                              >
                                <ArrowRightLeft className="h-3.5 w-3.5" aria-hidden="true" />
                              </button>
                              <button
                                type="button"
                                title="Delete"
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
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Reassign Department Modal */}
      {reassignTarget && (
        <div className="anim-backdrop-in fixed inset-0 z-[60] flex items-center justify-center bg-slate-950/50 p-4 backdrop-blur-[2px]">
          <div role="dialog" aria-modal="true" className="anim-palette-in w-full max-w-md space-y-4 rounded-2xl bg-white p-5 shadow-2xl">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-slate-900">Reassign {reassignTarget.ticket_code}</h3>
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
              <button type="button" onClick={() => setReassignTarget(null)} className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-700">
                Cancel
              </button>
              <button type="button" disabled={mutating} onClick={() => void handleReassignSubmit()} className="rounded-lg bg-sky-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-sky-700 disabled:opacity-50">
                {mutating ? 'Saving…' : 'Confirm Reassign'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Delete Ticket Confirmation Modal */}
      {deleteTarget && (
        <div className="anim-backdrop-in fixed inset-0 z-[60] flex items-center justify-center bg-slate-950/50 p-4 backdrop-blur-[2px]">
          <div role="dialog" aria-modal="true" className="anim-palette-in w-full max-w-sm space-y-4 rounded-2xl bg-white p-5 shadow-2xl">
            <h3 className="text-sm font-bold text-rose-700">Delete Ticket {deleteTarget.ticket_code}?</h3>
            <p className="text-xs text-slate-600">
              Removes <strong>&ldquo;{deleteTarget.masked_subject}&rdquo;</strong> from the active queue, updates cluster/spike totals, and writes a permanent audit event.
            </p>
            <div className="flex justify-end gap-2">
              <button type="button" onClick={() => setDeleteTarget(null)} className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-700">
                Cancel
              </button>
              <button type="button" disabled={mutating} onClick={() => void handleDeleteConfirm()} className="rounded-lg bg-rose-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50">
                {mutating ? 'Deleting…' : 'Confirm Delete'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
