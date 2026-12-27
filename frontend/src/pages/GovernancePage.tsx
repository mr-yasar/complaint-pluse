import { useCallback, useEffect, useState } from 'react';
import {
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Database,
  Download,
  KeyRound,
  RefreshCw,
  RotateCcw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  UserCheck,
  X,
} from 'lucide-react';
import { ApiError, apiClient } from '../api/client';
import { useAuth } from '../context/AuthContext';
import { useToast } from '../components/ToastProvider';
import { DEPT_BADGE_CLASSES, DEPT_DOT_COLORS, DEPT_SHORT } from '../types/api';
import type {
  ActiveSessionItem,
  AuditVerifyResponse,
  ConformalHealthResponse,
  DeadLetterItem,
  DriftHistoryEntry,
  DriftReport,
  EnterpriseSecurityPosture,
  FeedbackMemoryItem,
  GovernanceOverviewResponse,
  OutboundDlqItem,
  RegistrySnapshot,
  ResilienceSnapshot,
  StructuredAuditEvent,
} from '../types/api';
import { formatIstTimestamp } from '../utils/time';

type SubTab = 'audit' | 'drift' | 'registry' | 'dlq';

interface GovernancePageProps {
  refreshSignal: number;
  onDataMutated?: () => void;
}

const EVENT_TYPES = [
  'ALL',
  'LOGIN_SUCCESS',
  'RBAC_BLOCKED',
  'EMAIL_RECEIVED',
  'TICKET_CLUSTERED',
  'DEPT_ROUTED',
  'DEPT_OVERRIDDEN',
  'REPLY_APPROVED',
  'TICKET_DELETED',
  'ROLLBACK_EXECUTED',
];

function eventBadge(ev: string): string {
  if (ev === 'RBAC_BLOCKED' || ev === 'TICKET_DELETED') return 'bg-[#FEE2E2] text-[#B91C1C] border-[#FECACA]';
  if (ev === 'DEPT_OVERRIDDEN' || ev === 'ROLLBACK_EXECUTED') return 'bg-[#EFF6FF] text-[#1E3A8A] border-[#BFDBFE]';
  if (ev === 'LOGIN_SUCCESS' || ev === 'REPLY_APPROVED') return 'bg-[#ECFDF5] text-[#065F46] border-[#A7F3D0]';
  if (ev === 'TICKET_CLUSTERED') return 'bg-[#FFFBEB] text-[#92400E] border-[#FDE68A]';
  return 'bg-[#F3F4F6] text-[#374151] border-[#E5E7EB]';
}

function outcomeBadge(out: string): string {
  if (out === 'BLOCKED' || out === 'FAILED') return 'bg-[#FEE2E2] text-[#B91C1C]';
  return 'bg-[#ECFDF5] text-[#065F46]';
}

export function GovernancePage({ refreshSignal, onDataMutated }: GovernancePageProps) {
  const { isAdmin } = useAuth();
  const { pushToast } = useToast();
  const [subTab, setSubTab] = useState<SubTab>('audit');
  const [overview, setOverview] = useState<GovernanceOverviewResponse | null>(null);
  const [showLogins, setShowLogins] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Structured Audit Trail state
  const [auditEvents, setAuditEvents] = useState<StructuredAuditEvent[]>([]);
  const [secPosture, setSecPosture] = useState<EnterpriseSecurityPosture | null>(null);
  const [resilience, setResilience] = useState<ResilienceSnapshot | null>(null);
  const [conformalHealth, setConformalHealth] = useState<ConformalHealthResponse | null>(null);
  const [flushBusy, setFlushBusy] = useState(false);
  const [secBusy, setSecBusy] = useState(false);
  const [rotateBusy, setRotateBusy] = useState(false);
  const [activeSessions, setActiveSessions] = useState<ActiveSessionItem[]>([]);
  const [revokeSessBusy, setRevokeSessBusy] = useState<string | null>(null);
  const [feedbackMem, setFeedbackMem] = useState<FeedbackMemoryItem[]>([]);
  const [memRevokeBusy, setMemRevokeBusy] = useState<string | null>(null);
  const [eventFilter, setEventFilter] = useState('ALL');
  const [outcomeFilter, setOutcomeFilter] = useState('ALL');
  const [auditSearch, setAuditSearch] = useState('');
  const [rollbackTarget, setRollbackTarget] = useState<StructuredAuditEvent | null>(null);
  const [rollbackBusy, setRollbackBusy] = useState(false);
  const [chainStatus, setChainStatus] = useState<AuditVerifyResponse | null>(null);
  const [chainBusy, setChainBusy] = useState(false);

  // 7-Signal Drift state (auto-loads on mount!)
  const [driftHistory, setDriftHistory] = useState<DriftHistoryEntry[]>([]);
  const [latestDrift, setLatestDrift] = useState<DriftReport | null>(null);
  const [driftBusy, setDriftBusy] = useState(false);
  const [autoDriftRan, setAutoDriftRan] = useState(false);

  // Model Registry state
  const [registry, setRegistry] = useState<RegistrySnapshot | null>(null);
  const [bundleRbName, setBundleRbName] = useState<string | null>(null);
  const [bundleRbReason, setBundleRbReason] = useState('');
  const [bundleRbConfirm, setBundleRbConfirm] = useState(false);

  // DLQ state (legacy + outbound NexoraMail DLQ)
  const [dlqItems, setDlqItems] = useState<DeadLetterItem[]>([]);
  const [outboundDlq, setOutboundDlq] = useState<OutboundDlqItem[]>([]);
  const [retryBusyId, setRetryBusyId] = useState<number | null>(null);
  const [discardItem, setDiscardItem] = useState<DeadLetterItem | null>(null);
  const [discardReason, setDiscardReason] = useState('');

  const loadOverview = useCallback(async (signal?: AbortSignal) => {
    try {
      const res = await apiClient.getGovernanceOverview(signal);
      setOverview(res.data);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      if (err instanceof ApiError) setErrorMsg(`${err.errorCode}: ${err.message}`);
    }
  }, []);

  const loadFeedbackMemory = useCallback(async (signal?: AbortSignal) => {
    if (!isAdmin) return;
    try {
      const res = await apiClient.getFeedbackMemory(signal);
      setFeedbackMem(Array.isArray(res.data?.items) ? res.data.items : []);
    } catch {
      // Non-blocking
    }
  }, [isAdmin]);

  const handleRevokeMemory = async (memoryId: string) => {
    setMemRevokeBusy(memoryId);
    try {
      await apiClient.revokeFeedbackMemory(memoryId);
      pushToast('success', 'Memory Revoked', `Soft-revoked pattern ${memoryId} immediately.`);
      await Promise.all([loadFeedbackMemory(), loadAuditEvents()]);
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
    } finally {
      setMemRevokeBusy(null);
    }
  };

  const loadAuditEvents = useCallback(
    async (signal?: AbortSignal) => {
      try {
        const res = await apiClient.getAuditEvents(
          { event_type: eventFilter, outcome: outcomeFilter, search: auditSearch, limit: 150 },
          signal,
        );
        setAuditEvents(res.data.items);
      } catch {
        // Non-blocking
      }
    },
    [eventFilter, outcomeFilter, auditSearch],
  );

  const runLiveDriftEval = useCallback(
    async (silent = false) => {
      setDriftBusy(true);
      try {
        const res = await apiClient.evaluateDrift(48, true);
        setLatestDrift(res.data);
        const hist = await apiClient.getDriftHistory(20);
        setDriftHistory(hist.data.history);
        if (!silent) {
          pushToast('success', '7-Signal Drift Evaluated', `Verdict: ${res.data.overall_status}`);
        }
        await loadOverview();
      } catch (err) {
        if (!silent && err instanceof ApiError) {
          pushToast('error', err.errorCode, err.message);
        }
      } finally {
        setDriftBusy(false);
      }
    },
    [pushToast, loadOverview],
  );

  const loadRegistry = useCallback(async (signal?: AbortSignal) => {
    try {
      const res = await apiClient.getRegistry(signal);
      setRegistry(res.data);
    } catch {
      // Non-blocking
    }
  }, []);

  const loadDlq = useCallback(async (signal?: AbortSignal) => {
    try {
      const [legacyRes, outRes] = await Promise.all([
        apiClient.listDlq('PENDING', 50, signal),
        apiClient.getOutboundDlq(signal),
      ]);
      setDlqItems(legacyRes.data.items);
      setOutboundDlq(outRes.data.items);
    } catch {
      // Non-blocking
    }
  }, []);

  const handleRetryOutboundDlq = async (dlqId: number) => {
    setRetryBusyId(dlqId);
    try {
      const res = await apiClient.retryOutboundDlq(dlqId);
      pushToast(
        res.data.status === 'DELIVERED' ? 'success' : 'warning',
        res.data.status === 'DELIVERED' ? 'Delivery Succeeded' : 'Retry Failed',
        `${res.data.ticket_id} • status=${res.data.status} (attempt ${res.data.attempts})`,
      );
      await Promise.all([loadDlq(), loadOverview(), loadAuditEvents()]);
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
    } finally {
      setRetryBusyId(null);
    }
  };

  const verifyChain = useCallback(async (notify = false, signal?: AbortSignal) => {
    setChainBusy(true);
    try {
      const res = await apiClient.verifyAuditChain(signal);
      setChainStatus(res.data);
      if (notify) {
        pushToast(
          res.data.intact ? 'success' : 'error',
          res.data.intact ? 'Audit Chain Verified' : 'Audit Chain Tampered!',
          `${res.data.total_events} event(s) checked • ${res.data.reason}`,
        );
      }
    } catch {
      // Non-blocking
    } finally {
      setChainBusy(false);
    }
  }, [pushToast]);

  const loadSecurityConsole = useCallback(async (signal?: AbortSignal) => {
    setSecBusy(true);
    try {
      const [pRes, sRes, rRes] = await Promise.all([
        apiClient.getSecurityPosture(signal),
        apiClient.listActiveSessions(signal),
        apiClient.getResilience(signal).catch(() => null),
      ]);
      setSecPosture(
        pRes.data && Array.isArray(pRes.data.controls) ? pRes.data : null,
      );
      setActiveSessions(Array.isArray(sRes.data?.items) ? sRes.data.items : []);
      if (rRes && rRes.data && rRes.data.circuit_breaker && rRes.data.cache && rRes.data.metrics) {
        setResilience(rRes.data);
      }
      const chRes = await apiClient.getConformalHealth(100, signal).catch(() => null);
      if (chRes && chRes.data && typeof chRes.data.n_evaluated === 'number') setConformalHealth(chRes.data);
    } catch {
      // Non-blocking
    } finally {
      setSecBusy(false);
    }
  }, []);

  const handleFlushCache = async () => {
    setFlushBusy(true);
    try {
      const res = await apiClient.flushCache();
      pushToast('success', 'Cache Flushed', `Cleared ${res.data.cleared_entries} aggregate cache entries.`);
      await Promise.all([loadSecurityConsole(), loadAuditEvents()]);
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
    } finally {
      setFlushBusy(false);
    }
  };

  const handleRotatePiiKey = async () => {
    setRotateBusy(true);
    try {
      const res = await apiClient.rotatePiiKey();
      pushToast(
        'success',
        'PII Key Rotated',
        `Rotated ${res.data.old_kid} → ${res.data.new_kid} (${res.data.rows_reencrypted} rows re-encrypted)`,
      );
      await Promise.all([loadSecurityConsole(), loadAuditEvents(), verifyChain(false)]);
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
    } finally {
      setRotateBusy(false);
    }
  };

  const handleRevokeSession = async (jti: string) => {
    setRevokeSessBusy(jti);
    try {
      await apiClient.revokeSession(jti);
      pushToast('success', 'Session Revoked', `Terminated session ${jti.slice(0, 12)}… immediately.`);
      await Promise.all([loadSecurityConsole(), loadAuditEvents()]);
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
    } finally {
      setRevokeSessBusy(null);
    }
  };

  // Auto-load Overview, Audit Trail, Hash-Chain Verification, and 7-Signal Drift immediately on mount!
  useEffect(() => {
    const ctrl = new AbortController();
    void loadOverview(ctrl.signal);
    void loadAuditEvents(ctrl.signal);
    void verifyChain(false, ctrl.signal);
    void loadRegistry(ctrl.signal);
    void loadDlq(ctrl.signal);
    void loadFeedbackMemory(ctrl.signal);
    void loadSecurityConsole(ctrl.signal);
    return () => ctrl.abort();
  }, [refreshSignal, loadOverview, loadAuditEvents, verifyChain, loadRegistry, loadDlq, loadFeedbackMemory, loadSecurityConsole]);

  useEffect(() => {
    if (autoDriftRan) return;
    setAutoDriftRan(true);
    void runLiveDriftEval(true);
  }, [autoDriftRan, runLiveDriftEval]);

  const handleConfirmRollback = async () => {
    if (!rollbackTarget) return;
    setRollbackBusy(true);
    try {
      const res = await apiClient.rollbackAuditEvent(rollbackTarget.id);
      pushToast(
        'success',
        'Override Rolled Back',
        `${res.data.ticket_code} restored to ${DEPT_SHORT[res.data.restored_department] ?? res.data.restored_department}`,
      );
      setRollbackTarget(null);
      await Promise.all([loadAuditEvents(), loadOverview()]);
      onDataMutated?.();
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
      else pushToast('error', 'Rollback Failed', 'Unable to revert audit event.');
    } finally {
      setRollbackBusy(false);
    }
  };

  const handleBundleRollback = async () => {
    if (!bundleRbName || bundleRbReason.trim().length < 5 || !bundleRbConfirm) return;
    try {
      const res = await apiClient.rollbackBundle(bundleRbName, bundleRbReason.trim(), bundleRbConfirm);
      pushToast('success', 'Bundle Rollback Complete', `Restored ${res.data.restored_bundle_id}`);
      setBundleRbName(null);
      setBundleRbReason('');
      setBundleRbConfirm(false);
      await Promise.all([loadRegistry(), loadOverview(), loadAuditEvents()]);
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
    }
  };

  const handleReplayDlq = async () => {
    try {
      const res = await apiClient.replayDlq(25);
      pushToast('success', 'DLQ Replay Complete', `Replayed ${res.data.replayed_count}/${res.data.inspected}`);
      await Promise.all([loadDlq(), loadOverview()]);
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
    }
  };

  const handleDiscardDlq = async () => {
    if (!discardItem || discardReason.trim().length < 3) return;
    try {
      await apiClient.resolveDlq(discardItem.dlq_id, 'DISCARDED', discardReason.trim());
      pushToast('success', 'DLQ Entry Discarded', `#${discardItem.dlq_id}`);
      setDiscardItem(null);
      setDiscardReason('');
      await Promise.all([loadDlq(), loadOverview()]);
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-[-0.015em] text-[#111827]">Governance, RBAC &amp; Audit Trail</h1>
          <p className="text-xs text-[#6B7280]">
            Real role login tracking • Cross-role 403 blocks • 7-Signal Drift • One-click override rollback
          </p>
        </div>
        <button
          type="button"
          disabled={driftBusy}
          onClick={() => void runLiveDriftEval(false)}
          className="inline-flex items-center gap-1.5 rounded-lg bg-[#1E3A8A] px-4 py-2 text-xs font-semibold text-white transition-all duration-200 hover:bg-[#1E40AF] disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${driftBusy ? 'animate-spin' : ''}`} aria-hidden="true" />
          {driftBusy ? 'Evaluating Drift…' : 'Re-evaluate Live Drift'}
        </button>
      </div>

      {errorMsg && (
        <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs font-medium text-rose-800">
          {errorMsg}
        </div>
      )}

      {isAdmin && conformalHealth && (
        <section
          data-testid="conformal-health-panel"
          className={`flex flex-wrap items-center justify-between gap-3 rounded-xl border px-4 py-2.5 text-xs ${
            conformalHealth.drift_alert
              ? 'border-[#FECACA] bg-[#FEF2F2] text-[#991B1B]'
              : 'border-[#E5E7EB] bg-white text-[#111827]'
          }`}
        >
          <div className="flex flex-wrap items-center gap-2 font-semibold">
            <span>Live Conformal Validity Watch (95% Target)</span>
            <span className="rounded-full border border-current/20 px-2 py-0.5 font-mono text-[10px] uppercase">
              {conformalHealth.status}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-4 font-mono text-[11px] tabular-nums">
            <span>n={conformalHealth.n_evaluated}</span>
            <span>
              Coverage={typeof conformalHealth.live_empirical_coverage === 'number' ? `${(conformalHealth.live_empirical_coverage * 100).toFixed(1)}%` : '—'}
            </span>
            <span>
              Singleton={typeof conformalHealth.singleton_accuracy === 'number' ? `${(conformalHealth.singleton_accuracy * 100).toFixed(1)}%` : '—'}
            </span>
            <span>
              p={typeof conformalHealth.binomial_p_value === 'number' ? conformalHealth.binomial_p_value.toFixed(4) : '—'}
            </span>
          </div>
        </section>
      )}

      {/* 4 Split Auth & Governance KPI Cards */}
      {overview && (
        <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <button
              type="button"
              onClick={() => setShowLogins((v) => !v)}
              className="flex w-full items-center justify-between text-left"
            >
              <div>
                <p className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#6B7280]">
                  Active Role Logins (24H)
                </p>
                <p className="mt-1.5 text-[28px] font-semibold leading-none tabular-nums text-[#111827]">
                  {overview.active_role_logins_24h}
                </p>
              </div>
              {showLogins ? (
                <ChevronUp className="h-4 w-4 text-slate-400" />
              ) : (
                <ChevronDown className="h-4 w-4 text-slate-400" />
              )}
            </button>
            <p className="mt-0.5 text-[11px] text-slate-500">
              Click to inspect successful officer logins
            </p>
            {showLogins && (
              <ul className="mt-2.5 max-h-36 space-y-1 overflow-y-auto border-t border-slate-100 pt-2 text-[11px]">
                {overview.recent_logins.length === 0 ? (
                  <li className="text-slate-400">No login events recorded yet.</li>
                ) : (
                  overview.recent_logins.map((lg) => (
                    <li key={lg.id} className="flex items-center justify-between gap-2 text-slate-700">
                      <span className="inline-flex items-center gap-1 truncate font-medium">
                        <UserCheck className="h-3 w-3 text-emerald-600" />
                        {lg.actor_name}
                      </span>
                      <span className="shrink-0 tabular-nums text-slate-400">
                        {formatIstTimestamp(lg.timestamp).slice(0, 17)}
                      </span>
                    </li>
                  ))
                )}
              </ul>
            )}
          </div>

          <div className="cp-card p-5">
            <p className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#6B7280]">
              Blocked Access Attempts (RBAC 403)
            </p>
            <p className={`mt-1.5 text-[28px] font-semibold leading-none tabular-nums ${overview.rbac_blocked_24h > 0 ? 'text-[#B91C1C]' : 'text-[#6B7280]'}`}>
              {overview.rbac_blocked_24h}
            </p>
            <p className="mt-1.5 text-xs text-[#6B7280]">
              {overview.rbac_blocked_24h === 0
                ? '0 = No unauthorized access attempts'
                : 'Cross-role access blocked and audited'}
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
              Failed Emails (DLQ)
            </p>
            {overview.dlq_failed_count === 0 ? (
              <div className="mt-1.5 flex items-center gap-1.5 text-sm font-bold text-emerald-700">
                <CheckCircle2 className="h-4 w-4 shrink-0" />
                0 Failed — All emails processed cleanly
              </div>
            ) : (
              <div className="mt-1 flex items-center justify-between">
                <span className="text-2xl font-bold tabular-nums text-rose-600">
                  {overview.dlq_failed_count}
                </span>
                <button
                  type="button"
                  onClick={() => void handleReplayDlq()}
                  className="rounded-lg bg-rose-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-rose-700"
                >
                  Retry Batch
                </button>
              </div>
            )}
          </div>

          <div className="cp-card p-5">
            <p className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#6B7280]">
              Overrides &amp; Rollbacks (24H)
            </p>
            <p className={`mt-1.5 text-[28px] font-semibold leading-none tabular-nums ${overview.overrides_and_rollbacks_24h > 0 ? 'text-[#1E3A8A]' : 'text-[#6B7280]'}`}>
              {overview.overrides_and_rollbacks_24h}
            </p>
            <p className="mt-1.5 text-xs text-[#6B7280]">
              Reassignments, deletions &amp; reverts
            </p>
          </div>
        </section>
      )}

      {/* v3.8 Enterprise Security Posture (12/12), Resilience & Latency, and Active Sessions Kill-Switch */}
      {secPosture && (
        <section className="space-y-4" data-testid="enterprise-security-console">
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
            <div className="cp-card xl:col-span-2 p-5">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#F3F4F6] pb-3.5">
                <div className="flex items-center gap-2.5">
                  <ShieldCheck className="h-5 w-5 text-[#059669]" />
                  <div>
                    <h2 className="text-sm font-semibold tracking-[-0.015em] text-[#111827]">
                      Enterprise Security Posture ({secPosture.controls_passed}/{secPosture.controls_total} Verified • OWASP ASVS L2+)
                    </h2>
                    <p className="text-[11px] text-[#6B7280]">
                      Active Key: <span className="font-mono font-semibold text-[#111827]">{secPosture.active_pii_kid}</span> •{' '}
                      100% Encrypted PII ({secPosture.plaintext_pii_rows} plaintext rows) • Triggers: {secPosture.triggers_active ? 'ON' : 'OFF'}
                    </p>
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    disabled={secBusy}
                    onClick={() => void loadSecurityConsole()}
                    className="inline-flex items-center gap-1 rounded-lg border border-[#E5E7EB] bg-white px-2.5 py-1.5 text-[11px] font-semibold text-[#111827] transition-colors hover:border-[#D1D5DB] hover:bg-[#F9FAFB] disabled:opacity-50"
                  >
                    <RefreshCw className={`h-3 w-3 text-[#6B7280] ${secBusy ? 'animate-spin' : ''}`} />
                    Re-Verify Posture
                  </button>
                  <button
                    type="button"
                    disabled={rotateBusy}
                    onClick={() => void handleRotatePiiKey()}
                    className="inline-flex items-center gap-1 rounded-lg bg-[#1E3A8A] px-3 py-1.5 text-[11px] font-semibold text-white transition-colors hover:bg-[#1E40AF] disabled:opacity-50"
                  >
                    <KeyRound className="h-3 w-3" />
                    {rotateBusy ? 'Rotating…' : 'Rotate PII Key'}
                  </button>
                  <button
                    type="button"
                    onClick={() => void apiClient.downloadSecurityReport().catch((e: unknown) => pushToast('error', 'EXPORT_FAILED', String(e)))}
                    className="inline-flex items-center gap-1 rounded-lg border border-[#E5E7EB] bg-white px-2.5 py-1.5 text-[11px] font-semibold text-[#111827] transition-colors hover:border-[#D1D5DB] hover:bg-[#F9FAFB]"
                  >
                    <Download className="h-3 w-3 text-[#1E3A8A]" />
                    Export Compliance JSON
                  </button>
                </div>
              </div>
              <div className="mt-3.5 grid grid-cols-1 gap-2 sm:grid-cols-2">
                {secPosture.controls.map((c) => (
                  <div
                    key={c.id}
                    className={`flex items-start gap-2 rounded-lg border px-3 py-2 text-[11px] ${
                      c.passed
                        ? 'border-[#E5E7EB] bg-[#F9FAFB] text-[#111827]'
                        : 'border-[#FECACA] bg-[#FEE2E2] text-[#B91C1C]'
                    }`}
                  >
                    {c.passed ? (
                      <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#059669]" />
                    ) : (
                      <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#B91C1C]" />
                    )}
                    <div className="min-w-0">
                      <div className="truncate font-semibold">{c.title}</div>
                      <div className="truncate text-[10px] text-[#6B7280]">{c.detail}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="flex flex-col gap-4">
              {resilience && (
                <div className="cp-card p-5" data-testid="resilience-latency-card">
                  <div className="flex items-center justify-between gap-2 border-b border-[#F3F4F6] pb-3">
                    <div>
                      <h2 className="text-sm font-semibold tracking-[-0.015em] text-[#111827]">
                        Resilience &amp; Latency
                      </h2>
                      <p className="text-[11px] text-[#6B7280]">Circuit breaker, zero-PII cache &amp; p50/p95</p>
                    </div>
                    <button
                      type="button"
                      disabled={flushBusy}
                      onClick={() => void handleFlushCache()}
                      className="rounded-lg border border-[#E5E7EB] bg-white px-2.5 py-1 text-[11px] font-semibold text-[#111827] transition-colors hover:border-[#D1D5DB] hover:bg-[#F9FAFB] disabled:opacity-50"
                    >
                      {flushBusy ? 'Flushing…' : 'Flush Cache'}
                    </button>
                  </div>
                  <div className="mt-3 grid grid-cols-2 gap-2.5 text-xs">
                    <div className="rounded-lg border border-[#E5E7EB] bg-[#F9FAFB] p-2.5">
                      <div className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#6B7280]">Bridge Breaker</div>
                      <div className={`mt-1 font-mono text-xs font-semibold ${resilience.circuit_breaker.state === 'CLOSED' ? 'text-[#065F46]' : 'text-[#B91C1C]'}`}>
                        {resilience.circuit_breaker.state}
                      </div>
                    </div>
                    <div className="rounded-lg border border-[#E5E7EB] bg-[#F9FAFB] p-2.5">
                      <div className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#6B7280]">Cache Hit %</div>
                      <div className="mt-1 font-mono text-xs font-semibold tabular-nums text-[#111827]">
                        {resilience.cache.hit_rate_percent.toFixed(1)}% ({resilience.cache.entries})
                      </div>
                    </div>
                    <div className="rounded-lg border border-[#E5E7EB] bg-[#F9FAFB] p-2.5">
                      <div className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#6B7280]">p50 / p95 Latency</div>
                      <div className="mt-1 font-mono text-xs font-semibold tabular-nums text-[#111827]">
                        {resilience.metrics.p50_ms.toFixed(1)} / {resilience.metrics.p95_ms.toFixed(1)} ms
                      </div>
                    </div>
                    <div className="rounded-lg border border-[#E5E7EB] bg-[#F9FAFB] p-2.5">
                      <div className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#6B7280]">Pending DLQ</div>
                      <div className={`mt-1 font-mono text-xs font-semibold tabular-nums ${resilience.dlq_pending > 0 ? 'text-[#B91C1C]' : 'text-[#6B7280]'}`}>
                        {resilience.dlq_pending}
                      </div>
                    </div>
                  </div>
                </div>
              )}

              <div className="cp-card flex-1 p-5">
                <div className="flex items-center justify-between border-b border-[#F3F4F6] pb-3">
                  <div>
                    <h2 className="text-sm font-semibold tracking-[-0.015em] text-[#111827]">
                      Active Sessions Registry ({activeSessions.length} Active)
                    </h2>
                    <p className="text-[11px] text-[#6B7280]">Persistent server-side kill-switch</p>
                  </div>
                </div>
                <div className="mt-2.5 max-h-64 overflow-y-auto">
                  <table className="w-full text-left text-[11px]">
                    <thead className="sticky top-0 bg-[#F9FAFB] text-[10px] font-semibold uppercase tracking-[0.06em] text-[#6B7280]">
                      <tr>
                        <th className="px-2 py-1.5">User</th>
                        <th className="px-2 py-1.5">Role</th>
                        <th className="px-2 py-1.5">Last Active</th>
                        <th className="px-2 py-1.5 text-right">Action</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#F3F4F6]">
                      {activeSessions.length === 0 ? (
                        <tr>
                          <td colSpan={4} className="px-2 py-4 text-center text-[#9CA3AF]">
                            No active sessions
                          </td>
                        </tr>
                      ) : (
                        activeSessions.map((s) => (
                          <tr key={s.jti}>
                            <td className="px-2 py-1.5 font-mono font-medium text-[#111827]">{s.username}</td>
                            <td className="px-2 py-1.5 text-[#6B7280]">{s.role.replace('ROLE_', '')}</td>
                            <td className="px-2 py-1.5 tabular-nums text-[#6B7280]">{formatIstTimestamp(s.last_seen_at).slice(11, 19)}</td>
                            <td className="px-2 py-1.5 text-right">
                              <button
                                type="button"
                                disabled={revokeSessBusy === s.jti}
                                onClick={() => void handleRevokeSession(s.jti)}
                                className="rounded border border-[#FECACA] bg-[#FEE2E2] px-2 py-0.5 text-[10px] font-semibold text-[#B91C1C] transition-colors hover:bg-[#FECACA] disabled:opacity-50"
                              >
                                {revokeSessBusy === s.jti ? '…' : 'Revoke'}
                              </button>
                            </td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Sub-navigation */}
      <div className="flex flex-wrap gap-2 border-b border-slate-200 pb-2.5">
        {(
          [
            ['audit', 'Structured Audit Trail'],
            ['drift', '7-Signal Drift Monitor'],
            ['registry', 'Model Registry & Rollback'],
            ['dlq', 'Failed Emails (DLQ)'],
          ] as Array<[SubTab, string]>
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setSubTab(id)}
            className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-all duration-200 ${
              subTab === id
                ? 'bg-[#1E3A8A] text-white'
                : 'border border-[#E5E7EB] bg-white text-[#374151] hover:border-[#D1D5DB] hover:bg-[#F9FAFB]'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* Sub-tab 1: Human-Readable Structured Audit Trail */}
      {subTab === 'audit' && (
        <section className="space-y-3">
          <div className="flex flex-wrap items-center gap-2.5 rounded-xl border border-slate-200 bg-white p-3 shadow-sm">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
              <input
                type="text"
                value={auditSearch}
                onChange={(e) => setAuditSearch(e.target.value)}
                placeholder="Search actor, ticket, or summary…"
                className="w-60 rounded-lg border border-slate-200 bg-slate-50 py-1.5 pl-8 pr-3 text-xs focus:border-sky-500 focus:bg-white focus:outline-none"
              />
            </div>
            <select
              value={eventFilter}
              onChange={(e) => setEventFilter(e.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium"
            >
              {EVENT_TYPES.map((ev) => (
                <option key={ev} value={ev}>
                  {ev === 'ALL' ? 'All Events' : ev}
                </option>
              ))}
            </select>
            <select
              value={outcomeFilter}
              onChange={(e) => setOutcomeFilter(e.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium"
            >
              <option value="ALL">All Outcomes</option>
              <option value="SUCCESS">SUCCESS</option>
              <option value="BLOCKED">BLOCKED</option>
              <option value="FAILED">FAILED</option>
            </select>
            <div className="ml-auto flex flex-wrap items-center gap-2">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-bold ${
                  chainStatus?.intact
                    ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                    : chainStatus === null
                      ? 'border-slate-200 bg-slate-50 text-slate-600'
                      : 'border-rose-300 bg-rose-50 text-rose-800'
                }`}
              >
                <ShieldCheck className="h-3.5 w-3.5" />
                {chainStatus === null
                  ? 'Audit Chain: Verifying…'
                  : chainStatus.intact
                    ? `Audit Chain: SHA-256 Verified (${chainStatus.total_events} events)`
                    : `Audit Chain: INTEGRITY ALERT (#${chainStatus.broken_event_id ?? '?'})`}
              </span>
              <button
                type="button"
                disabled={chainBusy}
                onClick={() => void verifyChain(true)}
                className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
              >
                {chainBusy ? 'Verifying…' : 'Verify Chain Now'}
              </button>
              <button
                type="button"
                onClick={() =>
                  void apiClient
                    .downloadAuditExport('csv')
                    .then(() => pushToast('success', 'Audit Exported', 'Downloaded complaint_pulse_audit.csv'))
                    .catch((err) => pushToast('error', 'Export Failed', err instanceof ApiError ? err.message : 'Unable to export CSV'))
                }
                className="rounded-lg bg-slate-900 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-slate-800"
              >
                Export Audit CSV
              </button>
            </div>
          </div>

          <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
            <div className="overflow-x-auto">
              <table className="w-full min-w-[920px] text-left text-xs">
                <thead className="border-b border-slate-200 bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                  <tr>
                    <th className="px-3.5 py-2.5">Time (IST)</th>
                    <th className="px-3.5 py-2.5">Actor</th>
                    <th className="px-3.5 py-2.5">Event</th>
                    <th className="px-3.5 py-2.5">Target</th>
                    <th className="px-3.5 py-2.5">Outcome</th>
                    <th className="px-3.5 py-2.5">Plain-English Summary</th>
                    <th className="px-3.5 py-2.5 text-right">Rollback</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {auditEvents.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="px-4 py-10 text-center text-slate-500">
                        No matching audit events yet.
                      </td>
                    </tr>
                  ) : (
                    auditEvents.map((ev) => (
                      <tr key={ev.id} className="hover:bg-slate-50">
                        <td className="whitespace-nowrap px-3.5 py-2.5 text-[11px] tabular-nums text-slate-500">
                          {formatIstTimestamp(ev.timestamp)}
                        </td>
                        <td className="whitespace-nowrap px-3.5 py-2.5 font-semibold text-slate-800">
                          {ev.actor_name}
                        </td>
                        <td className="px-3.5 py-2.5">
                          <span className={`inline-flex rounded border px-2 py-0.5 font-mono text-[10px] font-bold ${eventBadge(ev.event_type)}`}>
                            {ev.event_type}
                          </span>
                        </td>
                        <td className="px-3.5 py-2.5">
                          <div className="flex items-center gap-1.5">
                            <span className="font-mono font-semibold text-slate-800">
                              {ev.target_id ?? '—'}
                            </span>
                            {ev.target_dept && DEPT_SHORT[ev.target_dept] && (
                              <span className={`rounded-full border px-1.5 py-0.5 text-[10px] font-semibold ${DEPT_BADGE_CLASSES[ev.target_dept] ?? ''}`}>
                                {DEPT_SHORT[ev.target_dept]}
                              </span>
                            )}
                          </div>
                        </td>
                        <td className="px-3.5 py-2.5">
                          <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${outcomeBadge(ev.outcome)}`}>
                            {ev.outcome}
                          </span>
                        </td>
                        <td className="max-w-md px-3.5 py-2.5 text-slate-700">
                          {ev.summary}
                        </td>
                        <td className="px-3.5 py-2.5 text-right">
                          {ev.reversible && !ev.rolled_back ? (
                            <button
                              type="button"
                              onClick={() => setRollbackTarget(ev)}
                              className="inline-flex items-center gap-1 rounded-lg border border-[#E5E7EB] bg-white px-2.5 py-1 text-[11px] font-semibold text-[#1E3A8A] transition-colors hover:border-[#1E3A8A]/40 hover:bg-[#EFF6FF]"
                            >
                              <RotateCcw className="h-3 w-3" />
                              Rollback
                            </button>
                          ) : ev.rolled_back ? (
                            <span className="text-[10px] font-semibold text-slate-400">Reverted</span>
                          ) : (
                            <span className="text-slate-300">—</span>
                          )}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {/* Phase 3.2 + v4.1: Active-Learning Feedback Memory Governance Card (Admin-Only) */}
          {isAdmin && (
          <div className="cp-card overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E5E7EB] bg-[#F9FAFB] px-4 py-3">
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-[0.06em] text-[#111827]">
                  Active-Learning Feedback Memory ({feedbackMem.filter((m) => m.active !== false).length} active / {feedbackMem.length} total)
                </h3>
                <p className="text-[11px] text-[#6B7280]">
                  Deduplicated, conflict-safe patterns learned from Admin overrides with soft-revoke audit retention.
                </p>
              </div>
              <button
                type="button"
                onClick={() => void loadFeedbackMemory()}
                className="rounded-lg border border-[#E5E7EB] bg-white px-2.5 py-1 text-[11px] font-semibold text-[#111827] transition-colors hover:bg-[#F9FAFB]"
              >
                Refresh
              </button>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[820px] text-left text-xs">
                <thead className="border-b border-slate-200 bg-slate-50 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                  <tr>
                    <th className="px-3.5 py-2">Learned Pattern Preview</th>
                    <th className="px-3.5 py-2">Transition</th>
                    <th className="px-3.5 py-2">Status</th>
                    <th className="px-3.5 py-2">Actor</th>
                    <th className="px-3.5 py-2">Source Ticket</th>
                    <th className="px-3.5 py-2">Updated (IST)</th>
                    <th className="px-3.5 py-2 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {feedbackMem.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="px-4 py-6 text-center text-xs text-slate-500">
                        No learned patterns stored yet. Override a quarantined/gray-zone ticket to teach the router.
                      </td>
                    </tr>
                  ) : (
                    feedbackMem.map((m) => {
                      const isActive = m.active !== false;
                      const dept = m.override_dept ?? m.target_department;
                      const prev = m.previous_dept ?? 'UNASSIGNED';
                      return (
                        <tr key={m.id} className={isActive ? 'hover:bg-slate-50' : 'bg-slate-50/60 opacity-75'}>
                          <td className="max-w-md min-w-0 break-words [overflow-wrap:anywhere] px-3.5 py-2.5 text-slate-800">
                            {m.preview}
                          </td>
                          <td className="px-3.5 py-2.5 whitespace-nowrap">
                            <div className="flex items-center gap-1.5">
                              <span className="font-mono text-[10px] text-[#6B7280]">{DEPT_SHORT[prev] ?? prev}</span>
                              <span className="text-[#9CA3AF]">→</span>
                              <span className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${DEPT_BADGE_CLASSES[dept] ?? 'border-[#E5E7EB] bg-[#F9FAFB] text-[#111827]'}`}>
                                <span
                                  className="h-1.5 w-1.5 shrink-0 rounded-full"
                                  style={{ backgroundColor: DEPT_DOT_COLORS[dept] ?? '#6B7280' }}
                                  aria-hidden="true"
                                />
                                {DEPT_SHORT[dept] ?? dept}
                              </span>
                            </div>
                          </td>
                          <td className="px-3.5 py-2.5 whitespace-nowrap">
                            <span
                              className={`inline-flex rounded-full border px-2 py-0.5 font-mono text-[10px] font-semibold ${
                                isActive
                                  ? 'border-[#A7F3D0] bg-[#ECFDF5] text-[#065F46]'
                                  : 'border-[#E5E7EB] bg-[#F3F4F6] text-[#6B7280]'
                              }`}
                            >
                              {isActive ? 'ACTIVE' : 'REVOKED'}
                            </span>
                          </td>
                          <td className="px-3.5 py-2.5 whitespace-nowrap text-[#374151]">{m.actor ?? m.approved_by}</td>
                          <td className="px-3.5 py-2.5 whitespace-nowrap font-mono text-[#1E3A8A]">{m.source_ticket_id || '—'}</td>
                          <td className="px-3.5 py-2.5 whitespace-nowrap text-[11px] tabular-nums text-slate-500">
                            {formatIstTimestamp(m.updated_at || m.created_at)}
                          </td>
                          <td className="px-3.5 py-2.5 text-right whitespace-nowrap">
                            <button
                              type="button"
                              disabled={!isActive || memRevokeBusy === m.id}
                              onClick={() => void handleRevokeMemory(m.id)}
                              className="inline-flex items-center gap-1 rounded-lg border border-rose-300 bg-rose-50 px-2.5 py-1 text-[11px] font-semibold text-rose-700 hover:bg-rose-100 disabled:cursor-not-allowed disabled:opacity-40"
                            >
                              <Trash2 className="h-3 w-3" />
                              {!isActive ? 'Revoked' : memRevokeBusy === m.id ? 'Revoking…' : 'Revoke'}
                            </button>
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </div>
          )}
        </section>
      )}

      {/* Sub-tab 2: Auto-Loaded 7-Signal Drift */}
      {subTab === 'drift' && (
        <section className="space-y-4">
          {latestDrift && (
            <div className="grid gap-3 md:grid-cols-4">
              <div className="rounded-xl border border-[#BFDBFE] bg-[#EFF6FF] p-4">
                <div className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#1E3A8A]">Overall Verdict</div>
                <div className="mt-1 font-mono text-sm font-bold text-slate-900">
                  {latestDrift.overall_status}
                </div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="text-[10px] font-bold uppercase text-slate-500">Cluster PSI</div>
                <div className="mt-1 font-mono text-sm font-bold tabular-nums text-slate-900">
                  {latestDrift.cluster_psi.toFixed(4)}
                </div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="text-[10px] font-bold uppercase text-slate-500">Dept JSD</div>
                <div className="mt-1 font-mono text-sm font-bold tabular-nums text-slate-900">
                  {latestDrift.dept_jsd.toFixed(4)}
                </div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="text-[10px] font-bold uppercase text-slate-500">Retrain Scope</div>
                <div className="mt-1 font-mono text-sm font-bold text-slate-900">
                  {latestDrift.retrain_scope}
                </div>
              </div>
            </div>
          )}

          {latestDrift?.signal_statuses && (
            <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
              {Object.entries(latestDrift.signal_statuses).map(([sig, st]) => (
                <div key={sig} className="flex items-center justify-between rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-xs">
                  <span className="font-medium text-slate-700">{sig}</span>
                  <span className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-bold ${st === 'OK' || st === 'HEALTHY' || st === 'NORMAL' ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-800'}`}>
                    {st}
                  </span>
                </div>
              ))}
            </div>
          )}

          <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-[11px] font-semibold uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-2.5">Snapshot</th>
                  <th className="px-4 py-2.5">Status</th>
                  <th className="px-4 py-2.5">Samples (N)</th>
                  <th className="px-4 py-2.5">Cluster PSI</th>
                  <th className="px-4 py-2.5">Novelty</th>
                  <th className="px-4 py-2.5">Override Rate</th>
                  <th className="px-4 py-2.5">Evaluated (IST)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {driftHistory.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="px-4 py-8 text-center font-sans text-slate-500">
                      {driftBusy ? 'Evaluating live 7-signal drift…' : 'Click Re-evaluate Live Drift to record a snapshot.'}
                    </td>
                  </tr>
                ) : (
                  driftHistory.map((d) => (
                    <tr key={d.snapshot_id} className="hover:bg-slate-50">
                      <td className="px-4 py-2.5">#{d.snapshot_id}</td>
                      <td className="px-4 py-2.5 font-semibold">{d.drift_status}</td>
                      <td className="px-4 py-2.5 tabular-nums">{d.sample_size}</td>
                      <td className="px-4 py-2.5 tabular-nums">{d.cluster_psi.toFixed(4)}</td>
                      <td className="px-4 py-2.5 tabular-nums">{d.novelty_rate.toFixed(3)}</td>
                      <td className="px-4 py-2.5 tabular-nums">{d.override_rate.toFixed(3)}</td>
                      <td className="px-4 py-2.5 font-sans text-slate-500">{formatIstTimestamp(d.created_at)}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Sub-tab 3: Model Registry & Rollback */}
      {subTab === 'registry' && (
        <section className="space-y-3">
          {registry && (
            <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-xs font-semibold text-emerald-900">
              <ShieldCheck className="h-4 w-4 text-emerald-600" />
              Registry Integrity: {registry.integrity.integrity_ok ? 'VERIFIED' : 'CHECK REQUIRED'} • {registry.integrity.entry_count} chained bundles
            </div>
          )}
          {registry &&
            Object.entries(registry.bundles).map(([bundleName, entries]) => (
              <div key={bundleName} className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                <div className="mb-2 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Database className="h-4 w-4 text-sky-600" />
                    <h3 className="font-mono text-sm font-bold text-slate-900">{bundleName}</h3>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setBundleRbName(bundleName);
                      setBundleRbReason('');
                      setBundleRbConfirm(false);
                    }}
                    className="inline-flex items-center gap-1 rounded-lg bg-rose-600 px-3 py-1 text-xs font-semibold text-white hover:bg-rose-700"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    Rollback Bundle
                  </button>
                </div>
                <div className="space-y-1.5 font-mono text-[11px]">
                  {entries.map((e) => (
                    <div key={e.bundle_id} className="flex flex-wrap justify-between gap-2 rounded-lg bg-slate-50 px-3 py-2">
                      <span className="font-semibold text-slate-800">{e.bundle_id}</span>
                      <span className="text-slate-600">{e.status}</span>
                      <span className="text-slate-400">{formatIstTimestamp(e.created_utc)}</span>
                    </div>
                  ))}
                </div>
              </div>
            ))}
        </section>
      )}

      {/* Sub-tab 4: DLQ (Outbound NexoraMail + Legacy Pipeline) */}
      {subTab === 'dlq' && (
        <section className="space-y-4">
          <div className="space-y-2">
            <h3 className="text-xs font-bold uppercase tracking-wide text-slate-600">
              Outbound NexoraMail Delivery Queue ({outboundDlq.filter((x) => x.status === 'PENDING').length} pending)
            </h3>
            {outboundDlq.length === 0 ? (
              <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-4 text-xs font-semibold text-emerald-800">
                0 Failed Outbound Deliveries — All replies delivered cleanly to NexoraMail.
              </div>
            ) : (
              <div className="space-y-2">
                {outboundDlq.map((entry) => (
                  <div key={entry.id} className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-3.5 text-xs">
                    <div>
                      <div className="font-mono font-semibold text-slate-900">
                        #{entry.id} • {entry.ticket_id} • {entry.event_kind} •{' '}
                        <span className={entry.status === 'DELIVERED' ? 'text-emerald-700' : 'text-amber-700'}>
                          {entry.status}
                        </span>
                      </div>
                      <p className="text-[11px] text-slate-500">
                        Attempts: {entry.attempts} {entry.last_error ? `• ${entry.last_error}` : ''}
                      </p>
                    </div>
                    {entry.status === 'PENDING' && (
                      <button
                        type="button"
                        disabled={retryBusyId === entry.id}
                        onClick={() => void handleRetryOutboundDlq(entry.id)}
                        className="inline-flex items-center gap-1 rounded-lg bg-[#1E3A8A] px-3 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-[#1E40AF] disabled:opacity-50"
                      >
                        <RefreshCw className={`h-3 w-3 ${retryBusyId === entry.id ? 'animate-spin' : ''}`} />
                        {retryBusyId === entry.id ? 'Retrying…' : 'Retry Delivery'}
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="flex justify-end">
            <button
              type="button"
              onClick={() => void handleReplayDlq()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#1E3A8A] px-3.5 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-[#1E40AF]"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry Failed Batch
            </button>
          </div>
          {dlqItems.length === 0 ? (
            <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-6 text-center text-xs font-semibold text-emerald-800">
              0 Failed — All emails processed cleanly.
            </div>
          ) : (
            <div className="space-y-2">
              {dlqItems.map((item) => (
                <div key={item.dlq_id} className="flex items-start justify-between gap-3 rounded-xl border border-slate-200 bg-white p-3.5 text-xs">
                  <div>
                    <div className="font-mono font-semibold text-slate-900">
                      #{item.dlq_id} • {item.error_stage} • {item.error_code}
                    </div>
                    <p className="text-slate-600">{item.masked_subject}</p>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setDiscardItem(item);
                      setDiscardReason('');
                    }}
                    className="inline-flex items-center gap-1 rounded border border-rose-200 bg-rose-50 px-2.5 py-1 font-medium text-rose-700 hover:bg-rose-100"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    Discard
                  </button>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {/* Override Rollback Modal */}
      {rollbackTarget && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4">
          <div role="dialog" aria-modal="true" className="w-full max-w-md space-y-4 rounded-2xl bg-white p-5 shadow-2xl">
            <div className="flex items-center justify-between">
              <h3 className="flex items-center gap-1.5 text-sm font-semibold text-[#111827]">
                <RotateCcw className="h-4 w-4 text-[#1E3A8A]" />
                Confirm Override Rollback
              </h3>
              <button type="button" onClick={() => setRollbackTarget(null)}>
                <X className="h-4 w-4 text-slate-500" />
              </button>
            </div>
            <p className="text-xs text-slate-600">{rollbackTarget.summary}</p>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setRollbackTarget(null)}
                className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={rollbackBusy}
                onClick={() => void handleConfirmRollback()}
                className="rounded-lg bg-[#1E3A8A] px-4 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-[#1E40AF] disabled:opacity-50"
              >
                {rollbackBusy ? 'Rolling Back…' : 'Rollback Override'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Bundle Rollback Modal */}
      {bundleRbName && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4">
          <div role="dialog" aria-modal="true" className="w-full max-w-md space-y-3 rounded-2xl bg-white p-5 shadow-2xl">
            <h3 className="flex items-center gap-1.5 text-sm font-bold text-rose-800">
              <ShieldAlert className="h-4 w-4" />
              Atomic Rollback: {bundleRbName}
            </h3>
            <input
              type="text"
              value={bundleRbReason}
              onChange={(e) => setBundleRbReason(e.target.value)}
              placeholder="Reason (min 5 chars)"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
            />
            <label className="flex items-center gap-2 text-xs text-slate-700">
              <input
                type="checkbox"
                checked={bundleRbConfirm}
                onChange={(e) => setBundleRbConfirm(e.target.checked)}
              />
              Confirm restoring previous verified bundle
            </label>
            <div className="flex justify-end gap-2">
              <button type="button" onClick={() => setBundleRbName(null)} className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs">
                Cancel
              </button>
              <button
                type="button"
                disabled={bundleRbReason.trim().length < 5 || !bundleRbConfirm}
                onClick={() => void handleBundleRollback()}
                className="rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-50"
              >
                Execute Rollback
              </button>
            </div>
          </div>
        </div>
      )}

      {/* DLQ Discard Modal */}
      {discardItem && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4">
          <div role="dialog" aria-modal="true" className="w-full max-w-md space-y-3 rounded-2xl bg-white p-5 shadow-2xl">
            <h3 className="text-sm font-bold text-slate-900">Discard DLQ Entry #{discardItem.dlq_id}</h3>
            <input
              type="text"
              value={discardReason}
              onChange={(e) => setDiscardReason(e.target.value)}
              placeholder="Reason for discarding…"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
            />
            <div className="flex justify-end gap-2">
              <button type="button" onClick={() => setDiscardItem(null)} className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs">
                Cancel
              </button>
              <button
                type="button"
                disabled={discardReason.trim().length < 3}
                onClick={() => void handleDiscardDlq()}
                className="rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-50"
              >
                Confirm Discard
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
