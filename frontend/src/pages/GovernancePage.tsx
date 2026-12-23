import { useCallback, useEffect, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Database,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Terminal,
  Trash2,
  X,
} from 'lucide-react';
import { ApiError, apiClient } from '../api/client';
import { useToast } from '../components/ToastProvider';
import type {
  AuditLogItem,
  DeadLetterItem,
  DriftHistoryEntry,
  DriftReport,
  GovernancePosture,
  RecentLogRecord,
  RegistrySnapshot,
  RetrainResponse,
} from '../types/api';

type SubTab = 'drift' | 'registry' | 'dlq' | 'logs';

interface GovernancePageProps {
  refreshSignal: number;
}

export function GovernancePage({ refreshSignal }: GovernancePageProps) {
  const { pushToast } = useToast();
  const [subTab, setSubTab] = useState<SubTab>('drift');
  const [posture, setPosture] = useState<GovernancePosture | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [driftHistory, setDriftHistory] = useState<DriftHistoryEntry[]>([]);
  const [latestDrift, setLatestDrift] = useState<DriftReport | null>(null);
  const [driftBusy, setDriftBusy] = useState(false);

  const [registry, setRegistry] = useState<RegistrySnapshot | null>(null);
  const [retrainResult, setRetrainResult] = useState<RetrainResponse | null>(null);
  const [retrainBusy, setRetrainBusy] = useState(false);
  const [rollbackBundleName, setRollbackBundleName] = useState<string | null>(null);
  const [rollbackReason, setRollbackReason] = useState('');
  const [rollbackConfirm, setRollbackConfirm] = useState(false);

  const [dlqItems, setDlqItems] = useState<DeadLetterItem[]>([]);
  const [dlqFilter, setDlqFilter] = useState('PENDING');
  const [discardItem, setDiscardItem] = useState<DeadLetterItem | null>(null);
  const [discardReason, setDiscardReason] = useState('');

  const [logs, setLogs] = useState<RecentLogRecord[]>([]);
  const [auditItems, setAuditItems] = useState<AuditLogItem[]>([]);
  const [auditCursorStack, setAuditCursorStack] = useState<Array<string | null>>([null]);
  const [auditNextCursor, setAuditNextCursor] = useState<string | null>(null);
  const [auditHasMore, setAuditHasMore] = useState(false);

  const loadPosture = useCallback(async (signal?: AbortSignal) => {
    try {
      const res = await apiClient.getGovernancePosture(signal);
      setPosture(res.data);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      if (err instanceof ApiError) setErrorMsg(`${err.errorCode}: ${err.message}`);
    }
  }, []);

  const loadDrift = useCallback(async (signal?: AbortSignal) => {
    try {
      const res = await apiClient.getDriftHistory(20, signal);
      setDriftHistory(res.data.history);
    } catch {
      // Handled by toast/posture.
    }
  }, []);

  const loadRegistry = useCallback(async (signal?: AbortSignal) => {
    try {
      const res = await apiClient.getRegistry(signal);
      setRegistry(res.data);
    } catch {
      // Handled silently on tab load.
    }
  }, []);

  const loadDlq = useCallback(
    async (signal?: AbortSignal) => {
      try {
        const res = await apiClient.listDlq(dlqFilter, 50, signal);
        setDlqItems(res.data.items);
      } catch {
        // Handled silently on tab load.
      }
    },
    [dlqFilter],
  );

  const loadLogsAndAudit = useCallback(async (cursor: string | null, signal?: AbortSignal) => {
    try {
      const [logRes, auditRes] = await Promise.all([
        apiClient.getRecentLogs(null, 40, signal),
        apiClient.getAuditLog({ cursor, limit: 25 }, signal),
      ]);
      setLogs(logRes.data.items);
      setAuditItems(auditRes.data.items);
      setAuditNextCursor(auditRes.data.next_cursor);
      setAuditHasMore(auditRes.data.has_more);
    } catch {
      // Handled silently on tab load.
    }
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    void loadPosture(ctrl.signal);
    if (subTab === 'drift') void loadDrift(ctrl.signal);
    if (subTab === 'registry') void loadRegistry(ctrl.signal);
    if (subTab === 'dlq') void loadDlq(ctrl.signal);
    if (subTab === 'logs')
      void loadLogsAndAudit(auditCursorStack[auditCursorStack.length - 1] ?? null, ctrl.signal);
    return () => ctrl.abort();
  }, [subTab, refreshSignal, loadPosture, loadDrift, loadRegistry, loadDlq, loadLogsAndAudit, auditCursorStack]);

  const handleEvaluateDrift = async () => {
    setDriftBusy(true);
    try {
      const res = await apiClient.evaluateDrift(48, true);
      setLatestDrift(res.data);
      pushToast('success', 'Drift Evaluated', `Verdict: ${res.data.overall_status}`);
      await Promise.all([loadDrift(), loadPosture()]);
    } catch (err) {
      if (err instanceof ApiError) {
        pushToast(err.status === 409 ? 'warning' : 'error', err.errorCode, err.message);
      }
    } finally {
      setDriftBusy(false);
    }
  };

  const handleShadowRetrain = async (component: 'department_classifier' | 'priority_scorer') => {
    setRetrainBusy(true);
    try {
      const res = await apiClient.triggerRetrain(component, true, false);
      setRetrainResult(res.data);
      pushToast('info', 'Shadow Retrain Complete', `Status: ${res.data.status}`);
      await loadPosture();
    } catch (err) {
      if (err instanceof ApiError) {
        pushToast(err.status === 409 ? 'warning' : 'error', err.errorCode, err.message);
      }
    } finally {
      setRetrainBusy(false);
    }
  };

  const handleRollbackConfirm = async () => {
    if (!rollbackBundleName || rollbackReason.trim().length < 5 || !rollbackConfirm) return;
    try {
      const res = await apiClient.rollbackBundle(
        rollbackBundleName,
        rollbackReason.trim(),
        rollbackConfirm,
      );
      pushToast(
        'success',
        'Atomic Rollback Complete',
        `Restored ${res.data.restored_bundle_id} (ready=${String(res.data.engine_ready_post_rollback)})`,
      );
      setRollbackBundleName(null);
      setRollbackReason('');
      setRollbackConfirm(false);
      await Promise.all([loadRegistry(), loadPosture()]);
    } catch (err) {
      if (err instanceof ApiError) {
        pushToast(err.status === 409 ? 'warning' : 'error', err.errorCode, err.message);
      }
    }
  };

  const handleReplayDlq = async () => {
    try {
      const res = await apiClient.replayDlq(25);
      pushToast(
        'success',
        'DLQ Replay Complete',
        `Replayed ${res.data.replayed_count}/${res.data.inspected} • PermFail ${res.data.permanent_failure_count}`,
      );
      await Promise.all([loadDlq(), loadPosture()]);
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
      await Promise.all([loadDlq(), loadPosture()]);
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
    }
  };

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Admin Governance &amp; MLOps Console</h1>
        <p className="text-xs text-slate-600">
          7-Signal drift governance • Hash-chained bundle registry • Atomic rollback • DLQ &amp; audit
        </p>
      </div>

      {errorMsg && (
        <div role="alert" className="rounded-lg border border-rose-300 bg-rose-50 p-3 text-sm text-rose-900">
          {errorMsg}
        </div>
      )}

      {posture && (
        <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-sm">
            <div className="text-[11px] uppercase tracking-wide text-slate-500">Runtime Posture</div>
            <div className="mt-1 flex items-center gap-1.5 font-mono text-sm font-bold text-emerald-700">
              <ShieldCheck className="h-4 w-4" aria-hidden="true" />
              {posture.offline_mode_enforced ? 'OFFLINE' : 'ONLINE'} •{' '}
              {posture.db_integrity_ok ? 'WAL OK' : 'DB WARN'}
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-slate-500">
              Registry: {posture.registry_integrity_ok ? 'CHAIN OK' : 'BROKEN'} (
              {posture.registry_entry_count})
            </div>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-sm">
            <div className="text-[11px] uppercase tracking-wide text-slate-500">Latest Drift</div>
            <div className="mt-1 font-mono text-sm font-bold text-slate-900">
              {posture.latest_drift_status}
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-slate-500">
              scope={posture.latest_retrain_scope}
            </div>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-sm">
            <div className="text-[11px] uppercase tracking-wide text-slate-500">RBAC 403 (24h)</div>
            <div className="mt-1 font-mono text-xl font-bold text-rose-700">
              {posture.rbac_forbidden_events_24h}
            </div>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-sm">
            <div className="text-[11px] uppercase tracking-wide text-slate-500">DLQ Pending</div>
            <div className="mt-1 font-mono text-xl font-bold text-amber-700">
              {posture.dlq_pending_count}
              <span className="ml-1.5 text-xs font-normal text-slate-500">
                ({posture.dlq_permanent_failure_count} perm-fail)
              </span>
            </div>
          </div>
        </section>
      )}

      <div className="flex flex-wrap gap-2 border-b border-slate-200 pb-2">
        {(
          [
            ['drift', '7-Signal Drift'],
            ['registry', 'Registry & Rollback'],
            ['dlq', 'Dead-Letter Queue'],
            ['logs', 'Logs & Audit Trail'],
          ] as Array<[SubTab, string]>
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setSubTab(id)}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold ${
              subTab === id
                ? 'bg-slate-900 text-white'
                : 'border border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {subTab === 'drift' && (
        <section className="space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Drift Evaluation &amp; History</h2>
            <button
              type="button"
              disabled={driftBusy}
              onClick={() => void handleEvaluateDrift()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-sky-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-800 disabled:opacity-50"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              {driftBusy ? 'Evaluating…' : 'Evaluate Live Drift'}
            </button>
          </div>

          {latestDrift && (
            <div className="rounded-xl border border-sky-200 bg-sky-50 p-4 text-xs text-slate-900">
              <div className="flex flex-wrap items-center justify-between gap-2 font-mono font-semibold">
                <span>Status: {latestDrift.overall_status}</span>
                <span>Scope: {latestDrift.retrain_scope}</span>
                <span>
                  PSI={latestDrift.cluster_psi.toFixed(4)} • JSD={latestDrift.dept_jsd.toFixed(4)}
                </span>
              </div>
              {latestDrift.triggered_reasons && latestDrift.triggered_reasons.length > 0 && (
                <p className="mt-1.5 text-slate-700">
                  Reasons: {latestDrift.triggered_reasons.join('; ')}
                </p>
              )}
            </div>
          )}

          <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase text-slate-600">
                <tr>
                  <th className="px-3 py-2">Snapshot</th>
                  <th className="px-3 py-2">Status</th>
                  <th className="px-3 py-2">N</th>
                  <th className="px-3 py-2">Cluster PSI</th>
                  <th className="px-3 py-2">Novelty</th>
                  <th className="px-3 py-2">Override</th>
                  <th className="px-3 py-2">Created</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {driftHistory.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="px-3 py-6 text-center font-sans text-slate-500">
                      No drift snapshots recorded yet.
                    </td>
                  </tr>
                ) : (
                  driftHistory.map((d) => (
                    <tr key={d.snapshot_id}>
                      <td className="px-3 py-2">#{d.snapshot_id}</td>
                      <td className="px-3 py-2 font-semibold">{d.drift_status}</td>
                      <td className="px-3 py-2">{d.sample_size}</td>
                      <td className="px-3 py-2">{d.cluster_psi.toFixed(4)}</td>
                      <td className="px-3 py-2">{d.novelty_rate.toFixed(3)}</td>
                      <td className="px-3 py-2">{d.override_rate.toFixed(3)}</td>
                      <td className="px-3 py-2 text-slate-500">{d.created_at}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {subTab === 'registry' && (
        <section className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200 bg-white p-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Shadow Auto-Retrain Dry Run</h2>
              <p className="text-xs text-slate-500">
                Runs anti-poisoning checks without mutating live artifacts (`dry_run: true`).
              </p>
            </div>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={retrainBusy}
                onClick={() => void handleShadowRetrain('department_classifier')}
                className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
              >
                Shadow Retrain Dept
              </button>
              <button
                type="button"
                disabled={retrainBusy}
                onClick={() => void handleShadowRetrain('priority_scorer')}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-50 disabled:opacity-50"
              >
                Shadow Retrain Priority
              </button>
            </div>
          </div>

          {retrainResult && (
            <div className="rounded-xl border border-amber-300 bg-amber-50 p-3.5 text-xs text-amber-950">
              <div className="font-mono font-semibold">
                status={retrainResult.status} • promoted={String(retrainResult.promoted)}
              </div>
              {retrainResult.rejection_reasons && retrainResult.rejection_reasons.length > 0 && (
                <ul className="mt-1 list-disc pl-5">
                  {retrainResult.rejection_reasons.map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                </ul>
              )}
            </div>
          )}

          {registry && (
            <div className="space-y-3">
              {Object.entries(registry.bundles).map(([bundleName, entries]) => (
                <div
                  key={bundleName}
                  className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm"
                >
                  <div className="mb-2 flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <Database className="h-4 w-4 text-sky-600" aria-hidden="true" />
                      <h3 className="font-mono text-sm font-semibold text-slate-900">
                        {bundleName}
                      </h3>
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        setRollbackBundleName(bundleName);
                        setRollbackReason('');
                        setRollbackConfirm(false);
                      }}
                      className="inline-flex items-center gap-1 rounded-lg bg-rose-700 px-3 py-1 text-xs font-semibold text-white hover:bg-rose-800"
                    >
                      <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                      Rollback Bundle
                    </button>
                  </div>
                  <div className="space-y-1.5 font-mono text-[11px]">
                    {entries.map((e) => (
                      <div
                        key={e.bundle_id}
                        className="flex flex-wrap items-center justify-between gap-2 rounded bg-slate-50 px-2.5 py-1.5"
                      >
                        <span className="font-semibold text-slate-800">{e.bundle_id}</span>
                        <span className="text-slate-600">{e.status}</span>
                        <span className="text-slate-500">{e.created_utc}</span>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {subTab === 'dlq' && (
        <section className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <select
              aria-label="Filter DLQ status"
              value={dlqFilter}
              onChange={(e) => setDlqFilter(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
            >
              <option value="PENDING">PENDING</option>
              <option value="REPLAYED">REPLAYED</option>
              <option value="PERMANENT_FAILURE">PERMANENT_FAILURE</option>
              <option value="DISCARDED">DISCARDED</option>
            </select>
            <button
              type="button"
              onClick={() => void handleReplayDlq()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-sky-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-800"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              Replay Pending Batch
            </button>
          </div>

          <div className="space-y-2">
            {dlqItems.length === 0 ? (
              <div className="rounded-xl border border-slate-200 bg-white p-6 text-center text-xs text-slate-500">
                No DLQ entries for status {dlqFilter}.
              </div>
            ) : (
              dlqItems.map((item) => (
                <div
                  key={item.dlq_id}
                  className="flex flex-wrap items-start justify-between gap-3 rounded-xl border border-slate-200 bg-white p-3.5 text-xs"
                >
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="font-mono font-semibold text-slate-900">
                      #{item.dlq_id} • {item.error_stage} • {item.error_code} ({item.retry_count}/
                      {item.max_retries})
                    </div>
                    <p className="truncate text-slate-700">{item.masked_subject}</p>
                    <p className="font-mono text-[11px] text-slate-500">
                      {item.error_detail_scrubbed}
                    </p>
                  </div>
                  {item.status === 'PENDING' && (
                    <button
                      type="button"
                      onClick={() => {
                        setDiscardItem(item);
                        setDiscardReason('');
                      }}
                      className="inline-flex items-center gap-1 rounded border border-rose-300 bg-rose-50 px-2.5 py-1 font-medium text-rose-800 hover:bg-rose-100"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      Discard
                    </button>
                  )}
                </div>
              ))
            )}
          </div>
        </section>
      )}

      {subTab === 'logs' && (
        <div className="grid gap-4 xl:grid-cols-2">
          <section className="rounded-xl border border-slate-200 bg-slate-950 p-4 text-slate-100">
            <h2 className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-400">
              <Terminal className="h-4 w-4" aria-hidden="true" />
              Zero-PII Live Ring-Buffer Logs
            </h2>
            <div className="max-h-96 space-y-1.5 overflow-y-auto font-mono text-[11px]">
              {logs.map((rec, i) => (
                <div key={i} className="rounded bg-slate-900 px-2.5 py-1.5">
                  <span className="text-sky-400">[{rec.level}]</span>{' '}
                  <span className="text-slate-400">{rec.component}</span> {rec.message}
                </div>
              ))}
            </div>
          </section>

          <section className="rounded-xl border border-slate-200 bg-white p-4">
            <h2 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
              Keyset Security Audit Trail
            </h2>
            <div className="max-h-80 space-y-1.5 overflow-y-auto font-mono text-[11px]">
              {auditItems.map((a) => (
                <div key={a.sec_log_id} className="rounded border border-slate-100 bg-slate-50 p-2">
                  <div className="flex justify-between font-semibold text-slate-800">
                    <span>{a.action_type}</span>
                    <span className="text-slate-500">{a.officer_id ?? 'system'}</span>
                  </div>
                  <div className="font-sans text-slate-600">{a.reason}</div>
                </div>
              ))}
            </div>
            <div className="mt-3 flex justify-end gap-2 text-xs">
              <button
                type="button"
                disabled={auditCursorStack.length <= 1}
                onClick={() => setAuditCursorStack((s) => s.slice(0, -1))}
                className="inline-flex items-center gap-1 rounded border border-slate-300 px-2 py-1 disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
                Prev
              </button>
              <button
                type="button"
                disabled={!auditHasMore || !auditNextCursor}
                onClick={() => {
                  if (auditNextCursor) setAuditCursorStack((s) => [...s, auditNextCursor]);
                }}
                className="inline-flex items-center gap-1 rounded border border-slate-300 px-2 py-1 disabled:opacity-40"
              >
                Next
                <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          </section>
        </div>
      )}

      {rollbackBundleName && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4">
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="rollback-modal-title"
            className="w-full max-w-md space-y-3 rounded-xl bg-white p-5 shadow-xl"
          >
            <div className="flex items-center justify-between">
              <h3 id="rollback-modal-title" className="flex items-center gap-1.5 text-sm font-semibold text-rose-800">
                <ShieldAlert className="h-4 w-4" aria-hidden="true" />
                Atomic Rollback: {rollbackBundleName}
              </h3>
              <button type="button" aria-label="Close rollback modal" onClick={() => setRollbackBundleName(null)}>
                <X className="h-4 w-4 text-slate-500" aria-hidden="true" />
              </button>
            </div>
            <input
              type="text"
              aria-label="Rollback reason"
              value={rollbackReason}
              onChange={(e) => setRollbackReason(e.target.value)}
              placeholder="Mandatory rollback reason (min 5 chars)"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
            />
            <label className="flex items-center gap-2 text-xs font-medium text-slate-800">
              <input
                type="checkbox"
                checked={rollbackConfirm}
                onChange={(e) => setRollbackConfirm(e.target.checked)}
              />
              I confirm restoring the previous hash-verified bundle atomically
            </label>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setRollbackBundleName(null)}
                className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={rollbackReason.trim().length < 5 || !rollbackConfirm}
                onClick={() => void handleRollbackConfirm()}
                className="rounded-lg bg-rose-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-800 disabled:opacity-50"
              >
                Execute Rollback
              </button>
            </div>
          </div>
        </div>
      )}

      {discardItem && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4">
          <div
            role="dialog"
            aria-modal="true"
            className="w-full max-w-md space-y-3 rounded-xl bg-white p-5 shadow-xl"
          >
            <h3 className="text-sm font-semibold text-slate-900">
              Discard DLQ Entry #{discardItem.dlq_id}
            </h3>
            <input
              type="text"
              aria-label="Discard reason"
              value={discardReason}
              onChange={(e) => setDiscardReason(e.target.value)}
              placeholder="Reason for discarding…"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
            />
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setDiscardItem(null)}
                className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={discardReason.trim().length < 3}
                onClick={() => void handleDiscardDlq()}
                className="rounded-lg bg-rose-700 px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-50"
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
