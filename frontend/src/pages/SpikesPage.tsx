import { useCallback, useEffect, useMemo, useState } from 'react';
import { CheckCircle2, FileText, Flame, Radar, X } from 'lucide-react';
import { ApiError, apiClient } from '../api/client';
import { useAuth } from '../context/AuthContext';
import { useToast } from '../components/ToastProvider';
import { lintOfficerText } from '../utils/securityLint';
import type { ClusterSummary, SpikeAlert } from '../types/api';

interface SpikesPageProps {
  refreshSignal: number;
}

export function SpikesPage({ refreshSignal }: SpikesPageProps) {
  const { isAdmin } = useAuth();
  const { pushToast } = useToast();

  const [alerts, setAlerts] = useState<SpikeAlert[]>([]);
  const [activeOnly, setActiveOnly] = useState(true);
  const [loading, setLoading] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [ackTarget, setAckTarget] = useState<SpikeAlert | null>(null);
  const [ackNote, setAckNote] = useState('');
  const [markResolved, setMarkResolved] = useState(false);

  const [summaryCluster, setSummaryCluster] = useState<ClusterSummary | null>(null);
  const [summaryClusterId, setSummaryClusterId] = useState<number | null>(null);
  const [summaryLoading, setSummaryLoading] = useState(false);

  const ackLint = useMemo(
    () => lintOfficerText(ackNote, { allowNewlines: true, allowInternalAlias: false }),
    [ackNote],
  );

  const loadSpikes = useCallback(
    async (signal?: AbortSignal) => {
      setLoading(true);
      setErrorMsg(null);
      try {
        const res = await apiClient.listSpikes({ active_only: activeOnly, limit: 50 }, signal);
        setAlerts(res.data.items);
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        if (err instanceof ApiError) setErrorMsg(`${err.errorCode}: ${err.message}`);
        else setErrorMsg('Failed to load spike alerts.');
      } finally {
        setLoading(false);
      }
    },
    [activeOnly],
  );

  useEffect(() => {
    const ctrl = new AbortController();
    void loadSpikes(ctrl.signal);
    return () => ctrl.abort();
  }, [loadSpikes, refreshSignal]);

  const handleRunScan = async () => {
    setScanning(true);
    try {
      const res = await apiClient.scanSpikes(48);
      pushToast(
        'success',
        'Live Spike Scan Complete',
        `${res.data.alerts_detected} detected • ${res.data.alerts_persisted} persisted`,
      );
      await loadSpikes();
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
      else pushToast('error', 'Spike Scan Failed', 'Unable to execute scan.');
    } finally {
      setScanning(false);
    }
  };

  const handleAckSubmit = async () => {
    if (!ackTarget || ackNote.trim().length < 3 || !ackLint.safe) return;
    try {
      await apiClient.acknowledgeSpike(ackTarget.alert_id, ackNote.trim(), markResolved);
      pushToast(
        'success',
        markResolved ? 'Spike Resolved' : 'Spike Acknowledged',
        `Alert #${ackTarget.alert_id} updated`,
      );
      setAckTarget(null);
      setAckNote('');
      setMarkResolved(false);
      await loadSpikes();
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
      else pushToast('error', 'Update Failed', 'Failed to update spike alert.');
    }
  };

  const openSummary = async (clusterId: number) => {
    setSummaryClusterId(clusterId);
    setSummaryCluster(null);
    setSummaryLoading(true);
    try {
      const res = await apiClient.getClusterSummary(clusterId, 48, 4);
      setSummaryCluster(res.data);
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
      else pushToast('error', 'Summary Error', 'Could not load LexRank cluster summary.');
    } finally {
      setSummaryLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Spikes &amp; Verbatim Summaries</h1>
          <p className="text-xs text-slate-600">
            Causal 3-signal spike detector • 100% verbatim extractive LexRank incident summaries
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700">
            <input
              type="checkbox"
              checked={activeOnly}
              onChange={(e) => setActiveOnly(e.target.checked)}
            />
            Active only
          </label>
          {isAdmin && (
            <button
              type="button"
              disabled={scanning}
              onClick={() => void handleRunScan()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
            >
              <Radar className="h-3.5 w-3.5" aria-hidden="true" />
              {scanning ? 'Scanning…' : 'Run Live Spike Scan'}
            </button>
          )}
        </div>
      </div>

      {errorMsg && (
        <div role="alert" className="rounded-lg border border-rose-300 bg-rose-50 p-3 text-sm text-rose-900">
          {errorMsg}
        </div>
      )}

      {loading && alerts.length === 0 ? (
        <p className="text-sm text-slate-500">Loading spike alerts…</p>
      ) : alerts.length === 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-600">
          No spike alerts in current scope.
        </div>
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          {alerts.map((al) => (
            <article
              key={al.alert_id}
              className="space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm"
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <Flame className="h-4 w-4 text-rose-600" aria-hidden="true" />
                    <h2 className="text-sm font-semibold text-slate-900">{al.cluster_label}</h2>
                  </div>
                  <p className="mt-0.5 font-mono text-[11px] text-slate-500">
                    Alert #{al.alert_id} • Cluster #{al.cluster_id} • {al.dominant_department}
                  </p>
                </div>
                <span className="rounded-full border border-rose-300 bg-rose-50 px-2 py-0.5 font-mono text-[11px] font-semibold text-rose-800">
                  {al.status}
                </span>
              </div>

              <div className="grid grid-cols-3 gap-2 rounded-lg bg-slate-50 p-2.5 text-center text-xs">
                <div>
                  <div className="text-[10px] uppercase text-slate-500">Z-Score</div>
                  <div className="font-mono font-bold text-rose-700">{al.z_score.toFixed(2)}</div>
                </div>
                <div>
                  <div className="text-[10px] uppercase text-slate-500">Unique Senders</div>
                  <div className="font-mono font-bold text-slate-900">{al.unique_sender_count}</div>
                </div>
                <div>
                  <div className="text-[10px] uppercase text-slate-500">Raw Emails</div>
                  <div className="font-mono font-bold text-slate-900">{al.raw_email_count}</div>
                </div>
              </div>

              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => void openSummary(al.cluster_id)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-sky-300 bg-sky-50 px-3 py-1.5 text-xs font-semibold text-sky-900 hover:bg-sky-100"
                >
                  <FileText className="h-3.5 w-3.5" aria-hidden="true" />
                  LexRank Summary
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setAckTarget(al);
                    setAckNote('');
                    setMarkResolved(false);
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-800"
                >
                  <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                  Ack / Resolve
                </button>
              </div>
            </article>
          ))}
        </div>
      )}

      {ackTarget && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4">
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="ack-spike-title"
            className="w-full max-w-md space-y-3 rounded-xl bg-white p-5 shadow-xl"
          >
            <div className="flex items-center justify-between">
              <h3 id="ack-spike-title" className="text-sm font-semibold text-slate-900">
                Acknowledge Spike Alert #{ackTarget.alert_id}
              </h3>
              <button type="button" aria-label="Close modal" onClick={() => setAckTarget(null)}>
                <X className="h-4 w-4 text-slate-500" aria-hidden="true" />
              </button>
            </div>
            <textarea
              rows={3}
              aria-label="Acknowledgement note"
              value={ackNote}
              onChange={(e) => setAckNote(e.target.value)}
              placeholder="Zero-PII operational note (min 3 chars)…"
              className="w-full rounded-lg border border-slate-300 p-2.5 text-xs"
            />
            {!ackLint.safe && (
              <p role="alert" className="text-xs font-medium text-rose-700">
                {ackLint.findings.map((f) => f.label).join(' • ')}
              </p>
            )}
            <label className="flex items-center gap-2 text-xs text-slate-700">
              <input
                type="checkbox"
                checked={markResolved}
                onChange={(e) => setMarkResolved(e.target.checked)}
              />
              Mark alert as RESOLVED
            </label>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setAckTarget(null)}
                className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={ackNote.trim().length < 3 || !ackLint.safe}
                onClick={() => void handleAckSubmit()}
                className="rounded-lg bg-emerald-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-800 disabled:opacity-50"
              >
                Confirm
              </button>
            </div>
          </div>
        </div>
      )}

      {summaryClusterId !== null && (
        <div className="fixed inset-0 z-50 flex justify-end bg-slate-950/50">
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="cluster-summary-title"
            className="flex h-full w-full max-w-xl flex-col bg-white shadow-2xl"
          >
            <div className="flex items-center justify-between border-b border-slate-200 bg-slate-900 px-5 py-4 text-white">
              <h3 id="cluster-summary-title" className="text-sm font-semibold">
                Cluster #{summaryClusterId} — Verbatim LexRank Summary
              </h3>
              <button
                type="button"
                aria-label="Close summary drawer"
                onClick={() => setSummaryClusterId(null)}
              >
                <X className="h-5 w-5" aria-hidden="true" />
              </button>
            </div>
            <div className="flex-1 space-y-4 overflow-y-auto p-5 text-sm">
              {summaryLoading || !summaryCluster ? (
                <p className="text-slate-500">Computing extractive LexRank summary…</p>
              ) : (
                <>
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-full bg-emerald-100 px-2.5 py-0.5 font-mono text-xs font-semibold text-emerald-900">
                      {(summaryCluster.extractive_faithfulness * 100).toFixed(0)}% Verbatim Extractive
                      Faithfulness
                    </span>
                    <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-mono text-xs text-slate-700">
                      {summaryCluster.n_tickets_analyzed} tickets
                    </span>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 text-slate-800">
                    {summaryCluster.summary_text}
                  </div>
                  <div>
                    <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
                      Selected Verbatim Sentences
                    </h4>
                    <ol className="list-decimal space-y-1.5 pl-5 text-xs text-slate-700">
                      {summaryCluster.selected_sentences.map((s, idx) => (
                        <li key={idx}>{s}</li>
                      ))}
                    </ol>
                  </div>
                  {summaryCluster.diagnostic_tokens_preserved &&
                    summaryCluster.diagnostic_tokens_preserved.length > 0 && (
                      <div>
                        <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
                          Preserved Diagnostic Tokens
                        </h4>
                        <div className="flex flex-wrap gap-1.5">
                          {summaryCluster.diagnostic_tokens_preserved.map((tok) => (
                            <span
                              key={tok}
                              className="rounded border border-sky-200 bg-sky-50 px-2 py-0.5 font-mono text-[11px] text-sky-900"
                            >
                              {tok}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
