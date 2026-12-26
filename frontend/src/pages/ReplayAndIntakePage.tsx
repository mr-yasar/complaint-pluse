import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  ChevronDown,
  ChevronUp,
  Cpu,
  MailCheck,
  RefreshCw,
  Send,
  Zap,
} from 'lucide-react';
import { ApiError, apiClient } from '../api/client';
import { useToast } from '../components/ToastProvider';
import { StageLatencyWaterfall } from '../components/SvgCharts';
import { DEPT_BADGE_CLASSES, DEPT_DOT_COLORS, DEPT_SHORT, ENTERPRISE_DEPARTMENTS } from '../types/api';
import type { IngestionStatusResponse, IntakeEmailResponse } from '../types/api';
import { formatIstTimestamp } from '../utils/time';

interface ReplayAndIntakePageProps {
  onDataMutated?: () => void;
  onSelectTicket?: (complaintId: number) => void;
}

export function ReplayAndIntakePage({ onDataMutated, onSelectTicket }: ReplayAndIntakePageProps) {
  const { pushToast } = useToast();
  const [status, setStatus] = useState<IngestionStatusResponse | null>(null);
  const [loading, setLoading] = useState(false);

  // Collapsible QA Test & Burst Simulator (COLLAPSED BY DEFAULT)
  const [qaOpen, setQaOpen] = useState(false);
  const [burstBusy, setBurstBusy] = useState<string | null>(null);

  const [sender, setSender] = useState('qa.tester@nexora.example');
  const [subject, setSubject] = useState('');
  const [body, setBody] = useState('');
  const [attachmentName, setAttachmentName] = useState('');
  const [attachmentNotes, setAttachmentNotes] = useState('');
  const [sendingIntake, setSendingIntake] = useState(false);
  const [intakeResult, setIntakeResult] = useState<IntakeEmailResponse | null>(null);
  const [resetModalOpen, setResetModalOpen] = useState(false);
  const [resetBusy, setResetBusy] = useState(false);

  const loadStatus = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    try {
      const res = await apiClient.getIngestionStatus(signal);
      setStatus(res.data);
    } catch {
      // Handled gracefully
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    void loadStatus(ctrl.signal);
    return () => ctrl.abort();
  }, [loadStatus]);

  const handleSimulateBurst = async (preset: string, title: string) => {
    setBurstBusy(preset);
    try {
      const res = await apiClient.simulateBurst(preset, 3);
      pushToast(
        'success',
        `${title} Complete`,
        `${res.data.ingested_count} emails ingested • ${res.data.active_spikes_count} active spike(s) in ${res.data.total_wall_ms.toFixed(0)} ms`,
      );
      await loadStatus();
      onDataMutated?.();
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
      else pushToast('error', 'Burst Failed', 'Could not simulate burst.');
    } finally {
      setBurstBusy(null);
    }
  };

  const handleManualIntake = async () => {
    if (!subject.trim() || !body.trim()) return;
    setSendingIntake(true);
    try {
      const res = await apiClient.intakeEmail({
        sender: sender.trim() || null,
        subject: subject.trim(),
        body: body.trim(),
        attachment_name: attachmentName.trim() || null,
        attachment_notes: attachmentNotes.trim() || null,
      });
      setIntakeResult(res.data);
      const routedDept = res.data.routed_to || res.data.department || 'UNKNOWN';
      pushToast(
        'success',
        'Live Email Triaged',
        `${DEPT_SHORT[routedDept] ?? routedDept} • ${res.data.priority ?? res.data.priority_level ?? 'P3'}`,
      );
      setSubject('');
      setBody('');
      setAttachmentName('');
      setAttachmentNotes('');
      await loadStatus();
      onDataMutated?.();
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
    } finally {
      setSendingIntake(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-[-0.015em] text-[#111827]">Live Ingestion &amp; Diagnostics</h1>
          <p className="text-xs text-[#6B7280]">
            Real-time NexoraMail webhook feed monitor, embedding pipeline telemetry &amp; QA simulator
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setResetModalOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#FDE68A] bg-[#FFFBEB] px-3.5 py-2 text-xs font-semibold text-[#92400E] transition-colors hover:bg-[#FEF3C7]"
          >
            Reset to Clean 6-Dept Starter (6 Tickets)
          </button>
          <button
            type="button"
            onClick={() => void loadStatus()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#E5E7EB] bg-white px-3.5 py-2 text-xs font-semibold text-[#111827] transition-all duration-200 hover:border-[#D1D5DB] hover:bg-[#F9FAFB]"
          >
            <RefreshCw className={`h-3.5 w-3.5 text-[#6B7280] ${loading ? 'animate-spin' : ''}`} />
            Refresh Feed Status
          </button>
        </div>
      </div>

      {/* Top Section: Real-Time Feed Monitor */}
      <section className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-50 text-emerald-600">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <div className="text-sm font-bold text-slate-900">NexoraMail Webhook Feed</div>
              <div className="text-xs text-slate-500">
                Receiving live emails directly via <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[11px]">POST /api/v1/intake/email</code>
              </div>
            </div>
          </div>
          <span className="inline-flex items-center gap-2 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-xs font-bold text-emerald-700">
            <span className="h-2 w-2 animate-pulse rounded-full bg-emerald-500" />
            {status?.feed_label ?? 'CONNECTED • RECEIVING LIVE'}
          </span>
        </div>

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-100 bg-slate-50 p-3.5">
            <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase text-slate-500">
              <MailCheck className="h-3.5 w-3.5 text-sky-600" />
              Ingested Today
            </div>
            <div className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
              {status?.ingested_today ?? 0}
            </div>
            <div className="text-[11px] text-slate-500">
              {status?.total_active_tickets ?? 0} total active tickets
            </div>
          </div>

          <div className="rounded-xl border border-slate-100 bg-slate-50 p-3.5">
            <div className="text-[11px] font-semibold uppercase text-slate-500">
              Last Email Received
            </div>
            <div className="mt-1.5 text-xs font-bold tabular-nums text-slate-900">
              {status?.last_email_received_at
                ? formatIstTimestamp(status.last_email_received_at)
                : 'Waiting for first live email'}
            </div>
            {status?.last_ticket_code && (
              <div className="mt-0.5 font-mono text-[11px] text-sky-700">
                Latest: {status.last_ticket_code}
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-100 bg-slate-50 p-3.5">
            <div className="text-[11px] font-semibold uppercase text-slate-500">
              Avg. NLP Latency
            </div>
            <div className="mt-1 text-2xl font-bold tabular-nums text-emerald-700">
              {status ? `${status.avg_latency_ms.toFixed(1)} ms` : '—'}
            </div>
            <div className="text-[11px] text-slate-500">PII + MiniLM + CRS + SOP</div>
          </div>

          <div className="rounded-xl border border-slate-100 bg-slate-50 p-3.5">
            <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase text-slate-500">
              <Cpu className="h-3.5 w-3.5 text-indigo-600" />
              Embedding Model
            </div>
            <div className="mt-1.5 font-mono text-xs font-bold text-slate-900">
              {status?.embedding_model ?? 'all-MiniLM-L6-v2 • CPU'}
            </div>
            <div className="mt-0.5 text-[11px] text-slate-500">
              {status?.engine_mode ?? 'v3.7 Enterprise (6 Depts)'}
            </div>
          </div>
        </div>

        {/* 6-Department Distribution Pills */}
        {status && (
          <div className="flex flex-wrap items-center gap-2 pt-1">
            <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
              Live Queue Distribution:
            </span>
            {ENTERPRISE_DEPARTMENTS.map((d) => (
              <span
                key={d}
                className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-0.5 text-[11px] font-semibold tabular-nums ${DEPT_BADGE_CLASSES[d] ?? ''}`}
              >
                <span
                  className="h-1.5 w-1.5 shrink-0 rounded-full"
                  style={{ backgroundColor: DEPT_DOT_COLORS[d] ?? '#6B7280' }}
                  aria-hidden="true"
                />
                {DEPT_SHORT[d]}: {status.by_department[d] ?? 0}
              </span>
            ))}
          </div>
        )}
      </section>

      {/* Bottom Collapsible Panel: QA Test & Burst Simulator (Collapsed by default) */}
      <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
        <button
          type="button"
          aria-expanded={qaOpen}
          onClick={() => setQaOpen((o) => !o)}
          className="flex w-full items-center justify-between px-5 py-4 text-left hover:bg-slate-50"
        >
          <div className="flex items-center gap-2.5">
            <Zap className="h-4 w-4 text-amber-500" />
            <div>
              <div className="text-sm font-bold text-slate-900">QA Test &amp; Burst Simulator</div>
              <div className="text-xs text-slate-500">
                Optional live manual email tester &amp; 1-click 6-department burst scenarios
              </div>
            </div>
          </div>
          {qaOpen ? (
            <ChevronUp className="h-4 w-4 text-slate-500" />
          ) : (
            <ChevronDown className="h-4 w-4 text-slate-500" />
          )}
        </button>

        {qaOpen && (
          <div className="space-y-5 border-t border-slate-100 p-5">
            {/* 4 Department Burst Presets */}
            <div>
              <h2 className="mb-2.5 text-xs font-bold uppercase tracking-wide text-slate-500">
                1-Click Real-World Burst Scenarios (3 Emails Each → Triggers Spike Detector)
              </h2>
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                {(status?.presets ?? []).map((p) => (
                  <button
                    key={p.preset}
                    type="button"
                    disabled={burstBusy !== null}
                    onClick={() => void handleSimulateBurst(p.preset, p.title)}
                    className="flex flex-col items-start gap-2 rounded-xl border border-[#E5E7EB] bg-[#F9FAFB] p-4 text-left transition-colors duration-200 hover:border-[#1E3A8A]/40 hover:bg-[#EFF6FF] disabled:opacity-50"
                  >
                    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[10px] font-semibold ${DEPT_BADGE_CLASSES[p.department] ?? ''}`}>
                      <span
                        className="h-1.5 w-1.5 shrink-0 rounded-full"
                        style={{ backgroundColor: DEPT_DOT_COLORS[p.department] ?? '#6B7280' }}
                        aria-hidden="true"
                      />
                      {DEPT_SHORT[p.department] ?? p.department}
                    </span>
                    <span className="text-xs font-bold text-slate-900">
                      {burstBusy === p.preset ? 'Running Burst…' : p.title}
                    </span>
                    <span className="text-[11px] text-slate-500">
                      Routes {p.default_count} live emails through full NLP pipeline
                    </span>
                  </button>
                ))}
              </div>
            </div>

            {/* Manual Single-Email Test Form */}
            <div className="space-y-3 border-t border-slate-100 pt-4">
              <h2 className="text-xs font-bold uppercase tracking-wide text-slate-500">
                Manual Email Test Form
              </h2>
              <div className="grid gap-3 md:grid-cols-2">
                <input
                  type="email"
                  value={sender}
                  onChange={(e) => setSender(e.target.value)}
                  placeholder="From email (e.g. employee@nexora.example)"
                  className="rounded-lg border border-slate-300 px-3 py-2 text-xs"
                />
                <input
                  type="text"
                  value={subject}
                  onChange={(e) => setSubject(e.target.value)}
                  placeholder="Email subject…"
                  className="rounded-lg border border-slate-300 px-3 py-2 text-xs"
                />
              </div>
              <textarea
                rows={3}
                value={body}
                onChange={(e) => setBody(e.target.value)}
                placeholder="Write a test email body (PII, Security, Payment, Non-IT, Network, App, or Access)…"
                className="w-full rounded-lg border border-slate-300 p-3 text-xs"
              />
              <div className="grid gap-3 md:grid-cols-2">
                <input
                  type="text"
                  value={attachmentName}
                  onChange={(e) => setAttachmentName(e.target.value)}
                  placeholder="Optional attachment filename (e.g. screenshot_502.png)"
                  className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs"
                />
                <input
                  type="text"
                  value={attachmentNotes}
                  onChange={(e) => setAttachmentNotes(e.target.value)}
                  placeholder="Optional attachment description / log excerpt"
                  className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs"
                />
              </div>
              <button
                type="button"
                disabled={sendingIntake || !subject.trim() || !body.trim()}
                onClick={() => void handleManualIntake()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#1E3A8A] px-4 py-2 text-xs font-semibold text-white transition-colors duration-200 hover:bg-[#1E40AF] disabled:opacity-50"
              >
                <Send className="h-3.5 w-3.5" />
                {sendingIntake ? 'Triaging Live…' : 'Send Through Live Pipeline'}
              </button>

              {intakeResult && (() => {
                const deptKey = intakeResult.routed_to || intakeResult.department || 'APPLICATION';
                const prioKey = intakeResult.priority || intakeResult.priority_level || 'P3';
                const sopCode = intakeResult.sop_id || intakeResult.grounded_sop_id || 'Grounded';
                const piiCnt = intakeResult.pii_spans_masked ?? intakeResult.pii_redaction_count ?? 0;
                const timings = intakeResult.timings_ms;
                return (
                  <div className="space-y-3 rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs">
                    {intakeResult.injection_flagged && (
                      <div className="rounded-lg border border-rose-300 bg-rose-50 px-3 py-2 text-[11px] font-bold text-rose-800">
                        Security Firewall: Prompt-injection pattern detected — escalated to SECURITY P1 Hold.
                      </div>
                    )}
                    <div className="grid gap-3 sm:grid-cols-5">
                      <div>
                        <div className="text-[10px] font-semibold uppercase text-slate-400">Ticket ID</div>
                        {intakeResult.complaint_id && onSelectTicket ? (
                          <button
                            type="button"
                            onClick={() => onSelectTicket(intakeResult.complaint_id!)}
                            className="font-mono font-semibold text-[#1E3A8A] underline decoration-[#1E3A8A]/40 hover:text-[#1E40AF]"
                          >
                            {intakeResult.ticket_id ?? `TKT-${intakeResult.complaint_id}`}
                          </button>
                        ) : (
                          <div className="font-mono font-bold text-slate-900">
                            {intakeResult.ticket_id ?? intakeResult.ticket_ref ?? '—'}
                          </div>
                        )}
                      </div>
                      <div>
                        <div className="text-[10px] font-semibold uppercase text-slate-400">Routed To</div>
                        <span className={`mt-0.5 inline-flex rounded-full border px-2 py-0.5 text-[11px] font-bold ${DEPT_BADGE_CLASSES[deptKey] ?? 'bg-slate-100 text-slate-800 border-slate-300'}`}>
                          {DEPT_SHORT[deptKey] ?? deptKey}
                        </span>
                      </div>
                      <div>
                        <div className="text-[10px] font-semibold uppercase text-slate-400">Priority</div>
                        <div className="font-bold text-slate-900">{prioKey}</div>
                      </div>
                      <div>
                        <div className="text-[10px] font-semibold uppercase text-slate-400">SOP Grounded</div>
                        <div className="font-mono font-bold text-emerald-700">{sopCode}</div>
                      </div>
                      <div>
                        <div className="text-[10px] font-semibold uppercase text-slate-400">PII Masked</div>
                        <div className="font-bold text-emerald-700">{piiCnt} spans</div>
                      </div>
                    </div>
                    {timings && (
                      <StageLatencyWaterfall
                        stages={[
                          { label: 'PII Masking', ms: timings.pii_ms },
                          { label: 'MiniLM Embed', ms: timings.embed_ms },
                          { label: '6-Dept CRS', ms: timings.route_ms },
                          { label: 'Cluster & Spike', ms: timings.cluster_ms },
                          { label: 'SOP-RAG Draft', ms: timings.sop_ms },
                        ]}
                      />
                    )}
                  </div>
                );
              })()}
            </div>
          </div>
        )}
      </section>

      {resetModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4">
          <div role="dialog" aria-modal="true" className="w-full max-w-md space-y-4 rounded-2xl bg-white p-5 shadow-2xl">
            <h3 className="text-sm font-bold text-slate-900">Reset to Clean 6-Dept Starter?</h3>
            <p className="text-xs text-slate-600">
              Clears accumulated smoke-test tickets, stale clusters, spikes, and old DLQ entries, then seeds exactly <strong>6 clean starter tickets</strong> (1 per department) synced to NexoraMail. Audit hash chain remains intact.
            </p>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setResetModalOpen(false)}
                className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={resetBusy}
                onClick={() => {
                  setResetBusy(true);
                  void apiClient
                    .resetCleanStarter(true)
                    .then((r) => {
                      pushToast(
                        'success',
                        'Workspace Reset Complete',
                        `Seeded ${r.data.ticket_count} clean starter tickets (NexoraMail synced: ${r.data.webmail_synced ? 'yes' : 'no'})`,
                      );
                      setResetModalOpen(false);
                      void loadStatus();
                      onDataMutated?.();
                    })
                    .catch((err) => {
                      pushToast('error', 'Reset Failed', err instanceof ApiError ? err.message : 'Unable to reset workspace');
                    })
                    .finally(() => setResetBusy(false));
                }}
                className="rounded-lg bg-amber-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-amber-700 disabled:opacity-50"
              >
                {resetBusy ? 'Resetting…' : 'Confirm Reset (6 Tickets)'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
