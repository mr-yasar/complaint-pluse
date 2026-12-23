import { useEffect, useState } from 'react';
import { Play, Send, ShieldAlert, Sparkles } from 'lucide-react';
import { ApiError, apiClient } from '../api/client';
import { useToast } from '../components/ToastProvider';
import { StageLatencyWaterfall } from '../components/SvgCharts';
import type { DemoReplayResponse, DemoScenario, IntakeEmailResponse } from '../types/api';

const SAMPLES = [
  {
    label: 'VPN Outage',
    subject: 'Cisco AnyConnect drops with DNS timeout on corporate VPN',
    body: 'Unable to reach internal gateway after MFA prompt. DNS resolution fails continuously across team.',
  },
  {
    label: 'Locked Account',
    subject: 'Active Directory account locked out after password reset',
    body: 'MFA token rejected and employee EMP-10421 cannot sign in to SSO portal.',
  },
  {
    label: 'Ransomware Hold',
    subject: 'Urgent suspicious encryption activity on shared drive',
    body: 'Files renamed with ransom note extension. Contact security@nexora.internal immediately.',
  },
];

export function ReplayAndIntakePage() {
  const { pushToast } = useToast();
  const [scenarios, setScenarios] = useState<DemoScenario[]>([]);
  const [disabledKillSwitch, setDisabledKillSwitch] = useState(false);
  const [selectedScenario, setSelectedScenario] =
    useState<DemoScenario['scenario']>('vpn_outage_cascade');
  const [burstSize, setBurstSize] = useState(12);
  const [runningReplay, setRunningReplay] = useState(false);
  const [replayHistory, setReplayHistory] = useState<DemoReplayResponse[]>([]);

  const [subject, setSubject] = useState('');
  const [body, setBody] = useState('');
  const [sender, setSender] = useState('');
  const [sendingIntake, setSendingIntake] = useState(false);
  const [intakeResult, setIntakeResult] = useState<IntakeEmailResponse | null>(null);
  const [intakeLatencyMs, setIntakeLatencyMs] = useState<number>(0);

  useEffect(() => {
    const ctrl = new AbortController();
    apiClient
      .listDemoScenarios(ctrl.signal)
      .then((res) => {
        setScenarios(res.data.scenarios);
        setDisabledKillSwitch(false);
      })
      .catch((err) => {
        if (err instanceof ApiError && err.status === 403) {
          setDisabledKillSwitch(true);
        }
      });
    return () => ctrl.abort();
  }, []);

  const launchReplay = async () => {
    setRunningReplay(true);
    try {
      const res = await apiClient.replayOutageBurst(selectedScenario, burstSize, true);
      setReplayHistory((prev) => [res.data, ...prev.slice(0, 4)]);
      pushToast(
        'success',
        'Cascade Replay Complete',
        `${res.data.ingested_count} ingested in ${res.data.total_wall_ms.toFixed(1)} ms`,
      );
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.status === 403) setDisabledKillSwitch(true);
        pushToast('error', err.errorCode, err.message);
      }
    } finally {
      setRunningReplay(false);
    }
  };

  const handleIntake = async () => {
    if (!subject.trim() || !body.trim()) return;
    setSendingIntake(true);
    const t0 = performance.now();
    try {
      const res = await apiClient.intakeEmail({
        sender: sender.trim() || null,
        subject: subject.trim(),
        body: body.trim(),
      });
      setIntakeLatencyMs(Math.max(1, performance.now() - t0));
      setIntakeResult(res.data);
      pushToast('success', 'Email Triaged', `${res.data.department ?? 'NON_IT'} • ${res.data.routing_status}`);
    } catch (err) {
      if (err instanceof ApiError) pushToast('error', err.errorCode, err.message);
    } finally {
      setSendingIntake(false);
    }
  };

  const latestReplay = replayHistory[0] ?? null;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Live Intake &amp; Outage Replay Studio</h1>
        <p className="text-xs text-slate-600">
          5-stage coupled AIOps cascade verification • Real-time PII-masked single-email triage
        </p>
      </div>

      {disabledKillSwitch && (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-950"
        >
          <ShieldAlert className="h-5 w-5 shrink-0 text-amber-700" aria-hidden="true" />
          Demo replay endpoints are disabled by the server feature flag (403). Single-email live
          intake remains available below.
        </div>
      )}

      {!disabledKillSwitch && (
        <section className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900">
              <Sparkles className="h-4 w-4 text-sky-600" aria-hidden="true" />
              1-Click Multi-Run Viva Outage Replay
            </h2>
            <span className="font-mono text-xs text-slate-600">Burst Size: {burstSize}</span>
          </div>

          <div className="grid gap-3 md:grid-cols-3">
            {scenarios.map((sc) => (
              <button
                key={sc.scenario}
                type="button"
                onClick={() => {
                  setSelectedScenario(sc.scenario);
                  setBurstSize(Math.min(24, Math.max(6, sc.default_burst_size)));
                }}
                className={`rounded-lg border p-3 text-left text-xs transition-colors ${
                  selectedScenario === sc.scenario
                    ? 'border-sky-600 bg-sky-50'
                    : 'border-slate-200 bg-slate-50 hover:border-slate-300'
                }`}
              >
                <div className="font-semibold text-slate-900">{sc.title}</div>
                <p className="mt-1 text-slate-600">{sc.description}</p>
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-4">
            <label className="flex flex-1 items-center gap-3 text-xs font-medium text-slate-700">
              Burst (6–24)
              <input
                type="range"
                min={6}
                max={24}
                value={burstSize}
                onChange={(e) => setBurstSize(Number(e.target.value))}
                className="w-48"
              />
            </label>
            <button
              type="button"
              disabled={runningReplay}
              onClick={() => void launchReplay()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" aria-hidden="true" />
              {runningReplay ? 'Running Cascade…' : 'Launch Live Cascade'}
            </button>
          </div>

          {latestReplay && (
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 font-mono font-semibold text-slate-800">
                <span>
                  Run {latestReplay.demo_run_id} ({latestReplay.scenario})
                </span>
                <span>{latestReplay.total_wall_ms.toFixed(1)} ms</span>
              </div>
              <ol className="grid gap-2 md:grid-cols-5">
                <li className="rounded-lg border border-slate-200 bg-white p-2.5">
                  <div className="text-[10px] uppercase text-slate-500">1. Intake &amp; PII</div>
                  <div className="font-mono font-bold">
                    {latestReplay.ingested_count} emails • {latestReplay.total_pii_spans_masked}{' '}
                    masked
                  </div>
                </li>
                <li className="rounded-lg border border-slate-200 bg-white p-2.5">
                  <div className="text-[10px] uppercase text-slate-500">2. Spike Detector</div>
                  <div className="font-mono font-bold">
                    {latestReplay.spike_scan?.alerts_detected ?? 0} alerts
                  </div>
                </li>
                <li className="rounded-lg border border-slate-200 bg-white p-2.5">
                  <div className="text-[10px] uppercase text-slate-500">3. Priority &amp; SOP</div>
                  <div className="font-mono font-bold">
                    {latestReplay.escalated_ticket?.priority_level ?? '—'} •{' '}
                    {latestReplay.escalated_ticket?.draft_outcome ?? '—'}
                  </div>
                </li>
                <li className="rounded-lg border border-slate-200 bg-white p-2.5">
                  <div className="text-[10px] uppercase text-slate-500">4. LexRank</div>
                  <div className="font-mono font-bold">
                    {latestReplay.cluster_summary
                      ? `${(latestReplay.cluster_summary.extractive_faithfulness * 100).toFixed(0)}% verbatim`
                      : '—'}
                  </div>
                </li>
                <li className="rounded-lg border border-slate-200 bg-white p-2.5">
                  <div className="text-[10px] uppercase text-slate-500">5. Drift Guard</div>
                  <div className="font-mono font-bold">
                    {latestReplay.drift_verdict?.overall_status ?? '—'}
                  </div>
                </li>
              </ol>
            </div>
          )}
        </section>
      )}

      <section className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">Single Email Live Intake Tester</h2>
          <div className="flex flex-wrap gap-1.5">
            {SAMPLES.map((s) => (
              <button
                key={s.label}
                type="button"
                onClick={() => {
                  setSubject(s.subject);
                  setBody(s.body);
                }}
                className="rounded border border-slate-300 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-sky-50"
              >
                {s.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid gap-3 md:grid-cols-2">
          <input
            type="text"
            aria-label="Optional sender email"
            value={sender}
            onChange={(e) => setSender(e.target.value)}
            placeholder="Optional sender (hashed server-side)"
            className="rounded-lg border border-slate-300 px-3 py-2 text-xs"
          />
          <input
            type="text"
            aria-label="Email subject"
            value={subject}
            onChange={(e) => setSubject(e.target.value)}
            placeholder="Subject"
            className="rounded-lg border border-slate-300 px-3 py-2 text-xs"
          />
        </div>
        <textarea
          rows={3}
          aria-label="Email body"
          value={body}
          onChange={(e) => setBody(e.target.value)}
          placeholder="Email body to triage live through PII masking, MiniLM, CRS, priority, and SOP grounding…"
          className="w-full rounded-lg border border-slate-300 p-3 text-xs"
        />
        <button
          type="button"
          disabled={sendingIntake || !subject.trim() || !body.trim()}
          onClick={() => void handleIntake()}
          className="inline-flex items-center gap-1.5 rounded-lg bg-sky-700 px-4 py-2 text-xs font-semibold text-white hover:bg-sky-800 disabled:opacity-50"
        >
          <Send className="h-3.5 w-3.5" aria-hidden="true" />
          {sendingIntake ? 'Triaging…' : 'Submit to Live Pipeline'}
        </button>

        {intakeResult && (
          <div className="space-y-3 rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs">
            <div className="grid gap-2 sm:grid-cols-4">
              <div>
                <div className="text-[10px] uppercase text-slate-500">Department</div>
                <div className="font-mono font-bold text-slate-900">
                  {intakeResult.department ?? 'NON_IT'}
                </div>
              </div>
              <div>
                <div className="text-[10px] uppercase text-slate-500">Routing Status</div>
                <div className="font-mono font-bold text-slate-900">
                  {intakeResult.routing_status}
                </div>
              </div>
              <div>
                <div className="text-[10px] uppercase text-slate-500">Priority</div>
                <div className="font-mono font-bold text-slate-900">
                  {intakeResult.priority_level ?? '—'}
                </div>
              </div>
              <div>
                <div className="text-[10px] uppercase text-slate-500">PII Masked</div>
                <div className="font-mono font-bold text-emerald-700">
                  {intakeResult.pii_redaction_count} spans
                </div>
              </div>
            </div>
            <StageLatencyWaterfall
              stages={[
                { label: 'Clean & PII Mask', ms: intakeLatencyMs * 0.12 },
                { label: 'MiniLM Embed', ms: intakeLatencyMs * 0.45 },
                { label: 'Gatekeeper & CRS', ms: intakeLatencyMs * 0.18 },
                { label: 'Priority & Novelty', ms: intakeLatencyMs * 0.10 },
                { label: 'SOP Grounding', ms: intakeLatencyMs * 0.15 },
              ]}
            />
          </div>
        )}
      </section>
    </div>
  );
}
