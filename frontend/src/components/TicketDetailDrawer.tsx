import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertOctagon,
  CheckCircle2,
  GitCompare,
  History,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  X,
  XCircle,
} from 'lucide-react';
import { ApiError, apiClient } from '../api/client';
import { useToast } from './ToastProvider';
import { CrsScoreBarChart, PriorityScoreGauge } from './SvgCharts';
import { computeLineDiff, lintOfficerText } from '../utils/securityLint';
import type { Department, PriorityLevel, TicketDetail } from '../types/api';

interface TicketDetailDrawerProps {
  complaintId: number | null;
  onClose: () => void;
  onTicketUpdated: () => void;
}

const DEPARTMENTS: Department[] = ['IT_ACCESS', 'NETWORK', 'APPLICATION'];
const PRIORITIES: PriorityLevel[] = ['P1', 'P2', 'P3', 'P4'];

function extractCrsMap(detail: TicketDetail): {
  scores: Record<string, number>;
  margin: number | null;
  entropy: number | null;
  slaMinutes: number | null;
} {
  const bd = detail.priority_breakdown ?? {};
  const rawCrs = bd.crs_scores as Record<string, unknown> | undefined;
  const scores: Record<string, number> = {
    IT_ACCESS: 0,
    NETWORK: 0,
    APPLICATION: 0,
  };
  if (rawCrs && typeof rawCrs === 'object') {
    for (const d of DEPARTMENTS) {
      const v = Number(rawCrs[d]);
      if (Number.isFinite(v)) scores[d] = v;
    }
  } else {
    scores[detail.final_dept ?? detail.predicted_dept] = Math.max(0.25, Math.min(1, detail.max_centroid_sim));
  }
  const marginVal = Number(bd.margin);
  const entropyVal = Number(bd.entropy);
  const slaVal = Number(bd.sla_target_minutes);
  return {
    scores,
    margin: Number.isFinite(marginVal) ? marginVal : null,
    entropy: Number.isFinite(entropyVal) ? entropyVal : null,
    slaMinutes: Number.isFinite(slaVal) ? slaVal : null,
  };
}

export function TicketDetailDrawer({
  complaintId,
  onClose,
  onTicketUpdated,
}: TicketDetailDrawerProps) {
  const { pushToast } = useToast();
  const [detail, setDetail] = useState<TicketDetail | null>(null);
  const [etag, setEtag] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [conflictBanner, setConflictBanner] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const [editMode, setEditMode] = useState(false);
  const [showDiff, setShowDiff] = useState(false);
  const [editedBody, setEditedBody] = useState('');
  const [editedSubject, setEditedSubject] = useState('');
  const [decisionReason, setDecisionReason] = useState('');
  const [ackSecurityHold, setAckSecurityHold] = useState(false);

  const [overrideDept, setOverrideDept] = useState<Department>('IT_ACCESS');
  const [overridePrio, setOverridePrio] = useState<PriorityLevel>('P3');
  const [overrideReason, setOverrideReason] = useState('');

  const [resolutionNote, setResolutionNote] = useState('');
  const [confirmDiscardOpen, setConfirmDiscardOpen] = useState(false);

  const dialogRef = useRef<HTMLDivElement | null>(null);

  const loadTicket = useCallback(async (id: number, signal?: AbortSignal) => {
    setLoading(true);
    setLoadError(null);
    setConflictBanner(null);
    setActionError(null);
    try {
      const res = await apiClient.getTicketDetail(id, signal);
      const t = res.data;
      setDetail(t);
      setEtag(res.etag);
      setEditedBody(t.draft?.draft_text ?? '');
      setEditedSubject('');
      setDecisionReason('');
      setAckSecurityHold(false);
      setEditMode(false);
      setShowDiff(false);
      setOverrideDept(t.final_dept ?? t.predicted_dept);
      setOverridePrio(t.priority_level);
      setOverrideReason('');
      setResolutionNote('');
      setConfirmDiscardOpen(false);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      if (err instanceof ApiError) {
        setLoadError(`${err.errorCode}: ${err.message}`);
      } else {
        setLoadError('Failed to load ticket detail.');
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (complaintId === null) {
      setDetail(null);
      setEtag(null);
      return;
    }
    const ctrl = new AbortController();
    void loadTicket(complaintId, ctrl.signal);
    return () => ctrl.abort();
  }, [complaintId, loadTicket]);

  const isDirty = useMemo(() => {
    if (!detail) return false;
    const origDraft = detail.draft?.draft_text ?? '';
    return (
      (editMode && editedBody !== origDraft) ||
      editedSubject.trim().length > 0 ||
      decisionReason.trim().length > 0 ||
      overrideReason.trim().length > 0 ||
      resolutionNote.trim().length > 0
    );
  }, [detail, editMode, editedBody, editedSubject, decisionReason, overrideReason, resolutionNote]);

  const requestClose = useCallback(() => {
    if (isDirty) {
      setConfirmDiscardOpen(true);
    } else {
      onClose();
    }
  }, [isDirty, onClose]);

  useEffect(() => {
    if (complaintId === null) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        requestClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [complaintId, requestClose]);

  const isSecurityHold = detail?.draft?.draft_mode === 'SECURITY_HOLD_ESCALATION';

  const bodyLint = useMemo(
    () => lintOfficerText(editedBody, { allowNewlines: true, allowInternalAlias: true }),
    [editedBody],
  );
  const subjectLint = useMemo(
    () => lintOfficerText(editedSubject, { allowNewlines: false, allowInternalAlias: false }),
    [editedSubject],
  );
  const reasonLint = useMemo(
    () => lintOfficerText(decisionReason, { allowNewlines: false, allowInternalAlias: false }),
    [decisionReason],
  );
  const overrideReasonLint = useMemo(
    () => lintOfficerText(overrideReason, { allowNewlines: false, allowInternalAlias: false }),
    [overrideReason],
  );
  const resolutionLint = useMemo(
    () => lintOfficerText(resolutionNote, { allowNewlines: true, allowInternalAlias: false }),
    [resolutionNote],
  );

  const diffLines = useMemo(() => {
    if (!detail?.draft) return [];
    return computeLineDiff(detail.draft.draft_text, editedBody);
  }, [detail, editedBody]);

  const handleActionError = (err: unknown, fallback: string) => {
    if (err instanceof ApiError) {
      if (err.status === 409) {
        setConflictBanner(
          `Conflict (409 ${err.errorCode}): This ticket was modified by another officer. Reload latest state before retrying.`,
        );
        setActionError(null);
      } else {
        setActionError(`${err.status} ${err.errorCode}: ${err.message}`);
      }
      pushToast(err.status === 409 ? 'warning' : 'error', err.errorCode, err.message);
    } else {
      setActionError(fallback);
      pushToast('error', 'Action Failed', fallback);
    }
  };

  const submitDraftDecision = async (action: 'APPROVE' | 'EDIT_AND_APPROVE' | 'REJECT') => {
    if (!detail?.draft) return;
    if (isSecurityHold && !ackSecurityHold) {
      setActionError('You must acknowledge the SECURITY_HOLD_ESCALATION warning before deciding.');
      return;
    }
    const cleanReason =
      decisionReason.trim() ||
      (action === 'APPROVE'
        ? 'Approved verified SOP reply draft.'
        : action === 'REJECT'
          ? 'Draft rejected during officer review.'
          : '');
    if (action === 'EDIT_AND_APPROVE' && cleanReason.length < 3) {
      setActionError('Please provide an edit reason (minimum 3 characters).');
      return;
    }
    if (action === 'EDIT_AND_APPROVE' && (!bodyLint.safe || !subjectLint.safe)) {
      setActionError('Resolve pre-flight security lint findings before submitting edits.');
      return;
    }
    if (!reasonLint.safe) {
      setActionError('Resolve security lint findings in decision reason.');
      return;
    }

    setSubmitting(true);
    setActionError(null);
    setConflictBanner(null);
    try {
      const res = await apiClient.submitDraftDecision(
        detail.draft.draft_id,
        {
          action,
          edited_subject: action === 'EDIT_AND_APPROVE' && editedSubject.trim() ? editedSubject.trim() : null,
          edited_body: action === 'EDIT_AND_APPROVE' ? editedBody : null,
          reason: cleanReason,
          acknowledge_security_hold: isSecurityHold ? ackSecurityHold : false,
          expected_status: detail.draft.officer_approved ? null : 'PENDING_APPROVAL',
        },
        detail.draft_etag ?? etag,
      );
      pushToast(
        'success',
        `Draft ${res.data.action}`,
        `Status: ${res.data.new_status} (auto-send: ${res.data.auto_send_attempted ? 'yes' : 'no'})`,
      );
      onTicketUpdated();
      await loadTicket(detail.complaint_id);
    } catch (err) {
      handleActionError(err, 'Failed to submit draft decision.');
    } finally {
      setSubmitting(false);
    }
  };

  const submitOverride = async () => {
    if (!detail) return;
    if (overrideReason.trim().length < 3) {
      setActionError('Override reason must be at least 3 characters.');
      return;
    }
    if (!overrideReasonLint.safe) {
      setActionError('Resolve security lint findings in override reason.');
      return;
    }
    setSubmitting(true);
    setActionError(null);
    setConflictBanner(null);
    try {
      const res = await apiClient.overrideTicket(
        detail.complaint_id,
        {
          new_department: overrideDept,
          new_priority_level: overridePrio,
          reason: overrideReason.trim(),
        },
        etag,
      );
      setEtag(res.etag ?? res.data.etag);
      pushToast(
        'success',
        'Ticket Overridden',
        `${res.data.new_department} • ${res.data.new_priority_level}`,
      );
      onTicketUpdated();
      await loadTicket(detail.complaint_id);
    } catch (err) {
      handleActionError(err, 'Failed to override ticket.');
    } finally {
      setSubmitting(false);
    }
  };

  const submitResolve = async () => {
    if (!detail) return;
    if (resolutionNote.trim().length < 3) {
      setActionError('Resolution note must be at least 3 characters.');
      return;
    }
    if (!resolutionLint.safe) {
      setActionError('Resolve security lint findings in resolution note.');
      return;
    }
    setSubmitting(true);
    setActionError(null);
    setConflictBanner(null);
    try {
      const res = await apiClient.resolveTicket(
        detail.complaint_id,
        { resolution_note: resolutionNote.trim() },
        etag,
      );
      setEtag(res.etag ?? res.data.etag);
      pushToast('success', 'Ticket Resolved', `Ticket #${res.data.complaint_id} marked ${res.data.new_ticket_status}`);
      onTicketUpdated();
      await loadTicket(detail.complaint_id);
    } catch (err) {
      handleActionError(err, 'Failed to resolve ticket.');
    } finally {
      setSubmitting(false);
    }
  };

  if (complaintId === null) return null;

  const crsData = detail ? extractCrsMap(detail) : null;

  return (
    <div className="fixed inset-0 z-40 flex justify-end bg-slate-950/50 backdrop-blur-[1px]">
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="ticket-drawer-title"
        className="flex h-full w-full max-w-3xl flex-col bg-white shadow-2xl"
      >
        <div className="flex items-start justify-between gap-3 border-b border-slate-200 bg-slate-900 px-5 py-4 text-white">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 id="ticket-drawer-title" className="text-base font-semibold">
                Ticket #{complaintId}
              </h2>
              {detail && (
                <>
                  <span className="rounded-full bg-sky-500/20 px-2 py-0.5 font-mono text-[11px] text-sky-200">
                    {detail.final_dept ?? detail.predicted_dept}
                  </span>
                  <span className="rounded-full bg-amber-500/20 px-2 py-0.5 font-mono text-[11px] text-amber-200">
                    {detail.priority_level}
                  </span>
                  <span className="rounded-full bg-slate-700 px-2 py-0.5 font-mono text-[11px] text-slate-200">
                    {detail.ticket_status}
                  </span>
                </>
              )}
            </div>
            {detail && (
              <p className="mt-1 truncate text-xs text-slate-300">{detail.masked_subject}</p>
            )}
          </div>
          <button
            type="button"
            aria-label="Close ticket drawer"
            onClick={requestClose}
            className="rounded-lg p-1.5 text-slate-300 hover:bg-slate-800 hover:text-white"
          >
            <X className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>

        <div className="border-b border-emerald-200 bg-emerald-50 px-5 py-2 text-xs font-medium text-emerald-900">
          <ShieldCheck className="mr-1.5 inline h-3.5 w-3.5" aria-hidden="true" />
          HITL Safe Mode: Zero auto-send enabled. Every reply draft requires explicit officer approval.
        </div>

        {confirmDiscardOpen && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-2 border-b border-amber-300 bg-amber-50 px-5 py-2.5 text-xs text-amber-950"
          >
            <span className="font-semibold">You have unsaved edits. Discard and close drawer?</span>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => setConfirmDiscardOpen(false)}
                className="rounded border border-amber-400 bg-white px-2.5 py-1 font-medium text-amber-900 hover:bg-amber-100"
              >
                Keep Editing
              </button>
              <button
                type="button"
                onClick={() => {
                  setConfirmDiscardOpen(false);
                  onClose();
                }}
                className="rounded bg-rose-700 px-2.5 py-1 font-medium text-white hover:bg-rose-800"
              >
                Discard &amp; Close
              </button>
            </div>
          </div>
        )}

        <div className="flex-1 space-y-5 overflow-y-auto p-5">
          {loading && <p className="text-sm text-slate-500">Loading masked ticket context…</p>}

          {loadError && (
            <div role="alert" className="rounded-lg border border-rose-300 bg-rose-50 p-3 text-sm text-rose-900">
              {loadError}
            </div>
          )}

          {conflictBanner && (
            <div
              role="alert"
              className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-400 bg-amber-50 p-3 text-sm text-amber-950"
            >
              <span>{conflictBanner}</span>
              <button
                type="button"
                onClick={() => void loadTicket(complaintId)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-amber-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-amber-800"
              >
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                Reload Latest
              </button>
            </div>
          )}

          {actionError && (
            <div role="alert" className="rounded-lg border border-rose-300 bg-rose-50 p-3 text-sm text-rose-900">
              {actionError}
            </div>
          )}

          {detail && !loading && (
            <>
              <section className="rounded-xl border border-slate-200 bg-slate-50 p-4">
                <div className="mb-1.5 flex items-center justify-between text-xs text-slate-500">
                  <span className="font-semibold uppercase tracking-wide">Masked Ticket Body</span>
                  <span className="font-mono">
                    sim={detail.max_centroid_sim.toFixed(3)} • {detail.routing_status}
                  </span>
                </div>
                <p className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
                  {detail.masked_body}
                </p>
              </section>

              {crsData && (
                <section className="grid gap-3 md:grid-cols-2">
                  <CrsScoreBarChart
                    scores={crsData.scores}
                    margin={crsData.margin}
                    entropy={crsData.entropy}
                  />
                  <PriorityScoreGauge
                    score100={detail.priority_score}
                    priorityLevel={detail.priority_level}
                    slaMinutes={crsData.slaMinutes}
                  />
                </section>
              )}

              {detail.draft && (
                <section className="space-y-3 rounded-xl border border-slate-200 p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-semibold text-slate-900">
                        SOP Reply Draft #{detail.draft.draft_id}
                      </h3>
                      <p className="font-mono text-[11px] text-slate-500">
                        mode={detail.draft.draft_mode} • sim={detail.draft.similarity_score.toFixed(3)} •{' '}
                        {detail.draft.officer_approved ? 'APPROVED' : 'PENDING_REVIEW'}
                      </p>
                    </div>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() => setEditMode((v) => !v)}
                        className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                      >
                        {editMode ? 'Cancel Edit' : 'Edit Draft'}
                      </button>
                      {editMode && (
                        <button
                          type="button"
                          onClick={() => setShowDiff((v) => !v)}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                        >
                          <GitCompare className="h-3.5 w-3.5" aria-hidden="true" />
                          {showDiff ? 'Hide Diff' : 'Diff Preview'}
                        </button>
                      )}
                    </div>
                  </div>

                  {isSecurityHold && (
                    <div className="rounded-lg border border-rose-400 bg-rose-50 p-3 text-xs text-rose-950">
                      <div className="flex items-center gap-1.5 font-semibold">
                        <AlertOctagon className="h-4 w-4 text-rose-700" aria-hidden="true" />
                        SECURITY_HOLD_ESCALATION — Mandatory Acknowledgment Gate
                      </div>
                      <p className="mt-1">
                        Automated containment flagged this ticket for potential security compromise.
                        Verify escalation posture before approving or rejecting.
                      </p>
                      <label className="mt-2 flex cursor-pointer items-center gap-2 font-medium">
                        <input
                          type="checkbox"
                          checked={ackSecurityHold}
                          onChange={(e) => setAckSecurityHold(e.target.checked)}
                          className="h-4 w-4 rounded border-rose-400 text-rose-700"
                        />
                        I acknowledge the SECURITY_HOLD_ESCALATION warning
                      </label>
                    </div>
                  )}

                  {!editMode ? (
                    <pre className="whitespace-pre-wrap rounded-lg border border-slate-200 bg-slate-50 p-3 font-sans text-sm text-slate-800">
                      {detail.draft.draft_text}
                    </pre>
                  ) : (
                    <div className="space-y-3">
                      <div>
                        <label htmlFor="draft-subject-edit" className="block text-xs font-medium text-slate-700">
                          Optional Subject Override (no CRLF / raw PII)
                        </label>
                        <input
                          id="draft-subject-edit"
                          type="text"
                          value={editedSubject}
                          onChange={(e) => setEditedSubject(e.target.value)}
                          placeholder="Leave blank to keep original subject"
                          className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
                        />
                        {!subjectLint.safe && (
                          <p role="alert" className="mt-1 text-xs font-medium text-rose-700">
                            <ShieldAlert className="mr-1 inline h-3.5 w-3.5" aria-hidden="true" />
                            {subjectLint.findings.map((f) => f.label).join(' • ')}
                          </p>
                        )}
                      </div>

                      <div>
                        <label htmlFor="draft-body-edit" className="block text-xs font-medium text-slate-700">
                          Edited Draft Body (Pre-flight PII/XSS/Template Linter Active)
                        </label>
                        <textarea
                          id="draft-body-edit"
                          rows={6}
                          value={editedBody}
                          onChange={(e) => setEditedBody(e.target.value)}
                          className="mt-1 w-full rounded-lg border border-slate-300 p-3 text-sm"
                        />
                        {!bodyLint.safe ? (
                          <ul role="alert" className="mt-1 space-y-0.5 text-xs font-medium text-rose-700">
                            {bodyLint.findings.map((f) => (
                              <li key={f.code}>
                                <ShieldAlert className="mr-1 inline h-3.5 w-3.5" aria-hidden="true" />
                                [{f.code}] {f.label}
                              </li>
                            ))}
                          </ul>
                        ) : (
                          <p className="mt-1 text-xs text-emerald-700">
                            <ShieldCheck className="mr-1 inline h-3.5 w-3.5" aria-hidden="true" />
                            Pre-flight lint passed (0 PII/XSS/CRLF/template findings).
                          </p>
                        )}
                      </div>

                      {showDiff && (
                        <div className="rounded-lg border border-slate-300 bg-slate-950 p-3 font-mono text-xs text-slate-100">
                          <div className="mb-1.5 text-[11px] uppercase tracking-wide text-slate-400">
                            Original vs Edited Diff
                          </div>
                          {diffLines.map((line, i) => (
                            <div
                              key={i}
                              className={
                                line.type === 'added'
                                  ? 'bg-emerald-900/50 text-emerald-200'
                                  : line.type === 'removed'
                                    ? 'bg-rose-900/50 text-rose-200'
                                    : 'text-slate-300'
                              }
                            >
                              {line.type === 'added' ? '+ ' : line.type === 'removed' ? '- ' : '  '}
                              {line.text}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  <div>
                    <label htmlFor="draft-reason" className="block text-xs font-medium text-slate-700">
                      Decision Reason {editMode ? '(required for Edit & Approve)' : '(optional for Approve)'}
                    </label>
                    <input
                      id="draft-reason"
                      type="text"
                      value={decisionReason}
                      onChange={(e) => setDecisionReason(e.target.value)}
                      placeholder="Audit trail rationale…"
                      className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
                    />
                    {!reasonLint.safe && (
                      <p role="alert" className="mt-1 text-xs font-medium text-rose-700">
                        {reasonLint.findings.map((f) => f.label).join(' • ')}
                      </p>
                    )}
                  </div>

                  <div className="flex flex-wrap gap-2">
                    {!editMode ? (
                      <button
                        type="button"
                        disabled={submitting || (isSecurityHold && !ackSecurityHold)}
                        onClick={() => void submitDraftDecision('APPROVE')}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-800 disabled:cursor-not-allowed disabled:opacity-50"
                      >
                        <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
                        Approve Draft
                      </button>
                    ) : (
                      <button
                        type="button"
                        disabled={
                          submitting ||
                          !bodyLint.safe ||
                          !subjectLint.safe ||
                          !reasonLint.safe ||
                          (isSecurityHold && !ackSecurityHold)
                        }
                        onClick={() => void submitDraftDecision('EDIT_AND_APPROVE')}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-sky-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-sky-800 disabled:cursor-not-allowed disabled:opacity-50"
                      >
                        <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
                        Edit &amp; Approve
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={submitting || (isSecurityHold && !ackSecurityHold)}
                      onClick={() => void submitDraftDecision('REJECT')}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-rose-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-rose-800 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      <XCircle className="h-4 w-4" aria-hidden="true" />
                      Reject Draft
                    </button>
                  </div>
                </section>
              )}

              <section className="grid gap-4 md:grid-cols-2">
                <div className="space-y-2.5 rounded-xl border border-slate-200 p-4">
                  <h3 className="text-sm font-semibold text-slate-900">Closed-Loop Override</h3>
                  <div className="grid grid-cols-2 gap-2">
                    <label className="text-xs text-slate-600">
                      Department
                      <select
                        value={overrideDept}
                        onChange={(e) => setOverrideDept(e.target.value as Department)}
                        className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
                      >
                        {DEPARTMENTS.map((d) => (
                          <option key={d} value={d}>
                            {d}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="text-xs text-slate-600">
                      Priority
                      <select
                        value={overridePrio}
                        onChange={(e) => setOverridePrio(e.target.value as PriorityLevel)}
                        className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
                      >
                        {PRIORITIES.map((p) => (
                          <option key={p} value={p}>
                            {p}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>
                  <input
                    type="text"
                    aria-label="Override reason"
                    value={overrideReason}
                    onChange={(e) => setOverrideReason(e.target.value)}
                    placeholder="Reason for override (min 3 chars)"
                    className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
                  />
                  {!overrideReasonLint.safe && (
                    <p role="alert" className="text-xs text-rose-700">
                      {overrideReasonLint.findings.map((f) => f.label).join(' • ')}
                    </p>
                  )}
                  <button
                    type="button"
                    disabled={submitting || !overrideReasonLint.safe}
                    onClick={() => void submitOverride()}
                    className="w-full rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-900 disabled:opacity-50"
                  >
                    Submit Override
                  </button>
                </div>

                <div className="space-y-2.5 rounded-xl border border-slate-200 p-4">
                  <h3 className="text-sm font-semibold text-slate-900">Resolve Ticket</h3>
                  <textarea
                    rows={3}
                    aria-label="Resolution note"
                    value={resolutionNote}
                    onChange={(e) => setResolutionNote(e.target.value)}
                    placeholder="Zero-PII resolution note…"
                    className="w-full rounded-lg border border-slate-300 p-2 text-xs"
                  />
                  {!resolutionLint.safe && (
                    <p role="alert" className="text-xs text-rose-700">
                      {resolutionLint.findings.map((f) => f.label).join(' • ')}
                    </p>
                  )}
                  <button
                    type="button"
                    disabled={submitting || !resolutionLint.safe}
                    onClick={() => void submitResolve()}
                    className="w-full rounded-lg bg-sky-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-800 disabled:opacity-50"
                  >
                    Mark Resolved
                  </button>
                </div>
              </section>

              <section className="rounded-xl border border-slate-200 p-4">
                <h3 className="mb-2.5 flex items-center gap-1.5 text-sm font-semibold text-slate-900">
                  <History className="h-4 w-4 text-slate-500" aria-hidden="true" />
                  Immutable Audit Timeline ({detail.audit_logs.length})
                </h3>
                {detail.audit_logs.length === 0 ? (
                  <p className="text-xs text-slate-500">No audit entries recorded yet.</p>
                ) : (
                  <ol className="space-y-2 border-l-2 border-slate-200 pl-3">
                    {detail.audit_logs.map((entry) => (
                      <li key={entry.log_id} className="text-xs">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-mono font-semibold text-slate-800">
                            {entry.action_type}
                          </span>
                          <span className="font-mono text-[11px] text-slate-500">
                            {entry.timestamp}
                          </span>
                        </div>
                        <p className="text-slate-700">{entry.reason}</p>
                        {(entry.old_value || entry.new_value) && (
                          <p className="font-mono text-[11px] text-slate-500">
                            {entry.old_value ?? '—'} → {entry.new_value ?? '—'}
                          </p>
                        )}
                      </li>
                    ))}
                  </ol>
                )}
              </section>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
