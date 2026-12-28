import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertOctagon,
  Check,
  CheckCircle2,
  ClipboardCopy,
  GitCompare,
  History,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  X,
  XCircle,
} from 'lucide-react';
import { ApiError, apiClient } from '../api/client';
import { useAuth } from '../context/AuthContext';
import { useToast } from './ToastProvider';
import { CrsScoreBarChart, PriorityScoreGauge } from './SvgCharts';
import { computeLineDiff, lintOfficerText } from '../utils/securityLint';
import {
  DEPT_BADGE_CLASSES,
  DEPT_DOT_COLORS,
  DEPT_LABELS,
  DEPT_SHORT,
  ENTERPRISE_DEPARTMENTS,
  PRIORITY_BADGE_CLASSES,
} from '../types/api';
import type {
  Department,
  PriorityLevel,
  TicketDetail,
  TicketSplitGroupContext,
  TokenNormalization,
  XaiConformalPayload,
} from '../types/api';
import { formatIstTimestamp } from '../utils/time';

interface TicketDetailDrawerProps {
  complaintId: number | null;
  onClose: () => void;
  onTicketUpdated: () => void;
}

const DEPARTMENTS: Department[] = ENTERPRISE_DEPARTMENTS;
const PRIORITIES: PriorityLevel[] = ['P1', 'P2', 'P3', 'P4'];

function fmtNum(v: unknown, digits = 3, fallback = '—'): string {
  return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : fallback;
}

function extractCrsMap(detail: TicketDetail): {
  scores: Record<string, number>;
  margin: number | null;
  entropy: number | null;
  slaMinutes: number | null;
} {
  const bd = detail.priority_breakdown ?? {};
  const rawCrs = (detail.v2_intelligence?.crs_scores ?? bd.crs_scores) as Record<string, unknown> | undefined;
  const scores: Record<string, number> = {
    IT_ACCESS: 0,
    NETWORK: 0,
    APPLICATION: 0,
    SECURITY: 0,
    PAYMENT: 0,
    NON_IT: 0,
  };
  if (rawCrs && typeof rawCrs === 'object') {
    for (const d of DEPARTMENTS) {
      const v = Number(rawCrs[d]);
      if (Number.isFinite(v)) scores[d] = v;
    }
  } else {
    const safeSim =
      typeof detail.max_centroid_sim === 'number' && Number.isFinite(detail.max_centroid_sim)
        ? detail.max_centroid_sim
        : 0.25;
    scores[detail.final_dept ?? detail.predicted_dept] = Math.max(0.25, Math.min(1, safeSim));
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
  const { isAdmin } = useAuth();
  const { pushToast } = useToast();
  const [detail, setDetail] = useState<TicketDetail | null>(null);
  const [senderInfo, setSenderInfo] = useState<{
    masked: string;
    original: string | null;
    attachmentName: string | null;
    attachmentNotes: string | null;
    deliveryStatus: string | null;
    escalatedBy: string | null;
    escalationNote: string | null;
    suggestedDepartment: string | null;
    routingMode: string | null;
    quarantineCategory: string;
    quarantineReason: string;
    inDomainProb: number;
    maxSubclusterSim: number | null;
    oodSignals: Record<string, unknown>;
    normalizations: TokenNormalization[];
    normalizationLatencyMs: number;
  } | null>(null);
  const [splitGroup, setSplitGroup] = useState<TicketSplitGroupContext | null>(null);
  const [xaiConformal, setXaiConformal] = useState<XaiConformalPayload | null>(null);
  const [showAllNorms, setShowAllNorms] = useState(false);
  const [revealBusy, setRevealBusy] = useState(false);
  const [escalateDept, setEscalateDept] = useState<Department>('APPLICATION');
  const [escalateReason, setEscalateReason] = useState('');
  const [deliveryPill, setDeliveryPill] = useState<string | null>(null);
  const [deleteConfirmOpen, setDeleteConfirmOpen] = useState(false);
  const [etag, setEtag] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [conflictBanner, setConflictBanner] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const [editMode, setEditMode] = useState(false);
  const [replyTab, setReplyTab] = useState<'edit' | 'preview'>('preview');
  const [copiedBrief, setCopiedBrief] = useState(false);
  const [sendStage, setSendStage] = useState<'idle' | 'sending' | 'delivered'>('idle');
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
  const mountedRef = useRef(true);
  const activeReqIdRef = useRef(0);
  const activeFetchCtrlRef = useRef<AbortController | null>(null);
  const loadedComplaintIdRef = useRef<number | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      activeFetchCtrlRef.current?.abort();
      activeFetchCtrlRef.current = null;
    };
  }, []);

  const loadTicket = useCallback(async (id: number, externalSignal?: AbortSignal) => {
    const reqId = ++activeReqIdRef.current;
    activeFetchCtrlRef.current?.abort();
    const ctrl = new AbortController();
    activeFetchCtrlRef.current = ctrl;
    const onExternalAbort = () => ctrl.abort();
    if (externalSignal) {
      if (externalSignal.aborted) {
        ctrl.abort();
      } else {
        externalSignal.addEventListener('abort', onExternalAbort, { once: true });
      }
    }
    const isStale = () => !mountedRef.current || reqId !== activeReqIdRef.current || ctrl.signal.aborted;

    const switchedTicket = loadedComplaintIdRef.current !== id;
    loadedComplaintIdRef.current = id;
    if (switchedTicket) {
      setDetail(null);
      setSenderInfo(null);
      setSplitGroup(null);
      setXaiConformal(null);
      setDeliveryPill(null);
      setEtag(null);
    }

    setLoading(true);
    setLoadError(null);
    setConflictBanner(null);
    setActionError(null);
    try {
      const res = await apiClient.getTicketDetail(id, ctrl.signal);
      if (isStale()) return;
      const t = res.data;
      setDetail(t);
      setEtag(res.etag);
      try {
        const meta = await apiClient.getEnterpriseTicketMeta(id, false, ctrl.signal);
        if (isStale()) return;
        setSenderInfo({
          masked: meta.data?.sender_masked ?? 'Masked',
          original: null,
          attachmentName: meta.data?.attachment_name ?? null,
          attachmentNotes: meta.data?.attachment_notes ?? null,
          deliveryStatus: meta.data?.delivery_status ?? null,
          escalatedBy: meta.data?.escalated_by ?? null,
          escalationNote: meta.data?.escalation_note ?? null,
          suggestedDepartment: meta.data?.suggested_department ?? null,
          routingMode: meta.data?.routing_mode ?? null,
          quarantineCategory: meta.data?.quarantine_category ?? '',
          quarantineReason: meta.data?.quarantine_reason ?? '',
          inDomainProb: typeof meta.data?.in_domain_prob === 'number' ? meta.data.in_domain_prob : 1,
          maxSubclusterSim:
            typeof meta.data?.ood_signals?.max_subcluster_sim === 'number'
              ? meta.data.ood_signals.max_subcluster_sim
              : null,
          oodSignals: meta.data?.ood_signals ?? {},
          normalizations: Array.isArray(meta.data?.normalizations)
            ? meta.data.normalizations
            : Array.isArray(meta.data?.ood_signals?.normalizations)
              ? (meta.data.ood_signals.normalizations as TokenNormalization[])
              : [],
          normalizationLatencyMs:
            typeof meta.data?.normalization_latency_ms === 'number'
              ? meta.data.normalization_latency_ms
              : typeof meta.data?.ood_signals?.normalization_latency_ms === 'number'
                ? Number(meta.data.ood_signals.normalization_latency_ms)
                : 0,
        });
        setShowAllNorms(false);
        setSplitGroup(meta.data?.split_group ?? t?.split_group ?? null);
        setXaiConformal(meta.data?.xai_conformal ?? t?.xai_conformal ?? null);
        setDeliveryPill(meta.data?.delivery_status ?? null);
        const curDept = meta.data?.department ?? t?.final_dept ?? t?.predicted_dept;
        const altDept = DEPARTMENTS.find((d) => d !== curDept) ?? 'APPLICATION';
        setEscalateDept(altDept);
      } catch (metaErr) {
        if ((metaErr instanceof DOMException && metaErr.name === 'AbortError') || isStale()) return;
        setSenderInfo(null);
        setSplitGroup(t?.split_group ?? null);
        setXaiConformal(t?.xai_conformal ?? null);
      }
      if (isStale()) return;
      setEscalateReason('');
      setDeleteConfirmOpen(false);
      setEditedBody(t?.draft?.draft_text ?? '');
      setEditedSubject('');
      setDecisionReason('');
      setAckSecurityHold(false);
      setEditMode(false);
      setReplyTab('preview');
      setCopiedBrief(false);
      setSendStage('idle');
      setShowDiff(false);
      setOverrideDept((t?.final_dept ?? t?.predicted_dept ?? 'IT_ACCESS') as Department);
      setOverridePrio((t?.priority_level ?? 'P3') as PriorityLevel);
      setOverrideReason('');
      setResolutionNote('');
      setConfirmDiscardOpen(false);
    } catch (err) {
      if ((err instanceof DOMException && err.name === 'AbortError') || isStale()) return;
      if (err instanceof ApiError) {
        setLoadError(`${err.errorCode}: ${err.message}`);
      } else {
        setLoadError('Failed to load ticket detail.');
      }
    } finally {
      if (externalSignal) {
        externalSignal.removeEventListener('abort', onExternalAbort);
      }
      if (mountedRef.current && reqId === activeReqIdRef.current) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    if (complaintId === null) {
      activeReqIdRef.current += 1;
      activeFetchCtrlRef.current?.abort();
      activeFetchCtrlRef.current = null;
      loadedComplaintIdRef.current = null;
      setDetail(null);
      setSenderInfo(null);
      setSplitGroup(null);
      setXaiConformal(null);
      setDeliveryPill(null);
      setEtag(null);
      setLoading(false);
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

  const isSecurityHold =
    detail?.draft?.draft_mode === 'SECURITY_HOLD_ESCALATION' ||
    detail?.v2_intelligence?.sop_decision === 'SECURITY_HOLD_ESCALATION' ||
    Boolean(detail?.draft?.draft_text?.includes('SECURITY_HOLD_ESCALATION'));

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

  const handleRevealSender = async () => {
    if (!detail || !isAdmin) return;
    setRevealBusy(true);
    setActionError(null);
    try {
      const res = await apiClient.revealTicketSender(detail.complaint_id, 'Admin triage verification');
      setSenderInfo((prev) =>
        prev
          ? { ...prev, original: res.data.sender_raw, masked: res.data.sender_masked }
          : {
              masked: res.data.sender_masked,
              original: res.data.sender_raw,
              attachmentName: null,
              attachmentNotes: null,
              deliveryStatus: null,
              escalatedBy: null,
              escalationNote: null,
              suggestedDepartment: null,
              routingMode: null,
              quarantineCategory: '',
              quarantineReason: '',
              inDomainProb: 1,
              maxSubclusterSim: null,
              oodSignals: {},
              normalizations: [],
              normalizationLatencyMs: 0,
            },
      );
      pushToast('success', 'Sender Unmasked (Audited)', 'Logged PII_UNMASKED event in audit trail.');
    } catch (err) {
      handleActionError(err, 'Failed to reveal original sender.');
    } finally {
      setRevealBusy(false);
    }
  };

  const handleApproveAndSend = async () => {
    if (!detail) return;
    const textToSend = (editMode ? editedBody : detail.draft?.draft_text ?? '').trim();
    if (textToSend.length < 10) {
      setActionError('Reply body must be at least 10 characters.');
      return;
    }
    if (isSecurityHold && !ackSecurityHold) {
      setActionError('You must acknowledge the SECURITY_HOLD_ESCALATION warning before sending.');
      return;
    }
    setSubmitting(true);
    setSendStage('sending');
    setActionError(null);
    try {
      const res = await apiClient.approveAndSendReply(detail.complaint_id, textToSend, ackSecurityHold);
      setDeliveryPill(res.data.delivery_status);
      setSendStage('delivered');
      pushToast(
        res.data.delivery_status === 'DELIVERED_TO_NEXORAMAIL' ? 'success' : 'warning',
        res.data.delivery_status === 'DELIVERED_TO_NEXORAMAIL' ? 'Delivered to NexoraMail' : 'Queued in DLQ',
        `${res.data.ticket_id} • ${res.data.delivery_status}`,
      );
      onTicketUpdated();
      await loadTicket(detail.complaint_id);
    } catch (err) {
      setSendStage('idle');
      handleActionError(err, 'Failed to approve & send reply.');
    } finally {
      setSubmitting(false);
    }
  };

  const submitEscalate = async () => {
    if (!detail) return;
    if (escalateReason.trim().length < 5) {
      setActionError('Escalation reason must be at least 5 characters.');
      return;
    }
    setSubmitting(true);
    setActionError(null);
    try {
      const res = await apiClient.escalateEnterpriseTicket(
        detail.complaint_id,
        escalateDept,
        escalateReason.trim(),
      );
      pushToast('success', 'Ticket Escalated', `Suggested ${res.data.suggested_department}`);
      setEscalateReason('');
      onTicketUpdated();
      await loadTicket(detail.complaint_id);
    } catch (err) {
      handleActionError(err, 'Failed to escalate ticket.');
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
      await apiClient.overrideEnterpriseTicket(detail.complaint_id, {
        new_department: overrideDept,
        new_priority_level: overridePrio,
        reason: overrideReason.trim(),
      });
      pushToast(
        'success',
        'Department Reassigned',
        `${DEPT_LABELS[overrideDept] ?? overrideDept} • ${overridePrio}`,
      );
      onTicketUpdated();
      await loadTicket(detail.complaint_id);
    } catch (err) {
      handleActionError(err, 'Failed to override ticket.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleDeleteTicket = async () => {
    if (!detail) return;
    setSubmitting(true);
    try {
      await apiClient.deleteEnterpriseTicket(detail.complaint_id);
      pushToast('success', 'Ticket Deleted', `#CP-${String(detail.complaint_id).padStart(3, '0')} removed`);
      setDeleteConfirmOpen(false);
      onTicketUpdated();
      onClose();
    } catch (err) {
      handleActionError(err, 'Failed to delete ticket.');
    } finally {
      setSubmitting(false);
    }
  };

  const submitResolve = async () => {
    if (!detail) return;
    if (resolutionNote.trim().length < 5) {
      setActionError('Resolution note must be at least 5 characters.');
      return;
    }
    if (isSecurityHold && !ackSecurityHold) {
      setActionError('You must acknowledge the SECURITY_HOLD_ESCALATION warning before resolving.');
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
      const res = await apiClient.resolveEnterpriseTicket(
        detail.complaint_id,
        resolutionNote.trim(),
        ackSecurityHold,
      );
      setDeliveryPill(res.data.delivery_status);
      pushToast(
        'success',
        'Ticket Resolved',
        `${res.data.ticket_id} marked RESOLVED (${res.data.delivery_status})`,
      );
      onTicketUpdated();
      await loadTicket(detail.complaint_id);
    } catch (err) {
      handleActionError(err, 'Failed to resolve ticket.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleCopyBrief = async () => {
    if (!detail) return;
    const dept = detail.final_dept ?? detail.predicted_dept;
    const senderText = senderInfo ? (isAdmin && senderInfo.original ? senderInfo.original : senderInfo.masked) : 'Masked';
    const brief = [
      `Ticket: #CP-${String(detail.complaint_id).padStart(3, '0')}`,
      `Department: ${DEPT_LABELS[dept] ?? dept}`,
      `Priority: ${detail.priority_level} | Status: ${detail.ticket_status}`,
      `Sender: ${senderText}`,
      `Subject: ${detail.masked_subject}`,
      `SOP Ref: ${detail.v2_intelligence?.sop_id ?? 'N/A'}`,
      `Summary: ${(detail.masked_body ?? '').slice(0, 220)}`,
    ].join('\n');
    try {
      await navigator.clipboard.writeText(brief);
    } catch {
      // Fallback ignored in headless jsdom
    }
    setCopiedBrief(true);
    pushToast('success', 'Case Brief Copied', 'RBAC-safe summary copied to clipboard.');
    window.setTimeout(() => setCopiedBrief(false), 2000);
  };

  if (complaintId === null) return null;

  const crsData = detail ? extractCrsMap(detail) : null;

  return (
    <div className="anim-backdrop-in fixed inset-0 z-40 flex justify-end bg-slate-900/25 backdrop-blur-[3px]">
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="ticket-drawer-title"
        className="anim-drawer-in cp-drawer-shadow z-50 flex h-full w-full max-w-3xl flex-col border-l border-[#E5E7EB] bg-white"
      >
        <div className="flex items-start justify-between gap-3 border-b border-[#E5E7EB] bg-[#0F172A] px-6 py-4 text-white">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 id="ticket-drawer-title" className="text-base font-semibold tracking-[-0.015em]">
                Ticket #{complaintId}
              </h2>
              {detail && (
                <>
                  <span className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${DEPT_BADGE_CLASSES[detail.final_dept ?? detail.predicted_dept] ?? 'border-[#E5E7EB] bg-[#F9FAFB] text-[#111827]'}`}>
                    <span
                      className="h-1.5 w-1.5 shrink-0 rounded-full"
                      style={{ backgroundColor: DEPT_DOT_COLORS[detail.final_dept ?? detail.predicted_dept] ?? '#6B7280' }}
                      aria-hidden="true"
                    />
                    {DEPT_LABELS[detail.final_dept ?? detail.predicted_dept] ?? (detail.final_dept ?? detail.predicted_dept)}
                  </span>
                  <span className={`whitespace-nowrap rounded-md border px-2 py-0.5 text-[11px] font-semibold ${PRIORITY_BADGE_CLASSES[detail.priority_level] ?? 'border-[#E5E7EB] bg-[#F3F4F6] text-[#4B5563]'}`}>
                    {detail.priority_level}
                  </span>
                  <span className="whitespace-nowrap rounded-full border border-white/15 bg-white/10 px-2.5 py-0.5 text-[11px] font-semibold text-slate-200">
                    {detail.ticket_status}
                  </span>
                  {xaiConformal && (() => {
                    if (xaiConformal.mode === 'SECURITY_HOLD_REDACTED') {
                      return (
                        <span
                          data-testid="header-mondrian-pill"
                          className="whitespace-nowrap rounded-full border border-rose-400/40 bg-rose-500/20 px-2.5 py-0.5 text-[10px] font-semibold text-rose-100"
                        >
                          Mondrian 95%: Security Redacted
                        </span>
                      );
                    }
                    if (xaiConformal.mode === 'CUSTOM_DEPT_CENTROID_ONLY') {
                      return (
                        <span
                          data-testid="header-mondrian-pill"
                          className="whitespace-nowrap rounded-full border border-sky-400/40 bg-sky-500/20 px-2.5 py-0.5 text-[10px] font-semibold text-sky-100"
                        >
                          Custom Dept Centroid
                        </span>
                      );
                    }
                    const pset = Array.isArray(xaiConformal.conformal?.prediction_set)
                      ? xaiConformal.conformal.prediction_set
                      : [];
                    if (!xaiConformal.conformal) return null;
                    const isCert = xaiConformal.conformal.tier === 'SINGLETON_CERTIFIED_95';
                    return (
                      <span
                        data-testid="header-mondrian-pill"
                        className={`whitespace-nowrap rounded-full border px-2.5 py-0.5 text-[10px] font-semibold tabular-nums ${
                          isCert
                            ? 'border-emerald-400/40 bg-emerald-500/20 text-emerald-100'
                            : 'border-amber-400/40 bg-amber-500/20 text-amber-100'
                        }`}
                      >
                        {isCert
                          ? `Mondrian 95%: [${pset.join(', ')}] · Certified`
                          : `Mondrian 95%: Borderline [${pset.length || pset.join(', ')}]`}
                      </span>
                    );
                  })()}
                </>
              )}
            </div>
            {detail && (
              <p className="mt-1.5 min-w-0 break-words [overflow-wrap:anywhere] text-xs text-[#CBD5E1]">{detail.masked_subject}</p>
            )}
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            {detail && (
              <button
                type="button"
                onClick={() => void handleCopyBrief()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/[0.08] px-3 py-1.5 text-[11px] font-semibold text-slate-100 transition-colors hover:bg-white/[0.14]"
              >
                {copiedBrief ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <ClipboardCopy className="h-3.5 w-3.5" />}
                {copiedBrief ? 'Copied ✓' : 'Copy Case Brief'}
              </button>
            )}
            <button
              type="button"
              aria-label="Close ticket drawer"
              onClick={requestClose}
              className="rounded-lg p-1.5 text-[#94A3B8] transition-colors hover:bg-white/[0.08] hover:text-white"
            >
              <X className="h-5 w-5" aria-hidden="true" />
            </button>
          </div>
        </div>

        <div className="border-b border-[#E5E7EB] bg-[#F9FAFB] px-6 py-2 text-xs font-medium text-[#374151]">
          <ShieldCheck className="mr-1.5 inline h-3.5 w-3.5 text-[#059669]" aria-hidden="true" />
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

        <div className="flex-1 min-w-0 space-y-6 overflow-y-auto overflow-x-hidden p-6">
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
              {/* Executive 5-Stage Pipeline Gate Telemetry Strip */}
              {senderInfo && (() => {
                const sig = senderInfo.oodSignals ?? {};
                const s1 = String(sig.stage1_security ?? (isSecurityHold ? 'HOLD' : 'CLEAR'));
                const s2 = String(sig.stage2_hygiene ?? 'CLEAN');
                const zone = String(sig.zone ?? (senderInfo.routingMode === 'OOD_QUARANTINED' ? 'ZONE_3_QUARANTINED' : 'ZONE_1_IN_DOMAIN'));
                const norms = senderInfo.normalizations;
                const normLatencyMs = senderInfo.normalizationLatencyMs;
                const visibleNorms = showAllNorms ? norms : norms.slice(0, 6);
                const hiddenNormCount = Math.max(0, norms.length - 6);
                const winClause = typeof sig.winning_clause === 'string' && sig.winning_clause ? sig.winning_clause : null;
                const memMatch = Boolean(sig.feedback_memory_match);
                const memSim = typeof sig.feedback_memory_sim === 'number' ? sig.feedback_memory_sim : null;
                const effPct = Math.round(((typeof sig.effective_in_domain_prob === 'number' ? sig.effective_in_domain_prob : senderInfo.inDomainProb) ?? 1) * 100);
                return (
                  <section className="min-w-0 space-y-2.5 rounded-xl border border-[#E5E7EB] bg-white p-4">
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-semibold">
                      <span className={`rounded-full border px-2.5 py-0.5 ${s1 === 'HOLD' ? 'border-[#FECACA] bg-[#FEE2E2] text-[#B91C1C]' : 'border-[#E5E7EB] bg-[#F9FAFB] text-[#374151]'}`}>
                        S1 Security: {s1 === 'HOLD' ? 'Hold' : 'Clear'}
                      </span>
                      <span className={`rounded-full border px-2.5 py-0.5 ${s2 === 'GIBBERISH' ? 'border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]' : 'border-[#E5E7EB] bg-[#F9FAFB] text-[#374151]'}`}>
                        S2 Hygiene: {s2 === 'GIBBERISH' ? 'Gibberish' : 'Clean'}
                      </span>
                      <span className={`rounded-full border px-2.5 py-0.5 ${zone === 'ZONE_3_QUARANTINED' ? 'border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]' : zone === 'ZONE_2_GRAY_REVIEW' ? 'border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]' : 'border-[#BFDBFE] bg-[#EFF6FF] text-[#1E3A8A]'}`}>
                        S3 OOD: {zone === 'ZONE_3_QUARANTINED' ? `Zone 3 Quarantined (${effPct}%)` : zone === 'ZONE_2_GRAY_REVIEW' ? `Zone 2 Gray Review (${effPct}%)` : `Zone 1 In-Domain (${effPct}%)`}
                      </span>
                      <span className={`rounded-full border px-2.5 py-0.5 ${zone === 'ZONE_3_QUARANTINED' ? 'border-[#E5E7EB] bg-[#F3F4F6] text-[#4B5563]' : 'border-[#BFDBFE] bg-[#EFF6FF] text-[#1E3A8A]'}`}>
                        S4 Routing: {zone === 'ZONE_3_QUARANTINED' ? 'Held' : 'CRS Routed'}
                      </span>
                    </div>
                    {norms.length > 0 && (
                      <div className="space-y-1.5 border-t border-[#E5E7EB] pt-2.5" data-testid="normalized-tokens-panel">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[11px] font-semibold uppercase tracking-wider text-[#6B7280]">
                            NORMALIZED TOKENS
                          </span>
                          <span className="rounded border border-[#E5E7EB] bg-[#F9FAFB] px-1.5 py-0.5 font-mono text-[11px] text-[#6B7280] tabular-nums">
                            {normLatencyMs.toFixed(1)} ms
                          </span>
                        </div>
                        <div className="flex flex-wrap items-center gap-1.5">
                          {visibleNorms.map((c, idx) => (
                            <span
                              key={`norm-${idx}`}
                              className="inline-flex items-center gap-1.5 rounded-[6px] border border-[#E5E7EB] bg-[#F9FAFB] px-2 py-[3px] text-[12px]"
                            >
                              <span className="text-[#6B7280] line-through">{c.raw}</span>
                              <span className="text-[#9CA3AF]" aria-hidden="true">→</span>
                              <span className="font-semibold text-[#111827]">{c.fixed}</span>
                              <span className="rounded bg-[#EFF6FF] px-1.5 py-0.5 font-mono text-[10px] font-medium text-[#1E3A8A]">
                                {c.layer}
                              </span>
                            </span>
                          ))}
                          {hiddenNormCount > 0 && (
                            <button
                              type="button"
                              onClick={() => setShowAllNorms((v) => !v)}
                              className="rounded-[6px] border border-[#E5E7EB] bg-white px-2 py-[3px] text-[11px] font-medium text-[#1E3A8A] hover:bg-[#F9FAFB]"
                            >
                              {showAllNorms ? 'Show less' : `+${hiddenNormCount} more`}
                            </button>
                          )}
                        </div>
                      </div>
                    )}
                    {(winClause || memMatch) && (
                      <div className="flex flex-wrap gap-1.5 text-[10px]">
                        {winClause && (
                          <span className="max-w-full break-words [overflow-wrap:anywhere] rounded border border-[#E5E7EB] bg-[#F9FAFB] px-2 py-0.5 text-[#374151]">
                            Matched Clause: &ldquo;{winClause}&rdquo;
                          </span>
                        )}
                        {memMatch && (
                          <span className="rounded border border-[#A7F3D0] bg-[#ECFDF5] px-2 py-0.5 font-semibold text-[#065F46]">
                            Learned from Admin Feedback{memSim !== null ? ` (sim: ${memSim.toFixed(2)})` : ''}
                          </span>
                        )}
                      </div>
                    )}
                    {zone === 'ZONE_2_GRAY_REVIEW' && (
                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-950">
                        <span><strong>Gray-Zone Review:</strong> Borderline support intent ({effPct}%). Verify routed department or reassign.</span>
                        {isAdmin && (
                          <button
                            type="button"
                            disabled={submitting}
                            onClick={() => {
                              setSubmitting(true);
                              void apiClient
                                .overrideEnterpriseTicket(detail.complaint_id, {
                                  new_department: detail.final_dept ?? detail.predicted_dept,
                                  new_priority_level: detail.priority_level,
                                  reason: 'Confirmed gray-zone routing by Admin',
                                })
                                .then(() => {
                                  pushToast('success', 'Routing Confirmed', 'Department confirmed.');
                                  onTicketUpdated();
                                  void loadTicket(detail.complaint_id);
                                })
                                .catch((err) => handleActionError(err, 'Could not confirm routing.'))
                                .finally(() => setSubmitting(false));
                            }}
                            className="rounded-md bg-amber-700 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-amber-800 disabled:opacity-50"
                          >
                            Confirm Routing
                          </button>
                        )}
                      </div>
                    )}
                  </section>
                );
              })()}
              {(String(detail.final_dept ?? detail.predicted_dept) === 'UNASSIGNED' ||
                senderInfo?.routingMode === 'OOD_QUARANTINED') && (
                <section className="min-w-0 space-y-3 rounded-xl border-2 border-amber-400 bg-amber-50 p-4 text-amber-950">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 font-bold text-sm">
                      <AlertOctagon className="h-4 w-4 text-amber-700 shrink-0" aria-hidden="true" />
                      <span>Quarantined — Out-of-Domain / Unreadable Input</span>
                    </div>
                    <span className="rounded-full border border-amber-400 bg-amber-100 px-2.5 py-0.5 font-mono text-[11px] font-bold text-amber-900">
                      {senderInfo?.quarantineCategory || 'OUT_OF_DOMAIN'}
                    </span>
                  </div>
                  <p className="min-w-0 break-words [overflow-wrap:anywhere] text-xs leading-relaxed">
                    {senderInfo?.quarantineReason ||
                      'Blocked from auto-routing: message did not match any enterprise support department.'}
                  </p>
                  <div className="flex flex-wrap gap-3 font-mono text-[11px] text-amber-900">
                    <span>In-Domain Prob: <strong>{((senderInfo?.inDomainProb ?? 0) * 100).toFixed(1)}%</strong></span>
                    {senderInfo?.maxSubclusterSim !== null && senderInfo?.maxSubclusterSim !== undefined && (
                      <span>Nearest Sub-Cluster Sim: <strong>{senderInfo.maxSubclusterSim.toFixed(3)}</strong></span>
                    )}
                    <span>Auto-Cluster: <strong>Skipped</strong></span>
                    <span>Spike Check: <strong>Skipped</strong></span>
                  </div>
                  {isAdmin && (
                    <div className="flex flex-wrap items-center gap-2 pt-1">
                      <select
                        aria-label="Assign quarantined ticket department"
                        value={overrideDept}
                        onChange={(e) => setOverrideDept(e.target.value as Department)}
                        className="rounded-lg border border-amber-400 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-900"
                      >
                        {DEPARTMENTS.map((d) => (
                          <option key={d} value={d}>
                            {DEPT_LABELS[d] ?? d}
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        disabled={submitting}
                        onClick={() => {
                          setSubmitting(true);
                          setActionError(null);
                          void apiClient
                            .overrideEnterpriseTicket(detail.complaint_id, {
                              new_department: overrideDept,
                              new_priority_level: overridePrio,
                              reason: overrideReason.trim() || `Promoted from OOD quarantine to ${overrideDept}`,
                            })
                            .then((res) => {
                              pushToast('success', 'Assigned to Department', `Moved to ${DEPT_LABELS[overrideDept] ?? overrideDept} (SOP: ${res.data.sop_id ?? 'assigned'})`);
                              onTicketUpdated();
                              void loadTicket(detail.complaint_id);
                            })
                            .catch((err) => handleActionError(err, 'Failed to promote ticket.'))
                            .finally(() => setSubmitting(false));
                        }}
                        className="rounded-lg bg-[#1E3A8A] px-3.5 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#1E40AF] disabled:opacity-50"
                      >
                        Assign to Department
                      </button>
                      <button
                        type="button"
                        disabled={submitting}
                        onClick={() => setDeleteConfirmOpen(true)}
                        className="inline-flex items-center gap-1 rounded-lg border border-rose-300 bg-white px-3 py-1.5 text-xs font-semibold text-rose-700 hover:bg-rose-50 disabled:opacity-50"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        Dismiss / Delete Junk
                      </button>
                    </div>
                  )}
                </section>
              )}
              <section className="min-w-0 rounded-xl border border-slate-200 bg-slate-50 p-4">
                {senderInfo?.escalatedBy && senderInfo.suggestedDepartment && (
                  <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-950">
                    <span>
                      <strong>Escalated by {senderInfo.escalatedBy}:</strong> Suggested{' '}
                      <strong>{DEPT_LABELS[senderInfo.suggestedDepartment] ?? senderInfo.suggestedDepartment}</strong> —{' '}
                      {senderInfo.escalationNote}
                    </span>
                    {isAdmin && (
                      <button
                        type="button"
                        disabled={submitting}
                        onClick={() => {
                          setOverrideDept(senderInfo.suggestedDepartment as Department);
                          setOverrideReason(`Accepted officer escalation to ${senderInfo.suggestedDepartment}`);
                          void apiClient
                            .overrideEnterpriseTicket(detail.complaint_id, {
                              new_department: senderInfo.suggestedDepartment,
                              reason: `Accepted officer escalation from ${senderInfo.escalatedBy}`,
                            })
                            .then(() => {
                              pushToast('success', 'Reassignment Accepted', `Moved to ${senderInfo.suggestedDepartment}`);
                              onTicketUpdated();
                              void loadTicket(detail.complaint_id);
                            })
                            .catch((err) => handleActionError(err, 'Could not accept reassignment.'));
                        }}
                        className="rounded-md bg-amber-700 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-amber-800 disabled:opacity-50"
                      >
                        Accept Reassignment
                      </button>
                    )}
                  </div>
                )}

                <div className="mb-2.5 grid gap-2 border-b border-slate-200 pb-2.5 text-xs sm:grid-cols-3">
                  <div>
                    <span className="block text-[10px] font-bold uppercase text-slate-400">From (Sender)</span>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="font-medium text-slate-800">
                        {senderInfo ? (isAdmin && senderInfo.original ? senderInfo.original : senderInfo.masked) : '—'}
                      </span>
                      {isAdmin && senderInfo && !senderInfo.original && (
                        <button
                          type="button"
                          disabled={revealBusy}
                          onClick={() => void handleRevealSender()}
                          className="rounded-md border border-[#E5E7EB] bg-white px-2 py-0.5 text-[10px] font-semibold text-[#1E3A8A] transition-colors hover:border-[#1E3A8A]/40 hover:bg-[#EFF6FF] disabled:opacity-50"
                        >
                          {revealBusy ? 'Revealing…' : 'Reveal Original Sender'}
                        </button>
                      )}
                    </div>
                  </div>
                  <div>
                    <span className="block text-[10px] font-bold uppercase text-slate-400">To (Routed Portal)</span>
                    <span className="font-medium text-slate-800">
                      {DEPT_LABELS[detail.final_dept ?? detail.predicted_dept] ?? (detail.final_dept ?? detail.predicted_dept)}
                    </span>
                  </div>
                  <div>
                    <span className="block text-[10px] font-bold uppercase text-slate-400">Received</span>
                    <span className="font-medium tabular-nums text-slate-800">
                      {formatIstTimestamp(detail.created_at)}
                    </span>
                  </div>
                </div>

                {(senderInfo?.attachmentName || senderInfo?.attachmentNotes) && (
                  <div className="mb-2.5 rounded-lg border border-[#E5E7EB] bg-white px-3 py-2 text-xs text-[#111827]">
                    <span className="font-semibold">Attachment Reference:</span>{' '}
                    <span className="font-mono text-[#1E3A8A]">{senderInfo.attachmentName ?? 'Unnamed attachment'}</span>
                    {senderInfo.attachmentNotes && (
                      <p className="mt-0.5 text-[11px] text-[#6B7280]">{senderInfo.attachmentNotes}</p>
                    )}
                  </div>
                )}

                {deliveryPill && deliveryPill !== 'NOT_SENT' && (
                  <div className="mb-2">
                    <span
                      className={`inline-flex rounded-full px-2.5 py-0.5 text-[10px] font-bold ${
                        deliveryPill === 'DELIVERED_TO_NEXORAMAIL'
                          ? 'bg-emerald-100 text-emerald-800'
                          : 'bg-amber-100 text-amber-800'
                      }`}
                    >
                      {deliveryPill === 'DELIVERED_TO_NEXORAMAIL' ? 'Delivered to NexoraMail' : 'Queued in DLQ'}
                    </span>
                  </div>
                )}

                {splitGroup && splitGroup.clause_total >= 2 && (
                  <div
                    data-testid="split-group-card"
                    className="mb-3 rounded-lg border border-[#BFDBFE] bg-[#EFF6FF]/60 px-3 py-2.5 text-xs text-[#111827]"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="inline-flex items-center rounded-md border border-[#1E3A8A]/20 bg-white px-2 py-0.5 font-semibold text-[#1E3A8A]">
                          Split Sub-Ticket ({splitGroup.clause_index} of {splitGroup.clause_total})
                        </span>
                        {isAdmin && (
                          <span
                            data-testid="split-group-rollup"
                            className="inline-flex items-center rounded-md border border-[#E5E7EB] bg-white px-2 py-0.5 font-mono text-[10px] font-semibold tabular-nums text-[#374151]"
                          >
                            {splitGroup.derived_status} ({splitGroup.resolved_count}/{splitGroup.clause_total})
                          </span>
                        )}
                      </div>
                      {isAdmin && splitGroup.telemetry && (
                        <span
                          data-testid="split-group-telemetry"
                          className="rounded border border-[#E5E7EB] bg-white px-2 py-0.5 font-mono text-[10px] tabular-nums text-[#475569]"
                        >
                          D_JS={fmtNum(splitGroup.telemetry.d_js, 3)} • ΔH={fmtNum(splitGroup.telemetry.delta_h, 3)}
                        </span>
                      )}
                    </div>
                    {Array.isArray(splitGroup.linked_siblings) && splitGroup.linked_siblings.length > 0 && (
                      <div className="mt-2 flex flex-wrap items-center gap-1.5">
                        {splitGroup.linked_siblings.map((sib) => (
                          <span
                            key={sib.ticket_id}
                            data-testid={`split-sibling-${sib.ticket_id}`}
                            className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[10px] font-medium tabular-nums ${
                              sib.is_self
                                ? 'border-[#1E3A8A]/40 bg-white text-[#1E3A8A]'
                                : 'border-[#E5E7EB] bg-[#F9FAFB] text-[#4B5563]'
                            }`}
                          >
                            <span className="font-mono font-semibold">{sib.ticket_id}</span>
                            <span>•</span>
                            <span>{DEPT_SHORT[sib.department] ?? sib.department}</span>
                            <span>•</span>
                            <span className="uppercase">{sib.status}</span>
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {xaiConformal && (
                  <section
                    data-testid="xai-conformal-card"
                    className="mb-3 rounded-lg border border-[#E5E7EB] bg-[#F9FAFB] px-3.5 py-2.5 text-xs text-[#111827]"
                  >
                    {xaiConformal.mode === 'SECURITY_HOLD_REDACTED' ? (
                      <div className="flex items-center gap-2 font-medium text-[#991B1B]" data-testid="xai-security-redacted">
                        <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
                        <span>Security-Hold Redacted ({xaiConformal.threat_category ?? 'SECURITY_POLICY_HOLD'}) — Internal rule signals withheld.</span>
                      </div>
                    ) : xaiConformal.mode === 'CUSTOM_DEPT_CENTROID_ONLY' ? (
                      <div className="flex items-center gap-2 font-medium text-[#1E3A8A]" data-testid="xai-custom-dept-note">
                        <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
                        <span>Custom Department Centroid Routing — Full 6-department Shapley/Mondrian calibration applies to canonical departments only.</span>
                      </div>
                    ) : (
                      <div className="space-y-2">
                        {xaiConformal.conformal && (
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span
                              data-testid="mondrian-guarantee-pill"
                              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold tabular-nums ${
                                xaiConformal.conformal.tier === 'SINGLETON_CERTIFIED_95'
                                  ? 'border-[#A7F3D0] bg-[#ECFDF5] text-[#065F46]'
                                  : 'border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]'
                              }`}
                            >
                              {xaiConformal.conformal.tier === 'SINGLETON_CERTIFIED_95'
                                ? `Certified Auto-Safe [${(Array.isArray(xaiConformal.conformal.prediction_set) ? xaiConformal.conformal.prediction_set : []).join(', ')}]`
                                : `Borderline Review [${(Array.isArray(xaiConformal.conformal.prediction_set) ? xaiConformal.conformal.prediction_set : []).join(', ')}]`}
                            </span>
                            <span className="font-mono text-[10px] tabular-nums text-[#6B7280]">
                              {xaiConformal.conformal.method ?? 'MONDRIAN'} • 95% Guarantee
                            </span>
                          </div>
                        )}
                        {Array.isArray(xaiConformal.shapley?.top_supporting_spans) && xaiConformal.shapley.top_supporting_spans.length > 0 && (
                          <div>
                            <div className="mb-1 text-[10px] font-semibold uppercase tracking-[0.06em] text-[#6B7280]">
                              Why Routed Here — Full CRS (P / S / R)
                            </div>
                            <div className="flex flex-wrap gap-1.5" data-testid="shapley-evidence-strip">
                              {xaiConformal.shapley.top_supporting_spans.map((sp, spIdx) => (
                                <span
                                  key={`${sp?.span ?? 'span'}-${spIdx}`}
                                  className="inline-flex items-center gap-1 rounded border border-[#E5E7EB] bg-white px-2 py-0.5 font-mono text-[10px] tabular-nums text-[#111827]"
                                >
                                  <span className="font-semibold text-[#1E3A8A]">{sp?.span ?? ''}</span>
                                  <span className="text-[#059669]">+{fmtNum(sp?.phi_crs, 3, '0.000')}</span>
                                  <span className="rounded bg-[#F1F5F9] px-1 text-[9px] font-bold text-[#475569]">
                                    {sp?.dominant_signal ?? 'CRS'}
                                  </span>
                                </span>
                              ))}
                            </div>
                          </div>
                        )}
                        {typeof xaiConformal.counterfactual?.summary === 'string' && xaiConformal.counterfactual.summary && (
                          <div
                            data-testid="counterfactual-callout"
                            className="rounded border border-[#E5E7EB] bg-white px-2.5 py-1.5 text-[11px] text-[#374151]"
                          >
                            {xaiConformal.counterfactual.summary}
                          </div>
                        )}
                      </div>
                    )}
                  </section>
                )}

                <div className="mb-1.5 flex items-center justify-between text-xs text-slate-500">
                  <span className="font-semibold uppercase tracking-wide">Masked Ticket Body</span>
                  <span className="font-mono">
                    sim={fmtNum(detail.max_centroid_sim, 3)} • {detail.routing_status ?? 'UNKNOWN'}
                  </span>
                </div>
                <p className="min-w-0 whitespace-pre-wrap break-words [overflow-wrap:anywhere] text-sm leading-relaxed text-slate-800">
                  {detail.masked_body ?? ''}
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

              {detail.v2_intelligence && (
                <section
                  data-testid="v2-intelligence-panel"
                  className="space-y-3 rounded-xl border border-[#E5E7EB] bg-[#F9FAFB] p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="text-sm font-semibold text-[#111827]">
                      v5.1 NLP Explainability &amp; Grounded SOP-RAG
                    </h3>
                    <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                      <span className="rounded-full bg-[#0F172A] px-2.5 py-0.5 text-slate-100">
                        {detail.v2_intelligence.gate_decision ?? 'ROUTED'} (p={fmtNum(detail.v2_intelligence.p_it, 2)})
                      </span>
                      {typeof detail.v2_intelligence.ood_score === 'number' && Number.isFinite(detail.v2_intelligence.ood_score) && (
                        <span className="rounded-full border border-[#E5E7EB] bg-white px-2.5 py-0.5 text-[#374151]">
                          OOD={detail.v2_intelligence.ood_score.toFixed(2)}
                        </span>
                      )}
                      {detail.v2_intelligence.novelty_flag && (
                        <span className="rounded-full border border-[#FDE68A] bg-[#FFFBEB] px-2.5 py-0.5 font-semibold text-[#92400E]">
                          EMERGING_CANDIDATE
                        </span>
                      )}
                    </div>
                  </div>

                  <div className="grid gap-3 md:grid-cols-2">
                    <div className="rounded-lg border border-[#E5E7EB] bg-white p-3.5">
                      <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-[0.06em] text-[#6B7280]">
                        <span>Active Semantic Clustering</span>
                        {detail.v2_intelligence.active_weights && (
                          <span className="font-mono normal-case text-[#374151]">
                            α={fmtNum(detail.v2_intelligence.active_weights.alpha, 2)} / β=
                            {fmtNum(detail.v2_intelligence.active_weights.beta, 2)} / γ=
                            {fmtNum(detail.v2_intelligence.active_weights.gamma, 2)}
                          </span>
                        )}
                      </div>
                      <p className="mt-1 font-mono text-xs text-[#111827]">
                        {detail.v2_intelligence.matched_subcluster_id ?? 'UNASSIGNED'}
                        {typeof detail.v2_intelligence.nearest_centroid_cos === 'number' && Number.isFinite(detail.v2_intelligence.nearest_centroid_cos)
                          ? ` • cos=${detail.v2_intelligence.nearest_centroid_cos.toFixed(3)}`
                          : ''}
                      </p>
                      {Array.isArray(detail.v2_intelligence.matched_subcluster_keywords) && detail.v2_intelligence.matched_subcluster_keywords.length > 0 && (
                        <div className="mt-2 flex flex-wrap gap-1">
                          {detail.v2_intelligence.matched_subcluster_keywords.map((kw, i) => (
                            <span
                              key={`${kw}-${i}`}
                              className="rounded border border-[#E5E7EB] bg-[#F9FAFB] px-1.5 py-0.5 font-mono text-[10px] text-[#374151]"
                            >
                              {kw}
                            </span>
                          ))}
                        </div>
                      )}
                      {detail.v2_intelligence.p_scores &&
                        detail.v2_intelligence.s_scores &&
                        detail.v2_intelligence.r_scores && (
                          <svg
                            viewBox="0 0 240 132"
                            role="img"
                            aria-label="P, S, and R component scores per department"
                            className="mt-2.5 h-32 w-full"
                          >
                            {DEPARTMENTS.map((d, idx) => {
                              const y = idx * 21 + 4;
                              const pv = Math.max(0, Math.min(1, detail.v2_intelligence?.p_scores?.[d] ?? 0));
                              const sv = Math.max(0, Math.min(1, detail.v2_intelligence?.s_scores?.[d] ?? 0));
                              const rv = Math.max(0, Math.min(1, detail.v2_intelligence?.r_scores?.[d] ?? 0));
                              return (
                                <g key={d}>
                                  <text x="0" y={y + 9} fontSize="8" fill="#334155" fontFamily="monospace">
                                    {d.slice(0, 4)}
                                  </text>
                                  <rect x="34" y={y} width={pv * 180} height="4" rx="1" fill="#0284c7" />
                                  <rect x="34" y={y + 5} width={sv * 180} height="4" rx="1" fill="#0f766e" />
                                  <rect x="34" y={y + 10} width={rv * 180} height="4" rx="1" fill="#d97706" />
                                </g>
                              );
                            })}
                          </svg>
                        )}
                    </div>

                    <div className="rounded-lg border border-slate-200 bg-white p-3">
                      <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                        <span>ITIL Dual-Axis Priority</span>
                        {detail.v2_intelligence.hard_floor_applied && (
                          <span className="rounded bg-rose-600 px-1.5 py-0.5 text-[10px] font-semibold normal-case text-white">
                            Hard Floor Applied
                          </span>
                        )}
                      </div>
                      <div className="mt-2 grid grid-cols-2 gap-2 text-xs">
                        <div className="rounded border border-slate-100 bg-slate-50 p-2">
                          <div className="text-[10px] uppercase text-slate-500">Impact</div>
                          <div className="font-mono text-sm font-semibold text-slate-900">
                            {detail.v2_intelligence.itil_impact?.toFixed(2) ?? '—'} / 3.00
                          </div>
                        </div>
                        <div className="rounded border border-slate-100 bg-slate-50 p-2">
                          <div className="text-[10px] uppercase text-slate-500">Urgency</div>
                          <div className="font-mono text-sm font-semibold text-slate-900">
                            {detail.v2_intelligence.itil_urgency?.toFixed(2) ?? '—'} / 3.00
                          </div>
                        </div>
                      </div>
                      {typeof detail.v2_intelligence.sla_target_minutes === 'number' && Number.isFinite(detail.v2_intelligence.sla_target_minutes) && (
                        <p className="mt-2 font-mono text-[11px] text-slate-600">
                          SLA Target: {detail.v2_intelligence.sla_target_minutes} min
                        </p>
                      )}
                    </div>
                  </div>

                  <div className="rounded-lg border border-[#E5E7EB] bg-[#F9FAFB] p-3.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2 font-mono text-xs font-semibold text-[#111827]">
                        <span>Internal Officer Runbook (Grounded SOP-RAG)</span>
                        <span className="rounded-full border border-[#E5E7EB] bg-white px-2 py-0.5 font-sans text-[10px] font-semibold text-[#6B7280]">
                          Internal Only • Hidden from Employee
                        </span>
                      </div>
                      {detail.v2_intelligence.sop_grounding_verified && (
                        <span className="inline-flex items-center gap-1 rounded-full border border-[#A7F3D0] bg-[#ECFDF5] px-2.5 py-0.5 text-[10px] font-semibold text-[#065F46]">
                          <ShieldCheck className="h-3 w-3" aria-hidden="true" />
                          {detail.v2_intelligence.sop_id ? `${detail.v2_intelligence.sop_id} • ` : ''}100% Citation Grounded
                        </span>
                      )}
                    </div>
                    {Array.isArray(detail.v2_intelligence.sop_citations) && detail.v2_intelligence.sop_citations.length > 0 && (
                      <div className="mt-2 flex flex-wrap gap-1.5">
                        {detail.v2_intelligence.sop_citations.map((cit, i) => (
                          <span
                            key={`${cit}-${i}`}
                            className="rounded border border-[#E5E7EB] bg-white px-1.5 py-0.5 font-mono text-[10px] text-[#374151]"
                          >
                            [CIT: {cit}]
                          </span>
                        ))}
                      </div>
                    )}
                    {((Array.isArray(detail.v2_intelligence.sop_preconditions) && detail.v2_intelligence.sop_preconditions.length > 0) ||
                      (Array.isArray(detail.v2_intelligence.sop_verification_steps) && detail.v2_intelligence.sop_verification_steps.length > 0) ||
                      (Array.isArray(detail.v2_intelligence.sop_rollback_steps) && detail.v2_intelligence.sop_rollback_steps.length > 0)) && (
                      <details className="mt-2 text-xs text-slate-700" open>
                        <summary className="cursor-pointer font-semibold text-slate-800">
                          Preconditions, Verification &amp; Rollback
                        </summary>
                        <div className="mt-1.5 grid gap-2 md:grid-cols-3">
                          <div>
                            <div className="text-[10px] font-semibold uppercase text-slate-500">
                              Preconditions
                            </div>
                            <ul className="mt-0.5 list-disc space-y-0.5 pl-4 text-[11px]">
                              {(Array.isArray(detail.v2_intelligence.sop_preconditions) ? detail.v2_intelligence.sop_preconditions : []).map((item, i) => (
                                <li key={`pre-${i}`}>{item}</li>
                              ))}
                            </ul>
                          </div>
                          <div>
                            <div className="text-[10px] font-semibold uppercase text-slate-500">
                              Verification
                            </div>
                            <ul className="mt-0.5 list-disc space-y-0.5 pl-4 text-[11px]">
                              {(Array.isArray(detail.v2_intelligence.sop_verification_steps) ? detail.v2_intelligence.sop_verification_steps : []).map((item, i) => (
                                <li key={`ver-${i}`}>{item}</li>
                              ))}
                            </ul>
                          </div>
                          <div>
                            <div className="text-[10px] font-semibold uppercase text-slate-500">
                              Rollback
                            </div>
                            <ul className="mt-0.5 list-disc space-y-0.5 pl-4 text-[11px]">
                              {(Array.isArray(detail.v2_intelligence.sop_rollback_steps) ? detail.v2_intelligence.sop_rollback_steps : []).map((item, i) => (
                                <li key={`rb-${i}`}>{item}</li>
                              ))}
                            </ul>
                          </div>
                        </div>
                      </details>
                    )}
                  </div>
                </section>
              )}

              {detail.draft && (
                <section className="space-y-4 rounded-xl border border-[#E5E7EB] bg-white p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-semibold text-[#111827]">
                        SOP Reply Draft #{detail.draft.draft_id}
                      </h3>
                      <p className="font-mono text-[11px] text-[#6B7280]">
                        mode={detail.draft.draft_mode ?? 'SOP'} • sim={fmtNum(detail.draft.similarity_score, 3)} •{' '}
                        {detail.draft.officer_approved ? 'APPROVED' : 'PENDING_REVIEW'}
                      </p>
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      <div className="inline-flex rounded-lg border border-[#E5E7EB] bg-[#F9FAFB] p-0.5 text-[11px] font-semibold">
                        <button
                          type="button"
                          onClick={() => { setEditMode(false); setReplyTab('preview'); }}
                          className={`rounded-md px-2.5 py-1 transition-colors ${!editMode && replyTab === 'preview' ? 'bg-[#1E3A8A] text-white' : 'text-[#6B7280] hover:text-[#111827]'}`}
                        >
                          Employee Preview
                        </button>
                        <button
                          type="button"
                          onClick={() => { setEditMode(true); setReplyTab('edit'); }}
                          className={`rounded-md px-2.5 py-1 transition-colors ${editMode ? 'bg-[#1E3A8A] text-white' : 'text-[#6B7280] hover:text-[#111827]'}`}
                        >
                          Edit Draft
                        </button>
                      </div>
                      {editMode && (
                        <button
                          type="button"
                          onClick={() => setShowDiff((v) => !v)}
                          className="inline-flex items-center gap-1 rounded-lg border border-[#E5E7EB] bg-white px-2.5 py-1 text-xs font-medium text-[#374151] transition-colors hover:bg-[#F9FAFB]"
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
                    <div className="min-w-0 rounded-xl border border-[#E5E7EB] bg-[#F9FAFB] p-4">
                      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[10px] font-semibold uppercase tracking-[0.06em] text-[#6B7280]">
                        <span className="flex flex-wrap items-center gap-2">
                          <span>Employee Reply Preview (Sent to NexoraMail)</span>
                          <span className="font-normal normal-case tracking-normal text-[#94A3B8]">
                            • Personalizes employee name on send
                          </span>
                        </span>
                        <span className="rounded border border-[#A7F3D0] bg-[#ECFDF5] px-2 py-0.5 text-[#065F46]">Zero Internal Jargon</span>
                      </div>
                      <pre className="min-w-0 whitespace-pre-wrap break-words [overflow-wrap:anywhere] font-sans text-sm leading-relaxed text-slate-800">
                        {(editedBody || detail.draft.draft_text).replace(/\[\s*CIT\s*:[^\]]*\]\s*/gi, '').replace(/\[\s*SECURITY_HOLD_ESCALATION\s*\]\s*/gi, '')}
                      </pre>
                    </div>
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
                    <button
                      type="button"
                      disabled={submitting || (isSecurityHold && !ackSecurityHold)}
                      onClick={() => void handleApproveAndSend()}
                      className={`inline-flex items-center gap-1.5 rounded-lg px-4 py-2 text-xs font-semibold text-white transition-all duration-200 disabled:cursor-not-allowed disabled:opacity-50 ${
                        sendStage === 'delivered' ? 'bg-[#059669]' : 'bg-[#1E3A8A] hover:bg-[#1E40AF]'
                      }`}
                    >
                      {sendStage === 'sending' ? (
                        <RefreshCw className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                      ) : (
                        <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
                      )}
                      {sendStage === 'sending'
                        ? 'Delivering via HMAC Bridge…'
                        : sendStage === 'delivered'
                          ? 'Delivered to Employee Inbox ✓'
                          : 'Approve & Send Reply'}
                    </button>
                    {editMode && (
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
                        className="inline-flex items-center gap-1.5 rounded-lg border border-[#E5E7EB] bg-white px-3.5 py-2 text-xs font-semibold text-[#111827] transition-all duration-200 hover:border-[#D1D5DB] hover:bg-[#F9FAFB] disabled:cursor-not-allowed disabled:opacity-50"
                      >
                        <CheckCircle2 className="h-4 w-4 text-[#1E3A8A]" aria-hidden="true" />
                        Save Draft Only
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={submitting || (isSecurityHold && !ackSecurityHold)}
                      onClick={() => void submitDraftDecision('REJECT')}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-[#FECACA] bg-[#FEE2E2] px-3.5 py-2 text-xs font-semibold text-[#B91C1C] transition-all duration-200 hover:bg-[#FECACA]/70 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      <XCircle className="h-4 w-4" aria-hidden="true" />
                      Reject Draft
                    </button>
                  </div>
                </section>
              )}

              <section className="grid gap-4 md:grid-cols-2">
                {isAdmin ? (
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
                      Reassign Department
                    </button>
                    <button
                      type="button"
                      disabled={submitting}
                      onClick={() => setDeleteConfirmOpen(true)}
                      className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-rose-300 bg-rose-50 px-3 py-1.5 text-xs font-semibold text-rose-700 hover:bg-rose-100 disabled:opacity-50"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      Delete Ticket
                    </button>
                  </div>
                ) : (
                  <div className="space-y-2.5 rounded-xl border border-amber-200 bg-amber-50/40 p-4">
                    <h3 className="text-sm font-semibold text-slate-900">Escalate / Request Re-route</h3>
                    <label className="block text-xs text-slate-600">
                      Suggested Department
                      <select
                        value={escalateDept}
                        onChange={(e) => setEscalateDept(e.target.value as Department)}
                        className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
                      >
                        {DEPARTMENTS.filter((d) => d !== (detail.final_dept ?? detail.predicted_dept)).map((d) => (
                          <option key={d} value={d}>
                            {DEPT_LABELS[d] ?? d}
                          </option>
                        ))}
                      </select>
                    </label>
                    <textarea
                      rows={2}
                      value={escalateReason}
                      onChange={(e) => setEscalateReason(e.target.value)}
                      placeholder="Explain why another department should own this ticket (min 5 chars)…"
                      className="w-full rounded-lg border border-slate-300 p-2 text-xs"
                    />
                    <button
                      type="button"
                      disabled={submitting || escalateReason.trim().length < 5}
                      onClick={() => void submitEscalate()}
                      className="w-full rounded-lg bg-amber-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-amber-800 disabled:opacity-50"
                    >
                      Escalate / Request Re-route
                    </button>
                  </div>
                )}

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
                    className="w-full rounded-lg bg-[#1E3A8A] px-3 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#1E40AF] disabled:opacity-50"
                  >
                    Mark Resolved
                  </button>
                </div>
              </section>

              <section className="rounded-xl border border-slate-200 p-4">
                <h3 className="mb-2.5 flex items-center gap-1.5 text-sm font-semibold text-slate-900">
                  <History className="h-4 w-4 text-slate-500" aria-hidden="true" />
                  Immutable Audit Timeline ({(Array.isArray(detail.audit_logs) ? detail.audit_logs : []).length})
                </h3>
                {(!Array.isArray(detail.audit_logs) || detail.audit_logs.length === 0) ? (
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

      {deleteConfirmOpen && detail && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4">
          <div role="dialog" aria-modal="true" className="w-full max-w-sm space-y-4 rounded-2xl bg-white p-5 shadow-2xl">
            <h3 className="text-sm font-bold text-rose-700">Delete Ticket #{detail.complaint_id}?</h3>
            <p className="text-xs text-slate-600">
              This removes the ticket from the Master Queue and updates cluster/spike totals while recording a permanent audit event.
            </p>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setDeleteConfirmOpen(false)}
                className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={() => void handleDeleteTicket()}
                className="rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
              >
                Confirm Delete
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
