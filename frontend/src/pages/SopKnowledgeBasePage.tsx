import { useEffect, useMemo, useState } from 'react';
import { BookOpen, Clock, Search, ShieldAlert, ShieldCheck } from 'lucide-react';
import { ApiError, apiClient } from '../api/client';
import { useAuth } from '../context/AuthContext';
import { DEPT_BADGE_CLASSES, DEPT_DOT_COLORS, DEPT_LABELS, DEPT_SHORT } from '../types/api';
import type { SopPlaybook } from '../types/api';

export function SopKnowledgeBasePage() {
  const { officer, isAdmin } = useAuth();
  const [sops, setSops] = useState<SopPlaybook[]>([]);
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoading(true);
    apiClient
      .listSops(isAdmin ? 'ALL' : officer?.department ?? undefined, ctrl.signal)
      .then((res) => {
        setSops(res.data.sops);
        setErrorMsg(null);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        if (err instanceof ApiError) setErrorMsg(`${err.errorCode}: ${err.message}`);
        else setErrorMsg('Failed to load SOP playbooks.');
      })
      .finally(() => setLoading(false));
    return () => ctrl.abort();
  }, [isAdmin, officer?.department]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return sops;
    return sops.filter(
      (s) =>
        s.sop_id.toLowerCase().includes(q) ||
        s.title.toLowerCase().includes(q) ||
        s.keywords.some((k) => k.toLowerCase().includes(q)) ||
        s.steps.some(([, txt]) => txt.toLowerCase().includes(q)),
    );
  }, [sops, query]);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 text-lg font-semibold tracking-[-0.015em] text-[#111827]">
            <BookOpen className="h-5 w-5 text-[#1E3A8A]" aria-hidden="true" />
            SOP Playbooks ({filtered.length})
          </h1>
          <p className="text-xs text-[#6B7280]">
            {isAdmin
              ? 'All 24 grounded playbooks across 6 enterprise departments'
              : `Grounded runbooks scoped to ${officer?.department ? DEPT_LABELS[officer.department] ?? officer.department : 'your department'}`}
          </p>
        </div>
        <div className="relative">
          <Search className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-[#9CA3AF]" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search SOP ID, keyword, or step…"
            className="w-72 rounded-lg border border-[#E5E7EB] bg-white py-2 pl-8 pr-3 text-xs text-[#111827] placeholder:text-[#9CA3AF] focus-visible:border-[#1E3A8A] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#1E3A8A]/25"
          />
        </div>
      </div>

      {errorMsg && (
        <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs font-medium text-rose-800">
          {errorMsg}
        </div>
      )}

      {loading ? (
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-xs text-slate-500">
          Loading grounded SOP playbooks…
        </div>
      ) : filtered.length === 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-xs text-slate-500">
          No SOP playbooks match your search query.
        </div>
      ) : (
        <div className="grid gap-4 lg:grid-cols-2">
          {filtered.map((sop) => (
            <article key={sop.sop_id} className="cp-card flex flex-col space-y-3 p-6">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-xs font-semibold text-[#111827]">{sop.sop_id}</span>
                    <span className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${DEPT_BADGE_CLASSES[sop.department] ?? ''}`}>
                      <span
                        className="h-1.5 w-1.5 shrink-0 rounded-full"
                        style={{ backgroundColor: DEPT_DOT_COLORS[sop.department] ?? '#6B7280' }}
                        aria-hidden="true"
                      />
                      {DEPT_SHORT[sop.department] ?? sop.department}
                    </span>
                    {sop.security_hold && (
                      <span className="inline-flex items-center gap-1 rounded-full border border-[#FECACA] bg-[#FEE2E2] px-2 py-0.5 text-[10px] font-semibold text-[#B91C1C]">
                        <ShieldAlert className="h-3 w-3" />
                        Security Hold
                      </span>
                    )}
                  </div>
                  <h2 className="mt-1.5 text-sm font-semibold text-[#111827]">{sop.title}</h2>
                </div>
                <span className="inline-flex items-center gap-1 rounded-lg border border-[#E5E7EB] bg-[#F9FAFB] px-2.5 py-1 font-mono text-[11px] font-semibold tabular-nums text-[#374151]">
                  <Clock className="h-3 w-3 text-[#6B7280]" />
                  SLA {sop.sla_minutes}m
                </span>
              </div>

              <div className="space-y-1.5 rounded-xl border border-[#E5E7EB] bg-[#F9FAFB] p-3.5">
                <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-[0.06em] text-[#065F46]">
                  <ShieldCheck className="h-3.5 w-3.5 text-[#059669]" />
                  Resolution Steps &amp; Citations
                </div>
                <ol className="space-y-1.5 text-xs text-[#374151]">
                  {sop.steps.map(([sid, txt]) => (
                    <li key={sid} className="flex items-start gap-2">
                      <span className="shrink-0 rounded border border-[#E5E7EB] bg-white px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#1E3A8A]">
                        [CIT: {sop.sop_id}#{sid}]
                      </span>
                      <span>{txt}</span>
                    </li>
                  ))}
                </ol>
              </div>

              <div className="grid gap-3 text-[11px] sm:grid-cols-3">
                <div className="rounded-lg bg-slate-50 p-2.5">
                  <div className="font-bold uppercase text-slate-500">Preconditions</div>
                  <ul className="mt-1 list-disc space-y-0.5 pl-3.5 text-slate-700">
                    {sop.preconditions.map((p, i) => <li key={i}>{p}</li>)}
                  </ul>
                </div>
                <div className="rounded-lg bg-slate-50 p-2.5">
                  <div className="font-bold uppercase text-slate-500">Verification</div>
                  <ul className="mt-1 list-disc space-y-0.5 pl-3.5 text-slate-700">
                    {sop.verification.map((v, i) => <li key={i}>{v}</li>)}
                  </ul>
                </div>
                <div className="rounded-lg bg-slate-50 p-2.5">
                  <div className="font-bold uppercase text-slate-500">Rollback</div>
                  <ul className="mt-1 list-disc space-y-0.5 pl-3.5 text-slate-700">
                    {sop.rollback.map((r, i) => <li key={i}>{r}</li>)}
                  </ul>
                </div>
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
