import { useEffect, useMemo, useState } from 'react';
import { BookOpen, Clock, Search, ShieldAlert, ShieldCheck } from 'lucide-react';
import { ApiError, apiClient } from '../api/client';
import { useAuth } from '../context/AuthContext';
import { DEPT_BADGE_CLASSES, DEPT_LABELS, DEPT_SHORT } from '../types/api';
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
          <h1 className="flex items-center gap-2 text-lg font-bold text-slate-900">
            <BookOpen className="h-5 w-5 text-sky-600" aria-hidden="true" />
            SOP Playbooks ({filtered.length})
          </h1>
          <p className="text-xs text-slate-500">
            {isAdmin
              ? 'All 24 grounded playbooks across 6 enterprise departments'
              : `Grounded runbooks scoped to ${officer?.department ? DEPT_LABELS[officer.department] ?? officer.department : 'your department'}`}
          </p>
        </div>
        <div className="relative">
          <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search SOP ID, keyword, or step…"
            className="w-72 rounded-lg border border-slate-200 bg-white py-1.5 pl-8 pr-3 text-xs shadow-sm focus:border-sky-500 focus:outline-none"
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
            <article key={sop.sop_id} className="flex flex-col space-y-3 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-xs font-bold text-slate-900">{sop.sop_id}</span>
                    <span className={`rounded-full border px-2 py-0.5 text-[10px] font-bold ${DEPT_BADGE_CLASSES[sop.department] ?? ''}`}>
                      {DEPT_SHORT[sop.department] ?? sop.department}
                    </span>
                    {sop.security_hold && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-rose-100 px-2 py-0.5 text-[10px] font-bold text-rose-800">
                        <ShieldAlert className="h-3 w-3" />
                        Security Hold
                      </span>
                    )}
                  </div>
                  <h2 className="mt-1.5 text-sm font-bold text-slate-900">{sop.title}</h2>
                </div>
                <span className="inline-flex items-center gap-1 rounded-lg bg-slate-100 px-2.5 py-1 font-mono text-[11px] font-semibold text-slate-700">
                  <Clock className="h-3 w-3" />
                  SLA {sop.sla_minutes}m
                </span>
              </div>

              <div className="space-y-1.5 rounded-xl border border-emerald-100 bg-emerald-50/50 p-3">
                <div className="flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wide text-emerald-800">
                  <ShieldCheck className="h-3.5 w-3.5" />
                  Resolution Steps &amp; Citations
                </div>
                <ol className="space-y-1 text-xs text-slate-800">
                  {sop.steps.map(([sid, txt]) => (
                    <li key={sid} className="flex items-start gap-2">
                      <span className="shrink-0 rounded border border-emerald-300 bg-white px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-900">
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
