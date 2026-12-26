/// <reference types="vite/client" />
import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { Lock, Server, ShieldCheck, UserCheck } from 'lucide-react';
import { ApiError, apiClient } from '../api/client';
import { useAuth } from '../context/AuthContext';
import type { ReadyStatus } from '../types/api';

const ADMIN_PRESET = {
  username: 'triage_admin',
  password: 'Nexora!Admin2026',
  label: 'System Admin',
  dept: 'ALL 6 DEPTS + GOVERNANCE',
};

const OFFICER_PRESETS = [
  { username: 'acc_officer', password: 'Nexora!Access2026', label: 'IT Access', dept: 'IT_ACCESS', dot: '#1E3A8A' },
  { username: 'net_officer', password: 'Nexora!Network2026', label: 'Network', dept: 'NETWORK', dot: '#475569' },
  { username: 'app_officer', password: 'Nexora!App2026', label: 'Application', dept: 'APPLICATION', dot: '#4338CA' },
  { username: 'sec_officer', password: 'Nexora!Security2026', label: 'Security', dept: 'SECURITY', dot: '#DC2626' },
  { username: 'pay_officer', password: 'Nexora!Payment2026', label: 'Payment', dept: 'PAYMENT', dot: '#059669' },
  { username: 'nonit_officer', password: 'Nexora!NonIT2026', label: 'Non-IT', dept: 'NON_IT', dot: '#6B7280' },
];

export function LoginScreen() {
  const { login } = useAuth();
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [lockoutSec, setLockoutSec] = useState(0);
  const [ready, setReady] = useState<ReadyStatus | null>(null);
  const [readyErr, setReadyErr] = useState(false);

  useEffect(() => {
    const ctrl = new AbortController();
    apiClient
      .getReady(ctrl.signal)
      .then((res) => {
        setReady(res.data);
        setReadyErr(false);
      })
      .catch(() => {
        setReadyErr(true);
      });
    return () => ctrl.abort();
  }, []);

  useEffect(() => {
    if (lockoutSec <= 0) return;
    const id = window.setInterval(() => setLockoutSec((s) => Math.max(0, s - 1)), 1000);
    return () => window.clearInterval(id);
  }, [lockoutSec]);

  const performLogin = async (u: string, p: string) => {
    setErrorMsg(null);
    setSubmitting(true);
    try {
      await login(u, p);
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.status === 423 || err.status === 429) {
          setLockoutSec(err.retryAfterSeconds ?? 300);
          setErrorMsg(err.message);
        } else {
          setErrorMsg(err.message);
        }
      } else {
        setErrorMsg('Unable to reach backend server.');
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void performLogin(username, password);
  };

  return (
    <main className="cp-login-grid flex min-h-screen items-center justify-center px-4 py-10">
      <div className="grid w-full max-w-4xl overflow-hidden rounded-xl border border-[#E5E7EB] bg-white shadow-[0_1px_2px_rgba(16,24,40,0.04),0_8px_24px_rgba(15,23,42,0.06)] md:grid-cols-5">
        <section className="flex flex-col justify-between bg-[#0F172A] p-8 text-slate-100 md:col-span-2">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/[0.06] px-3 py-1 text-xs font-medium text-slate-200">
              <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
              Real-Time Enterprise SOC
            </div>
            <h1 className="mt-4 text-2xl font-semibold tracking-[-0.015em] text-white">ComplaintPulse</h1>
            <p className="mt-2 text-sm leading-relaxed text-[#94A3B8]">
              Nexora IT Operations &amp; Governance console. Strictly in-memory JWT authentication,
              hard department isolation, and human-in-the-loop SOP controls.
            </p>
          </div>

          <div className="mt-8 space-y-3 border-t border-white/[0.08] pt-5 text-xs">
            <div className="flex items-center gap-2">
              <Server className="h-4 w-4 text-[#94A3B8]" aria-hidden="true" />
              {ready && !readyErr ? (
                <div className="flex flex-wrap gap-1.5">
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-300">
                    <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                    LIVE • REAL-TIME
                  </span>
                  <span className="rounded-full border border-white/10 bg-white/[0.06] px-2.5 py-0.5 text-[11px] font-semibold text-slate-200">
                    DB: HEALTHY
                  </span>
                  <span className="rounded-full border border-white/10 bg-white/[0.06] px-2.5 py-0.5 text-[11px] font-semibold text-slate-300">
                    4h Session • 30m Idle • RBAC Protected
                  </span>
                </div>
              ) : (
                <span className="rounded-full bg-[#FEE2E2]/15 px-2.5 py-0.5 font-mono text-rose-300">
                  BACKEND UNREACHABLE
                </span>
              )}
            </div>
            <p className="text-[#94A3B8]">
              Tokens remain strictly in React memory and are wiped immediately on logout or tab close.
            </p>
          </div>
        </section>

        <section className="p-8 md:col-span-3">
          <h2 className="text-xl font-semibold tracking-[-0.015em] text-[#111827]">Officer Sign-In</h2>
          <p className="mt-1 text-sm text-[#6B7280]">
            Authenticate with your Nexora IT credentials to open your isolated workspace.
          </p>

          {lockoutSec > 0 && (
            <div
              role="alert"
              className="mt-4 rounded-lg border border-[#FDE68A] bg-[#FFFBEB] px-3.5 py-2.5 text-sm text-[#92400E]"
            >
              <div className="flex items-center gap-2 font-semibold">
                <Lock className="h-4 w-4" aria-hidden="true" />
                Account Temporarily Locked (423)
              </div>
              <p className="mt-0.5 font-mono text-xs tabular-nums">Retry permitted in {lockoutSec}s</p>
            </div>
          )}

          {errorMsg && lockoutSec === 0 && (
            <div
              role="alert"
              className="mt-4 rounded-lg border border-[#FECACA] bg-[#FEE2E2] px-3.5 py-2.5 text-sm text-[#B91C1C]"
            >
              {errorMsg}
            </div>
          )}

          <form onSubmit={handleSubmit} className="mt-6 space-y-4">
            <div>
              <label htmlFor="login-username" className="block text-xs font-semibold uppercase tracking-[0.04em] text-[#6B7280]">
                Username
              </label>
              <input
                id="login-username"
                name="username"
                type="text"
                autoComplete="username"
                required
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                className="mt-1.5 w-full rounded-lg border border-[#E5E7EB] bg-white px-3 py-2 text-sm text-[#111827] placeholder:text-[#9CA3AF] transition-colors focus-visible:border-[#1E3A8A] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#1E3A8A]/25"
                placeholder="e.g. triage_admin"
              />
            </div>

            <div>
              <label htmlFor="login-password" className="block text-xs font-semibold uppercase tracking-[0.04em] text-[#6B7280]">
                Password
              </label>
              <input
                id="login-password"
                name="password"
                type="password"
                autoComplete="current-password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="mt-1.5 w-full rounded-lg border border-[#E5E7EB] bg-white px-3 py-2 text-sm text-[#111827] placeholder:text-[#9CA3AF] transition-colors focus-visible:border-[#1E3A8A] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#1E3A8A]/25"
                placeholder="••••••••••••"
              />
            </div>

            <button
              type="submit"
              disabled={submitting || lockoutSec > 0}
              className="w-full rounded-lg bg-[#1E3A8A] px-4 py-2.5 text-sm font-semibold text-white transition-all duration-200 hover:bg-[#1E40AF] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {submitting ? 'Authenticating…' : 'Sign In'}
            </button>
          </form>

          <div className="mt-6 space-y-2.5 border-t border-[#E5E7EB] pt-5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#6B7280]">
                Quick Demo Access (7 Roles)
              </span>
              <span className="rounded-md border border-[#E5E7EB] bg-[#F9FAFB] px-2 py-0.5 text-[11px] font-medium text-[#6B7280]">
                Live FastAPI Auth
              </span>
            </div>
            <button
              type="button"
              disabled={submitting || lockoutSec > 0}
              onClick={() => {
                setUsername(ADMIN_PRESET.username);
                setPassword(ADMIN_PRESET.password);
                void performLogin(ADMIN_PRESET.username, ADMIN_PRESET.password);
              }}
              className="flex w-full items-center justify-between rounded-lg border border-[#1E3A8A] bg-[#1E3A8A] px-3.5 py-2.5 text-left text-xs font-semibold text-white transition-all duration-200 hover:bg-[#1E40AF] disabled:opacity-50"
            >
              <span className="flex items-center gap-2">
                <ShieldCheck className="h-4 w-4 text-blue-200" aria-hidden="true" />
                {ADMIN_PRESET.label}
              </span>
              <span className="font-mono text-[10px] text-blue-100">{ADMIN_PRESET.dept}</span>
            </button>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
              {OFFICER_PRESETS.map((p) => (
                <button
                  key={p.username}
                  type="button"
                  disabled={submitting || lockoutSec > 0}
                  onClick={() => {
                    setUsername(p.username);
                    setPassword(p.password);
                    void performLogin(p.username, p.password);
                  }}
                  className="flex flex-col rounded-lg border border-[#E5E7EB] bg-white px-3 py-2 text-left text-xs text-[#111827] transition-all duration-200 hover:border-[#D1D5DB] hover:bg-[#F9FAFB] disabled:opacity-50"
                >
                  <span className="flex items-center gap-1.5 font-semibold">
                    <span className="h-1.5 w-1.5 shrink-0 rounded-full" style={{ backgroundColor: p.dot }} aria-hidden="true" />
                    <UserCheck className="h-3.5 w-3.5 shrink-0 text-[#6B7280]" aria-hidden="true" />
                    {p.label}
                  </span>
                  <span className="mt-0.5 font-mono text-[9px] text-[#6B7280]">{p.dept}</span>
                </button>
              ))}
            </div>
          </div>
        </section>
      </div>
    </main>
  );
}
