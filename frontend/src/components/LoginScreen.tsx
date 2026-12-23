/// <reference types="vite/client" />
import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { Lock, Server, ShieldCheck, UserCheck } from 'lucide-react';
import { ApiError, apiClient } from '../api/client';
import { useAuth } from '../context/AuthContext';
import type { ReadyStatus } from '../types/api';

const PRESETS = import.meta.env.DEV
  ? [
      {
        username: 'acc_officer',
        password: 'Nexora!Access2026',
        label: 'IT Access Officer',
        dept: 'IT_ACCESS',
      },
      {
        username: 'net_officer',
        password: 'Nexora!Network2026',
        label: 'Network Officer',
        dept: 'NETWORK',
      },
      {
        username: 'app_officer',
        password: 'Nexora!App2026',
        label: 'Application Officer',
        dept: 'APPLICATION',
      },
      {
        username: 'triage_admin',
        password: 'Nexora!Admin2026',
        label: 'Triage Command Admin',
        dept: 'ALL + GOVERNANCE',
      },
    ]
  : [];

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
        if (err.status === 423) {
          setLockoutSec(err.retryAfterSeconds ?? 60);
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
    <main className="flex min-h-screen items-center justify-center bg-slate-900 px-4 py-10">
      <div className="grid w-full max-w-4xl overflow-hidden rounded-2xl border border-slate-700 bg-white shadow-2xl md:grid-cols-5">
        <section className="flex flex-col justify-between bg-slate-950 p-8 text-slate-100 md:col-span-2">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full border border-sky-500/40 bg-sky-500/10 px-3 py-1 text-xs font-medium text-sky-300">
              <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
              Offline Zero-Trust SOC
            </div>
            <h1 className="mt-4 text-2xl font-bold tracking-tight text-white">ComplaintPulse</h1>
            <p className="mt-2 text-sm leading-relaxed text-slate-300">
              Nexora IT Operations &amp; Governance console. Strictly in-memory JWT authentication,
              hard department isolation, and human-in-the-loop SOP controls.
            </p>
          </div>

          <div className="mt-8 space-y-3 border-t border-slate-800 pt-5 text-xs">
            <div className="flex items-center gap-2">
              <Server className="h-4 w-4 text-slate-400" aria-hidden="true" />
              {ready && !readyErr ? (
                <span className="rounded-full bg-emerald-900/60 px-2.5 py-0.5 font-mono text-emerald-300">
                  {ready.status} • {ready.db_journal_mode.toUpperCase()} •{' '}
                  {ready.offline_mode_enforced ? 'OFFLINE LOCKED' : 'ONLINE'}
                </span>
              ) : (
                <span className="rounded-full bg-rose-900/60 px-2.5 py-0.5 font-mono text-rose-300">
                  BACKEND UNREACHABLE
                </span>
              )}
            </div>
            <p className="text-slate-400">
              Tokens remain strictly in React memory and are wiped immediately on logout or tab close.
            </p>
          </div>
        </section>

        <section className="p-8 md:col-span-3">
          <h2 className="text-xl font-semibold text-slate-900">Officer Sign-In</h2>
          <p className="mt-1 text-sm text-slate-600">
            Authenticate with your Nexora IT credentials to open your isolated workspace.
          </p>

          {lockoutSec > 0 && (
            <div
              role="alert"
              className="mt-4 rounded-lg border border-amber-300 bg-amber-50 px-3.5 py-2.5 text-sm text-amber-900"
            >
              <div className="flex items-center gap-2 font-semibold">
                <Lock className="h-4 w-4" aria-hidden="true" />
                Account Temporarily Locked (423)
              </div>
              <p className="mt-0.5 font-mono text-xs">Retry permitted in {lockoutSec}s</p>
            </div>
          )}

          {errorMsg && lockoutSec === 0 && (
            <div
              role="alert"
              className="mt-4 rounded-lg border border-rose-300 bg-rose-50 px-3.5 py-2.5 text-sm text-rose-900"
            >
              {errorMsg}
            </div>
          )}

          <form onSubmit={handleSubmit} className="mt-5 space-y-4">
            <div>
              <label htmlFor="login-username" className="block text-sm font-medium text-slate-700">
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
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm shadow-sm focus:border-sky-600"
                placeholder="e.g. triage_admin"
              />
            </div>

            <div>
              <label htmlFor="login-password" className="block text-sm font-medium text-slate-700">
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
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm shadow-sm focus:border-sky-600"
                placeholder="••••••••••••"
              />
            </div>

            <button
              type="submit"
              disabled={submitting || lockoutSec > 0}
              className="w-full rounded-lg bg-slate-900 px-4 py-2.5 text-sm font-semibold text-white hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {submitting ? 'Authenticating…' : 'Sign In'}
            </button>
          </form>

          {PRESETS.length > 0 && (
            <div className="mt-6 border-t border-slate-200 pt-5">
              <div className="mb-2 flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Local Dev Officer Presets
                </span>
                <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
                  Live FastAPI Auth
                </span>
              </div>
              <div className="grid gap-2 sm:grid-cols-2">
                {PRESETS.map((p) => (
                  <button
                    key={p.username}
                    type="button"
                    disabled={submitting || lockoutSec > 0}
                    onClick={() => {
                      setUsername(p.username);
                      setPassword(p.password);
                      void performLogin(p.username, p.password);
                    }}
                    className="flex items-center justify-between rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-left text-xs hover:border-sky-400 hover:bg-sky-50 disabled:opacity-50"
                  >
                    <span className="flex items-center gap-1.5 font-medium text-slate-800">
                      <UserCheck className="h-3.5 w-3.5 text-sky-700" aria-hidden="true" />
                      {p.label}
                    </span>
                    <span className="font-mono text-[10px] text-slate-500">{p.dept}</span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </section>
      </div>
    </main>
  );
}
