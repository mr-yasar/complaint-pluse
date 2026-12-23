import type { ReactNode } from 'react';
import {
  Activity,
  Flame,
  Inbox,
  LogOut,
  RefreshCw,
  Shield,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import type { ReadyStatus } from '../types/api';

export type NavTab = 'queue' | 'spikes' | 'governance' | 'replay';

interface AppShellProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  ready: ReadyStatus | null;
  onRefresh: () => void;
  children: ReactNode;
}

function formatCountdown(totalSec: number): string {
  const m = Math.floor(totalSec / 60);
  const s = totalSec % 60;
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

export function AppShell({ activeTab, onSelectTab, ready, onRefresh, children }: AppShellProps) {
  const { officer, isAdmin, remainingSeconds, logout } = useAuth();

  const navItems: Array<{ id: NavTab; label: string; icon: typeof Inbox; adminOnly?: boolean }> = [
    { id: 'queue', label: isAdmin ? 'All-Dept Queue' : 'Department Queue', icon: Inbox },
    { id: 'spikes', label: 'Spikes & Summaries', icon: Flame },
    { id: 'governance', label: 'Governance & Rollback', icon: ShieldCheck, adminOnly: true },
    { id: 'replay', label: 'Intake & Outage Replay', icon: Sparkles, adminOnly: true },
  ];

  const visibleNav = navItems.filter((n) => !n.adminOnly || isAdmin);

  return (
    <div className="flex h-screen flex-col bg-slate-100">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-700 bg-slate-900 px-4 py-2.5 text-slate-100">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 font-bold tracking-tight text-white">
            <Activity className="h-5 w-5 text-sky-400" aria-hidden="true" />
            <span>ComplaintPulse</span>
          </div>
          {ready && (
            <span className="hidden rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-0.5 font-mono text-[11px] text-emerald-300 sm:inline-flex">
              {ready.status} • {ready.db_journal_mode.toUpperCase()} •{' '}
              {ready.offline_mode_enforced ? 'OFFLINE' : 'ONLINE'}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-800 px-2.5 py-1 font-mono">
            <Shield className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
            {officer?.officer_id} • {officer?.department ?? 'ALL_DEPTS'}
          </span>
          <span
            aria-label="Session remaining time"
            className={`rounded-full px-2.5 py-1 font-mono ${
              remainingSeconds < 120
                ? 'bg-rose-900/70 text-rose-200'
                : 'bg-slate-800 text-slate-200'
            }`}
          >
            {formatCountdown(remainingSeconds)}
          </span>
          <button
            type="button"
            onClick={onRefresh}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 font-medium text-slate-200 hover:bg-slate-700"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            Refresh
          </button>
          <button
            type="button"
            onClick={() => void logout()}
            className="inline-flex items-center gap-1 rounded-lg bg-rose-700 px-2.5 py-1 font-medium text-white hover:bg-rose-600"
          >
            <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
            Logout
          </button>
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        <nav
          aria-label="Primary workspace navigation"
          className="flex w-56 shrink-0 flex-col border-r border-slate-800 bg-slate-950 p-3 text-slate-300"
        >
          <div className="mb-2 px-2 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
            {isAdmin ? 'Admin Command' : 'Officer Console'}
          </div>
          <div className="space-y-1">
            {visibleNav.map((item) => {
              const Icon = item.icon;
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-current={active ? 'page' : undefined}
                  onClick={() => onSelectTab(item.id)}
                  className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-sm font-medium transition-colors ${
                    active
                      ? 'bg-sky-600 text-white shadow-sm'
                      : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                  }`}
                >
                  <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </div>
        </nav>

        <main className="min-w-0 flex-1 overflow-y-auto p-5">{children}</main>
      </div>
    </div>
  );
}
