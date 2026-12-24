import { useEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import {
  Activity,
  BookOpen,
  ChevronDown,
  Flame,
  Inbox,
  LogOut,
  RefreshCw,
  Server,
  ShieldCheck,
  UserCheck,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { DEPT_LABELS, ROLE_DISPLAY_NAMES } from '../types/api';
import type { ReadyStatus } from '../types/api';
import { formatIstClock, formatSessionRemaining } from '../utils/time';

export type NavTab = 'queue' | 'spikes' | 'sops' | 'governance' | 'replay';

interface AppShellProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  ready: ReadyStatus | null;
  onRefresh: () => void;
  onOpenPalette?: () => void;
  children: ReactNode;
}

const TAB_TITLES: Record<NavTab, { title: string; subtitle: string }> = {
  queue: {
    title: 'Master Queue',
    subtitle: 'All Live Emails • 6 Enterprise Departments',
  },
  spikes: {
    title: 'Spikes & Summaries',
    subtitle: 'Dual-Mode Burst Detection & Semantic Cluster Intelligence',
  },
  sops: {
    title: 'SOP Playbooks',
    subtitle: 'Grounded Enterprise Runbooks & Citation Checklists',
  },
  governance: {
    title: 'Governance & Audit',
    subtitle: 'RBAC, 7-Signal Drift, Rollback & Human-Readable Audit Trail',
  },
  replay: {
    title: 'Live Ingestion & Diagnostics',
    subtitle: 'Real-Time Webhook Feed Monitor & QA Simulator',
  },
};

export function AppShell({ activeTab, onSelectTab, ready, onRefresh, onOpenPalette, children }: AppShellProps) {
  const { officer, isAdmin, remainingSeconds, logout } = useAuth();
  const [istClock, setIstClock] = useState<string>(() => formatIstClock());
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const id = window.setInterval(() => setIstClock(formatIstClock()), 1000);
    return () => window.clearInterval(id);
  }, []);

  useEffect(() => {
    if (!menuOpen) return;
    const onOutside = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    window.addEventListener('mousedown', onOutside);
    return () => window.removeEventListener('mousedown', onOutside);
  }, [menuOpen]);

  const navItems: Array<{
    id: NavTab;
    label: string;
    hint: string;
    icon: typeof Inbox;
    adminOnly?: boolean;
    officerOnly?: boolean;
  }> = [
    {
      id: 'queue',
      label: isAdmin ? 'Master Queue' : 'Department Queue',
      hint: 'All Live Emails',
      icon: Inbox,
    },
    {
      id: 'spikes',
      label: isAdmin ? 'Spikes & Summaries' : 'Department Clusters & Spikes',
      hint: 'Clusters & Bursts',
      icon: Flame,
    },
    {
      id: 'sops',
      label: 'SOP Playbooks',
      hint: isAdmin ? 'All 24 Runbooks' : '4 Scoped Runbooks',
      icon: BookOpen,
      officerOnly: true,
    },
    {
      id: 'governance',
      label: 'Governance & Audit',
      hint: 'RBAC, Drift & Rollback',
      icon: ShieldCheck,
      adminOnly: true,
    },
    {
      id: 'replay',
      label: 'Live Ingestion & Diagnostics',
      hint: 'Feed & QA Simulator',
      icon: Server,
      adminOnly: true,
    },
  ];

  const visibleNav = navItems.filter((n) => (!n.adminOnly || isAdmin) && (!n.officerOnly || !isAdmin));
  const roleLabel = officer ? ROLE_DISPLAY_NAMES[officer.role] ?? officer.full_name : 'Officer';
  const identityLabel = isAdmin
    ? 'Admin • All Departments'
    : `${roleLabel} • ${officer?.department ? DEPT_LABELS[officer.department] ?? officer.department : 'Scoped'}`;

  const pageMeta = TAB_TITLES[activeTab];

  return (
    <div className="flex h-screen bg-slate-50 text-slate-900">
      {/* Fixed Left Sidebar */}
      <aside className="flex w-64 shrink-0 flex-col border-r border-slate-800 bg-slate-950 text-slate-200">
        <div className="flex h-16 items-center gap-2.5 border-b border-slate-800/80 px-5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-500/20 text-sky-400">
            <Activity className="h-5 w-5" aria-hidden="true" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-white">ComplaintPulse</div>
            <div className="text-[10px] font-medium uppercase tracking-wider text-slate-400">
              Nexora Command Suite
            </div>
          </div>
        </div>

        <nav aria-label="Primary workspace navigation" className="flex-1 space-y-1 p-3">
          <div className="mb-2 px-3 pt-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
            {isAdmin ? 'Admin Portal' : 'Officer Console'}
          </div>
          {visibleNav.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={active ? 'page' : undefined}
                onClick={() => onSelectTab(item.id)}
                className={`group flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition-all ${
                  active
                    ? 'bg-sky-600 text-white shadow-sm ring-1 ring-sky-400/40'
                    : 'text-slate-300 hover:bg-slate-800/80 hover:text-white'
                }`}
              >
                <Icon
                  className={`h-4 w-4 shrink-0 ${active ? 'text-white' : 'text-slate-400 group-hover:text-sky-300'}`}
                  aria-hidden="true"
                />
                <span className="min-w-0">
                  <span className="block truncate text-xs font-semibold">{item.label}</span>
                  <span
                    className={`block truncate text-[10px] ${active ? 'text-sky-100' : 'text-slate-500'}`}
                  >
                    {item.hint}
                  </span>
                </span>
              </button>
            );
          })}
        </nav>

        <div className="border-t border-slate-800/80 p-4 text-[11px] text-slate-400">
          <div className="flex items-center justify-between">
            <span>Engine</span>
            <span
              data-testid="engine-version-badge"
              className="rounded-md bg-slate-800 px-2 py-0.5 font-mono text-[10px] font-semibold text-sky-300"
            >
              {ready?.engine_version ? 'v3.7 • 6 Dept' : 'v3.7 • 6 Dept'}
            </span>
          </div>
          <div className="mt-1.5 flex items-center justify-between">
            <span>Embedder</span>
            <span className="font-mono text-[10px] text-slate-300">MiniLM-L6 • CPU</span>
          </div>
        </div>
      </aside>

      {/* Main Column */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-4 border-b border-slate-200/80 bg-white/85 px-6 shadow-sm backdrop-blur-md">
          <div className="min-w-0">
            <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
              <span>{pageMeta.title}</span>
              <span className="hidden text-xs font-normal text-slate-400 md:inline">/</span>
              <span className="hidden truncate text-xs font-medium text-slate-500 md:inline">
                {pageMeta.subtitle}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2.5 text-xs">
            {onOpenPalette && (
              <button
                type="button"
                aria-label="Open Command Palette"
                onClick={onOpenPalette}
                className="hidden items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50/90 px-2.5 py-1 text-[11px] font-medium text-slate-600 transition-colors hover:bg-slate-100 sm:inline-flex"
              >
                <span>Commands</span>
                <kbd className="rounded border border-slate-300 bg-white px-1 py-0.5 font-mono text-[10px] text-slate-500">
                  Ctrl+K
                </kbd>
              </button>
            )}

            <span className="hidden items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-[11px] font-semibold text-emerald-700 sm:inline-flex">
              <span className="radar-dot" aria-hidden="true" />
              LIVE • REAL-TIME
            </span>

            <span className="hidden rounded-full border border-teal-200 bg-teal-50 px-2.5 py-1 text-[11px] font-semibold text-teal-800 lg:inline-flex">
              DB: {ready?.db_integrity_ok === false ? 'CHECK' : 'HEALTHY'}
            </span>

            <span
              data-testid="live-ist-clock"
              className="hidden rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-semibold tabular-nums text-slate-700 xl:inline-flex"
            >
              {istClock}
            </span>

            <button
              type="button"
              onClick={onRefresh}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 transition-colors hover:bg-slate-50"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              Refresh
            </button>

            <div className="relative" ref={menuRef}>
              <button
                type="button"
                aria-expanded={menuOpen}
                onClick={() => setMenuOpen((o) => !o)}
                className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-800 transition-colors hover:bg-slate-100"
              >
                <UserCheck className="h-3.5 w-3.5 text-sky-600" aria-hidden="true" />
                <span className="max-w-[200px] truncate">{identityLabel}</span>
                <ChevronDown className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
              </button>

              {menuOpen && (
                <div
                  role="menu"
                  className="absolute right-0 mt-2 w-64 rounded-xl border border-slate-200 bg-white p-2 shadow-xl"
                >
                  <div className="border-b border-slate-100 px-3 py-2.5">
                    <div className="text-xs font-bold text-slate-900">{identityLabel}</div>
                    <div className="mt-0.5 text-[11px] text-slate-500">
                      Role: {roleLabel}
                    </div>
                    <div
                      aria-label="Session remaining time"
                      className={`mt-2 rounded-md px-2 py-1 text-[11px] font-medium tabular-nums ${
                        remainingSeconds < 120
                          ? 'bg-rose-50 text-rose-700'
                          : 'bg-emerald-50 text-emerald-700'
                      }`}
                    >
                      {formatSessionRemaining(remainingSeconds)}
                    </div>
                  </div>
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      setMenuOpen(false);
                      void logout();
                    }}
                    className="mt-1 flex w-full items-center gap-2 rounded-lg px-3 py-2 text-xs font-semibold text-rose-700 hover:bg-rose-50"
                  >
                    <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
                    Logout
                  </button>
                </div>
              )}
            </div>
          </div>
        </header>

        <main key={activeTab} className="anim-page-in min-w-0 flex-1 overflow-y-auto p-6">{children}</main>
      </div>
    </div>
  );
}
