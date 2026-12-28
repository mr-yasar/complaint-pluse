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
    <div className="flex h-screen bg-[#F7F8FA] text-[#111827]">
      {/* Fixed Left Sidebar — Matte Executive Dark-Navy */}
      <aside className="flex w-64 shrink-0 flex-col border-r border-white/[0.08] bg-[#0F172A] text-slate-200">
        <div className="flex h-16 items-center gap-3 border-b border-white/[0.08] px-5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#1E3A8A] text-white">
            <Activity className="h-4 w-4" aria-hidden="true" />
          </div>
          <div>
            <div className="text-sm font-semibold tracking-[-0.015em] text-white">ComplaintPulse</div>
            <div className="text-[10px] font-medium uppercase tracking-[0.06em] text-[#94A3B8]">
              Nexora Command Suite
            </div>
          </div>
        </div>

        <nav aria-label="Primary workspace navigation" className="flex-1 space-y-1 p-3">
          <div className="mb-2 px-3 pt-1 text-[10px] font-semibold uppercase tracking-[0.06em] text-[#64748B]">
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
                className={`group flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left transition-all duration-200 ${
                  active
                    ? 'bg-[#1E3A8A] text-white shadow-[inset_3px_0_0_#93C5FD]'
                    : 'text-[#94A3B8] hover:bg-white/[0.06] hover:text-[#F8FAFC]'
                }`}
              >
                <Icon
                  className={`h-4 w-4 shrink-0 ${active ? 'text-white' : 'text-[#94A3B8] group-hover:text-[#F8FAFC]'}`}
                  aria-hidden="true"
                />
                <span className="min-w-0">
                  <span className="block truncate text-xs font-semibold">{item.label}</span>
                  <span
                    className={`block truncate text-[10px] ${active ? 'text-blue-200' : 'text-[#64748B]'}`}
                  >
                    {item.hint}
                  </span>
                </span>
              </button>
            );
          })}
        </nav>

        <div className="border-t border-white/[0.08] p-4 text-[11px] text-[#94A3B8]">
          <div className="flex items-center justify-between">
            <span>Engine</span>
            <span
              data-testid="engine-version-badge"
              className="rounded-md border border-white/10 bg-white/[0.06] px-2 py-0.5 font-mono text-[10px] font-semibold text-[#F8FAFC]"
            >
              {ready?.engine_version === 'v1' ? 'v1.0 • 4 Dept' : 'v5.1 • 6 Dept'}
            </span>
          </div>
          <div className="mt-1.5 flex items-center justify-between">
            <span>Embedder</span>
            <span
              data-testid="embedder-backend-badge"
              className="font-mono text-[10px] text-[#CBD5E1]"
            >
              {ready?.embedding_backend?.toLowerCase() === 'torch' ? 'MiniLM-L6 • CPU (Torch)' : 'ONNX INT8 • CPU'}
            </span>
          </div>
        </div>
      </aside>

      {/* Main Column */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-4 border-b border-[#E5E7EB] bg-white/90 px-6 backdrop-blur-md">
          <div className="min-w-0">
            <div className="flex items-center gap-2 text-sm font-semibold tracking-[-0.015em] text-[#111827]">
              <span>{pageMeta.title}</span>
              <span className="hidden text-xs font-normal text-[#D1D5DB] md:inline">/</span>
              <span className="hidden truncate text-xs font-normal text-[#6B7280] md:inline">
                {pageMeta.subtitle}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs">
            {onOpenPalette && (
              <button
                type="button"
                aria-label="Open Command Palette"
                onClick={onOpenPalette}
                className="hidden items-center gap-1.5 rounded-lg border border-[#E5E7EB] bg-white px-2.5 py-1.5 text-[11px] font-medium text-[#6B7280] transition-colors duration-200 hover:border-[#D1D5DB] hover:bg-[#F9FAFB] hover:text-[#111827] sm:inline-flex"
              >
                <span>Commands</span>
                <kbd className="rounded border border-[#E5E7EB] bg-[#F9FAFB] px-1.5 py-0.5 font-mono text-[10px] text-[#6B7280]">
                  Ctrl+K
                </kbd>
              </button>
            )}

            <span className="hidden items-center gap-1.5 whitespace-nowrap rounded-full border border-[#E5E7EB] bg-[#F9FAFB] px-2.5 py-1 text-[11px] font-semibold text-[#111827] sm:inline-flex">
              <span className="radar-dot" aria-hidden="true" />
              LIVE • REAL-TIME
            </span>

            <span className="hidden whitespace-nowrap rounded-full border border-[#E5E7EB] bg-[#F9FAFB] px-2.5 py-1 text-[11px] font-semibold text-[#374151] lg:inline-flex">
              DB: {ready?.db_integrity_ok === false ? 'CHECK' : 'HEALTHY'}
            </span>

            <span
              data-testid="live-ist-clock"
              className="hidden whitespace-nowrap rounded-full border border-[#E5E7EB] bg-white px-2.5 py-1 text-[11px] font-semibold tabular-nums text-[#6B7280] xl:inline-flex"
            >
              {istClock}
            </span>

            <button
              type="button"
              onClick={onRefresh}
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border border-[#E5E7EB] bg-white px-3 py-1.5 text-xs font-semibold text-[#111827] transition-all duration-200 hover:border-[#D1D5DB] hover:bg-[#F9FAFB]"
            >
              <RefreshCw className="h-3.5 w-3.5 text-[#6B7280]" aria-hidden="true" />
              Refresh
            </button>

            <div className="relative" ref={menuRef}>
              <button
                type="button"
                aria-expanded={menuOpen}
                onClick={() => setMenuOpen((o) => !o)}
                className="inline-flex items-center gap-2 rounded-lg border border-[#E5E7EB] bg-white px-3 py-1.5 text-xs font-semibold text-[#111827] transition-all duration-200 hover:border-[#D1D5DB] hover:bg-[#F9FAFB]"
              >
                <UserCheck className="h-3.5 w-3.5 text-[#1E3A8A]" aria-hidden="true" />
                <span className="max-w-[200px] truncate">{identityLabel}</span>
                <ChevronDown className="h-3.5 w-3.5 text-[#9CA3AF]" aria-hidden="true" />
              </button>

              {menuOpen && (
                <div
                  role="menu"
                  className="absolute right-0 mt-2 w-64 rounded-xl border border-[#E5E7EB] bg-white p-2 shadow-lg"
                >
                  <div className="border-b border-[#F3F4F6] px-3 py-2.5">
                    <div className="text-xs font-semibold text-[#111827]">{identityLabel}</div>
                    <div className="mt-0.5 text-[11px] text-[#6B7280]">
                      Role: {roleLabel}
                    </div>
                    <div
                      aria-label="Session remaining time"
                      className={`mt-2 rounded-md px-2 py-1 text-[11px] font-medium tabular-nums ${
                        remainingSeconds < 120
                          ? 'bg-[#FEE2E2] text-[#B91C1C]'
                          : 'bg-[#ECFDF5] text-[#065F46]'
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
                    className="mt-1 flex w-full items-center gap-2 rounded-lg px-3 py-2 text-xs font-semibold text-[#B91C1C] transition-colors hover:bg-[#FEE2E2]/60"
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
