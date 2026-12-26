import { useEffect, useMemo, useRef, useState } from 'react';
import {
  BookOpen,
  Eye,
  Flame,
  Inbox,
  LogOut,
  RefreshCw,
  Search,
  Server,
  ShieldCheck,
  Ticket,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import type { NavTab } from './AppShell';
import { DEPT_SHORT, ENTERPRISE_DEPARTMENTS } from '../types/api';
import type { EnterpriseTicket } from '../types/api';

export interface CommandItem {
  id: string;
  group: 'Navigation' | 'Quick Filters' | 'Tickets' | 'Quick Actions';
  label: string;
  hint?: string;
  icon: typeof Inbox;
  run: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  tickets: EnterpriseTicket[];
  onNavigate: (tab: NavTab) => void;
  onQuickFilter: (filter: { dept?: string; prio?: string; status?: string }) => void;
  onSelectTicket: (complaintId: number) => void;
  onRefresh: () => void;
  onToggleUnmask?: () => void;
}

export function CommandPalette({
  open,
  onClose,
  tickets,
  onNavigate,
  onQuickFilter,
  onSelectTicket,
  onRefresh,
  onToggleUnmask,
}: CommandPaletteProps) {
  const { officer, isAdmin, logout } = useAuth();
  const [query, setQuery] = useState('');
  const [activeIdx, setActiveIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!open) return;
    setQuery('');
    setActiveIdx(0);
    window.setTimeout(() => inputRef.current?.focus(), 10);
  }, [open]);

  const items = useMemo<CommandItem[]>(() => {
    const out: CommandItem[] = [
      { id: 'nav-queue', group: 'Navigation', label: isAdmin ? 'Master Queue' : 'Department Queue', hint: 'All live tickets', icon: Inbox, run: () => onNavigate('queue') },
      { id: 'nav-spikes', group: 'Navigation', label: 'Spikes & Summaries', hint: 'Clusters & bursts', icon: Flame, run: () => onNavigate('spikes') },
      { id: 'nav-sops', group: 'Navigation', label: 'SOP Knowledge Base', hint: isAdmin ? '24 runbooks' : 'Scoped runbooks', icon: BookOpen, run: () => onNavigate('sops') },
    ];
    if (isAdmin) {
      out.push(
        { id: 'nav-gov', group: 'Navigation', label: 'Governance & Audit', hint: 'RBAC, Drift & Memory', icon: ShieldCheck, run: () => onNavigate('governance') },
        { id: 'nav-replay', group: 'Navigation', label: 'Live Ingestion & Diagnostics', hint: 'Feed & QA simulator', icon: Server, run: () => onNavigate('replay') },
      );
    }

    // Quick Filters
    out.push({ id: 'flt-all', group: 'Quick Filters', label: 'Filter: All Tickets', icon: Inbox, run: () => { onNavigate('queue'); onQuickFilter({ dept: 'ALL', prio: 'ALL', status: 'ALL' }); } });
    const allowedDepts = isAdmin ? ENTERPRISE_DEPARTMENTS : (officer?.department ? [officer.department] : []);
    for (const d of allowedDepts) {
      out.push({
        id: `flt-${d}`,
        group: 'Quick Filters',
        label: `Filter: ${DEPT_SHORT[d] ?? d}`,
        hint: d,
        icon: Inbox,
        run: () => { onNavigate('queue'); onQuickFilter({ dept: d, prio: 'ALL', status: 'ALL' }); },
      });
    }
    out.push(
      { id: 'flt-p1', group: 'Quick Filters', label: 'Filter: P1 Critical', hint: 'Urgent SLA', icon: Flame, run: () => { onNavigate('queue'); onQuickFilter({ prio: 'P1', status: 'ALL' }); } },
      { id: 'flt-rev', group: 'Quick Filters', label: 'Filter: Needs Review', hint: 'Review / Hold', icon: ShieldCheck, run: () => { onNavigate('queue'); onQuickFilter({ status: 'Needs Review' }); } },
    );
    if (isAdmin) {
      out.push({ id: 'flt-ood', group: 'Quick Filters', label: 'Filter: Quarantined / OOD', hint: 'Unassigned junk', icon: ShieldCheck, run: () => { onNavigate('queue'); onQuickFilter({ dept: 'UNASSIGNED', prio: 'ALL', status: 'ALL' }); } });
    }

    // Quick Actions (strictly RBAC-aware: NEVER list Show Original Sender for Officers!)
    out.push({ id: 'act-refresh', group: 'Quick Actions', label: 'Refresh Live Queue', hint: 'Shortcut: R', icon: RefreshCw, run: () => onRefresh() });
    if (isAdmin && onToggleUnmask) {
      out.push({ id: 'act-unmask', group: 'Quick Actions', label: 'Toggle Show Original Sender (Audited)', hint: 'Admin PII • 5m auto-remask', icon: Eye, run: () => onToggleUnmask() });
    }
    out.push({ id: 'act-logout', group: 'Quick Actions', label: 'Logout Session', icon: LogOut, run: () => void logout() });

    // Instant Ticket Jump
    for (const t of tickets.slice(0, 60)) {
      out.push({
        id: `tkt-${t.complaint_id}`,
        group: 'Tickets',
        label: `${t.ticket_code} — ${t.masked_subject}`,
        hint: `${t.department_short} • ${t.priority_level}`,
        icon: Ticket,
        run: () => { onNavigate('queue'); onSelectTicket(t.complaint_id); },
      });
    }

    const q = query.trim().toLowerCase();
    if (!q) return out.slice(0, 18);
    return out.filter(
      (it) =>
        it.label.toLowerCase().includes(q) ||
        (it.hint && it.hint.toLowerCase().includes(q)) ||
        it.group.toLowerCase().includes(q),
    ).slice(0, 20);
  }, [isAdmin, officer?.department, tickets, query, onNavigate, onQuickFilter, onSelectTicket, onRefresh, onToggleUnmask, logout]);

  useEffect(() => {
    setActiveIdx(0);
  }, [query]);

  if (!open) return null;

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setActiveIdx((i) => Math.min(items.length - 1, i + 1));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setActiveIdx((i) => Math.max(0, i - 1));
    } else if (e.key === 'Enter' && items[activeIdx]) {
      e.preventDefault();
      items[activeIdx].run();
      onClose();
    } else if (e.key === 'Escape') {
      e.preventDefault();
      onClose();
    }
  };

  return (
    <div
      className="anim-backdrop-in fixed inset-0 z-[60] flex items-start justify-center bg-slate-900/25 px-4 pt-20 backdrop-blur-[3px]"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Command Palette"
        className="anim-palette-in w-full max-w-xl overflow-hidden rounded-xl border border-[#E5E7EB] bg-white shadow-2xl"
      >
        <div className="flex items-center gap-2.5 border-b border-[#E5E7EB] px-4 py-3">
          <Search className="h-4 w-4 text-[#9CA3AF]" aria-hidden="true" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Jump to #CP- ticket, filter department, or run command…"
            className="w-full bg-transparent text-sm text-[#111827] placeholder:text-[#9CA3AF] focus:outline-none"
          />
          <kbd className="rounded border border-[#E5E7EB] bg-[#F9FAFB] px-1.5 py-0.5 font-mono text-[10px] text-[#6B7280]">
            ESC
          </kbd>
        </div>

        <div className="max-h-96 overflow-y-auto p-2">
          {items.length === 0 ? (
            <div className="px-4 py-8 text-center text-xs text-[#6B7280]">
              No matching commands or tickets.
            </div>
          ) : (
            items.map((it, idx) => {
              const Icon = it.icon;
              const active = idx === activeIdx;
              return (
                <button
                  key={it.id}
                  type="button"
                  onMouseEnter={() => setActiveIdx(idx)}
                  onClick={() => {
                    it.run();
                    onClose();
                  }}
                  className={`flex w-full items-center justify-between gap-3 rounded-lg px-3 py-2 text-left text-xs transition-colors duration-150 ${
                    active ? 'bg-[#EFF6FF] text-[#1E3A8A]' : 'text-[#111827] hover:bg-[#F9FAFB]'
                  }`}
                >
                  <span className="flex min-w-0 items-center gap-2.5">
                    <Icon className={`h-3.5 w-3.5 shrink-0 ${active ? 'text-[#1E3A8A]' : 'text-[#6B7280]'}`} />
                    <span className="truncate font-semibold">{it.label}</span>
                  </span>
                  <span className={`shrink-0 text-[10px] font-medium ${active ? 'text-[#1E3A8A]/80' : 'text-[#9CA3AF]'}`}>
                    {it.hint ?? it.group}
                  </span>
                </button>
              );
            })
          )}
        </div>
        <div className="flex items-center justify-between border-t border-[#F3F4F6] bg-[#F9FAFB] px-4 py-2 text-[10px] text-[#6B7280]">
          <span>Use ↑/↓ to navigate, Enter to select, Esc to close</span>
          <span className="font-mono">Ctrl+K / ⌘K</span>
        </div>
      </div>
    </div>
  );
}
