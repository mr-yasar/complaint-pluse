import { useCallback, useEffect, useState } from 'react';
import { apiClient } from './api/client';
import { AuthProvider, useAuth } from './context/AuthContext';
import { ToastProvider } from './components/ToastProvider';
import { ErrorBoundary } from './components/ErrorBoundary';
import { LoginScreen } from './components/LoginScreen';
import { AppShell } from './components/AppShell';
import type { NavTab } from './components/AppShell';
import { CommandPalette } from './components/CommandPalette';
import { TicketDetailDrawer } from './components/TicketDetailDrawer';
import { QueuePage } from './pages/QueuePage';
import type { QueueExternalFilter } from './pages/QueuePage';
import { SpikesPage } from './pages/SpikesPage';
import { SopKnowledgeBasePage } from './pages/SopKnowledgeBasePage';
import { GovernancePage } from './pages/GovernancePage';
import { ReplayAndIntakePage } from './pages/ReplayAndIntakePage';
import type { EnterpriseTicket, ReadyStatus } from './types/api';

function Workspace() {
  const { isAuthenticated, isAdmin, officer } = useAuth();
  const [activeTab, setActiveTab] = useState<NavTab>('queue');
  const [selectedTicketId, setSelectedTicketId] = useState<number | null>(null);
  const [affectedTicketIds, setAffectedTicketIds] = useState<number[] | null>(null);
  const [refreshSignal, setRefreshSignal] = useState(0);
  const [ready, setReady] = useState<ReadyStatus | null>(null);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [loadedTickets, setLoadedTickets] = useState<EnterpriseTicket[]>([]);
  const [externalFilter, setExternalFilter] = useState<QueueExternalFilter | null>(null);
  const [unmaskToggleSeq, setUnmaskToggleSeq] = useState(0);

  useEffect(() => {
    setActiveTab('queue');
    setSelectedTicketId(null);
    setAffectedTicketIds(null);
    setPaletteOpen(false);
    setLoadedTickets([]);
    setExternalFilter(null);
  }, [officer?.officer_id, isAuthenticated]);

  // Global Ctrl+K / Cmd+K Executive Command Palette shortcut
  useEffect(() => {
    if (!isAuthenticated) return;
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      } else if (e.key === 'Escape' && paletteOpen) {
        e.preventDefault();
        setPaletteOpen(false);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isAuthenticated, paletteOpen]);

  useEffect(() => {
    if (!isAuthenticated) return;
    const ctrl = new AbortController();
    apiClient
      .getReady(ctrl.signal)
      .then((res) => setReady(res.data))
      .catch(() => setReady(null));
    return () => ctrl.abort();
  }, [isAuthenticated, refreshSignal]);

  // Visibility-aware 10s smart live polling — pauses when hidden or drawer is open
  useEffect(() => {
    if (!isAuthenticated || selectedTicketId !== null) return;
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') {
        setRefreshSignal((n) => n + 1);
      }
    }, 10_000);
    return () => window.clearInterval(timer);
  }, [isAuthenticated, selectedTicketId]);

  const navigateToTab = useCallback(
    (tab: NavTab) => {
      if (!isAdmin && (tab === 'governance' || tab === 'replay')) {
        setActiveTab('queue');
        return;
      }
      if (tab !== 'queue') setAffectedTicketIds(null);
      setActiveTab(tab);
    },
    [isAdmin],
  );

  const handleQuickFilter = useCallback(
    (f: Omit<QueueExternalFilter, 'seq'>) => {
      setAffectedTicketIds(null);
      setActiveTab('queue');
      setExternalFilter((prev) => ({ ...f, seq: (prev?.seq ?? 0) + 1 }));
    },
    [],
  );

  const handleResetQueue = useCallback(() => {
    setAffectedTicketIds(null);
    setSelectedTicketId(null);
    setActiveTab('queue');
    setExternalFilter((prev) => ({
      dept: 'ALL',
      prio: 'ALL',
      status: 'ALL',
      kpiFilter: null,
      search: '',
      resetAll: true,
      scrollTop: true,
      seq: (prev?.seq ?? 0) + 1,
    }));
  }, []);

  if (!isAuthenticated) {
    return <LoginScreen />;
  }

  const effectiveTab: NavTab =
    !isAdmin && (activeTab === 'governance' || activeTab === 'replay') ? 'queue' : activeTab;

  return (
    <AppShell
      activeTab={effectiveTab}
      onSelectTab={navigateToTab}
      ready={ready}
      onRefresh={() => setRefreshSignal((n) => n + 1)}
      onOpenPalette={() => setPaletteOpen(true)}
    >
      <ErrorBoundary label="Active View">
        {effectiveTab === 'queue' && (
          <QueuePage
            refreshSignal={refreshSignal}
            onSelectTicket={setSelectedTicketId}
            onNavigateTab={navigateToTab}
            filterTicketIds={affectedTicketIds}
            onClearTicketIdsFilter={() => setAffectedTicketIds(null)}
            externalFilter={externalFilter}
            externalUnmaskToggleSeq={unmaskToggleSeq}
            onTicketsLoaded={setLoadedTickets}
          />
        )}
        {effectiveTab === 'spikes' && (
          <SpikesPage
            refreshSignal={refreshSignal}
            onSelectTicket={setSelectedTicketId}
            onViewAffectedTickets={(ids) => {
              setAffectedTicketIds(ids);
              setActiveTab('queue');
            }}
          />
        )}
        {effectiveTab === 'sops' && <SopKnowledgeBasePage />}
        {effectiveTab === 'governance' && isAdmin && (
          <GovernancePage
            refreshSignal={refreshSignal}
            onDataMutated={() => setRefreshSignal((n) => n + 1)}
          />
        )}
        {effectiveTab === 'replay' && isAdmin && (
          <ReplayAndIntakePage
            onDataMutated={() => setRefreshSignal((n) => n + 1)}
            onSelectTicket={(id) => {
              setSelectedTicketId(id);
              setActiveTab('queue');
            }}
          />
        )}
      </ErrorBoundary>

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        tickets={loadedTickets}
        onNavigate={navigateToTab}
        onResetQueue={handleResetQueue}
        onQuickFilter={handleQuickFilter}
        onSelectTicket={(id) => {
          setActiveTab('queue');
          setSelectedTicketId(id);
        }}
        onRefresh={() => setRefreshSignal((n) => n + 1)}
        onToggleUnmask={isAdmin ? () => setUnmaskToggleSeq((s) => s + 1) : undefined}
      />

      <TicketDetailDrawer
        complaintId={selectedTicketId}
        onClose={() => setSelectedTicketId(null)}
        onTicketUpdated={() => setRefreshSignal((n) => n + 1)}
      />
    </AppShell>
  );
}

export function App() {
  return (
    <AuthProvider>
      <ToastProvider>
        <ErrorBoundary label="ComplaintPulse">
          <Workspace />
        </ErrorBoundary>
      </ToastProvider>
    </AuthProvider>
  );
}

export default App;
