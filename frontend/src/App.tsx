import { useEffect, useState } from 'react';
import { apiClient } from './api/client';
import { AuthProvider, useAuth } from './context/AuthContext';
import { ToastProvider } from './components/ToastProvider';
import { ErrorBoundary } from './components/ErrorBoundary';
import { LoginScreen } from './components/LoginScreen';
import { AppShell } from './components/AppShell';
import type { NavTab } from './components/AppShell';
import { TicketDetailDrawer } from './components/TicketDetailDrawer';
import { QueuePage } from './pages/QueuePage';
import { SpikesPage } from './pages/SpikesPage';
import { GovernancePage } from './pages/GovernancePage';
import { ReplayAndIntakePage } from './pages/ReplayAndIntakePage';
import type { ReadyStatus } from './types/api';

function Workspace() {
  const { isAuthenticated, isAdmin, officer } = useAuth();
  const [activeTab, setActiveTab] = useState<NavTab>('queue');
  const [selectedTicketId, setSelectedTicketId] = useState<number | null>(null);
  const [refreshSignal, setRefreshSignal] = useState(0);
  const [ready, setReady] = useState<ReadyStatus | null>(null);

  useEffect(() => {
    setActiveTab('queue');
    setSelectedTicketId(null);
  }, [officer?.officer_id, isAuthenticated]);

  useEffect(() => {
    if (!isAuthenticated) return;
    const ctrl = new AbortController();
    apiClient
      .getReady(ctrl.signal)
      .then((res) => setReady(res.data))
      .catch(() => setReady(null));
    return () => ctrl.abort();
  }, [isAuthenticated, refreshSignal]);

  if (!isAuthenticated) {
    return <LoginScreen />;
  }

  const effectiveTab: NavTab =
    !isAdmin && (activeTab === 'governance' || activeTab === 'replay') ? 'queue' : activeTab;

  return (
    <AppShell
      activeTab={effectiveTab}
      onSelectTab={setActiveTab}
      ready={ready}
      onRefresh={() => setRefreshSignal((n) => n + 1)}
    >
      <ErrorBoundary label="Active View">
        {effectiveTab === 'queue' && (
          <QueuePage refreshSignal={refreshSignal} onSelectTicket={setSelectedTicketId} />
        )}
        {effectiveTab === 'spikes' && <SpikesPage refreshSignal={refreshSignal} />}
        {effectiveTab === 'governance' && isAdmin && (
          <GovernancePage refreshSignal={refreshSignal} />
        )}
        {effectiveTab === 'replay' && isAdmin && <ReplayAndIntakePage />}
      </ErrorBoundary>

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
