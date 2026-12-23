import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { apiClient } from '../api/client';
import type { OfficerProfile } from '../types/api';

interface AuthState {
  token: string | null;
  officer: OfficerProfile | null;
  expiresAtMs: number | null;
}

interface AuthContextValue {
  token: string | null;
  officer: OfficerProfile | null;
  expiresAtMs: number | null;
  remainingSeconds: number;
  isAuthenticated: boolean;
  isAdmin: boolean;
  login: (username: string, password: string) => Promise<OfficerProfile>;
  logout: () => Promise<void>;
  forceClearSession: () => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [auth, setAuth] = useState<AuthState>({
    token: null,
    officer: null,
    expiresAtMs: null,
  });
  const [remainingSeconds, setRemainingSeconds] = useState<number>(0);

  const authRef = useRef<AuthState>(auth);
  authRef.current = auth;

  const forceClearSession = useCallback(() => {
    apiClient.clearCache();
    setAuth({ token: null, officer: null, expiresAtMs: null });
    setRemainingSeconds(0);
  }, []);

  useEffect(() => {
    apiClient.configureAuth(
      () => authRef.current.token,
      () => authRef.current.officer?.officer_id ?? null,
      forceClearSession,
    );
  }, [forceClearSession]);

  useEffect(() => {
    if (!auth.expiresAtMs || !auth.token) {
      setRemainingSeconds(0);
      return;
    }
    const tick = () => {
      const rem = Math.max(0, Math.floor((auth.expiresAtMs! - Date.now()) / 1000));
      setRemainingSeconds(rem);
      if (rem <= 0) {
        forceClearSession();
      }
    };
    tick();
    const id = window.setInterval(tick, 1000);
    return () => window.clearInterval(id);
  }, [auth.expiresAtMs, auth.token, forceClearSession]);

  const login = useCallback(async (username: string, password: string): Promise<OfficerProfile> => {
    apiClient.clearCache();
    const res = await apiClient.login(username.trim(), password);
    const { access_token, officer, expires_in_seconds } = res.data;
    const expiresAtMs = Date.now() + expires_in_seconds * 1000;
    setAuth({ token: access_token, officer, expiresAtMs });
    setRemainingSeconds(expires_in_seconds);
    return officer;
  }, []);

  const logout = useCallback(async (): Promise<void> => {
    const hadToken = Boolean(authRef.current.token);
    if (hadToken) {
      try {
        await apiClient.logout();
      } catch {
        // Always wipe in-memory credentials & ETag cache even if backend is unreachable.
      }
    }
    forceClearSession();
  }, [forceClearSession]);

  const value = useMemo<AuthContextValue>(
    () => ({
      token: auth.token,
      officer: auth.officer,
      expiresAtMs: auth.expiresAtMs,
      remainingSeconds,
      isAuthenticated: Boolean(auth.token && auth.officer),
      isAdmin: auth.officer?.role === 'ROLE_TRIAGE_ADMIN',
      login,
      logout,
      forceClearSession,
    }),
    [auth, remainingSeconds, login, logout, forceClearSession],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used inside AuthProvider');
  }
  return ctx;
}
