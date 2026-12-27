import { useEffect, useRef } from 'react';

export interface SseEventPayload {
  event: string;
  tenant_id: string;
  department: string | null;
  trace_id: string;
  data: Record<string, unknown>;
}

/**
 * Secure real-time SSE consumer:
 *   - NEVER places JWTs in URL query strings.
 *   - Mints a 30-second, single-use opaque CSPRNG stream ticket via POST /api/events/ticket.
 *   - Uses jittered exponential backoff reconnect on drop.
 *   - Automatically falls back to 10-second polling while disconnected.
 */
export function useSecureEventStream(
  getAccessToken: () => string | null,
  onEvent: (evt: SseEventPayload) => void,
  onFallbackPoll: () => void,
  enabled: boolean,
): void {
  const onEventRef = useRef(onEvent);
  const onPollRef = useRef(onFallbackPoll);
  const getTokRef = useRef(getAccessToken);
  onEventRef.current = onEvent;
  onPollRef.current = onFallbackPoll;
  getTokRef.current = getAccessToken;

  useEffect(() => {
    if (!enabled) return;
    let stopped = false;
    let attempt = 0;
    let es: EventSource | null = null;
    let retryTimer: number | null = null;
    let fallbackTimer: number | null = null;

    const startFallbackPolling = () => {
      if (fallbackTimer !== null) return;
      fallbackTimer = window.setInterval(() => {
        if (!document.hidden) onPollRef.current();
      }, 10000);
    };

    const stopFallbackPolling = () => {
      if (fallbackTimer !== null) {
        window.clearInterval(fallbackTimer);
        fallbackTimer = null;
      }
    };

    const scheduleReconnect = () => {
      if (stopped) return;
      startFallbackPolling();
      attempt += 1;
      const base = Math.min(30000, 1000 * Math.pow(2, attempt - 1));
      const delay = base + Math.floor(Math.random() * base * 0.25);
      retryTimer = window.setTimeout(() => void connect(), delay);
    };

    const connect = async () => {
      if (stopped) return;
      const token = getTokRef.current();
      if (!token) return;
      try {
        const res = await fetch('/api/events/ticket', {
          method: 'POST',
          headers: { Authorization: `Bearer ${token}` },
        });
        if (!res.ok) throw new Error(`ticket HTTP ${res.status}`);
        const { ticket } = (await res.json()) as { ticket: string };
        if (stopped || !ticket) return;

        es = new EventSource(`/api/events/stream?ticket=${encodeURIComponent(ticket)}`);
        es.onopen = () => {
          attempt = 0;
          stopFallbackPolling();
        };
        for (const evType of ['ticket.created', 'ticket.updated', 'spike.detected', 'outage.emerging']) {
          es.addEventListener(evType, (e: Event) => {
            const msg = e as MessageEvent<string>;
            try {
              const parsed = JSON.parse(msg.data) as SseEventPayload;
              onEventRef.current(parsed);
            } catch {
              // Ignore malformed frame
            }
          });
        }
        es.onerror = () => {
          if (es) {
            es.close();
            es = null;
          }
          scheduleReconnect();
        };
      } catch {
        scheduleReconnect();
      }
    };

    void connect();

    return () => {
      stopped = true;
      stopFallbackPolling();
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      if (es) {
        es.close();
        es = null;
      }
    };
  }, [enabled]);
}
