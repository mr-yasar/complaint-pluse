import { useEffect, useRef } from 'react';

export function useVisibilityPolling(
  callback: (signal: AbortSignal) => void | Promise<void>,
  intervalMs: number,
  enabled: boolean,
): void {
  const cbRef = useRef(callback);
  cbRef.current = callback;

  useEffect(() => {
    if (!enabled || intervalMs <= 0) return;

    let activeController: AbortController | null = null;
    let timerId: number | null = null;

    const run = () => {
      if (document.hidden) return;
      if (activeController) {
        activeController.abort();
      }
      activeController = new AbortController();
      void Promise.resolve(cbRef.current(activeController.signal));
    };

    const schedule = () => {
      if (timerId !== null) window.clearInterval(timerId);
      timerId = window.setInterval(run, intervalMs);
    };

    const onVisChange = () => {
      if (!document.hidden) {
        run();
      } else if (activeController) {
        activeController.abort();
      }
    };

    document.addEventListener('visibilitychange', onVisChange);
    schedule();

    return () => {
      document.removeEventListener('visibilitychange', onVisChange);
      if (timerId !== null) window.clearInterval(timerId);
      if (activeController) activeController.abort();
    };
  }, [enabled, intervalMs]);
}
