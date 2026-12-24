/** Human-readable IST clock & relative timestamp utilities (zero external deps). */

export function formatIstClock(date: Date = new Date()): string {
  try {
    const formatted = new Intl.DateTimeFormat('en-IN', {
      timeZone: 'Asia/Kolkata',
      hour: '2-digit',
      minute: '2-digit',
      hour12: true,
    }).format(date);
    return `LIVE • ${formatted.toUpperCase()} IST`;
  } catch {
    return `LIVE • ${date.toTimeString().slice(0, 5)} IST`;
  }
}

export function formatIstTimestamp(utcSql: string | null | undefined): string {
  if (!utcSql) return '—';
  const normalized = utcSql.includes('T') ? utcSql : `${utcSql.replace(' ', 'T')}Z`;
  const parsed = new Date(normalized);
  if (Number.isNaN(parsed.getTime())) return utcSql;
  try {
    return (
      new Intl.DateTimeFormat('en-IN', {
        timeZone: 'Asia/Kolkata',
        day: '2-digit',
        month: 'short',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: true,
      }).format(parsed) + ' IST'
    );
  } catch {
    return parsed.toISOString();
  }
}

export function formatRelativeTime(utcSql: string | null | undefined): string {
  if (!utcSql) return '—';
  const normalized = utcSql.includes('T') ? utcSql : `${utcSql.replace(' ', 'T')}Z`;
  const parsed = new Date(normalized);
  if (Number.isNaN(parsed.getTime())) return utcSql;
  const diffSec = Math.max(0, Math.floor((Date.now() - parsed.getTime()) / 1000));
  if (diffSec < 60) return `${diffSec}s ago`;
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  const diffDay = Math.floor(diffHr / 24);
  return `${diffDay}d ago`;
}

export function formatSessionRemaining(totalSeconds: number): string {
  const safe = Math.max(0, Math.floor(totalSeconds));
  const h = Math.floor(safe / 3600);
  const m = Math.floor((safe % 3600) / 60);
  if (h > 0) return `Session valid: ${h}h ${m}m remaining`;
  return `Session valid: ${m}m remaining`;
}
