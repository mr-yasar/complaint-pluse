import type { PriorityLevel } from '../types/api';

const DEPT_COLORS: Record<string, string> = {
  IT_ACCESS: '#0284c7',
  NETWORK: '#4f46e5',
  APPLICATION: '#7c3aed',
  SECURITY: '#e11d48',
  PAYMENT: '#059669',
  NON_IT: '#d97706',
};

const DEPT_SHORT_LABELS: Record<string, string> = {
  IT_ACCESS: 'IT Access',
  NETWORK: 'Network',
  APPLICATION: 'Application',
  SECURITY: 'Security',
  PAYMENT: 'Payment',
  NON_IT: 'Non-IT',
};

export function CrsScoreBarChart({
  scores,
  margin,
  entropy,
}: {
  scores: Record<string, number>;
  margin?: number | null;
  entropy?: number | null;
}) {
  const keys = Object.keys(scores).length > 3 ? Object.keys(scores) : ['IT_ACCESS', 'NETWORK', 'APPLICATION'];
  const height = 16 + keys.length * 26;
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-sm">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <span className="text-[11px] font-bold uppercase tracking-wide text-slate-500">
          Composite Routing Score (CRS)
        </span>
        <span className="font-mono text-[10px] text-slate-500">
          {margin !== undefined && margin !== null ? `margin=${margin.toFixed(3)}` : 'margin=—'}
          {entropy !== undefined && entropy !== null ? ` • H=${entropy.toFixed(3)}` : ''}
        </span>
      </div>
      <svg
        role="img"
        aria-label="Composite Routing Score probabilities by department"
        viewBox={`0 0 360 ${height}`}
        className="w-full"
      >
        {keys.map((dept, idx) => {
          const val = Math.max(0, Math.min(1, Number(scores[dept] ?? 0)));
          const y = 8 + idx * 26;
          const barW = Math.round(val * 200);
          return (
            <g key={dept}>
              <text x="0" y={y + 12} className="fill-slate-700 text-[10px] font-semibold">
                {DEPT_SHORT_LABELS[dept] ?? dept}
              </text>
              <rect x="92" y={y + 2} width="200" height="13" rx="4" fill="#f1f5f9" />
              <rect x="92" y={y + 2} width={barW} height="13" rx="4" fill={DEPT_COLORS[dept] ?? '#0284c7'} />
              <text x="300" y={y + 12} className="fill-slate-800 font-mono text-[10px] font-bold">
                {(val * 100).toFixed(1)}%
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function PriorityScoreGauge({
  score100,
  priorityLevel,
  slaMinutes,
}: {
  score100: number;
  priorityLevel: PriorityLevel;
  slaMinutes?: number | null;
}) {
  const clamped = Math.max(0, Math.min(100, score100));
  const xPos = 16 + (clamped / 100) * 328;
  const fill =
    priorityLevel === 'P1'
      ? '#be123c'
      : priorityLevel === 'P2'
        ? '#ea580c'
        : priorityLevel === 'P3'
          ? '#d97706'
          : '#475569';

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-sm">
      <div className="mb-1.5 flex items-center justify-between">
        <span className="text-[11px] font-bold uppercase tracking-wide text-slate-500">
          Priority Severity Gauge
        </span>
        <span className="font-mono text-xs font-bold text-slate-800">
          {priorityLevel} • {clamped.toFixed(0)}/100
          {slaMinutes ? ` • SLA ${slaMinutes}m` : ''}
        </span>
      </div>
      <svg
        role="img"
        aria-label={`Priority severity gauge at ${clamped.toFixed(1)} out of 100`}
        viewBox="0 0 360 56"
        className="w-full"
      >
        <rect x="16" y="16" width="92" height="14" rx="3" fill="#cbd5e1" />
        <rect x="108" y="16" width="70" height="14" fill="#fbbf24" />
        <rect x="178" y="16" width="60" height="14" fill="#f97316" />
        <rect x="238" y="16" width="106" height="14" rx="3" fill="#ef4444" />
        <line x1={xPos} y1="9" x2={xPos} y2="37" stroke={fill} strokeWidth="3" />
        <circle cx={xPos} cy="9" r="4" fill={fill} />
        <text x="16" y="48" className="fill-slate-600 font-mono text-[10px]">
          0 (P4)
        </text>
        <text x="128" y="48" className="fill-slate-600 font-mono text-[10px]">
          P3
        </text>
        <text x="196" y="48" className="fill-slate-600 font-mono text-[10px]">
          P2
        </text>
        <text x="276" y="48" className="fill-slate-600 font-mono text-[10px]">
          P1
        </text>
        <text x="322" y="48" className="fill-slate-600 font-mono text-[10px]">
          100
        </text>
      </svg>
    </div>
  );
}

export function StageLatencyWaterfall({
  stages,
}: {
  stages: Array<{ label: string; ms: number; color?: string }>;
}) {
  const total = Math.max(
    0.001,
    stages.reduce((acc, s) => acc + Math.max(0, s.ms), 0),
  );
  const rowH = 26;
  const height = 16 + stages.length * rowH;
  const palette = ['#0ea5e9', '#6366f1', '#8b5cf6', '#10b981', '#f59e0b', '#475569'];

  let offset = 0;
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-sm">
      <div className="mb-2 flex items-center justify-between">
        <span className="text-[11px] font-bold uppercase tracking-wide text-slate-500">
          Pipeline Stage Latency Waterfall
        </span>
        <span className="font-mono text-xs font-semibold text-slate-700">
          Total {total.toFixed(1)} ms
        </span>
      </div>
      <svg
        role="img"
        aria-label="Pipeline stage latency waterfall chart"
        viewBox={`0 0 420 ${height}`}
        className="w-full"
      >
        {stages.map((st, idx) => {
          const ms = Math.max(0, st.ms);
          const share = ms / total;
          const xStart = 128 + offset * 210;
          const width = Math.max(3, share * 210);
          offset += share;
          const y = 8 + idx * rowH;
          return (
            <g key={st.label}>
              <text x="0" y={y + 13} className="fill-slate-700 font-mono text-[10px]">
                {st.label}
              </text>
              <rect x="128" y={y + 2} width="210" height="14" rx="3" fill="#f1f5f9" />
              <rect
                x={xStart}
                y={y + 2}
                width={Math.min(width, 338 - xStart)}
                height="14"
                rx="3"
                fill={st.color ?? palette[idx % palette.length]}
              />
              <text x="344" y={y + 13} className="fill-slate-800 font-mono text-[10px]">
                {ms.toFixed(1)}ms ({(share * 100).toFixed(0)}%)
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function DepartmentVolumeBarChart({
  data,
}: {
  data: Array<{ department: string; label: string; count: number }>;
}) {
  const maxVal = Math.max(1, ...data.map((d) => d.count));
  const chartW = 540;
  const chartH = 210;
  const padL = 36;
  const padB = 42;
  const innerW = chartW - padL - 20;
  const innerH = chartH - padB - 20;
  const step = innerW / Math.max(1, data.length);
  const barW = Math.min(54, step * 0.62);

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="mb-3 flex items-center justify-between">
        <div>
          <h3 className="text-sm font-bold text-slate-900">Live Ticket Volume by Department</h3>
          <p className="text-xs text-slate-500">All 6 active enterprise departments</p>
        </div>
        <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-semibold tabular-nums text-slate-700">
          Total: {data.reduce((a, b) => a + b.count, 0)}
        </span>
      </div>
      <svg
        role="img"
        aria-label="Live ticket volume bar chart across six departments"
        viewBox={`0 0 ${chartW} ${chartH}`}
        className="w-full"
      >
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const y = 20 + innerH * (1 - frac);
          const v = Math.round(maxVal * frac);
          return (
            <g key={frac}>
              <line x1={padL} y1={y} x2={chartW - 14} y2={y} stroke="#e2e8f0" strokeDasharray="3 3" />
              <text x={padL - 6} y={y + 3} textAnchor="end" className="fill-slate-400 text-[10px]">
                {v}
              </text>
            </g>
          );
        })}
        {data.map((d, i) => {
          const x = padL + i * step + (step - barW) / 2;
          const h = Math.max(d.count > 0 ? 4 : 1, (d.count / maxVal) * innerH);
          const y = 20 + innerH - h;
          const fill = DEPT_COLORS[d.department] ?? '#0284c7';
          return (
            <g key={d.department}>
              <rect x={x} y={y} width={barW} height={h} rx="6" fill={fill} />
              <text
                x={x + barW / 2}
                y={y - 6}
                textAnchor="middle"
                className="fill-slate-800 text-[11px] font-bold"
              >
                {d.count}
              </text>
              <text
                x={x + barW / 2}
                y={chartH - 18}
                textAnchor="middle"
                className="fill-slate-600 text-[10px] font-medium"
              >
                {d.label}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function TopClustersHorizontalBarChart({
  clusters,
}: {
  clusters: Array<{ cluster_key: string; label: string; department: string; ticket_count: number }>;
}) {
  const top = clusters.slice(0, 7);
  const maxVal = Math.max(1, ...top.map((c) => c.ticket_count));
  const rowH = 30;
  const h = Math.max(130, 24 + top.length * rowH);

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="mb-3 flex items-center justify-between">
        <div>
          <h3 className="text-sm font-bold text-slate-900">Top Active Issue Clusters</h3>
          <p className="text-xs text-slate-500">Semantic MiniLM clusters ranked by ticket count</p>
        </div>
        <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-semibold tabular-nums text-slate-700">
          {clusters.length} active
        </span>
      </div>
      {top.length === 0 ? (
        <div className="flex h-36 items-center justify-center text-xs text-slate-400">
          No active clusters yet — send live emails to populate clusters.
        </div>
      ) : (
        <svg
          role="img"
          aria-label="Horizontal bar chart of top active issue clusters"
          viewBox={`0 0 540 ${h}`}
          className="w-full"
        >
          {top.map((c, idx) => {
            const y = 12 + idx * rowH;
            const barW = Math.max(6, (c.ticket_count / maxVal) * 260);
            const shortLbl = c.label.length > 26 ? `${c.label.slice(0, 25)}…` : c.label;
            return (
              <g key={c.cluster_key}>
                <text x="0" y={y + 13} className="fill-slate-700 text-[11px] font-medium">
                  {shortLbl}
                </text>
                <rect x="210" y={y + 2} width="260" height="14" rx="5" fill="#f1f5f9" />
                <rect
                  x="210"
                  y={y + 2}
                  width={barW}
                  height="14"
                  rx="5"
                  fill={DEPT_COLORS[c.department] ?? '#0284c7'}
                />
                <text x="480" y={y + 13} className="fill-slate-800 text-[11px] font-bold">
                  {c.ticket_count}
                </text>
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}
