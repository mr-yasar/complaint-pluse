import type { Department, PriorityLevel } from '../types/api';

const DEPT_COLORS: Record<Department, string> = {
  IT_ACCESS: '#0072B2',
  NETWORK: '#009E73',
  APPLICATION: '#D55E00',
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
  const depts: Department[] = ['IT_ACCESS', 'NETWORK', 'APPLICATION'];
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wide text-slate-600">
          Composite Routing Score (CRS)
        </span>
        <span className="font-mono text-[11px] text-slate-600">
          {margin !== undefined && margin !== null ? `margin=${margin.toFixed(3)}` : 'margin=—'}
          {entropy !== undefined && entropy !== null ? ` • H=${entropy.toFixed(3)}` : ''}
        </span>
      </div>
      <svg
        role="img"
        aria-label="Composite Routing Score probabilities by department"
        viewBox="0 0 360 102"
        className="w-full"
      >
        {depts.map((dept, idx) => {
          const val = Math.max(0, Math.min(1, Number(scores[dept] ?? 0)));
          const y = 10 + idx * 30;
          const barW = Math.round(val * 200);
          return (
            <g key={dept}>
              <text x="0" y={y + 14} className="fill-slate-700 font-mono text-[11px]">
                {dept}
              </text>
              <rect x="96" y={y + 2} width="200" height="16" rx="4" fill="#E2E8F0" />
              <rect x="96" y={y + 2} width={barW} height="16" rx="4" fill={DEPT_COLORS[dept]} />
              <text x="304" y={y + 14} className="fill-slate-800 font-mono text-[11px] font-semibold">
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
      ? '#BE123C'
      : priorityLevel === 'P2'
        ? '#B45309'
        : priorityLevel === 'P3'
          ? '#4338CA'
          : '#475569';

  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
      <div className="mb-1.5 flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wide text-slate-600">
          Priority Severity Gauge
        </span>
        <span className="font-mono text-xs font-semibold text-slate-800">
          {priorityLevel} • {clamped.toFixed(1)}/100
          {slaMinutes ? ` • SLA ${slaMinutes}m` : ''}
        </span>
      </div>
      <svg
        role="img"
        aria-label={`Priority severity gauge at ${clamped.toFixed(1)} out of 100`}
        viewBox="0 0 360 56"
        className="w-full"
      >
        <rect x="16" y="16" width="92" height="14" rx="3" fill="#CBD5E1" />
        <rect x="108" y="16" width="70" height="14" fill="#818CF8" />
        <rect x="178" y="16" width="60" height="14" fill="#F59E0B" />
        <rect x="238" y="16" width="106" height="14" rx="3" fill="#F43F5E" />
        <line x1={xPos} y1="9" x2={xPos} y2="37" stroke={fill} strokeWidth="3" />
        <circle cx={xPos} cy="9" r="4" fill={fill} />
        <text x="16" y="48" className="fill-slate-600 font-mono text-[10px]">
          0 (P4)
        </text>
        <text x="104" y="48" className="fill-slate-600 font-mono text-[10px]">
          P3
        </text>
        <text x="176" y="48" className="fill-slate-600 font-mono text-[10px]">
          P2
        </text>
        <text x="236" y="48" className="fill-slate-600 font-mono text-[10px]">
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
  const palette = ['#E69F00', '#0072B2', '#CC79A7', '#009E73', '#D55E00', '#4A5568'];

  let offset = 0;
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
      <div className="mb-2 flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wide text-slate-600">
          Pipeline Stage Latency Waterfall
        </span>
        <span className="font-mono text-xs text-slate-700">Total {total.toFixed(2)} ms</span>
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
              <rect x="128" y={y + 2} width="210" height="14" rx="3" fill="#E2E8F0" />
              <rect
                x={xStart}
                y={y + 2}
                width={Math.min(width, 338 - xStart)}
                height="14"
                rx="3"
                fill={st.color ?? palette[idx % palette.length]}
              />
              <text x="344" y={y + 13} className="fill-slate-800 font-mono text-[10px]">
                {ms.toFixed(2)}ms ({(share * 100).toFixed(0)}%)
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
