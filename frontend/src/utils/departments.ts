/** Canonical 6-Department Visual Token Map (single source of truth across all 7 portals). */

export type DeptCode =
  | 'IT_ACCESS'
  | 'NETWORK'
  | 'APPLICATION'
  | 'SECURITY'
  | 'PAYMENT'
  | 'NON_IT'
  | 'UNASSIGNED';

export interface DepartmentVisualToken {
  code: DeptCode;
  label: string;
  shortLabel: string;
  badgeClass: string;
  activeTabClass: string;
  hex: string;
  softBgHex: string;
}

export const DEPARTMENT_ORDER: DeptCode[] = [
  'IT_ACCESS',
  'NETWORK',
  'APPLICATION',
  'SECURITY',
  'PAYMENT',
  'NON_IT',
];

export const DEPARTMENT_TOKENS: Record<DeptCode, DepartmentVisualToken> = {
  IT_ACCESS: {
    code: 'IT_ACCESS',
    label: 'IT Access & Identity',
    shortLabel: 'IT Access',
    badgeClass: 'bg-indigo-50 text-indigo-800 border-indigo-200',
    activeTabClass: 'bg-indigo-600 text-white',
    hex: '#4f46e5',
    softBgHex: '#eef2ff',
  },
  NETWORK: {
    code: 'NETWORK',
    label: 'Network & Connectivity',
    shortLabel: 'Network',
    badgeClass: 'bg-cyan-50 text-cyan-800 border-cyan-200',
    activeTabClass: 'bg-cyan-600 text-white',
    hex: '#0891b2',
    softBgHex: '#ecfeff',
  },
  APPLICATION: {
    code: 'APPLICATION',
    label: 'Application & Software',
    shortLabel: 'Application',
    badgeClass: 'bg-violet-50 text-violet-800 border-violet-200',
    activeTabClass: 'bg-violet-600 text-white',
    hex: '#7c3aed',
    softBgHex: '#f5f3ff',
  },
  SECURITY: {
    code: 'SECURITY',
    label: 'Security & InfoSec',
    shortLabel: 'Security',
    badgeClass: 'bg-rose-50 text-rose-800 border-rose-200',
    activeTabClass: 'bg-rose-600 text-white',
    hex: '#e11d48',
    softBgHex: '#fff1f2',
  },
  PAYMENT: {
    code: 'PAYMENT',
    label: 'Payment & Billing',
    shortLabel: 'Payment',
    badgeClass: 'bg-emerald-50 text-emerald-800 border-emerald-200',
    activeTabClass: 'bg-emerald-600 text-white',
    hex: '#059669',
    softBgHex: '#ecfdf5',
  },
  NON_IT: {
    code: 'NON_IT',
    label: 'Non-IT (HR & Facilities)',
    shortLabel: 'Non-IT',
    badgeClass: 'bg-amber-50 text-amber-800 border-amber-200',
    activeTabClass: 'bg-amber-600 text-white',
    hex: '#d97706',
    softBgHex: '#fffbeb',
  },
  UNASSIGNED: {
    code: 'UNASSIGNED',
    label: 'Needs Review (Out-of-Domain)',
    shortLabel: 'Out-of-Domain',
    badgeClass: 'bg-amber-100 text-amber-900 border-amber-400',
    activeTabClass: 'bg-amber-700 text-white',
    hex: '#b45309',
    softBgHex: '#fef3c7',
  },
};

export function getDeptToken(code: string | null | undefined): DepartmentVisualToken {
  const key = String(code ?? '').toUpperCase() as DeptCode;
  return DEPARTMENT_TOKENS[key] ?? DEPARTMENT_TOKENS.APPLICATION;
}
