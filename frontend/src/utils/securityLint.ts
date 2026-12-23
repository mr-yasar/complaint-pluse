export interface LintFinding {
  code: string;
  label: string;
}

export interface SecurityLintResult {
  safe: boolean;
  findings: LintFinding[];
}

export interface LintOptions {
  allowNewlines?: boolean;
  allowInternalAlias?: boolean;
}

const INTERNAL_ALIAS_RE = /\b[A-Za-z0-9._%+-]+@nexora\.internal\b/gi;
const EMAIL_RE = /\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,128}\.[A-Za-z]{2,16}\b/;
const PHONE_RE = /(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{2,5}\)|\d{3,4})[-.\s]\d{3,4}[-.\s]\d{3,4}\b/;
const IPV4_RE = /(?<!v)(?<!\d\.)\b(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}\b(?!\.\d)/i;
const VERSION_CONTEXT_RE = /(?:version|ver|v\.?|release|build|patch)\s*$/i;
const PASSWORD_CUE_RE = /\b(?:password|passwd|pwd|passphrase|passcode)\s*(?:is|was|:|=|->|=>)\s*\S+/i;
const TOKEN_RE = /\b(?:eyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}|Bearer\s+[A-Za-z0-9_.\-=+/]{16,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,})/i;
const EMP_ID_RE = /\b(?:EMP|STAFF|BADGE)[-\s]?\d{4,10}\b/i;
const XSS_RE = /<\s*\/?\s*script\b|javascript:|onerror\s*=|onload\s*=/i;
const TEMPLATE_RE = /\{\{|\}\}|\{%|%\}|\$\{/;
const BIDI_RE = /[\u202a-\u202e\u2066-\u2069]/;

function hasRealIpv4(text: string): boolean {
  const match = IPV4_RE.exec(text);
  if (!match) return false;
  const before = text.slice(Math.max(0, match.index - 12), match.index);
  if (VERSION_CONTEXT_RE.test(before)) return false;
  return true;
}

export function lintOfficerText(
  text: string,
  options: LintOptions = {},
): SecurityLintResult {
  const allowNewlines = options.allowNewlines ?? true;
  const allowInternalAlias = options.allowInternalAlias ?? false;
  const findings: LintFinding[] = [];

  if (!text) return { safe: true, findings };

  if (!allowNewlines && /[\r\n\x00]/.test(text)) {
    findings.push({ code: 'CRLF_INJECTION', label: 'Newline or NUL control char not allowed' });
  } else if (/\x00/.test(text)) {
    findings.push({ code: 'NUL_CHAR', label: 'NUL control char not allowed' });
  }

  if (BIDI_RE.test(text)) {
    findings.push({ code: 'BIDI_OVERRIDE', label: 'Unicode BiDi override detected' });
  }
  if (XSS_RE.test(text)) {
    findings.push({ code: 'XSS_PATTERN', label: 'Script or event-handler markup detected' });
  }
  if (TEMPLATE_RE.test(text)) {
    findings.push({ code: 'TEMPLATE_INJECTION', label: 'Template expression delimiter detected' });
  }

  const scrubbed = allowInternalAlias ? text.replace(INTERNAL_ALIAS_RE, '[INTERNAL_ALIAS]') : text;

  if (TOKEN_RE.test(scrubbed)) {
    findings.push({ code: 'RAW_AUTH_TOKEN', label: 'Raw JWT/Bearer/API token detected' });
  }
  if (PASSWORD_CUE_RE.test(scrubbed)) {
    findings.push({ code: 'RAW_PASSWORD', label: 'Potential plaintext password detected' });
  }
  if (EMAIL_RE.test(scrubbed)) {
    findings.push({ code: 'RAW_EMAIL', label: 'Raw email address detected' });
  }
  if (hasRealIpv4(scrubbed)) {
    findings.push({ code: 'RAW_IPV4', label: 'Raw IPv4 address detected' });
  }
  if (EMP_ID_RE.test(scrubbed)) {
    findings.push({ code: 'RAW_EMP_ID', label: 'Raw employee/badge ID detected' });
  }
  if (PHONE_RE.test(scrubbed)) {
    findings.push({ code: 'RAW_PHONE', label: 'Raw phone number detected' });
  }

  return { safe: findings.length === 0, findings };
}

export interface DiffLine {
  type: 'same' | 'added' | 'removed';
  text: string;
}

export function computeLineDiff(original: string, edited: string): DiffLine[] {
  const a = original.replace(/\r\n/g, '\n').split('\n');
  const b = edited.replace(/\r\n/g, '\n').split('\n');
  const m = a.length;
  const n = b.length;

  const dp: number[][] = Array.from({ length: m + 1 }, () => new Array<number>(n + 1).fill(0));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (a[i] === b[j]) {
        dp[i][j] = dp[i + 1][j + 1] + 1;
      } else {
        dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
  }

  const out: DiffLine[] = [];
  let i = 0;
  let j = 0;
  while (i < m && j < n) {
    if (a[i] === b[j]) {
      out.push({ type: 'same', text: a[i] });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      out.push({ type: 'removed', text: a[i] });
      i++;
    } else {
      out.push({ type: 'added', text: b[j] });
      j++;
    }
  }
  while (i < m) {
    out.push({ type: 'removed', text: a[i] });
    i++;
  }
  while (j < n) {
    out.push({ type: 'added', text: b[j] });
    j++;
  }
  return out;
}
