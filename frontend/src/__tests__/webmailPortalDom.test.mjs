// @vitest-environment node
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
import { JSDOM } from 'jsdom';
import { describe, expect, it } from 'vitest';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function loadWebmailHtmlFromSource() {
  const pyPath = path.resolve(__dirname, '../../../webmail_portal.py');
  const src = fs.readFileSync(pyPath, 'utf-8');
  const m = src.match(/HTML_PAGE\s*=\s*r?"""([\s\S]*?)"""/);
  if (!m) {
    throw new Error('Could not locate HTML template inside webmail_portal.py');
  }
  return m[1].replaceAll('__CSP_NONCE__', 'test-nonce-123');
}

describe('NexoraMail :8080 CSP Event-Delegation & Real JSDOM Execution', () => {
  it('enforces 0 inline on*= handlers, valid JS syntax, and 100% bijective data-action coverage', () => {
    const html = loadWebmailHtmlFromSource();
    const inlineOn =
      html.match(/\bon(click|change|submit|input|keydown|keyup|mouseover|onerror|onload)\s*=/gi) ?? [];
    expect(inlineOn).toEqual([]);

    const scriptMatch = html.match(/<script[^>]*>([\s\S]*?)<\/script>/i);
    expect(scriptMatch).toBeTruthy();
    const scriptSrc = scriptMatch[1];

    expect(() => new vm.Script(scriptSrc, { filename: 'webmail_portal_inline.js' })).not.toThrow();

    const htmlActions = new Set([...html.matchAll(/data-action=["']([^"']+)["']/g)].map((m) => m[1]));
    const jsActions = new Set([...scriptSrc.matchAll(/act\s*===\s*["']([^"']+)["']/g)].map((m) => m[1]));
    if (scriptSrc.includes('dataset.action === "close-thread-bg"')) {
      jsActions.add('close-thread-bg');
    }
    expect(htmlActions.size).toBe(12);
    expect([...htmlActions].filter((a) => !jsActions.has(a))).toEqual([]);
    expect([...jsActions].filter((a) => !htmlActions.has(a))).toEqual([]);
  });

  it('executes real script in JSDOM, exercises all 12 delegated actions, nested span closest(), and preflight buttons', async () => {
    const html = loadWebmailHtmlFromSource();
    const calls = [];
    const jsErrors = [];

    let preflightMode = 'SOP_QUICKFIX';
    let firstPreflightSignal;

    const dom = new JSDOM(html, {
      url: 'http://127.0.0.1:8080/',
      runScripts: 'dangerously',
      beforeParse(win) {
        win.addEventListener('error', (ev) => jsErrors.push(ev.error ?? ev.message));
        win.setInterval = () => 0;
        win.fetch = async (input, init) => {
          const url = typeof input === 'string' ? input : String(input);
          const method = (init?.method ?? 'GET').toUpperCase();
          const bodyStr = typeof init?.body === 'string' ? init.body : undefined;
          calls.push({ url, method, body: bodyStr });

          if (url === '/api/health') {
            return new Response(JSON.stringify({ connected: true }), { status: 200 });
          }
          if (url === '/api/mail/sent') {
            return new Response(
              JSON.stringify({
                items: [
                  {
                    ticket_id: '#CP-901',
                    routed_department: 'NETWORK',
                    department_label: 'Network',
                    priority: 'P2',
                    subject: 'VPN error 800',
                    status: 'HELD FOR REVIEW',
                    sent_at: '2026-12-28T06:00:00Z',
                  },
                ],
              }),
              { status: 200 },
            );
          }
          if (url === '/api/mail/inbox') {
            return new Response(
              JSON.stringify({
                unread_count: 1,
                items: [
                  {
                    id: 55,
                    ticket_id: '#CP-902',
                    from_department: 'PAYMENT',
                    department_label: 'Payment',
                    officer_name: 'Pay Officer',
                    subject: 'Resolved payout',
                    reply_body: 'Issue resolved cleanly.',
                    status: 'RESOLVED',
                    is_read: false,
                    received_at: '2026-12-28T06:10:00Z',
                  },
                ],
              }),
              { status: 200 },
            );
          }
          if (url.startsWith('/api/mail/thread/')) {
            const tid = decodeURIComponent(url.split('/').pop() || '');
            const isHeld = tid === '#CP-901';
            return new Response(
              JSON.stringify({
                sent: {
                  ticket_id: tid,
                  sender_name: 'Asha',
                  sender_email: 'asha@nexora.example',
                  routed_department: isHeld ? 'UNASSIGNED' : 'PAYMENT',
                  department_label: isHeld ? 'Unassigned' : 'Payment',
                  status: isHeld ? 'HELD FOR REVIEW' : 'RESOLVED',
                  subject: isHeld ? 'VPN error' : 'Salary payout',
                  body: 'Need urgent help with issue.',
                  sent_at: '2026-12-28T06:00:00Z',
                },
                replies: isHeld
                  ? []
                  : [
                      {
                        status: 'RESOLVED',
                        officer_name: 'Pay Officer',
                        department_label: 'Payment',
                        reply_body: 'Credited now.',
                        received_at: '2026-12-28T06:15:00Z',
                      },
                    ],
              }),
              { status: 200 },
            );
          }
          if (url.includes('/read')) {
            return new Response(JSON.stringify({ ok: true }), { status: 200 });
          }
          if (url === '/api/mail/send') {
            return new Response(
              JSON.stringify({
                ticket_id: '#CP-999',
                department: 'IT_ACCESS',
                department_label: 'IT Access',
                priority: 'P2',
                timings_ms: { total_ms: 12.4 },
              }),
              { status: 200 },
            );
          }
          if (url === '/api/mail/preflight') {
            if (!firstPreflightSignal && init?.signal) {
              firstPreflightSignal = init.signal;
            }
            if (preflightMode === 'SOP_QUICKFIX') {
              return new Response(
                JSON.stringify({
                  mode: 'SOP_QUICKFIX',
                  deflect_token: 'tok-sop-1',
                  sop_title: 'Okta Password Self-Reset',
                  safe_steps: ['Open SSO portal', 'Click Forgot Password'],
                }),
                { status: 200 },
              );
            }
            return new Response(
              JSON.stringify({
                mode: 'ACTIVE_OUTAGE',
                deflect_token: 'tok-out-1',
                headline: 'VPN outage & degraded auth',
              }),
              { status: 200 },
            );
          }
          if (url === '/api/mail/deflect-confirm') {
            return new Response(JSON.stringify({ ok: true }), { status: 200 });
          }
          return new Response(JSON.stringify({}), { status: 200 });
        };
      },
    });

    const doc = dom.window.document;
    const flush = () => new Promise((r) => setTimeout(r, 30));

    // 1. Nested <span> click inside [data-action="show-tab"] (proves closest('[data-action]')!)
    doc.querySelector('#nav-sent span').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    await flush();
    expect(doc.getElementById('tab-sent').classList.contains('hidden')).toBe(false);

    // 2. Refresh sent (load-sent)
    doc.querySelector('[data-action="load-sent"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    await flush();
    expect(doc.querySelector('[data-action="open-thread"]')).toBeTruthy();

    // 3. Open held thread (open-thread) -> click edit-resend
    doc.querySelector('[data-action="open-thread"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    await flush();
    expect(doc.getElementById('threadModal').classList.contains('hidden')).toBe(false);
    expect(doc.querySelector('[data-action="edit-resend"]')).toBeTruthy();
    doc.querySelector('[data-action="edit-resend"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    await flush();
    expect(doc.getElementById('tab-compose').classList.contains('hidden')).toBe(false);

    // 4. Inbox (show-tab nested span) + load-inbox + mark-read -> open resolved thread -> send-followup
    doc.querySelector('#nav-inbox span').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    await flush();
    doc.querySelector('[data-action="load-inbox"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    await flush();
    doc.querySelector('[data-action="mark-read"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    await flush();
    expect(doc.querySelector('[data-action="send-followup"]')).toBeTruthy();
    doc.querySelector('[data-action="send-followup"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    await flush();

    // 5. Re-open thread & close via close-thread and backdrop close-thread-bg
    doc.querySelector('#nav-sent').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    await flush();
    doc.querySelector('[data-action="open-thread"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    await flush();
    doc.querySelector('[data-action="close-thread"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    expect(doc.getElementById('threadModal').classList.contains('hidden')).toBe(true);
    doc.querySelector('[data-action="open-thread"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    await flush();
    doc.getElementById('threadModal').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    expect(doc.getElementById('threadModal').classList.contains('hidden')).toBe(true);

    // 6. Preset -> Clear -> Preset -> Preflight ACTIVE_OUTAGE (un-escaped '&') + AbortController + SOP_QUICKFIX -> Send
    doc.querySelector('[data-action="load-preset"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    expect(doc.getElementById('subject').value.length).toBeGreaterThan(0);
    doc.querySelector('[data-action="clear-compose"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    expect(doc.getElementById('subject').value).toBe('');
    doc.querySelector('[data-action="load-preset"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));

    preflightMode = 'SOP_QUICKFIX';
    dom.window.runPreflightCheck();
    preflightMode = 'ACTIVE_OUTAGE';
    await dom.window.runPreflightCheck();
    expect(firstPreflightSignal?.aborted).toBe(true);
    expect(doc.getElementById('preflightPanel').textContent).toContain('VPN outage & degraded auth');
    expect(doc.getElementById('preflightPanel').textContent).not.toContain('&amp;');
    const meTooBtn = [...doc.querySelectorAll('#preflightPanel button')].find((b) =>
      b.textContent?.includes('Me Too'),
    );
    expect(meTooBtn).toBeTruthy();
    meTooBtn.click();
    await flush();

    preflightMode = 'SOP_QUICKFIX';
    await dom.window.runPreflightCheck();
    const solvedBtn = [...doc.querySelectorAll('#preflightPanel button')].find((b) =>
      b.textContent?.includes('This Solved My Issue'),
    );
    expect(solvedBtn).toBeTruthy();
    solvedBtn.click();
    await flush();

    doc.querySelector('[data-action="send-mail"]').dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    await flush();

    expect(calls.some((c) => c.url === '/api/mail/send' && c.method === 'POST')).toBe(true);
    expect(calls.some((c) => c.url === '/api/mail/deflect-confirm' && (c.body ?? '').includes('OUTAGE_ME_TOO'))).toBe(true);
    expect(calls.some((c) => c.url === '/api/mail/deflect-confirm' && (c.body ?? '').includes('SOP_SELF_SOLVED'))).toBe(true);
    expect(calls.some((c) => c.url.includes('/read'))).toBe(true);
    expect(jsErrors).toEqual([]);
    dom.window.close();
  });
});
