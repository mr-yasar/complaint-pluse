#!/usr/bin/env bash
# ==============================================================================
# Complaint Pulse v4.0.1 — Portable live Docker E2E verifier
#
# Proves, on a REAL Linux Docker host (GitHub Actions, Codespaces, EC2, ...):
#   * 3 services healthy, backends run as non-root UID 10001, zero host-port bypass
#   * Nginx edge proxy, SPA, favicons, per-request CSP nonce, OWASP headers (no duplicates)
#   * Cross-container business flow: Nginx -> NexoraMail -> HMAC+Nonce bridge -> Complaint Pulse
#     (MiniLM + 6-layer normalizer + AES-GCM-encrypted SQLite) incl. OOD quarantine
#   * 0 plaintext e-mail addresses on disk inside the container
#   * Graceful SIGTERM shutdown (uvicorn lifespan -> WAL checkpoint) and clean `compose down`
#
# Usage (from repo root, stack already up):
#   docker compose up -d --build --wait && bash scripts/verify_docker_stack.sh
#
# STACK_MODE=local  -> HTTP-only dry run against an already running NON-Docker stack
#                      (CP_URL=http://127.0.0.1:8000 WM_URL=http://127.0.0.1:8080); skips docker-only steps.
# ==============================================================================
set -euo pipefail

STACK_MODE="${STACK_MODE:-docker}"
CP_URL="${CP_URL:-http://127.0.0.1}"
WM_URL="${WM_URL:-http://127.0.0.1:8080}"
ADMIN_USER="${ADMIN_USER:-triage_admin}"
ADMIN_PASS="${ADMIN_PASS:-Nexora!Admin2026}"
SHUTDOWN_TIMEOUT="${SHUTDOWN_TIMEOUT:-25}"
LOCAL_DB_PATH="${LOCAL_DB_PATH:-data/complaint_pulse_live.db}"

PY="${PY:-$(command -v python3 || command -v python || command -v py || true)}"
[ -n "$PY" ] || { echo "FATAL: python3 (or python) is required on the host for JSON parsing." >&2; exit 2; }

TMP="$(mktemp -d)"
HDR="$TMP/headers.txt"
BODY="$TMP/body.txt"
PASSED=0
CODE=""
COMPOSE_DOWN_DONE=0

dc() { docker compose "$@"; }

on_exit() {
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    echo
    echo "################ FAILURE (exit=$rc) ################"
    if [ "$STACK_MODE" = "docker" ] && [ "$COMPOSE_DOWN_DONE" -eq 0 ]; then
      echo "--- docker compose ps -a ---"; dc ps -a || true
      for s in complaint-pulse nexoramail nginx; do
        echo "--- logs: $s (last 150 lines) ---"; dc logs --no-color --tail=150 "$s" || true
      done
    fi
  fi
  rm -rf "$TMP"
  exit "$rc"
}
trap on_exit EXIT

pass() { PASSED=$((PASSED + 1)); echo "  [PASS] $1"; }
die()  { echo "  [FAIL] $1" >&2; exit 1; }
step() { echo; echo "[$1]"; }

# req METHOD URL [curl args...]  -> sets CODE; writes $HDR / $BODY
req() {
  local method="$1" url="$2"; shift 2
  CODE="$(curl -sS --max-time 60 -X "$method" -D "$HDR" -o "$BODY" -w '%{http_code}' "$@" "$url")"
}
expect_code() { # description expected
  [ "$CODE" = "$2" ] || { echo "---- body ----"; head -c 600 "$BODY" || true; echo; die "$1 (expected HTTP $2, got $CODE)"; }
  pass "$1 -> HTTP $CODE"
}
J() { "$PY" -c 'import json,sys; d=json.load(sys.stdin); print(eval(sys.argv[1]))' "$1" < "$BODY"; }
hdr_count() { grep -ci "^$1:" "$HDR" || true; }
assert_single_header() { # header-name description
  local n; n="$(hdr_count "$1")"
  [ "$n" = "1" ] || die "$2: header '$1' must appear exactly once (found $n)"
  pass "$2: '$1' present exactly once"
}
cid() { dc ps -a -q "$1"; }

echo "=============================================================================="
echo "COMPLAINT PULSE v4.0.1 — LIVE ${STACK_MODE^^} STACK E2E VERIFIER"
echo "  CP_URL=$CP_URL   WM_URL=$WM_URL"
echo "=============================================================================="

# ------------------------------------------------------------------------------
if [ "$STACK_MODE" = "docker" ]; then
  step "1. Container health, non-root UID 10001 & zero host-port bypass"
  command -v docker >/dev/null || die "docker CLI not found"
  for svc in complaint-pulse nexoramail nginx; do
    id="$(cid "$svc")"; [ -n "$id" ] || die "service '$svc' has no container"
    st="$(docker inspect -f '{{.State.Status}}' "$id")"
    [ "$st" = "running" ] || die "service '$svc' is '$st' (expected running)"
    pass "service '$svc' is running"
  done
  for svc in complaint-pulse nexoramail; do
    h="$(docker inspect -f '{{.State.Health.Status}}' "$(cid "$svc")")"
    [ "$h" = "healthy" ] || die "service '$svc' health is '$h' (expected healthy)"
    pass "service '$svc' is healthy"
  done
  for svc in complaint-pulse nexoramail; do
    u="$(dc exec -T "$svc" id -u | tr -d '\r')"; g="$(dc exec -T "$svc" id -g | tr -d '\r')"
    [ "$u" = "10001" ] && [ "$g" = "10001" ] || die "'$svc' runs as uid=$u gid=$g (expected 10001:10001, non-root)"
    pass "'$svc' runs as non-root uid=$u gid=$g"
  done
  for svc in complaint-pulse nexoramail; do
    ports="$(docker port "$(cid "$svc")" || true)"
    [ -z "$ports" ] || die "'$svc' publishes host ports (Nginx bypass!): $ports"
    pass "'$svc' publishes NO host ports (expose-only)"
  done
  nports="$(docker port "$(cid nginx)" || true)"
  echo "$nports" | grep -q '^80/tcp'   || die "nginx does not publish :80"
  echo "$nports" | grep -q '^8080/tcp' || die "nginx does not publish :8080"
  pass "only nginx binds host ports (80, 8080)"
else
  step "1. (skipped in STACK_MODE=$STACK_MODE) container checks"
fi

# ------------------------------------------------------------------------------
step "2. Edge proxy, SPA, favicons, CSP nonce & OWASP headers"
if [ "$STACK_MODE" = "docker" ]; then
  req GET "$CP_URL/healthz"; expect_code "GET /healthz (nginx)" 200
  [ "$(tr -d '\r\n ' < "$BODY")" = "ok" ] || die "/healthz body must be 'ok'"
  pass "/healthz body is 'ok'"
fi
req GET "$CP_URL/api/health/live";  expect_code "GET /api/health/live" 200
assert_single_header "X-Content-Type-Options" "CP /api/health/live"
assert_single_header "X-Frame-Options" "CP /api/health/live"
assert_single_header "Content-Security-Policy" "CP /api/health/live"
req GET "$CP_URL/api/health/ready"; expect_code "GET /api/health/ready" 200
[ "$(J 'd["status"]')" = "READY" ] || die "ready status is not READY"
pass "readiness status READY (offline MiniLM + engines loaded)"
req GET "$CP_URL/";                 expect_code "GET / (React SPA)" 200
grep -q 'id="root"' "$BODY" || die "SPA HTML missing #root"
pass "SPA HTML served"
assert_single_header "Content-Security-Policy" "CP /"
req GET "$CP_URL/favicon.ico";      expect_code "GET /favicon.ico (CP)" 200

req GET "$WM_URL/health";           expect_code "GET :8080/health" 200
req GET "$WM_URL/";                 expect_code "GET :8080/ (NexoraMail #1)" 200
N1="$(grep -io "nonce-[A-Za-z0-9_-]*" "$HDR" | head -n1 || true)"
assert_single_header "X-Frame-Options" "WM /"
assert_single_header "X-Content-Type-Options" "WM /"
assert_single_header "Content-Security-Policy" "WM /"
req GET "$WM_URL/";                 expect_code "GET :8080/ (NexoraMail #2)" 200
N2="$(grep -io "nonce-[A-Za-z0-9_-]*" "$HDR" | head -n1 || true)"
[ -n "$N1" ] && [ -n "$N2" ] && [ "$N1" != "$N2" ] || die "CSP nonce not unique per request ($N1 vs $N2)"
pass "per-request CSP nonce differs ($N1 != $N2)"
grep -q 'id="cpLink"' "$BODY" || die "NexoraMail 'Open Complaint Pulse' link missing"
! grep -q 'http://complaint-pulse' "$BODY" || die "internal service URL leaked into browser HTML"
pass "no internal service hostname leaked into NexoraMail HTML"
req GET "$WM_URL/favicon.ico";      expect_code "GET :8080/favicon.ico" 200

# ------------------------------------------------------------------------------
step "3. Cross-container business flow (Nginx -> NexoraMail -> HMAC bridge -> Complaint Pulse)"
req POST "$CP_URL/api/auth/login" -H 'Content-Type: application/json' \
  -d "{\"username\":\"$ADMIN_USER\",\"password\":\"$ADMIN_PASS\"}"
expect_code "POST /api/auth/login (triage_admin)" 200
TOKEN="$(J 'd["access_token"]')"; [ -n "$TOKEN" ] || die "empty JWT"
pass "JWT issued"
AUTH="Authorization: Bearer $TOKEN"

req GET "$CP_URL/api/governance/security-posture" -H "$AUTH"; expect_code "GET security-posture" 200
[ "$(J 'd["controls_passed"]')/$(J 'd["controls_total"]')" = "12/12" ] || die "security posture is not 12/12"
[ "$(J 'd["compliance_grade"]')" = "OWASP_ASVS_L2_HARDENED" ] || die "grade is not OWASP_ASVS_L2_HARDENED"
[ "$(J 'd["plaintext_pii_rows"]')" = "0" ] || die "plaintext_pii_rows != 0"
pass "security posture 12/12 OWASP_ASVS_L2_HARDENED, plaintext_pii_rows=0"

req GET "$CP_URL/api/governance/audit-verify" -H "$AUTH"; expect_code "GET audit-verify" 200
[ "$(J 'd["intact"] is True and d["hmac_verified"] is True and d["triggers_active"] is True')" = "True" ] \
  || die "audit chain not intact / hmac not verified / triggers inactive"
pass "audit chain intact, HMAC verified, immutability triggers active"

RUN_ID="$(date +%s)"
req POST "$WM_URL/api/mail/send" -H 'Content-Type: application/json' \
  -d "{\"sender_name\":\"Docker E2E\",\"sender\":\"e2e.pay.${RUN_ID}@nexora.example\",\"subject\":\"slry nt crdtd\",\"body\":\"pls check my slry nt crdtd and upi failed\"}"
expect_code "POST :8080/api/mail/send (noisy payment complaint)" 200
[ "$(J 'd["routed_to"]')" = "PAYMENT" ] || { cat "$BODY"; die "noisy complaint routed to '$(J 'd["routed_to"]')' (expected PAYMENT)"; }
PAY_TICKET="$(J 'd["ticket_id"]')"
pass "'slry nt crdtd ... upi failed' routed_to=PAYMENT ($PAY_TICKET) via HMAC bridge"

req POST "$WM_URL/api/mail/send" -H 'Content-Type: application/json' \
  -d "{\"sender_name\":\"Docker E2E\",\"sender\":\"e2e.ood.${RUN_ID}@nexora.example\",\"subject\":\"fahhhh went fishing\",\"body\":\"fahhhh went fishing\"}"
expect_code "POST :8080/api/mail/send (OOD probe)" 200
[ "$(J 'd["routed_to"]')" = "UNASSIGNED" ] || { cat "$BODY"; die "OOD probe routed to '$(J 'd["routed_to"]')' (expected UNASSIGNED)"; }
OOD_TICKET="$(J 'd["ticket_id"]')"
pass "'fahhhh went fishing' quarantined routed_to=UNASSIGNED ($OOD_TICKET)"

req GET "$CP_URL/api/tickets?limit=100" -H "$AUTH"; expect_code "GET /api/tickets (Admin via Nginx)" 200
[ "$(J "'$PAY_TICKET' in [i['ticket_code'] for i in d['items']] and '$OOD_TICKET' in [i['ticket_code'] for i in d['items']]")" = "True" ] \
  || die "live tickets $PAY_TICKET / $OOD_TICKET not visible to Admin"
pass "Admin sees live tickets $PAY_TICKET and $OOD_TICKET"

DB_SCRIPT='
import sqlite3, sys
path = sys.argv[1]
c = sqlite3.connect("file:%s?mode=ro" % path, uri=True)
plain = enc = 0
for (t,) in c.execute("SELECT name FROM sqlite_master WHERE type=\"table\"").fetchall():
    cols = [r[1] for r in c.execute("PRAGMA table_info(%s)" % t).fetchall()]
    for col in ("sender_raw", "sender_original"):
        if col in cols:
            plain += c.execute("SELECT COUNT(*) FROM %s WHERE %s LIKE \"%%@%%\" AND %s NOT LIKE \"enc:v1:%%\"" % (t, col, col)).fetchone()[0]
            enc += c.execute("SELECT COUNT(*) FROM %s WHERE %s LIKE \"enc:v1:%%\"" % (t, col)).fetchone()[0]
print("%d %d" % (plain, enc))
'
if [ "$STACK_MODE" = "docker" ]; then
  DB_RES="$(dc exec -T complaint-pulse python -c "$DB_SCRIPT" /app/data/complaint_pulse_live.db | tr -d '\r')"
else
  DB_RES="$("$PY" -c "$DB_SCRIPT" "$LOCAL_DB_PATH" | tr -d '\r')"
fi
PLAIN_ROWS="${DB_RES%% *}"; ENC_ROWS="${DB_RES##* }"
[ "$PLAIN_ROWS" = "0" ] || die "found $PLAIN_ROWS plaintext e-mail rows on disk"
[ "$ENC_ROWS" -ge 2 ] || die "expected >= 2 AES-GCM encrypted sender rows, found $ENC_ROWS"
pass "on-disk SQLite: 0 plaintext '@' sender rows, $ENC_ROWS encrypted (enc:v1:) rows"

# ------------------------------------------------------------------------------
if [ "$STACK_MODE" = "docker" ]; then
  step "4. Graceful SIGTERM shutdown, WAL checkpoint & clean compose down"
  CP_ID="$(cid complaint-pulse)"; WM_ID="$(cid nexoramail)"; NG_ID="$(cid nginx)"
  dc stop --timeout "$SHUTDOWN_TIMEOUT"
  for pair in "complaint-pulse:$CP_ID" "nexoramail:$WM_ID" "nginx:$NG_ID"; do
    name="${pair%%:*}"; id="${pair##*:}"
    ec="$(docker inspect -f '{{.State.ExitCode}}' "$id")"
    [ "$ec" = "0" ] || die "'$name' exited with code $ec after SIGTERM (expected clean 0)"
    pass "'$name' stopped gracefully (exit code 0, within ${SHUTDOWN_TIMEOUT}s)"
  done
  docker logs "$CP_ID" 2>&1 | grep -q "Application shutdown complete" \
    || die "complaint-pulse did not log 'Application shutdown complete' (lifespan/WAL checkpoint not executed)"
  pass "complaint-pulse lifespan shutdown completed (WAL checkpoint executed)"
  dc down --timeout "$SHUTDOWN_TIMEOUT"
  COMPOSE_DOWN_DONE=1
  pass "docker compose down --timeout $SHUTDOWN_TIMEOUT exited 0"
else
  step "4. (skipped in STACK_MODE=$STACK_MODE) graceful shutdown"
fi

echo
echo "=============================================================================="
echo "DOCKER STACK E2E VERDICT: ${PASSED} CHECKS PASSED, 0 FAILED  (mode=$STACK_MODE)"
echo "=============================================================================="
