#!/usr/bin/env bash
# EconoIntelliPlatform — post-install smoke test (run ON the VPS, after
# systemd + Nginx are up; see RUNBOOK.md). Verifies, in order:
#   1. loopback upstream answers /v1/ready with worker_online true
#   2. public HTTPS vhost answers (when SMOKE_BASE_URL is set)
#   3. authenticated /v1/session + /v1/capabilities (when SMOKE_API_KEY set)
#   4. upload -> run -> poll -> succeeded -> report (when SMOKE_API_KEY set)
#   5. dashboard root serves live mode (no 'preview' marker leak)
#
# Env (no secrets are embedded in this script; export them in your shell):
#   SMOKE_BASE_URL   e.g. https://__SERVER_NAME__   (default: loopback only)
#   SMOKE_UPSTREAM   default http://127.0.0.1:8765
#   SMOKE_API_KEY    researcher+ bearer key (never printed)
#   SMOKE_TIMEOUT    poll budget seconds (default 180)
#
# Exit codes: 0 all enabled checks passed; 1 a check failed; 2 usage/env error.
# The full-run check (4) proves the subprocess worker path end-to-end,
# including Python child spawn under the systemd sandbox. It does NOT
# prove R variants — see check 4b note in the runbook.

set -u -o pipefail

UPSTREAM="${SMOKE_UPSTREAM:-http://127.0.0.1:8765}"
BASE_URL="${SMOKE_BASE_URL:-}"
API_KEY="${SMOKE_API_KEY:-}"
TIMEOUT="${SMOKE_TIMEOUT:-180}"
FAIL=0

say()  { printf '[smoke] %s\n' "$*"; }
fail() { printf '[smoke] FAIL: %s\n' "$*" >&2; FAIL=1; }

command -v curl >/dev/null 2>&1 || { echo "curl is required" >&2; exit 2; }
command -v python3 >/dev/null 2>&1 || { echo "python3 is required (for JSON assertions)" >&2; exit 2; }

json_get() { # $1=json-on-stdin $2=dotted.path -> value or empty
  python3 -c 'import json,sys
doc=json.load(sys.stdin)
cur=doc
for part in sys.argv[1].split("."):
    if isinstance(cur,dict): cur=cur.get(part)
    else: cur=None
print("" if cur is None else cur)' "$1"
}

wait_ready() { # $1=url
  local url="$1" deadline=$(( $(date +%s) + 30 )) body
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if body="$(curl -fsS --max-time 5 "$url" 2>/dev/null)"; then
      printf '%s' "$body"; return 0
    fi
    sleep 2
  done
  return 1
}

say "1) loopback upstream readiness"
if ready_body="$(wait_ready "$UPSTREAM/v1/ready")"; then
  worker_online="$(printf '%s' "$ready_body" | json_get worker_online)"
  if [ "$worker_online" = "True" ]; then
    say "   /v1/ready ok, worker_online=true"
  else
    fail "/v1/ready reachable but worker_online=$worker_online (expected true; check --worker-scratch / journal)"
  fi
else
  fail "loopback upstream $UPSTREAM/v1/ready unreachable within 30s (systemctl status econointelli; journalctl -u econointelli -n 50)"
fi

if [ -n "$BASE_URL" ]; then
  say "2) public HTTPS vhost readiness ($BASE_URL)"
  if ready_body="$(wait_ready "$BASE_URL/v1/ready")"; then
    say "   public /v1/ready ok"
  else
    fail "public vhost $BASE_URL/v1/ready unreachable (nginx -t; TLS cert; DNS; Cloudflare origin rules)"
  fi
fi

# Authenticated checks need a key; without one we still pass checks 1/2/5.
if [ -z "$API_KEY" ]; then
  say "3-4) skipped (SMOKE_API_KEY unset) — set a researcher key to run the full upload->run smoke"
else
  EFFECTIVE_BASE="${BASE_URL:-$UPSTREAM}"
  auth=(-H "Authorization: Bearer $API_KEY")

  say "3) authenticated session + capabilities ($EFFECTIVE_BASE)"
  if sess="$(curl -fsS --max-time 15 "${auth[@]}" "$EFFECTIVE_BASE/v1/session" 2>/dev/null)"; then
    actor="$(printf '%s' "$sess" | json_get actor_id)"
    [ -n "$actor" ] || fail "/v1/session returned no actor_id"
    say "   session ok (actor present; value not printed)"
  else
    fail "/v1/session failed (key invalid/revoked? vhost stripping Authorization?)"
  fi
  if caps="$(curl -fsS --max-time 15 "${auth[@]}" "$EFFECTIVE_BASE/v1/capabilities" 2>/dev/null)"; then
    say "   capabilities ok (engines: $(printf '%s' "$caps" | json_get engines.python) python; full variant/R availability asserted in runbook step 8)"
  else
    fail "/v1/capabilities failed"
  fi

  say "4) upload -> run -> poll -> report (cross-section OLS fixture)"
  WORKDIR="$(mktemp -d)"
  trap 'rm -rf "$WORKDIR"' EXIT
  printf 'x,y,x1\n' > "$WORKDIR/t.csv"
  i=1; while [ "$i" -le 20 ]; do
    printf '%s,%s,%s\n' "$i" "$(python3 -c "import math;print(f'{math.sin($i)*2+$i*0.3:.4f}')")" "$i" >> "$WORKDIR/t.csv"
    i=$((i+1))
  done
  IDEM="smoke-upload-$(date +%s)-$$"
  if up="$(curl -fsS --max-time 60 "${auth[@]}" -H "Idempotency-Key: $IDEM" \
        -F "file=@$WORKDIR/t.csv;type=text/csv" \
        -F 'meta={"dataset_label":"smoke.csv","declared_encoding":"utf-8","decimal_separator":"."}' \
        "$EFFECTIVE_BASE/v1/datasets" 2>/dev/null)"; then
    dsv="$(printf '%s' "$up" | json_get dataset_version_id)"
    [ -n "$dsv" ] || fail "upload response carried no dataset_version_id"
  else
    fail "dataset upload failed"; dsv=""
  fi

  if [ -n "$dsv" ]; then
    IDEM_RUN="smoke-run-$(date +%s)-$$"
    if run="$(curl -fsS --max-time 60 "${auth[@]}" -H "Idempotency-Key: $IDEM_RUN" \
          -H 'Content-Type: application/json' \
          -d "{\"dataset_version_id\":\"$dsv\",\"model_variant_id\":\"ols\",\"data_type\":\"cross_section\",\"roles\":{\"dependent\":\"y\",\"regressors\":[\"x1\"]},\"settings\":{\"deterministic_terms\":[\"const\"]},\"preparation_policy\":{\"missing\":\"report_only\",\"outlier_screen\":\"flag_only\"}}" \
          "$EFFECTIVE_BASE/v1/runs" 2>/dev/null)"; then
      run_id="$(printf '%s' "$run" | json_get run_id)"
      [ -n "$run_id" ] || fail "run-create response carried no run_id"
    else
      fail "run creation failed"; run_id=""
    fi
  else
    run_id=""
  fi

  if [ -n "$run_id" ]; then
    deadline=$(( $(date +%s) + TIMEOUT )); status=""
    while [ "$(date +%s)" -lt "$deadline" ]; do
      if poll="$(curl -fsS --max-time 15 "${auth[@]}" "$EFFECTIVE_BASE/v1/runs/$run_id" 2>/dev/null)"; then
        status="$(printf '%s' "$poll" | json_get status)"
        case "$status" in
          succeeded|failed|cancelled) break ;;
        esac
      fi
      sleep 2
    done
    if [ "$status" = "succeeded" ]; then
      say "   run reached succeeded"
      if curl -fsS --max-time 30 "${auth[@]}" "$EFFECTIVE_BASE/v1/runs/$run_id/report?format=json" -o "$WORKDIR/report.json" 2>/dev/null; then
        say "   report rendered from stored records"
      else
        fail "report fetch failed for succeeded run"
      fi
    else
      fail "run did not reach succeeded within ${TIMEOUT}s (last status: ${status:-none}); check journal + scratch dir"
    fi
  fi
fi

say "5) dashboard live-mode root"
DASH_URL="${BASE_URL:-$UPSTREAM}"
if dash="$(curl -fsS --max-time 15 "$DASH_URL/" 2>/dev/null)"; then
  if printf '%s' "$dash" | grep -q "const APP_MODE_HINT = 'live';"; then
    say "   dashboard serves live mode"
  else
    fail "dashboard root did not contain the live-mode marker (preview leak or wrong vhost upstream)"
  fi
else
  fail "dashboard root unreachable at $DASH_URL/"
fi

if [ "$FAIL" -eq 0 ]; then
  say "SMOKE PASSED"
  exit 0
fi
say "SMOKE FAILED — see FAIL lines above; do not cut over on a failed smoke"
exit 1
