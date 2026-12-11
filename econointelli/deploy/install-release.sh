#!/usr/bin/env bash
# EconoIntelliPlatform — staged install + atomic cutover + rollback.
#
# Run as root ON the VPS (after the tarball + .sha256 have been shipped and
# verified). Layout (all paths created here; nothing pre-existing is
# overwritten except the `current` symlink flip):
#
#   /opt/econointelli/releases/<id>/        staged tree (immutable)
#   /opt/econointelli/releases/<id>/venv/   CPython 3.12 venv from the lock
#   /opt/econointelli/current -> releases/<id>   (atomic symlink flip)
#   /var/lib/econointelli/                  persistent state (SQLite + blobs)
#   /run/econointelli/worker-scratch/       per-attempt scratch (RuntimeDirectory)
#   /etc/systemd/system/econointelli.service     rendered from the template
#   /etc/nginx/conf.d/econointelli.conf          rendered dedicated vhost
#
# Usage:
#   sudo bash install-release.sh <tarball> <release-id> \
#       --server-name <dns> --cert <fullchain> --key <keyfile> \
#       [--tenant <id> --actor <id>] [--with-r] [--rscript /usr/bin/Rscript]
#
# Bootstrap: when --tenant/--actor are given AND the store is fresh, this
# script runs deploy/bootstrap_admin.py once and prints the key to the
# terminal (operator copies it into a password manager immediately). On
# later releases the same command is a no-op refusal (BOOTSTRAP_CLOSED) —
# that is expected and non-fatal.
#
# Rollback (code only; state is forward-compatible by design — see RUNBOOK):
#   sudo bash install-release.sh --rollback [<previous-release-id>]
# flips `current` back, re-renders the unit if needed, restarts, and
# re-runs the readiness check. State/blobs are NEVER deleted by rollback.

set -eu -o pipefail

APP_USER="econointelli"
APP_GROUP="econointelli"
OPT_ROOT="/opt/econointelli"
RELEASES_DIR="$OPT_ROOT/releases"
CURRENT_LINK="$OPT_ROOT/current"
STATE_DIR="/var/lib/econointelli"
UNIT_PATH="/etc/systemd/system/econointelli.service"
NGINX_CONF="/etc/nginx/conf.d/econointelli.conf"
UPSTREAM_PORT="8765"

TARBALL=""; RELEASE_ID=""
SERVER_NAME=""; CERT=""; KEY=""
TENANT=""; ACTOR=""; WITH_R=0; RSCRIPT_PATH=""
ROLLBACK=0; ROLLBACK_ID=""

die() { printf 'install-release: %s\n' "$*" >&2; exit 1; }
need_root() { [ "$(id -u)" -eq 0 ] || die "must run as root (sudo)."; }

parse_args() {
  local positional=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --server-name) SERVER_NAME="${2:?--server-name needs a value}"; shift 2 ;;
      --cert) CERT="${2:?--cert needs a value}"; shift 2 ;;
      --key)  KEY="${2:?--key needs a value}"; shift 2 ;;
      --tenant) TENANT="${2:?--tenant needs a value}"; shift 2 ;;
      --actor)  ACTOR="${2:?--actor needs a value}"; shift 2 ;;
      --rscript) RSCRIPT_PATH="${2:?--rscript needs a value}"; shift 2 ;;
      --with-r) WITH_R=1; shift ;;
      --rollback) ROLLBACK=1; shift ;;
      --help|-h)
        sed -n '2,30p' "$0"; exit 0 ;;
      --*) die "unknown option: $1" ;;
      *) positional+=("$1"); shift ;;
    esac
  done
  if [ "$ROLLBACK" -eq 1 ]; then
    ROLLBACK_ID="${positional[0]:-}"
    return
  fi
  [ "${#positional[@]}" -eq 2 ] || die "usage: install-release.sh <tarball> <release-id> --server-name <dns> --cert <chain> --key <key> [--tenant T --actor A] [--with-r]"
  TARBALL="${positional[0]}"; RELEASE_ID="${positional[1]}"
}

assert_boring_id() {
  case "$1" in
    *[!A-Za-z0-9._-]*|'') die "invalid release id: $1" ;;
  esac
}

ensure_user_dirs() {
  id "$APP_USER" >/dev/null 2>&1 || \
    useradd --system --home-dir "$STATE_DIR" --shell /usr/sbin/nologin "$APP_USER"
  mkdir -p "$RELEASES_DIR" "$STATE_DIR/state" "$STATE_DIR/blobs"
  chown -R "$APP_USER:$APP_GROUP" "$STATE_DIR"
  chmod 0700 "$STATE_DIR"
  # Releases are root-owned read-only trees; the service user only reads.
  chown -R root:root "$OPT_ROOT" 2>/dev/null || true
}

render_unit() { # $1 = release dir (its venv python + tree root)
  local rel="$1"
  local py="$rel/venv/bin/python"
  [ -x "$py" ] || die "venv python missing at $py (build the venv first)"
  local tmp; tmp="$(mktemp)"
  # CURRENT_LINK is the stable path the unit references, so a rollback is a
  # symlink flip + restart with no unit rewrite. The python path goes
  # through the same symlink for the same reason.
  sed \
    -e "s#__PYTHON__#$CURRENT_LINK/venv/bin/python#g" \
    -e "s#__APP_ROOT__#$CURRENT_LINK#g" \
    "$rel/deploy/econointelli.service" > "$tmp"
  if [ -n "$RSCRIPT_PATH" ]; then
    sed -i "s#__RSCRIPT__#$RSCRIPT_PATH#g" "$tmp"
    # Uncomment the ECONO_RSCRIPT line when a path was supplied.
    sed -i 's|^#Environment=ECONO_RSCRIPT=|Environment=ECONO_RSCRIPT=|' "$tmp"
  else
    sed -i '/__RSCRIPT__/d; /^#ECONO_RSCRIPT placeholder/d' "$tmp"
  fi
  # R package library override only when explicitly requested via env;
  # otherwise the app's default discovery (system lib / R_LIBS_USER unset).
  if [ -n "${R_LIBS_USER_OVERRIDE:-}" ]; then
    sed -i "s#__R_LIBS_USER__#$R_LIBS_USER_OVERRIDE#g" "$tmp"
    sed -i 's|^#Environment=R_LIBS_USER=|Environment=R_LIBS_USER=|' "$tmp"
  else
    sed -i '/__R_LIBS_USER__/d' "$tmp"
  fi
  # Placeholder check targets __UPPER_SNAKE__ tokens on non-comment lines
  # (comments legitimately mention e.g. __pycache__ / __main__.py).
  grep -v '^[[:space:]]*#' "$tmp" | grep -q '__[A-Z_]*__' && die "unrendered placeholder remains in unit (see $tmp)" || true
  install -m 0644 "$tmp" "$UNIT_PATH"
  rm -f "$tmp"
}

render_nginx() { # $1 = release dir
  local rel="$1"
  [ -n "$SERVER_NAME" ] || die "--server-name is required for a fresh install"
  [ -f "$CERT" ] || die "certificate not found: $CERT"
  [ -f "$KEY" ] || die "key not found: $KEY"
  local tmp; tmp="$(mktemp)"
  sed \
    -e "s#__SERVER_NAME__#$SERVER_NAME#g" \
    -e "s#__CERT__#$CERT#g" \
    -e "s#__KEY__#$KEY#g" \
    -e "s#__UPSTREAM_PORT__#$UPSTREAM_PORT#g" \
    "$rel/deploy/nginx-econointelli.conf.template" > "$tmp"
  grep -v '^[[:space:]]*#' "$tmp" | grep -q '__[A-Z_]*__' && die "unrendered placeholder remains in nginx conf (see $tmp)" || true
  # Stage the entire rendered Nginx file outside conf.d for validation.
  # The previous dedicated vhost is restored if nginx rejects it.
  local candidate="$NGINX_CONF.candidate.$$"
  cp "$tmp" "$candidate"
  rm -f "$tmp"
  local included=0
  if [ -f "$NGINX_CONF" ]; then
    local backup="$NGINX_CONF.before-$RELEASE_ID"
    cp -a "$NGINX_CONF" "$backup"
    included=1
  fi
  mv "$candidate" "$NGINX_CONF"
  if ! nginx -t; then
    if [ "$included" -eq 1 ]; then
      cp -a "$NGINX_CONF.before-$RELEASE_ID" "$NGINX_CONF"
    else
      rm -f "$NGINX_CONF"
    fi
    nginx -t || die "could not restore the previous Nginx configuration"
    die "new Nginx vhost rejected; previous configuration retained"
  fi
}

build_venv() { # $1 = release dir
  local rel="$1"
  local py312="" cand
  for cand in python3.12 /usr/bin/python3.12 /usr/local/bin/python3.12; do
    if command -v "$cand" >/dev/null 2>&1; then py312="$cand"; break; fi
  done
  [ -n "$py312" ] || die "CPython 3.12 not found (install python3.12 + venv/ensurepip first; see RUNBOOK prerequisites)"
  "$py312" -m venv "$rel/venv"
  "$rel/venv/bin/python" -m pip install --upgrade pip
  # Hash-locked install: --require-hashes is mandatory with the bundled
  # lock. --only-binary :all: matches how the lock was resolved; if a
  # platform wheel is ever missing this fails loudly instead of building
  # from source silently.
  "$rel/venv/bin/python" -m pip install \
    --require-hashes --only-binary :all: \
    -r "$rel/deploy/requirements.lock.txt"
  "$rel/venv/bin/python" -m pip check
}

wait_ready() {
  local deadline=$(( $(date +%s) + 60 ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if curl -fsS --max-time 5 "http://127.0.0.1:$UPSTREAM_PORT/v1/ready" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  return 1
}

activate() { # $1 = release dir
  local rel="$1"
  # Atomic flip: create temp symlink then rename over `current`.
  ln -sfn "$rel" "$CURRENT_LINK.tmp.$$"
  mv -Tf "$CURRENT_LINK.tmp.$$" "$CURRENT_LINK"
  systemctl daemon-reload
  systemctl enable econointelli.service >/dev/null 2>&1 || true
  systemctl restart econointelli.service
  wait_ready || die "service did not become ready on http://127.0.0.1:$UPSTREAM_PORT/v1/ready within 60s (journalctl -u econointelli -n 100)"
}

check_r() {
  command -v Rscript >/dev/null 2>&1 || command -v R >/dev/null 2>&1 || true
  local rs="${RSCRIPT_PATH:-}"
  if [ -z "$rs" ]; then rs="$(command -v Rscript || true)"; fi
  if [ -z "$rs" ]; then
    printf 'install-release: WARNING no Rscript found; R variants will report unavailable (r_runtime_unavailable). Install R + pinned packages (RUNBOOK) or pass --rscript.\n' >&2
    return
  fi
  "$rs" --version >/dev/null 2>&1 || die "Rscript at $rs does not run"
  # Package presence is advisory here; the app probes honestly and marks
  # R variants unavailable if a package is missing. Fail only if the
  # operator explicitly asked for R and a core package is absent.
  if [ "$WITH_R" -eq 1 ]; then
    local missing="" pkg
    for pkg in jsonlite AER vars urca panelvar lme4 strucchange sandwich lmtest plm quantreg rugarch; do
      "$rs" -e "quit(status=ifelse(requireNamespace('$pkg',quietly=TRUE),0,1))" >/dev/null 2>&1 || missing="$missing $pkg"
    done
    [ -z "$missing" ] || die "R present but packages missing:$missing (see RUNBOOK R provisioning)"
    printf 'install-release: Rscript + required packages present.\n'
  fi
}

do_install() {
  need_root
  [ -f "$TARBALL" ] || die "tarball not found: $TARBALL"
  [ -f "$TARBALL.sha256" ] || die "checksum file not found: $TARBALL.sha256"
  assert_boring_id "$RELEASE_ID"
  command -v nginx >/dev/null 2>&1 || die "nginx not found on PATH (install nginx 1.31.x first)"
  command -v systemctl >/dev/null 2>&1 || die "systemctl not found (this installer targets systemd hosts)"
  command -v curl >/dev/null 2>&1 || die "curl required"

  # Verify before touching anything else.
  ( cd "$(dirname "$TARBALL")" && sha256sum -c "$(basename "$TARBALL").sha256" )

  ensure_user_dirs
  local rel="$RELEASES_DIR/$RELEASE_ID"
  [ -e "$rel" ] && die "release already staged: $rel (pick a new id or roll back)"
  tar -xzf "$TARBALL" -C "$RELEASES_DIR"
  local staged="$RELEASES_DIR/econointelli-$RELEASE_ID"
  [ -d "$staged" ] || die "unexpected tarball layout (expected econointelli-$RELEASE_ID/)"
  # The tarball top dir is econointelli-<id>; rename to the bare id dir.
  # (Do NOT pre-create $rel: `mv staged rel` into an existing dir would
  # nest it as rel/econointelli-<id>/ instead of renaming.)
  mv "$staged" "$rel"
  chown -R root:root "$rel"
  find "$rel" -type d -exec chmod 0755 {} +
  find "$rel" -type f -exec chmod 0644 {} +

  build_venv "$rel"

  # Smoke the staged tree directly (loopback, throwaway store/scratch)
  # BEFORE flipping `current`: a broken venv/import must never cut over.
  local smoke_store smoke_scratch smoke_pid
  smoke_store="$(mktemp -d)"; smoke_scratch="$(mktemp -d)"
  # Port 18765 avoids colliding with a live instance during staging.
  # Run from the release root so `econo` resolves (same as the unit's
  # WorkingDirectory); the installer's cwd is arbitrary.
  ( cd "$rel" && "$rel/venv/bin/python" -m econo --host 127.0.0.1 --port 18765 \
    --store-root "$smoke_store" --worker-scratch "$smoke_scratch" \
    >"$smoke_store/smoke.log" 2>&1 ) &
  smoke_pid=$!
  local ok=0 tries=0
  while [ "$tries" -lt 30 ]; do
    if curl -fsS --max-time 3 http://127.0.0.1:18765/v1/ready >/dev/null 2>&1; then ok=1; break; fi
    tries=$((tries+1)); sleep 1
  done
  kill "$smoke_pid" >/dev/null 2>&1 || true; wait "$smoke_pid" 2>/dev/null || true
  rm -rf "$smoke_store" "$smoke_scratch"
  [ "$ok" -eq 1 ] || die "staged-tree smoke failed (see journal/manual run); live release untouched"

  check_r
  render_unit "$rel"
  render_nginx "$rel"
  activate "$rel"
  systemctl reload nginx || die "Nginx config tested but reload failed; investigate without restarting unrelated vhosts"

  # First-admin bootstrap (fresh stores only; safe no-op refusal later).
  if [ -n "$TENANT" ] && [ -n "$ACTOR" ]; then
    printf 'Bootstrap: minting first tenant_admin for tenant=%s actor=%s (printed once)...\n' "$TENANT" "$ACTOR"
    if sudo -u "$APP_USER" "$rel/venv/bin/python" "$rel/deploy/bootstrap_admin.py" \
         --store-root "$STATE_DIR" --tenant "$TENANT" --actor "$ACTOR"; then
      printf 'Copy the key above into your password manager NOW; it is shown once.\n'
    else
      printf 'Bootstrap skipped/refused (tenant likely already has keys). Existing keys unaffected.\n' >&2
    fi
  fi

  printf 'Installed release %s -> %s\n' "$RELEASE_ID" "$CURRENT_LINK"
  printf 'Service: systemctl status econointelli | journalctl -u econointelli -f\n'
  printf 'Then run deploy/smoke.sh with SMOKE_API_KEY set (RUNBOOK step 8).\n'
}

do_rollback() {
  need_root
  [ -d "$RELEASES_DIR" ] || die "no releases dir at $RELEASES_DIR"
  local target=""
  if [ -n "$ROLLBACK_ID" ]; then
    assert_boring_id "$ROLLBACK_ID"; target="$RELEASES_DIR/$ROLLBACK_ID"
  else
    # Default: newest staged release that is not the current one.
    local cur; cur="$(basename "$(readlink -f "$CURRENT_LINK" 2>/dev/null || echo none)")"
    target="$(ls -1dt "$RELEASES_DIR"/*/ 2>/dev/null | grep -v "/$cur/" | head -n1 || true)"
    target="${target%/}"
  fi
  [ -n "$target" ] && [ -d "$target" ] || die "rollback target not found: ${target:-<none>} (list $RELEASES_DIR)"
  printf 'Rolling back to %s (code only; /var/lib/econointelli state is kept)\n' "$target"
  # The unit references CURRENT_LINK, so this is symlink + restart only.
  render_unit "$target" || die "cannot render unit for rollback target"
  activate "$target"
  printf 'Rollback complete: %s\n' "$target"
  printf 'NOTE: if the newer release migrated state incompatibly, restore the pre-upgrade state backup (RUNBOOK rollback) — code rollback alone cannot undo a schema/data migration.\n'
}

parse_args "$@"
if [ "$ROLLBACK" -eq 1 ]; then do_rollback; else do_install; fi
