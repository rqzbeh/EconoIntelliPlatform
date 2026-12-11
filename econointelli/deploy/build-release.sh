#!/usr/bin/env bash
# EconoIntelliPlatform — build a staged, versioned release tree.
#
# Run on the build host (or on the VPS into a staging dir — never in-place
# over the live tree). Produces:
#   <out>/econointelli-<release-id>.tar.gz      source snapshot (no venv,
#                                               no data, no secrets)
#   <out>/econointelli-<release-id>.tar.gz.sha256
#   <out>/requirements.lock.txt                 verbatim copy for the record
#
# The release id defaults to UTC timestamp + short content hash of the
# tree, so two builds of the same tree collide deterministically (good for
# reproducibility checks) and different trees never share an id.
#
# Usage:
#   bash deploy/build-release.sh [/path/to/output/dir] [release-id]
# Env:
#   PYTHON_BIN   interpreter for the hash step (default: python3)
#
# What goes in: econo/ package, dashboard.html, requirements.in,
# runtime-versions.md, deploy/ (this dir, minus build outputs), pytest.ini
# and tests/ are EXCLUDED from the runtime tarball (kept in the repo; the
# VPS never needs them). __pycache__/.pytest_cache are excluded everywhere.

set -eu -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"          # econointelli/
OUT_DIR="${1:-$APP_ROOT/dist}"
RELEASE_ID="${2:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "python not found: $PYTHON_BIN" >&2; exit 2; }
command -v tar >/dev/null 2>&1 || { echo "tar is required" >&2; exit 2; }

# --- deterministic-ish tree hash (file list + contents, sorted) -------------
HASH="$("$PYTHON_BIN" - "$APP_ROOT" <<'PY'
import hashlib, pathlib, sys
root = pathlib.Path(sys.argv[1])
skip_dirs = {"__pycache__", ".pytest_cache", "venv", ".venv", "dist"}
h = hashlib.sha256()
files = sorted(
    p for p in root.rglob("*")
    if p.is_file() and not any(part in skip_dirs for part in p.relative_to(root).parts)
    and p.suffix != ".pyc"
)
for p in files:
    rel = p.relative_to(root).as_posix()
    h.update(rel.encode())
    h.update(p.read_bytes())
print(h.hexdigest()[:12])
PY
)"

if [ -z "$RELEASE_ID" ]; then
  RELEASE_ID="$(date -u +%Y%m%dT%H%M%SZ)-$HASH"
fi

# Release ids are used as directory names on the VPS — keep them boring.
case "$RELEASE_ID" in
  *[!A-Za-z0-9._-]*|'') echo "invalid RELEASE_ID: $RELEASE_ID" >&2; exit 2 ;;
esac

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
PKG="$STAGE/econointelli-$RELEASE_ID"
mkdir -p "$PKG"

# Copy the runtime tree (explicit list beats a glob: nothing surprising
# ships, and the VPS install script can verify the same list).
cp -R "$APP_ROOT/econo" "$PKG/econo"
cp "$APP_ROOT/dashboard.html" "$PKG/dashboard.html"
cp "$APP_ROOT/requirements.in" "$PKG/requirements.in"
cp "$APP_ROOT/runtime-versions.md" "$PKG/runtime-versions.md"
cp -R "$APP_ROOT/deploy" "$PKG/deploy"
# Drop any local build outputs / caches from the staged copy.
find "$PKG" -name "__pycache__" -type d -prune -exec rm -rf {} +
find "$PKG" -name "*.pyc" -delete
rm -rf "$PKG/deploy/dist" 2>/dev/null || true

cp "$APP_ROOT/deploy/requirements.lock.txt" "$OUT_DIR/requirements.lock.txt"
printf '%s\n' "$RELEASE_ID" > "$PKG/RELEASE_ID.txt"
printf '%s\n' "$HASH" > "$PKG/TREE_SHA256.txt"
printf '%s\n' "requirements.lock.txt (Linux x86_64, CPython 3.12, hash-locked) is bundled in deploy/ and must be installed with --require-hashes" > "$PKG/RELEASE-NOTES.txt"

TARBALL="$OUT_DIR/econointelli-$RELEASE_ID.tar.gz"
# --sort=name + fixed owner/mtime keep rebuilds byte-stable for the same
# tree (tar >= 1.28 supports --sort; degrade loudly otherwise).
if tar --help 2>/dev/null | grep -q -- '--sort'; then
  tar --sort=name --owner=0 --group=0 --numeric-owner \
      --mtime='2020-01-01 00:00:00 UTC' \
      -czf "$TARBALL" -C "$STAGE" "econointelli-$RELEASE_ID"
else
  tar -czf "$TARBALL" -C "$STAGE" "econointelli-$RELEASE_ID"
fi

( cd "$OUT_DIR" && sha256sum "econointelli-$RELEASE_ID.tar.gz" \
    > "econointelli-$RELEASE_ID.tar.gz.sha256" )

printf 'release_id=%s\ntarball=%s\nsha256_file=%s\ntree_hash=%s\n' \
  "$RELEASE_ID" "$TARBALL" "$TARBALL.sha256" "$HASH"
printf 'Next: ship tarball + .sha256 to the VPS, verify, then deploy/install-release.sh (RUNBOOK.md steps 4-6).\n'
