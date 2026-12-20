#!/usr/bin/env bash
# Idempotent installer for the Yuki dashboard on yukiainetwork.com.
# Backs up the existing Caddy/nginx configuration and static sites first.
set -euo pipefail

STAMP="$(date -u +%Y%m%d-%H%M%S)"
PAYLOAD_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_DIR="/opt/yuki-web"
DOMAIN="yukiainetwork.com"
PORT="8010"
BACKUP_DIR="/root/backups/yuki-${STAMP}"

section() { printf '\n== %s ==\n' "$*"; }

section "1/6 backup existing configuration"
if [ "${SKIP_BACKUP:-0}" = "1" ]; then
    echo "backup skipped (SKIP_BACKUP=1); existing backups:"
    ls -1d /root/backups/yuki-* 2>/dev/null | tail -3 || true
else
    mkdir -p "$BACKUP_DIR"
    if [ -f /etc/caddy/Caddyfile ]; then
        cp -a /etc/caddy/Caddyfile "$BACKUP_DIR/Caddyfile.bak"
    fi
    # Back up only the generic web-facing configuration.  Do not enumerate
    # unrelated services or private application directories in this public
    # installer.
    tar czf "$BACKUP_DIR/configs.tar.gz" -C / \
        etc/caddy etc/nginx \
        2>/dev/null || true
    tar czf "$BACKUP_DIR/static-sites.tar.gz" -C / \
        var/www usr/share/caddy \
        2>/dev/null || true
    systemctl list-units --type=service --state=running --no-pager \
        > "$BACKUP_DIR/running-services.txt" 2>/dev/null || true
    ss -tlnp > "$BACKUP_DIR/listening.txt" 2>/dev/null || true
    caddy list-modules > "$BACKUP_DIR/caddy-modules.txt" 2>/dev/null || true
    echo "backup written to $BACKUP_DIR"
    ls -lh "$BACKUP_DIR"
fi

section "2/6 system user and application tree"
if ! id -u yuki >/dev/null 2>&1; then
    useradd --system --home "$APP_DIR" --shell /usr/sbin/nologin --user-group yuki
    echo "created system user yuki"
fi
install -d -o root -g root -m 0755 "$APP_DIR"
find "$APP_DIR" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
tar xzf "$PAYLOAD_DIR/payload.tar.gz" -C "$APP_DIR"
chmod 0755 "$APP_DIR/run.sh" "$APP_DIR/app.py"
chmod 0644 "$APP_DIR/snapshot.json" "$APP_DIR/requirements.txt"
chmod -R a+rX "$APP_DIR/src"
echo "installed $(find "$APP_DIR" -type f | wc -l) files into $APP_DIR"

section "3/6 python dependencies (vendored, no pip on this host)"
VENDOR="$APP_DIR/vendor"
install -d -m 0755 "$VENDOR"
if /usr/bin/python3 -c 'import dilithium_py' >/dev/null 2>&1; then
    echo "dilithium_py already available system-wide"
else
    DILITHIUM_VERSION="1.5.1"
    DILITHIUM_SHA256="21ab0cbd56e959d22b9dca59bd8af0e2a6f73703b14ad71d483ecf70438c73d7"
    DILITHIUM_WHEEL="dilithium_py-${DILITHIUM_VERSION}-py3-none-any.whl"
    DILITHIUM_URL="https://files.pythonhosted.org/packages/90/a2/2b9d0ce0ae5354145664e10252bb87488592bbbfb58e2c8883ce35231b6c/${DILITHIUM_WHEEL}"
    TMP_WHEEL="$(mktemp)"
    trap 'rm -f "$TMP_WHEEL"' EXIT
    curl -fsSL --max-time 120 "$DILITHIUM_URL" -o "$TMP_WHEEL"
    printf '%s  %s\n' "$DILITHIUM_SHA256" "$TMP_WHEEL" | sha256sum -c -
    /usr/bin/python3 - "$TMP_WHEEL" "$VENDOR" <<'PY'
import sys
import zipfile
wheel, vendor = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(wheel) as archive:
    for name in archive.namelist():
        if name.startswith("/") or ".." in name.split("/"):
            raise SystemExit(f"unsafe wheel member: {name}")
    archive.extractall(vendor)
PY
    rm -f "$TMP_WHEEL"
    trap - EXIT
    echo "vendored $DILITHIUM_WHEEL (sha256 pinned)"
fi
chmod -R a+rX "$VENDOR"
/usr/bin/python3 -c 'import sys; sys.path.insert(0, "'"$VENDOR"'"); import dilithium_py; print("dilithium_py import ok")' || \
    echo "WARNING: dilithium_py unavailable; dashboard will serve the snapshot"

section "4/6 systemd unit"
install -m 0644 "$APP_DIR/yuki-web.service" /etc/systemd/system/yuki-web.service
systemctl daemon-reload
systemctl enable yuki-web.service >/dev/null 2>&1 || true
systemctl restart yuki-web.service
sleep 2
systemctl --no-pager --lines=5 status yuki-web.service || true
curl -fsS "http://127.0.0.1:${PORT}/healthz" && echo "health check ok"

section "5/6 caddy site"
if grep -q "$DOMAIN" /etc/caddy/Caddyfile; then
    echo "site block already present, leaving Caddyfile untouched"
else
    cp -a /etc/caddy/Caddyfile "/etc/caddy/Caddyfile.before-yuki-${STAMP}"
    cat >> /etc/caddy/Caddyfile <<EOF

# ---------- Yuki AI Network dashboard (simulation) ----------
$DOMAIN {
	encode zstd gzip

	header {
		X-Content-Type-Options "nosniff"
		X-Frame-Options "DENY"
		Referrer-Policy "strict-origin-when-cross-origin"
		Permissions-Policy "geolocation=(), microphone=(), camera=()"
		Content-Security-Policy "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; base-uri 'self'; frame-ancestors 'none'"
		Strict-Transport-Security "max-age=31536000"
		-Server
	}

	# Block node-internal management paths that belong only on the
	# dispatch server (never served by this dashboard app).  Listed
	# here as defence-in-depth: even if the two services share a vhost
	# or Caddy is reconfigured to also proxy the dispatch port, these
	# paths are never publicly reachable.
	@management path /runtime /bonds /runtime/* /bonds/*
	respond @management 404

	reverse_proxy 127.0.0.1:$PORT
}
EOF
    echo "appended site block for $DOMAIN"
fi

if caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile 2>&1 | tail -3; then
    systemctl reload caddy
    echo "caddy reloaded"
else
    echo "ERROR: Caddyfile failed validation; restoring backup and not reloading"
    cp -a "$BACKUP_DIR/Caddyfile.bak" /etc/caddy/Caddyfile
    exit 1
fi

section "6/6 verification"
sleep 3
curl -fsS -o /dev/null -w "local  http  %{http_code}\n" "http://127.0.0.1:${PORT}/" || true
curl -sS -o /dev/null -L -w "public http  %{http_code} (after redirects)\n" -H "Host: $DOMAIN" "http://127.0.0.1/" || true
ss -tlnp | grep -E ":($PORT|80|443)\b" || true
printf '\nDone. Backup: %s\n' "$BACKUP_DIR"
