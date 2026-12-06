#!/usr/bin/env bash
# Idempotent installer for the Yuki dashboard on yuki.topofcloud.top.
# Backs up the existing Caddy/nginx configuration and static sites first.
set -euo pipefail

STAMP="$(date -u +%Y%m%d-%H%M%S)"
PAYLOAD_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_DIR="/opt/yuki-web"
DOMAIN="yuki.topofcloud.top"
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
    tar czf "$BACKUP_DIR/configs.tar.gz" -C / \
        etc/caddy etc/nginx/nginx.conf etc/nginx/sites-enabled etc/nginx/sites-available \
        etc/systemd/system/topofcloud-shop.service etc/systemd/system/aerovpn-api.service \
        2>/dev/null || true
    tar czf "$BACKUP_DIR/static-sites.tar.gz" -C / \
        var/www/transformers var/www/topofcloud opt/topofcloud-shop/public usr/share/caddy \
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
    /usr/bin/python3 - "$VENDOR" <<'PY'
import io
import json
import sys
import urllib.request
import zipfile

vendor = sys.argv[1]
meta = json.load(urllib.request.urlopen("https://pypi.org/pypi/dilithium-py/json", timeout=30))
candidates = [u for u in meta["urls"] if u["filename"].endswith(".whl")]
candidates.sort(key=lambda u: ("py3-none-any" not in u["filename"], u["filename"]))
if not candidates:
    raise SystemExit("no wheel published for dilithium-py")
chosen = candidates[0]
data = urllib.request.urlopen(chosen["url"], timeout=90).read()
with zipfile.ZipFile(io.BytesIO(data)) as archive:
    archive.extractall(vendor)
print(f"vendored {chosen['filename']} ({len(data)} bytes)")
PY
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
