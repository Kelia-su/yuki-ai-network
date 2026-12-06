# Dashboard deployment

The read-only dashboard that answers `yuki.topofcloud.top` (Section 22's
"issuance dashboard" and "contribution dashboard" pages), plus everything needed
to rebuild it.

It runs the prototype in-process, so the numbers on the page come from the same
code the tests exercise — not from a hand-maintained HTML file.

## What is on the server

| Path | Purpose |
| --- | --- |
| `/opt/yuki-web/app.py` | stdlib HTTP server, renders `/`, `/api/state`, `/healthz` |
| `/opt/yuki-web/src/yuki` | copy of this repository's package |
| `/opt/yuki-web/vendor` | vendored `dilithium-py` wheel (host has no pip) |
| `/opt/yuki-web/snapshot.json` | fallback state if live computation fails |
| `/etc/systemd/system/yuki-web.service` | unit, runs as user `yuki`, 256 MiB cap |
| `/etc/caddy/Caddyfile` | site block for `yuki.topofcloud.top` |

The service listens on `127.0.0.1:8010`; Caddy terminates TLS (automatic
Let's Encrypt) and adds HSTS/CSP headers. The unit runs with
`ProtectSystem=strict`, `NoNewPrivileges`, no writable paths and
`MemoryMax=256M`, because the host is a 1.2 GiB box shared with unrelated
services.

## Deploy / update

```bash
# on the machine you are deploying from
deploy/web/pack.sh                      # -> deploy/web/payload.tar.gz
scp deploy/web/payload.tar.gz deploy/web/install.sh root@HOST:/root/yuki-deploy/
ssh root@HOST 'bash /root/yuki-deploy/install.sh'
```

`install.sh` is idempotent. On every run it:

1. backs up `/etc/caddy/Caddyfile`, nginx config, running units, listening
   sockets and the static sites into `/root/backups/yuki-<timestamp>/`
   (skip with `SKIP_BACKUP=1`);
2. reinstalls `/opt/yuki-web` from the payload;
3. vendors `dilithium-py` if the system Python lacks it;
4. reinstalls and restarts `yuki-web.service`;
5. appends the Caddy site block **only if absent**, then runs
   `caddy validate` before reloading — a failed validation restores the backup
   and exits non-zero without reloading.

It never edits other site blocks and never stops unrelated services.

## Verify

```bash
curl -fsS http://127.0.0.1:8010/healthz
curl -fsS https://yuki.topofcloud.top/api/state | head -c 400
systemctl status yuki-web.service --no-pager
journalctl -u yuki-web.service -n 30 --no-pager
```

Expected `mode` in `/api/state` is `live`. If it says `snapshot`, the page still
renders but live computation failed; the reason is shown in the page footer and
in the journal.

## Rollback

```bash
systemctl disable --now yuki-web.service
rm -f /etc/systemd/system/yuki-web.service && systemctl daemon-reload
cp /root/backups/yuki-<timestamp>/Caddyfile.bak /etc/caddy/Caddyfile
caddy validate --config /etc/caddy/Caddyfile && systemctl reload caddy
```

Removing the site block is enough to take the page offline; nothing else on the
host depends on `/opt/yuki-web`.

## Security notes

* No input is accepted: every route is a `GET` and the handler ignores request
  bodies. There is no upload, no session, no cookie and no database.
* The service runs as an unprivileged system user with no home directory and no
  write access.
* The Caddyfile backup from before the first deployment is kept in
  `/root/backups/`. If the host's Caddyfile is edited by hand later, re-check
  that the Yuki block was not duplicated (`grep -c yuki.topofcloud.top`).
* This dashboard shows simulation output only. Test YUKI has no value.
