# RPC Endpoint Exposure Audit

> Updated: 2026-12-17. Scope: every HTTP surface shipped by the node process.

Three HTTP servers exist in the codebase; a fourth management surface is a
local CLI and deliberately has no HTTP transport.

## 1. Native node RPC (`src/yuki/native_rpc.py`)

| Route | Method | Sensitivity | Bind | Protection |
|-------|--------|-----------|------|-----------|
| `/health`, `/network` | GET | public read (O(1) status) | loopback | none (read-only) |
| `/head` | GET | public read (latest block view) | loopback | none (read-only) |
| `/block/{height}` | GET | public read | loopback | none (read-only) |
| `/account/{address}` | GET | public read (balance/nonce) | loopback | none (read-only) |
| `/transaction/{txid}` | GET | public read | loopback | none (read-only) |
| `/register` | POST | trusted write (account registration) | loopback | signature-proof; **new**: LAN token when bound beyond loopback |
| `/transfer` | POST | trusted write (signed transfer) | loopback | envelope signature; **new**: LAN token when bound beyond loopback |

Bind policy: `make_server` historically rejected any non-loopback address.
It now accepts `allow_non_loopback=True` **only together with `lan_token`**;
write endpoints then require the `X-Yuki-Lan-Token` header (constant-time
compare via `hmac.compare_digest`). Read endpoints remain open on such binds
so dashboards can poll them. Loopback binds behave exactly as before — the
VPS relay path (127.0.0.1:38025) is unchanged.

Caddy exposes only these read routes publicly at
`https://yuki.topofcloud.top/yuki-api/*`: `/health`, `/head`, `/block/…`,
`/account/…`, `/transaction/…` (method-restricted to GET by the Caddyfile
CORS header `GET, OPTIONS`; write POSTs are not proxied).

## 2. Text dispatch server (`src/yuki/text_dispatch.py`)

| Route | Method | Sensitivity | Bind | Protection |
|-------|--------|-----------|------|-----------|
| `/runtime` | GET | operator read | loopback; LAN opt-in | LAN token |
| `/bonds` | GET | operator read | loopback; LAN opt-in | LAN token |
| `/mining/job` | GET | worker read | loopback; LAN opt-in | account rate limit |
| `/text-audit-job` | GET | auditor read | loopback; LAN opt-in | account rate limit |
| `/text-task/{id}` | GET | worker read | loopback; LAN opt-in | read authorization + account limit |
| `/text-input/{digest}` | GET | worker read | loopback; LAN opt-in | read authorization + account limit |
| `/text-bisect-step*` | GET | auditor read | loopback; LAN opt-in | path validation |
| `/register`, `/transfer` (native passthrough) | POST | trusted write | inherited | signature; LAN token when server carries one |
| `/challenge` | POST | worker write | loopback; LAN opt-in | body validation + rate limit |
| `/text-commit` | POST | worker write | loopback; LAN opt-in | body validation + rate limit |
| `/text-result` | POST | worker write | loopback; LAN opt-in | evidence validation + rate limit |
| `/text-audit-verdict` | POST | auditor write | loopback; LAN opt-in | signature validation |
| `/promote-pending` | POST | admin write | loopback; LAN opt-in | LAN token |

Bind policy: loopback by default; `--allow-lan` opts into an RFC1918 bind and
**requires** `--lan-token-file` (server refuses to start otherwise). Sensitive
routes (`/runtime`, `/bonds`, `/promote-pending`, native write passthroughs)
fail closed with 401 when the server carries a token and the request lacks a
matching `X-Yuki-Lan-Token`.

## 3. Pool HTTP server ~~(`src/yuki/pool_http.py`)~~ — REMOVED

> **Note (v0.9):** `pool_http.py` and `pool.py` were removed as dead code. The active work-dispatch path is `text_dispatch.py` / `TextCoordinator`, accessed via `node_cli.py --text-dispatch`. The routes below are retained for historical reference only; they are no longer in the codebase.

| Route | Method | Sensitivity | Bind | Protection |
|-------|--------|-----------|------|-----------|
| `/health` | GET | public read | loopback | none |
| `/task/{id}?account=` | GET | worker read | loopback | account lookup (403 unknown account) |
| `/share` | POST | worker write | loopback | share signature validation |

Bind policy: caller-supplied host, no built-in LAN mode. Deployment binds it
to loopback only; if it is ever exposed beyond loopback, add the same LAN
token gate before any such deployment (not currently reachable externally).

## 4. Management CLI (`src/yuki/node_cli.py`) — no HTTP surface

`produce-block`, `seal-window`, `advance-test-clock`, `resolve-disputes`,
`register-text-task`, `serve` are process-local commands guarded by the
producer backup password and an on-disk process lock. There is no network path
to them; this is the intended admin boundary. (The manual clock commands are
superseded for utc-clock nodes by wall-time day advancement.)

## Residual risks / follow-ups

- The LAN token is a shared secret, not per-client identity; rotate it and
  keep the token file mode 0600. Per-client keys belong to mainnet hardening.
- Read endpoints reflect balances including accepted-but-unmined
  transactions; document this to integrators (already noted in module header).
- If the pool server is ever bound beyond loopback, it needs the same token
  gate before that bind is allowed.
