# Operator scripts

Consolidated operator tooling for the tYuki testnet. All credentials come from environment variables — nothing is hardcoded in these scripts.

## testnet_admin.py — consolidated admin tool

Supersedes the one-off VPS scripts (`settle_now.py`, `settle_final.py`, `check_seal.py`, `settle2.py`, `settle3.py`, `settle4.py`) that previously lived in `/srv/yuki-testnet/`. Those server-side throwaway scripts should be deleted from the VPS when convenient — every durable operation they encoded is available here as a subcommand.

Required environment variables:

    export YUKI_VPS_HOST=<VPS_IP>
    export YUKI_VPS_USER=root
    export YUKI_VPS_PASSWORD=...          # or YUKI_VPS_KEY for a key file
    export YUKI_NODE_PASSWORD=...

Subcommands drive `yuki.node_cli` over SSH on the remote node, mirroring the lifecycle handling of `testnet_settle.py`:

| Subcommand | Purpose |
|---|---|
| `status` | Chain height, day, work and reward counts |
| `produce-blocks --count N` | Produce N confirmation blocks (finalises rewards) |
| `resolve-disputes --day D` | Mark a test day's disputes resolved via node_cli |
| `ensure-dispute-row --day D` | Idempotently insert the resolved `disputes` row that `seal-window` requires |
| `seal-window --day D --window-id W [--window-cap C] [--min-age-days N]` | Seal one training settlement window |
| `balances [--address HEX ...]` | Print tYuki balances for configured workers or given addresses |

Examples:

    # full settlement pass for day 3, window tyuki-window-4
    python scripts/testnet_admin.py ensure-dispute-row --day 3
    python scripts/testnet_admin.py seal-window --day 3 --window-id tyuki-window-4
    python scripts/testnet_admin.py produce-blocks --count 5
    python scripts/testnet_admin.py balances

    # quick chain check
    python scripts/testnet_admin.py status

Typical settlement order: `ensure-dispute-row` → `seal-window` → `produce-blocks` → `balances`.

## snapshot_drill.py — offline snapshot verification

Verifies that the latest (or a specified height) `app_snapshots` row restores to exactly the stored `ledger_root`. Exits 0 on PASS, 1 on FAIL — suitable for cron or CI:

    python scripts/snapshot_drill.py --data-dir /srv/yuki-testnet/data
    python scripts/snapshot_drill.py --data-dir /srv/yuki-testnet/data --height 42

The script works entirely offline against the local database file; it never contacts the VPS.

## Related scripts

- `testnet_settle.py` — original single-window settlement flow (kept for reference; prefer `testnet_admin.py`)
- `testnet_deploy.py` — full deployment orchestrator (VPS coordinator + LAN workers)
- `snapshot_drill.py` — snapshot integrity drill (see above)

The restore semantics exercised by `snapshot_drill.py` are covered by the test suite in `tests/test_snapshot_restore.py`.
