# Testnet cleanup 2026-12-06T06:38:56Z

Removed testnet-only artifacts before any public release. No mainnet data existed.

| scope | path | bytes | action |
| --- | --- | --- | --- |
| local | `X:\Yuki\.tmp\wallettest\alice-restored.ks` | 376 | deleted |
| local | `X:\Yuki\.tmp\wallettest\alice.ks` | 376 | deleted |
| local | `X:\Yuki\.tmp\wallettest\bob.ks` | 374 | deleted |
| local | `X:\Yuki\.tmp\wallettest\state.json` | 14631 | deleted |
| local | `X:\Yuki\.tmp\wallettest\state.json.history.jsonl` | 335 | deleted |
| local | `X:\Yuki\.tmp\wallettest\tx1.json` | 5644 | deleted |
| server | `/opt/yuki-web/snapshot.json` | 3915 | deleted |

Network separation: all removed records belonged to `yuki-testnet` / chain id `0x59554b01`. Mainnet must use a different network id and chain id, so these signatures cannot replay.

Not touched: `/opt/yuki-web/app.py`, `src/`, `/root/backups/`, `X:\Yuki\.secrets\`.
