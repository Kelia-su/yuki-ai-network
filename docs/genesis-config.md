# Genesis Configuration — Yuki Testnet

> Generated: 2026-12-18  
> Status: **ACTIVE on yuki-testnet** (VPS 117.55.237.77)

---

## Founder Account

| Field | Value |
|-------|-------|
| Address | `9ac60dce7bacaa84b16410730d734dbaa453808768574d56b7a0517110775da1` |
| Keystore | `D:/Yuki/founder.yukibak` |
| Account label | `founder` |
| Network | `yuki-testnet` |
| Rate | 0.1% of protocol fee (from 1% total; remainder to treasury) |

**Recovery code is stored offline. Do not commit it.**

---

## Initial Validator Set (3 nodes)

| # | Machine | Role | Public Key (first 40 hex chars) |
|---|---------|------|--------------------------------|
| 1 | VPS `117.55.237.77` | Coordinator + Producer | `1fadaa1b0c64ff24b6c1ed259ab1450bb110f9f6…` |
| 2 | LAN `192.168.1.101` | Validator | `e18dc8d3fc48e8e3e58ddc6a6213b940266a8233…` |
| 3 | LAN `192.168.1.154` | Validator | `585489c63f3ecd90f7f7fe083e85d128083c09cf…` |

Keystores for 101 and 154 are at:
- `D:/Yuki/validator-101.yukibak` (account: `validator-101`)
- `D:/Yuki/validator-154.yukibak` (account: `validator-154`)

**Recovery codes for validators are stored offline. Do not commit them.**

Validator set hash (SHA-256 of canonical sorted pubkeys):
```
9a4a0d4b75f77a17def9724d46b7fb16660e1a039ea974777bde9adc116a9228
```

---

## Node Config Snapshot (`node-config.json` fields)

```json
{
  "network":           "yuki-testnet",
  "genesis_utc":       "2026-12-02T00:00:00+00:00",
  "auto_block_interval": 30.0,
  "founder_account":   "9ac60dce7bacaa84b16410730d734dbaa453808768574d56b7a0517110775da1",
  "treasury_account":  "e3fdf495f8af1bff555457c7f6f1f9877b45c93bd30a6f3ccfc6d8f9b3324ea0",
  "validators":        ["<3 full hex pubkeys — see _validator_pubkeys.json locally>"]
}
```

---

## DB Meta Records Written

| Key | Value (truncated) |
|-----|-------------------|
| `founder_account` | `9ac60dce7bacaa84b164…` |
| `validator_set_hash` | `9a4a0d4b75f77a17def9…` |
| `validator_set_json` | sorted JSON array of 3 pubkeys |
| `treasury_account` | `e3fdf495f8af1bff5554…` |

---

## Live Verification (2026-12-18)

```
GET /yuki-api/health
height: 48  clock_mode: utc-clock  network: yuki-testnet  day: 16
```

Auto-block at 30-second interval confirmed running.

---

## Mainnet Migration Notes

When moving to `yuki-mainnet`:

1. Run `node_cli init --network yuki-mainnet` with a fresh data directory
2. Supply `--founder <founder_address>` and `--genesis-utc <mainnet_launch_datetime>`
3. Add `--validators <pubkey1>,<pubkey2>,...` for the mainnet validator set
4. The 4 testnet environment flags (`YUKI_TRUST_UNSAMPLED`, `YUKI_ALLOW_CPU_TRAINING`,
   `YUKI_TRUST_CROSS_BACKEND`, `YUKI_ALLOW_INSECURE_TRUST`) are hard-banned on mainnet startup
