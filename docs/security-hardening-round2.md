# Security hardening round 2

Date: 2026-12-12

This is a controlled-testnet hardening round, not a mainnet audit.

## Critical: arbitration is no longer blocked by one cheater

`NativeNode.apply_referee_attestations` now decides a group as follows:

```text
per slot:
  eligible referee attestations only
  slot decided iff >= threshold distinct eligible referees
  and all eligible verdicts are unanimous

group:
  arbitrated iff every slot is decided and at least one slot passed
  accepted slots -> accepted
  failed slots   -> outlier
  undecided/contradictory slots -> group stays disputed
```

`referee_verified=1` only for an arbitrated group. `materialize_replica_works`
now accepts `accepted` + `outlier` slots for arbitrated groups and creates
works only for accepted slots, so the honest 2/3 can settle and the cheater is
not paid. The outlier keeps its locked bond and remains slashable.

## High: TLS overload no longer blocks the accept loop

The overload path in `native_rpc` (and the shared `http_limits` wrapper):

```text
ssl.SSLSocket with no completed handshake
  -> close immediately, never sendall/do_handshake on the accept thread

plaintext
  -> 0.2s write + bounded drain, then close
```

A malicious slow TLS client can no longer pin the main accept loop for 5s per
connection.

## High: Remaining cross-network / backend gaps

- `RefereeAttestation` v2 carries `chain_id` + `network` in the signed body.
- `verify_attestation`/`verify_assignment` enforce expected chain/network/suite.
- Ledger `native_network` now covers `NATIVE_REGISTER`, `NATIVE_BEACON`,
  `NATIVE_REPLICA_GROUP`, `NATIVE_REFEREE_ATTESTATION`, not just bundles.
- `NATIVE_REFEREE_ATTESTATION` payload requires `chain_id`.
- `text_work` rejects non-dict backend identities and missing backend on CUDA;
  `None` legacy fallback is CPU-only.

## Medium: Remaining HTTP services

The bounded HTTP wrapper is now used by:

```text
src/yuki/replica_server.py
src/yuki/pool_http.py
deploy/web/app.py
deploy/node-browser/app.py
```

They also get socket timeouts, CSP/frame/nosniff headers, safe JSON (`allow_nan=False`),
and escaped snapshot values. `TextCoordinator.submit` checks `is_banned` for the
local unsigned upload path too.

## Behavioral changes

```text
RefereeAttestation v1 bodies are rejected; clients must send v2 domain,
  chain_id and network.
NATIVE_REFEREE_ATTESTATION payloads require chain_id.
```

## Still pending before mainnet (P1; not in this round)

- BFT liveness/round timer and dual SQLite store consistency.
- SQLite migration transaction atomicity, TEXT/BLOB consistency, sealed-window
  pool/status filters.
- Founder rate/audit surcharge accounting and production spot-check rate NULL.
- GPU pool timeout SIGKILL/work-dir cleanup, hard-coded device index, wallet CLI
  recovery-code command-line exposure.
