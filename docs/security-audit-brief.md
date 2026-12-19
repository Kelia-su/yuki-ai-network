# Yuki AI Network — Security Audit Brief

> Version: 2026-12-19  
> Codebase: `github.com/Kelia-su/yuki-ai-network` (commit `4dcef38` and later)  
> Scope: pre-mainnet security review  
> Status: **DRAFT — not yet sent to auditor**

---

## 1. What Yuki Is

Yuki is an AI training incentive network. Workers train language models on
fixed assignments; a coordinator node verifies training results and issues
YUKI tokens as rewards. The chain is a single-producer (or v5 BFT 3-of-3)
append-only ledger backed by SQLite. All token arithmetic is exact
eight-decimal fixed-point; no floats in the ledger.

The audit covers the protocol implementation, not the trained model weights
or the token's economic value.

---

## 2. Scope

### In scope

| Component | File(s) | Priority |
|-----------|---------|---------|
| Account registry, nonces, transfers | `accounts.py` | **Critical** |
| Block production and validation | `native_node.py` | **Critical** |
| Issuance schedule, fee split | `issuance.py`, `native_node.py:4920` | **Critical** |
| HTTP coordinator (task dispatch, results, audit) | `text_dispatch.py` | **High** |
| Cryptographic primitives (Ed25519 + ML-DSA-44 hybrid) | `crypto/` | **High** |
| v5 BFT consensus (votes, certificates, quorum) | `consensus/` | **High** |
| Settlement (daily manifests, Merkle commitments) | `settlement.py`, `accounts.py` | **High** |
| Node key backup / wallet derivation | `crypto/backup.py`, `crypto/wallet.py` | **High** |
| Peer-audit loop, audit quota enforcement | `miner.py`, `audit_quota.py`, `text_dispatch.py` | **Medium** |
| Canonical training path (hash determinism) | `canonical_ops.py`, `canonical_model.py` | **Medium** |
| Datafetch (URL allowlist, SSRF) | `datafetch.py` | **Medium** |

### Out of scope

- PyTorch model training correctness (not a security property)
- Mining economics / token price
- VPS network infrastructure (firewall, DDoS)
- The `exchange_sandbox.py` module (testnet only, never deployed)
- Any file under `tests/`

---

## 3. Known Design Decisions (not bugs)

1. **Testnet env flags** — `YUKI_TRUST_UNSAMPLED`, `YUKI_ALLOW_CPU_TRAINING`,
   `YUKI_TRUST_CROSS_BACKEND`, `YUKI_ALLOW_INSECURE_TRUST` are **hard-banned on
   mainnet** (`native_node.py:596-608`). The ban is enforced at node startup and
   cannot be bypassed at runtime. These are intentional testnet shortcuts.

2. **SQLite concurrency** — the node uses `IMMEDIATE` transactions and a Python
   threading lock (`_lock`) to serialize writes. There is no distributed locking.
   The design is single-process by intent.

3. **p2p is unauthenticated** — `consensus/p2p.py:5` documents this. All BFT
   messages are individually signed; the transport layer is not authenticated.
   Acceptable for LAN deployment; mainnet requires TLS on p2p connections.

4. **Voter fee rolling** — when a validator account is not registered, its fee
   share rolls into `fees_collected` for the next block. This is intentional
   to avoid destroying value.

5. **`referee_daemon.py:load_resolver`** — `__import__` takes a `module:function`
   string. This string comes from the operator config file, not from network
   input. It is intentional operator extensibility, not a remote code path.

---

## 4. Attack Surface Map

### 4.1 HTTP Coordinator (`text_dispatch.py`)

Exposed endpoints on the coordinator (default port 38025):

| Path | Auth | Input size | Notes |
|------|------|------------|-------|
| `GET /mining/job` | Hybrid sig + timestamp | — | Rate-limited |
| `POST /text-result` | Hybrid sig + body SHA | 64 MB | Replay-audited before accept |
| `POST /text-commit` | Hybrid sig | 4 KB | Commitment before result |
| `GET /text-task/{digest}` | Hybrid sig | — | 64-hex digest key |
| `GET /text-input/{sha256}` | Hybrid sig | — | Serves baseline/corpus blobs |
| `GET /text-audit-job` | Hybrid sig + timestamp | — | Peer-audit task assignment |
| `GET /text-audit-payload/{work_id}` | Hybrid sig + timestamp | — | Evidence for peer auditor |
| `POST /text-audit-verdict` | Hybrid sig + timestamp | 4 KB | Peer verdict submission |
| `POST /challenge` | Hybrid sig | 4 KB | On-chain challenge |
| `GET /health` | None | — | Public |
| `GET /yuki-api/*` | LAN token | — | Internal operator API |

Replay protection: `MAX_CLOCK_SKEW = 120` s window + `_seen` LRU cache for
`2 * MAX_CLOCK_SKEW + 1` s. A replayed request within the window that was
already seen is rejected.

### 4.2 Account / Transfer Layer (`accounts.py`)

- Envelopes carry an exact sequential nonce; a used nonce is rejected immediately
- Chain-id binding prevents cross-chain replay
- Key rotation: old key signs the rotation, new key proof-of-possession required
- ML-DSA-44 (Dilithium) + Ed25519 hybrid; both must verify

### 4.3 Block Production (`native_node.py`)

- v4: single producer; signature verified against stored `producer_public`
- v5: quorum `= ceil(2n/3) + 1`, commit certificate required; certificate hash
  is verified against the block content hash
- `params_hash` binds model weights to the block; mismatch fails validation
- Issuance cap enforced per-day; overflow goes to pending, never silently lost

### 4.4 SQL (`native_node.py`, `node_store.py`, `accounts.py`)

All `conn.execute()` calls use parameterized queries (`?` placeholders).
The one apparent f-string SQL (`native_node.py:234`) builds only a
`WHERE id IN (?,?,?)` placeholder string from Python integers — no user input
is interpolated.

---

## 5. Specific Questions for the Auditor

1. **Double-spend via concurrent submit**: can two concurrent `POST /text-result`
   requests for the same `assignment_digest` both pass and both earn a reward?
   The `_audit_gate` semaphore serializes replays but does the DB upsert also
   prevent double-credit under concurrent HTTP threads?

   *Internal pre-analysis (verify independently):* the `works` table enforces
   `assignment_key TEXT NOT NULL UNIQUE` (`node_store.py:119`), and the whole
   accept path runs inside `self.node.store.transaction()` (BEGIN IMMEDIATE),
   so the second concurrent submit for the same assignment fails the insert
   and rolls back. The idempotent-retry path compares the existing row's
   `result_digest` and returns the stored receipt instead of re-crediting.
   The auditor should confirm there is no window where the replay result is
   cached outside the transaction before the insert commits.

2. **Reward overflow across day boundary**: if a block is produced exactly at
   midnight UTC, could a reward credited at height H land in day D while the
   block records day D+1?

   *Internal pre-analysis (verify independently):* `sync_clock_to_utc()`
   (`native_node.py:4759`) advances `current_day` monotonically from UTC
   (`day > current` guard), and every reward row captures
   `settlement_day = int(state["current_day"])` at accept time inside the
   same transaction that writes the work row. Day-window caps are enforced
   per `(day, window_id)` against the stored day, so a midnight rollover
   cannot move an already-written reward into a different day's budget. The
   auditor should check the ordering inside `_v5_proposer_loop`:
   `sync_clock_to_utc()` runs at the top of each interval before
   `v5_proposal_hash()` / `produce_block()`, so a reward minted at height H
   uses the day synced in the same iteration — confirm no interleaving with
   the HTTP accept path can write a work row between the sync and the block
   write with a stale-day read.

3. **v5 commit certificate binding**: the certificate carries `block_hash` which
   excludes the cert itself (circular dependency prevention). Is this exclusion
   safe — could an adversary substitute a different valid cert for the same block
   content to cause a split view?

   *Note:* the cert's votes are individually hybrid-signed over
   `(chain_id, height, block_hash, phase)`; validators sign exactly one
   precommit per `(height, round)`. The auditor should confirm replaying a
   cert from a stale round for the same block content is rejected by the
   `round` field binding in the vote payload.

4. **Fee arithmetic under floor8**: `per_voter = floor8(voter_total / n)`.
   With n=2, voter_total=0.00000001, `floor8(0.000000005)` = 0. Proposer gets
   everything. Is this acceptable (yes, by design) or should there be a minimum
   voter share?

5. **Peer-audit verdict without replay**: `audit_once()` calls
   `audit_worker_result(verify_share=False, referee=True)`. The auditor never
   verifies the original worker's signature on the share. Could a malicious
   coordinator serve fabricated evidence to make an honest miner submit a false
   verdict, consuming their audit quota credit?

   *Mitigated client-side (commit `df315b2`):* `audit_once()` now verifies
   `SHA256(evidence_bytes) == result_digest` returned by `/text-audit-job`
   immediately after decoding the base64 payload from `/text-audit-payload`.
   A coordinator serving forged evidence receives a `ProtocolError` and the
   auditor never calls `audit_worker_result` on tampered data. The residual
   question for the auditor: is `result_digest` itself trustworthy — i.e. could
   a malicious coordinator collude both the job assignment and the stored
   evidence to present a consistent but fabricated pair? (The coordinator
   controls both; the defence is that validators on other nodes can independently
   replay from the same coordinator and disagree, triggering a dispute.)

6. **`datafetch.py` SSRF**: the URL allowlist is enforced, but are there redirect
   chains that could bypass it? (The code documents it disables ambient
   `HTTP_PROXY` but explicit `opener` construction may still follow 302s.)

   *Internal pre-analysis (verify independently):* the default transport does
   not use urllib at all — it is a custom `_PinnedHTTPSConnection` that bypasses
   the system proxy entirely. Redirects are followed manually in `_open_pinned`
   (up to `_MAX_REDIRECTS = 2`); every hop calls `_validate_and_pin` from
   scratch, which re-runs the allowlist check and re-pins the address.
   `HTTP_PROXY`/`HTTPS_PROXY` are explicitly excluded via
   `urllib.request.ProxyHandler({})` (the legacy opener path). DNS rebinding is
   closed by pinning: hostname is resolved once, all returned addresses are
   checked (`_address_is_global`), and the TCP socket dials the pinned IP while
   TLS SNI uses the hostname. The documented residual risk is the injected
   `opener` test seam: when an `opener` is supplied, only the initial URL is
   re-validated — intermediate redirect hops it follows are not inspected by
   production code, and a hostile opener can bypass every check. The auditor
   should confirm: (a) no production code path passes a non-`None` `opener`; and
   (b) the `allow_hosts=None` case (empty tuple) means all hosts are blocked —
   not all hosts allowed.

7. **Key backup brute-force**: `crypto/backup.py` uses Argon2id; what are the
   KDF parameters and are they sufficient for a 10-character password?

   *Internal pre-analysis (verify independently):* the production profile
   (defined in `Argon2Params`) was raised in the M4 fix from m=64 MiB, t=3 to
   **m=256 MiB (262,144 KiB), t=4, p=4**, with a 16-byte random salt and a
   32-byte derived key (AES-256-GCM). Parameters are authenticated as AES-GCM
   additional data, so a file whose `kdf` header was weakened by an attacker
   fails decryption — parameter downgrade is not possible. `MAX_MEMORY_KIB` and
   `MAX_ITERATIONS` cap untrusted parameters on load. The auditor should: (a)
   assess whether m=256 MiB, t=4, p=4 provides adequate resistance for a
   10-character lowercase-alphanum password on 2026 GPU hardware (rule of thumb:
   256 MiB Argon2id at t=4 costs ~100–300 ms on a modern CPU, and GPU cracking
   is significantly harder than PBKDF2 due to memory bandwidth); (b) confirm
   that the KDF import failure path (`argon2-cffi` missing) raises a hard error
   rather than silently falling through to plaintext; and (c) check whether the
   `test_profile()` (m=64 KiB, t=1, p=1) is strictly unreachable in production
   code paths.

---

## 6. Test Coverage Summary

```
1541 passed, 2 skipped  (as of 2026-12-19)
```

Key test files:
- `test_native_node.py` — block production, reward, settlement
- `test_accounts.py` — nonce, transfer, rotation
- `test_text_dispatch.py` — HTTP coordinator flows
- `test_audit*.py` — audit quota, peer verdict
- `test_issuance.py` — daily cap, monthly decay

---

## 7. Environment

| Node | Role | OS | Chain height |
|------|------|-----|-------------|
| VPS `<VPS_PUBLIC_IP>` | Coordinator + BFT proposer | Debian | ~2000+ |
| LAN `<LAN_154_IP>` | Validator | Debian 13 | synced |
| LAN `<LAN_101_IP>` | Validator | Windows 11 | synced |

Network: `yuki-testnet`, `chain_id = 0x59554B01`.  
Soak test started 2026-12-18, 7-day target ending 2026-12-25.

---

## 8. Deliverables Requested

- Finding report with severity (critical / high / medium / low / info)
- PoC for any critical or high severity finding
- Remediation suggestions
- Re-review of fixes before mainnet launch

Estimated scope: **~36,000 lines of Python**, primary focus on the
~12,000 lines covering accounts, native_node, text_dispatch, and crypto.
