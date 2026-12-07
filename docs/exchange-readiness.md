# Exchange Integration Evidence & Listing Readiness Dossier (Local Draft)

> **Status: Local draft materials only — NOT a listing application and NOT production-ready.**
>
> * No mainnet is deployed, no asset has been issued, and test YUKI has no value.
> * No exchange has been contacted and no application has been submitted.
> * There is no listing commitment from any exchange.
> * All technical verification below was executed locally on `127.0.0.1` loopback against `yuki-testnet` using disposable test wallets.

---

## 1. Local Exchange Integration Evidence (Verified Today)

A reproducible single-host, loopback-only acceptance harness is provided in [`scripts/local_exchange_acceptance.py`](../scripts/local_exchange_acceptance.py). It exercises the public native testnet RPC ([`src/yuki/native_rpc.py`](../src/yuki/native_rpc.py)) and durable sandbox adapter ([`src/yuki/exchange_sandbox.py`](../src/yuki/exchange_sandbox.py)) against [`NativeNode`](../src/yuki/native_node.py) with temporary in-memory hybrid wallets (`Ed25519 + ML-DSA-44`).

### 1.1 Reproduction Command (Windows PowerShell)

```powershell
Set-Location 'X:\Yuki\yuki-ai-network'
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$runDir = 'D:\YukiRuntime\local-exchange-acceptance\run-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& '.\.venv\Scripts\python.exe' -B 'scripts\local_exchange_acceptance.py' --run-dir $runDir
```

### 1.2 Latest Observed Run

* **Run directory**: `D:\YukiRuntime\local-exchange-acceptance\run-20261207-092801`
* **Artifact**: `D:\YukiRuntime\local-exchange-acceptance\run-20261207-092801\acceptance.json`
* **Host / Environment**: `Cinnamoroll`, Python `3.13.3` (`.venv`), IPv4 loopback (`127.0.0.1`), `yuki-testnet`
* **Result**: `status: passed`, `elapsed_monotonic_s: 2.323`

| Scenario | Verified Behaviour (Observed) | Evidence |
| --- | --- | --- |
| Account registration & RPC safety | Disposable `exchange_hot`, `customer_deposit`, `customer_withdraw` registered over `POST /register` (hybrid PoP); `POST /faucet` returned HTTP `404` | `rpc_faucet_blocked: true` |
| Deposit confirmation progression | Customer signed transfer (`12.5` YUKI, fee `0.01`) observed via `ExchangeSandbox.observe_deposit(..., confirmations=4)`: `unmined` (`0` conf) and `block+1..3` stayed `pending`; `block+4` transitioned to `credited`; re-observation remained `credited` with 1 DB row | `deposit.txid: 2e2fe592...8852`, `deposit.progression` |
| Withdrawal outbox & restart retry | Hot wallet externally signed transfer (`7.25` YUKI, fee `0.01`) enqueued under `wd-local-accept-1` (`queued`); conflicting bytes under same `request_id` rejected (`ValueError`); broadcast returned `accepted`; sandbox closed/reopened and retried exact bytes with identical receipt; progressed `included` (`1..3` conf) -> `confirmed` (`4` conf); post-confirm retry did not regress state | `withdrawal.txid: 4f5a17b5...4bfc`, `restart_retry_idempotent: true` |
| Partial rollback (`rollback_to(5)`) | Reverted 4 blocks above height 5: deposit remained `credited` (`4` conf), withdrawal transitioned `confirmed -> reverted` (`0` conf, recipient balance `0`); exact-bytes replay + 4 blocks re-confirmed withdrawal (`confirmed`, `4` conf) | `rollbacks.partial_to_height_5`, `withdrawal.after_partial_replay` |
| Deep rollback (`rollback_to(1)`) | Reverted 8 blocks above height 1: both deposit and withdrawal transitioned to `reverted` (`0` conf) and balances reverted to initial funding (`20` / `50` / `0`); exact-bytes replay of both + 4 blocks re-confirmed both (`credited` / `confirmed`) | `rollbacks.deep_to_height_1`, `deposit.final`, `withdrawal.final` |
| Chain-identity pin check | Swapping `server.node` to a distinct `NativeNode` on the same loopback port caused `observe_deposit`, `observe_withdrawal`, and `broadcast` to raise `ValueError("RPC network identity changed")` without mutating `exchange-sandbox.db` | `identity_pin_checks` (all 3 `rejected_identity_mismatch`) |
| Final balances & restart reconciliation | After closing and reopening `NativeNode` from SQLite: `customer_deposit = 7.490000000000`, `exchange_hot = 55.240000000000`, `customer_withdraw = 7.250000000000`, `fees_collected = 0.020000000000`, `total_supply = 70.000000000000`; both `reconciled: true` and `mint_sources_reconciled: true` | `final_balances`, `reconciliation_after_restart` |

Related local repository tests and training evidence:

* `tests/test_native_rpc.py` (RPC loopback boundary, deposit observation, withdrawal lifecycle, rollback replay, identity pinning)
* `tests/test_native_node.py` (SQLite atomicity, nonce conflicts, fixed work assignments, window/day budgets, rollback)
* [`docs/local-training-acceptance.md`](local-training-acceptance.md) (single-host loopback real training acceptance; does not substitute for a multi-host soak)

---

## 2. Capability Matrix: Available Today vs Pending

| Capability | Status | Details |
| --- | --- | --- |
| Externally signed deposits/withdrawals (`Ed25519 + ML-DSA-44`) | **Implemented (local testnet)** | Verified in `scripts/local_exchange_acceptance.py` and `tests/test_native_rpc.py` |
| Confirmation-gated deposit credit (`pending` -> `credited` -> `reverted`) | **Implemented (local testnet)** | `ExchangeSandbox.observe_deposit` with configurable threshold (`4` default) |
| Durable withdrawal outbox & idempotent exact-bytes resend | **Implemented (local testnet)** | `ExchangeSandbox.enqueue_withdrawal`, `broadcast`, `observe_withdrawal` |
| Per-call RPC chain-identity pinning (`network`, `chain_id`, `producer`) | **Implemented (local testnet)** | Rejects swapped node on same loopback port without DB mutation |
| Supply & mint-source reconciliation (`reconciled` + `mint_sources_reconciled`) | **Implemented (local testnet)** | `NativeNode.reconcile()` persisted across restart |
| Standalone `exchange_sandbox` CLI wrapper | **Pending** | Library interface only today; no operator CLI subcommands yet |
| Multi-producer consensus & independent full-state replay | **Pending** | Current node is single-producer SQLite with narrow block commitments (account snapshot root only) and manual test clock |
| Institutional custody / HSM signing integration | **Pending** | Non-EVM hybrid `Ed25519 + ML-DSA-44` keys require custom HSM/MPC signer support |
| Production RPC hardening (TLS, auth, rate limits, HA, explorer, indexing) | **Pending** | Current RPC is intentionally IPv4 loopback-only plain HTTP without TLS or indexing |
| Whitepaper DOCX vs 12-decimal Markdown sync verification | **Pending** | English Markdown whitepaper Section 16.4 specifies `floor12` (`10^-12`); DOCX synchronization remains unverified |

---

## 3. Cross-Check Against Official Public Exchange Intake Criteria

The following summary cross-checks Yuki's current prototype evidence against the publicly documented listing intake frameworks of **Kraken** (`https://www.kraken.com/get-listed`) and **Coinbase** (`https://www.coinbase.com/listings/apply`). Both platforms state that listing evaluation is **free and merit-based** (no exchange listing fee; projects bear their own audit, legal, and operational costs) and prohibit informal outreach or spam.

| Exchange Requirement Area | Kraken (`kraken.com/get-listed`) | Coinbase (`coinbase.com/listings/apply`) | Yuki Current State |
| --- | --- | --- | --- |
| **Intake Channel & Policy** | Official Asset Listing Application Form only; one application per asset; no paid fast-track | Official listings portal / Asset Hub submission; free merit-based review; longer review for native L1 chains | **Not eligible to submit** (local prototype only) |
| **Corporate & UBO Disclosure** | Legal entity name, incorporation address, executives, board members, investors owning >=10% | Entity & team background vetting, UBO transparency, compliance screening | **Gap**: No legal entity or governance body defined |
| **Legal & Regulatory Posture** | Compliance in operational jurisdictions; EEA requires MiCA-compliant whitepaper + explanatory note in **iXBRL** filed with an NCA and published on ESMA interim register | Formal Legal Review (e.g., U.S. securities / investment-contract framework), scrutiny of distribution history & marketing claims, AML/Compliance Review | **Gap**: No jurisdiction, no legal opinion, no MiCA filing |
| **Code Finalization & Explorer** | Finalized mainnet source code verified and visible on a block explorer; TGE/network details | Source code repository review, consensus/network architecture review, node decentralization | **Gap**: Local uncommitted prototype; no mainnet, no block explorer, single producer |
| **Security & Technical Review** | Node reliability, secure RPC endpoints, independent security audit links | Independent security audits, consensus resilience, operational security, ongoing post-listing monitoring | **Gap**: No independent audit; loopback-only single-node HTTP |
| **Tokenomics & Market Profile** | Detailed tokenomics, distribution/sales history, privacy-feature disclosure, market cap & liquidity profile | Market demand, distribution transparency, community traction, liquidity & post-listing health | **Gap**: Whitepaper schedule exists (`181`-month decay, 12-decimal code), but zero live supply, zero users, zero liquidity |

---

## 4. Detailed Gap Report (Must Close Before Any Listing Application)

### 4.1 Issuer & Corporate Governance Gaps
* No legal issuer, foundation, or operating entity has been incorporated.
* No designated executive officers, directors, or beneficial-ownership (UBO) disclosures exist for exchange KYC/AML intake.
* No formal open-source license has been selected (`pyproject.toml` currently states `UNLICENSED — no license selected`).

### 4.2 Jurisdiction & Regulatory Compliance Gaps
* Target launch jurisdictions and restricted regions have not been chosen.
* No external legal opinion has been obtained on token classification (including U.S. securities/investment-contract analysis required for Coinbase or regional regulatory posture for Kraken).
* For EEA admission (e.g., Kraken EEA), no MiCA-compliant whitepaper or iXBRL explanatory note has been drafted or notified to a National Competent Authority (NCA).
* Whitepaper artifact consistency: English Markdown (`docs/whitepaper-v0.7-en.md` §16.4) aligns with 12-decimal settlement (`floor12`), while the `.docx` artifact synchronization remains unverified.

### 4.3 Independent Security Audit Gaps
* Zero external security audits have been completed across:
  * Hybrid cryptography (`Ed25519 + ML-DSA-44` composition, domain separation, `dilithium-py` dependency security and side-channel posture);
  * Native ledger state transitions, transaction serialization, nonce/replay/key-rotation logic, and rollback semantics;
  * Settlement arithmetic, fixed-window/day budget invariants, and audit-replay verification bounds;
  * Wallet encryption (`Argon2id + AES-256-GCM`) and HTTP/RPC input-handling surfaces.
* No public bug bounty or formal adversarial/long-running network test report exists.

### 4.4 Node Operations, Consensus & Custody Gaps
* **Consensus & Finality**: `NativeNode` is a single-producer SQLite testnode with a `manual-test-clock` and controlled prefix rollback (`rollback_to`). Multi-producer consensus (e.g., CometBFT/ABCI or equivalent), fork choice, independent full-state commitments (covering tasks, sealed windows, rewards, and treasury), and independent state replay from genesis are **not implemented**.
* **Custody Integration**: Yuki uses a custom native chain with hybrid post-quantum signatures (`Ed25519 + ML-DSA-44`, 1,344-byte public keys, 2,484-byte signatures). Exchanges will require custom custody/HSM signing support and deterministic address/transaction verification SDKs.
* **Operational Infrastructure**: Missing production node daemon packaging, TLS/authenticated RPC proxies, archival/indexing APIs, public block explorer, seed/sentry topology, automated backup/recovery runbooks, and 24/7 monitoring/alerting.
* **Sandbox CLI**: `ExchangeSandbox` currently exposes a Python library interface; a standalone testnet CLI (`observe-deposit` / `enqueue` / `broadcast` / `observe-withdrawal`) is pending.

### 4.5 Liquidity & Market Structure Gaps
* There is no live mainnet, no circulating token supply, no secondary trading venues, and no market-making agreements.
* Distribution and token-sale history (whether any genesis/treasury allocation or prior sales occur) must be finalized and transparently documented before intake.

### 4.6 Platform-Review & Integration Readiness Gaps
* Native Layer-1 integrations undergo deeper and slower engineering review than ERC-20/SPL tokens on both Kraken and Coinbase.
* Before any platform review can start, Yuki needs: a frozen mainnet specification (genesis, chain ID, precision, consensus, finality threshold), stable public testnet running continuously across independent operators, reproducible binary/package releases, complete API/RPC integration docs, and all corporate/legal/audit artifacts above.

---

## 5. Pending Owner Decisions (Not Decided by Engineering Prototype)

| Decision Item | Current Prototype State | Owner Input Required |
| --- | --- | --- |
| Issuing / operating entity & license | None (`UNLICENSED`) | Incorporate or designate legal entity, UBO structure, and repo license |
| Target jurisdictions & regulatory path | Undecided | Choose target regions (e.g., US / EEA MiCA / APAC) and engage legal counsel |
| Target exchange(s) | None selected | Confirm target venue(s) before designing custom custody/RPC integration |
| Mainnet consensus, chain ID & state commitment | Single-producer `yuki-testnet` v2 prototype | Approve multi-producer consensus architecture & full state-commitment schema |
| Sealed-window fork semantics | Durable coordinator evidence + prefix rollback | Define canonical protocol semantics under multi-producer reorgs |
| Independent security audit scope & firm | None engaged | Select external auditor(s) once protocol & mainnet client stabilize |
| Whitepaper DOCX alignment | Unverified against 12-decimal Markdown | Regenerate or retire `.docx` to ensure single authoritative specification |
