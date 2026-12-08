# Three-GPU one-block test (2026-12-09)

## Setup

| Card | Host | OS | Role |
| --- | --- | --- | --- |
| RTX 3070 Laptop | 192.168.1.100 | Windows | coordinator + worker 0 |
| RTX 5060 | 192.168.1.101 | Windows | worker 1 |
| RTX 5060 | 192.168.1.154 | Linux | worker 2 |

Each worker ran a 16-step text segment (2 layers, width 256, context 64, batch 32) from
its own one-step baseline and corpus, over the LAN dispatch server on port 18501 with a
shared token.  All three assignments were registered in the same settlement window
(`w-gpu3`, day 0).

## Result

All three cards trained and submitted successfully; the coordinator audited what it
could replay:

| Worker | Result | Reason |
| --- | --- | --- |
| RTX 3070 | `audited_pass` | same backend as the coordinator (0.0 replay difference) |
| RTX 5060 Windows | `pending_review` | the 3070 coordinator cannot replay a 5060 backend |
| RTX 5060 Linux | `pending_review` | same, and the platform fingerprint also differs |

One block was sealed and produced from the auditable work:

```
user_total  9.4
treasury    0.1
audit       0.1
surcharge   0.4
audit_pool_pending 0.5
total_supply 9.5
```

This is the intended gate, not a worker failure: `text_work` refuses to audit another
backend rather than judging an honest worker against the wrong tolerance.  To put all
three cards in one block, the coordinator needs a matching auditor for each fingerprint
(or a replication protocol that compares replicas instead of replaying one).

## Bug found and fixed during the test

The worker client had no LAN-token support: `--lan-token-file` existed only for wallet
registration, so a LAN worker could not authenticate to a LAN coordinator.  The worker
parser and `worker_once` now accept `--lan-token-file` and send `X-Yuki-Lan-Token`.

## Red-team plan (Claude)

Claude was asked to act as a funded attacker with several registered accounts.  Its
ranked attacks, and the current state:

| # | Attack | Current state |
| --- | --- | --- |
| 1 | Fill `/text-result` with well-formed but fake evidence to burn CPU audit time | Mitigated: cheap pre-check rejects wrong shapes, non-finite and all-zero deltas before replay; `YUKI_AUDIT_BUDGET_SECONDS` caps one account's replay CPU per epoch. A correct-shaped fake still costs the first replay up to the budget |
| 2 | Challenge honest work to freeze its reward for two blocks | Mitigated: challenges also charge the audit budget, and accounts with fewer than 20 accepted works get one challenge per epoch. No deposit exists by design |
| 3 | Race `/promote-pending` before the honest worker | LAN token required on LAN; loopback callers have full access. No signature on the sweep itself |
| 4 | Exploit the 3070/5060 audit gap | Mitigated by `pending_review`; the 5060 result simply cannot be settled by a 3070 coordinator, and a bad 5060 result is not mis-audited |
| 5 | Spoof the device fingerprint to bypass the per-device cap | Device binding is an admin-side record, not a client header, so there is nothing to spoof over HTTP - but there is also no cryptographic attestation |
| 6 | Abandon a banned account and register a new one | Registration is free and device binding is not enforced at registration; this remains open |

## Next fixes, in order

1. Pre-check evidence shape and digest before spawning a replay; add a per-account audit
   budget so attack 1 cannot consume unbounded CPU.
2. Require a checkpoint commitment or small audit deposit before accepting a result.
3. Make registration cost non-zero (device attestation or proof-of-work) and enforce the
   device cap at registration, not only through an admin call.
4. Add signature or independent authorization to `/promote-pending` on loopback.
5. Wire matching-backend auditors (or replicate-and-compare) so all three cards can enter
   the same block.
