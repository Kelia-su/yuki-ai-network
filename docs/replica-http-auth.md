# Replica transport and authentication boundary

`yuki.replica_http.ReplicaOperatorAPI` is an operator/test-only, in-process
request dispatcher. It starts no HTTP server, opens no listening socket, and is
not exposed by the node's network API. HTTP-shaped methods and paths do not
provide transport authentication or authorize a remote caller.

Any future network adapter must enforce mutual TLS (mTLS) before forwarding
requests to this dispatcher. Validate the client certificate against the
operator's trusted CA and authorize its identity for the requested operation.
Group creation, assignment and payout selection, and policy overrides belong
to trusted operators. A worker certificate must not grant those privileges.
TLS termination at a proxy requires an authenticated, protected connection to
the adapter; caller-supplied identity headers alone are not authentication.
This is a deployment requirement, not a feature implemented by the dispatcher.

Worker reveal signatures enforce a separate boundary inside `NativeNode`.
The hybrid worker signature uses the replica signing context and the
`yuki-replica-reveal/v1` domain. It binds the chain ID, coordinate digest, slot,
worker account, payout account, evidence digest, checkpoint digest, and result
digest to the assigned worker key. Registry checks bind that key to an active
worker unless the operator explicitly persisted the test-only
`allow_unregistered_workers` override. Commitment-required groups also verify
the evidence and reveal nonce against the commitment and assignment.

mTLS authenticates the transport caller; the worker signature authenticates
the reveal payload. Neither substitutes for the other, and neither authorizes
a worker to create groups, select payouts, record CPU-referee verdicts, or
settle rewards. Referee arbitration remains a trusted local operator action;
the dispatcher exposes only group creation, reveal submission, and group reads.

Schema v24 records `referee_verified` and `spot_checked`, both initially zero.
Accepted CPU-referee arbitration sets `referee_verified=1`. Agreeing evidence
evaluated with a positive spot-check rate sets `spot_checked=1` only when the
deterministic draw does not select the group for replay. A selected group stays
disputed until referee arbitration. Here `spot_checked` means eligibility
through the sampling policy, not completion of a CPU replay. Rate zero grants
no such eligibility. Materialization requires either flag to equal one in
addition to acceptance, finality, and the existing challenge/window checks.
Migration preserves existing rows without inferring verification from their
old status.

## Production deployment gate

Before starting a production replica adapter, run this checker from the repository
root with the same environment as the adapter:

```powershell
python -B scripts/check_production_config.py
```

Deployment must stop on exit code 1. A passing check prints `production config OK`.
Set `YUKI_REPLICA_MTLS=1` and configure existing files in
`YUKI_REPLICA_TLS_CERT`, `YUKI_REPLICA_TLS_KEY`, and
`YUKI_REPLICA_TLS_CLIENT_CA`. The adapter must enforce mTLS and client identity
authorization as described above; the checker validates configuration and file
presence, not certificate contents or transport behavior. Do not enable
`YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE=1` in production.

Set `YUKI_REPLICA_SPOT_CHECK_RATE` to a finite value between
`MIN_REPLICA_SPOT_CHECK_RATE` (`1e-3`, or 0.1%) and 1, inclusive. Evaluation
rejects positive rates below this minimum. Rate zero remains available for the
CPU-arbitration path, and cannot grant sampling eligibility for materialization.

Use `yuki.replica_selection.select_replica_workers(workers, count, seed)` as the
worker selection policy primitive. Supply at least two candidates with unique
accounts and unique worker public keys, fix the eligible pool before choosing an
independent public seed, and select at least two workers. The function ranks by
SHA-256 of `b"yuki-replica-select/v1" + seed + account + worker_public_key` and
returns the first `count` workers in slot order. This primitive is not wired into
`create_replica_group`; the trusted operator must apply the selection policy.
