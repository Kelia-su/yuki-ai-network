# Yuki replica audit release candidate

Status: **release candidate, not a production mainnet**.

## Verified in this candidate

- 813-test full suite.
- Real RTX 3070 + RTX 5060 evidence: replicated compare, worker signature,
  assignment-account/backend binding, finality, replicated works, seal.
- mTLS replica transport with client certificate OU authorization and CRL
  revocation (runtime expiry fail-closed, changed-CRL reload).
- Real dual-host mTLS test: 3070 server + 5060 worker, real 3070/5060 evidence,
  accepted/finalized/sealed. See `dual-host-mtls-20261210.md`.
- Minimum replica spot-check rate 1e-3 enforced.
- Challenge bonds and challenge state are atomic.
- Production config checker.

## Required production environment

```text
YUKI_REPLICA_MTLS=1
YUKI_REPLICA_SPOT_CHECK_RATE=0.001   # or higher
YUKI_REPLICA_TLS_CERT=/path/server.crt
YUKI_REPLICA_TLS_KEY=/path/server.key
YUKI_REPLICA_TLS_CLIENT_CA=/path/client-ca.crt
YUKI_REPLICA_TLS_CRL=/path/client.crl.pem
```

`YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE` must be absent.

Run:

```powershell
.\.venv\Scripts\python.exe scripts\check_production_config.py
```

It must print `production config OK` and exit 0.

## mTLS roles

`src/yuki/replica_server.py`:

- server certificate + client CA required;
- TLS 1.2+;
- client certificate OU must be exactly:
  - `yuki-replica-operator`: create groups, read groups;
  - `yuki-replica-worker`: submit reveals, read groups;
- worker cannot create groups or choose payouts;
- plaintext and missing/unknown client certificates are rejected.

The server is not started by default. It must be deployed behind the operator's
network policy, with normal host hardening, logging, rate limits and certificate
lifecycle management.

## Worker selection

`src/yuki/replica_selection.py` provides deterministic selection from a
registered worker pool using a public seed. It rejects duplicate identities and
insufficient pools. Operators should use it instead of hand-picking all slots.
`create_replica_group_from_registry` selects from persistent worker enrollment;
the caller supplies commitment/payout metadata for selected workers, not the
roster. Manual rosters remain an explicit insecure-test-mode path.

## Not done

- OCSP/CRL and automated certificate rotation.
- Independent external security audit.
- Production multi-host orchestration (service supervision, firewall, PKI).
- Full bond economics calibrated to risk.
- Sybil resistance beyond policy + minimum spot-check.
- A production-native BFT execution path.

Do not call this a production mainnet until those are closed and externally
reviewed.