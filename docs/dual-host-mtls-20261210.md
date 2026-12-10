# Dual-host mTLS replica test — 2026-12-10

## Topology

- RTX 3070 host (192.168.1.103): NativeNode + replica mTLS server on port 9443
- RTX 5060 host (192.168.1.101): worker client over SSH-launched process

## Certificates

Generated test CA, server cert with SAN 192.168.1.103, operator cert OU
`yuki-replica-operator`, worker cert OU `yuki-replica-worker`. The 5060 worker
connected with the worker certificate; plaintext is impossible on the listener.

## Result

5060 signed and submitted its reveal over mTLS:

```text
HTTP 200
{"slot": 0, "status": "revealed", "idempotent": false}
```

3070 completed:

```text
verdict accepted
worst_abs 1.3650481833e-05
finalize height 2
replicated works 5/5
seal user_total 9.4
entries 4.7 / 4.7
treasury 0.1
```

## Test artifacts

- `X:\Yuki\trials\dual_mtls\host_e2e.py`
- `X:\Yuki\trials\dual_mtls\remote_worker.py`

The test used the explicit insecure test mode for synthetic commitments; the
secure commitment path is covered separately by `test_commit_required_group_accepts_valid_evidence_nonce`.
The mTLS server and certificate checks are covered by `tests/test_replica_server.py`.

## Remaining deployment work

- OCSP/CRL and certificate rotation.
- Real operator/worker certificate provisioning.
- Firewall/port policy and service supervision.
- External audit.