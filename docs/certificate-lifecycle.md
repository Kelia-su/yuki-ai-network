# Replica mTLS certificate lifecycle

This is an operational procedure, not an automated PKI. The mTLS server is
`src/yuki/replica_server.py`; it is not started by default.

## Roles

| Certificate | OU | Allowed operations |
|---|---|---|
| server | none | TLS server identity |
| operator client | `yuki-replica-operator` | create/read replica groups |
| worker client | `yuki-replica-worker` | submit signed reveals, read groups |

A worker certificate must never be placed in an operator path. Do not reuse one
key for both roles.

## Issuance

1. Keep the client CA private key offline or in an HSM.
2. Issue server certificates with a SAN containing the exact bind address.
3. Issue client certificates with exactly one OU: operator or worker.
4. Set `keyUsage=digitalSignature` and `extendedKeyUsage=clientAuth` on client
   certificates.
5. Record serial, subject, OU, issuance time, expiry and owner in the operator
   inventory.

## Revocation

- Publish a PEM CRL from the client CA.
- Run the server with `crl_path=...` and `require_crl=True`.
- The server verifies the CRL issuer/signature and validity window at startup
  and rejects revoked client serials at connection time.
- Revoke immediately for lost keys, role changes, compromised hosts or
  decommissioned workers.
- Republish the CRL before `nextUpdate`; an expired CRL must fail startup.

## Rotation

1. Issue a replacement certificate/key with the same OU.
2. Deploy it to the worker/operator.
3. Verify a signed reveal/read succeeds.
4. Revoke the old certificate and publish an updated CRL.
5. Restart or reload the server so the new CRL is active.

The server reloads a changed CRL on the next connection and fails closed when the
CRL expires or cannot be parsed. There is no OCSP responder in this release
candidate; CRL is the sole revocation signal.

## Server configuration

```text
YUKI_REPLICA_MTLS=1
YUKI_REPLICA_SPOT_CHECK_RATE=0.001
YUKI_REPLICA_TLS_CERT=/etc/yuki/replica/server.crt
YUKI_REPLICA_TLS_KEY=/etc/yuki/replica/server.key
YUKI_REPLICA_TLS_CLIENT_CA=/etc/yuki/replica/client-ca.crt
YUKI_REPLICA_TLS_CRL=/etc/yuki/replica/client.crl.pem
```

`YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE` must not be set.

Run `scripts/check_production_config.py` before starting the adapter.

## Network and service

- Bind the mTLS listener to a private interface, not `0.0.0.0`.
- Allow only the replica worker/operator networks in the host firewall.
- Do not expose port 9443 or the configured port to the public Internet.
- Run under a dedicated service account with read-only access to the node DB
  except the intended write paths.
- Supervise with a service manager; restart on failure and retain logs.
- Never place plaintext HTTP in front of this listener.

## Remaining gaps

- OCSP is not implemented.
- No automated CRL publication or scheduling.
- No automated certificate issuance/rotation.
- No HSM integration.
