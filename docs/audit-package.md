# Yuki replica audit 鈥?external review package

Status: release candidate. This document defines what an independent reviewer
should inspect and what is explicitly out of scope.

## Scope

1. Replica commit/reveal and share weighting.
2. Heterogeneous cross-device comparison and tolerance.
3. Worker key / assignment account / payout / chain binding.
4. Finality, challenge bonds, spot-check and referee gates.
5. mTLS server authentication and CRL revocation.
6. Settlement inclusion of `replayed` and `replicated` work only.

Out of scope for this candidate: production BFT consensus (four OS-process app_hash consistency plus offline-leader/state-sync rejoin and two-of-four no-quorum stall are tested; view-change/state-sync remain prototype) (a persistent vote journal now exists for double-sign protection), economic bond
calibration, OCSP, automated PKI, and multi-region orchestration.

## Evidence bundle

- Commit under review: `b06857c`.
- Full suite: 1189 tests.
- Replica tests: `tests/test_replica_groups.py`, `test_replica_http.py`,
  `test_replica_server.py`, `test_replica_selection.py`.
- Config tests: `tests/test_production_config.py`.
- Signed assignment tests: `tests/test_replica_assignment.py` (envelope issuance and group-from-assignment).
- Real 3070/5060 measurements:
  `docs/cross-backend-measurement-20261210.md`.
- Real 3070/5060 replicated settlement:
  `docs/replica-real-e2e-20261210.md`.
- Dual-host mTLS run: `docs/dual-host-mtls-20261210.md`.
- Economics model: `docs/replica-economics-simulation.md`.
- Release integrity: `docs/release-integrity.md`.
- Tolerance model: `docs/tolerance-calibration.md`.
- Referee daemon: `docs/referee-daemon.md`.
- Design: `docs/cross-backend-audit-design.md`.
- Deployment: `docs/certificate-lifecycle.md`, `docs/replica-http-auth.md`.
- Release checklist: `docs/release-candidate.md`.

## Reviewer questions

1. Can a worker or operator replay a reveal across chain, group, slot, worker
   account or payout account?
2. Can a disputed/finalized group be re-evaluated or re-materialized?
3. Can a revoked/rotated worker key still finalize or materialize works?
4. Can a revoked mTLS client certificate still submit a reveal?
5. Can a group bypass the minimum spot-check or referee gate?
6. Can a caller hand-pick a Sybil roster, and is the production path using the
   pool-selection primitive?
7. Are `trusted` and `pending` works excluded from the settlement denominator?
8. Is the bond direction correct (uphold returns the challenger bond, rejection
   slashes it)?
9. Does every accepted replicated work trace to a single assignment weight with
   sum-preserving slot shares?
10. Does settlement read the same evidence bytes that were signed and checked
    for backend/plausibility?

## Known limitations to state in the report

- No OCSP; CRL is the sole revocation signal.
- No independent external audit yet; this package is input to one.
- No production BFT execution.
- Sybil resistance is policy + enrollment + minimum sampling, not a
  cryptographic guarantee.
- Internal audit found five P1s; P1-2 (caller seed) is fixed, P1-3 is partial,
  P1-4/P1-5 are partially bound; an assignment digest is now unique to one coordinate. The operator HTTP route `/replica/group/from-assignment` creates groups from a signed assignment envelope; the legacy slot roster route is test-mode-only in production. In production (no insecure test mode), legacy group creation without an assignment_id is rejected, P1-1 enrollment still lacks Sybil resistance.
  These are not external-audit replacements.
- Manual rosters require the insecure test-mode gate; production should use
  `create_replica_group_from_registry` over persistent worker enrollment.

## Reproduction commands

```powershell
$env:PYTHONUTF8="1"
.\.venv\Scripts\python.exe -B -m pytest -q -o addopts= -p no:cacheprovider --basetemp D:\YukiRuntime\tests\audit-full
```

Production config check:

```powershell
.\.venv\Scripts\python.exe scripts\check_production_config.py
```

Real dual-host test artifacts:

```text
X:\Yuki\trials\dual_mtls\host_e2e.py
X:\Yuki\trials\dual_mtls\remote_worker.py
```








































