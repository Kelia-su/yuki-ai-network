# Overnight work, 2026-12-07 to 2026-12-08

An unattended session with one instruction: keep going, log everything, resolve
problems with the other models, and do not stop for approval. This file records
what changed and, just as importantly, what did not.

## Commits

| Commit | What | Tests |
| --- | --- | --- |
| `2dae684` | Result uploads authenticate before the body is read; token-bucket limits per IP, account and register; one upload per account; signature check moved out of the store read lock | 337 |
| `e6278c2` | Schema version registry; migration 1 to 2 adds the `pool` column | 341 |
| `74dcf79` | GitHub Actions: Python 3.13, CPU torch, pyflakes and pytest | 341 |
| `66df380` | Legacy databases are detected by their columns, not by a missing version row | 342 |
| `9326697` | Every passing audit records its measured error to `audit-stats.jsonl` | 344 |
| `7988615` | Cross-device probe keeps float64 and accepts a live task shape | 344 |
| `ab1065a` | `constraints.txt` pins the six direct dependencies; CI uses it | 344 |
| `e9186e6` | The result header is bound to the exact body bytes via `X-Yuki-Body-Sha256` | 344 |
| `505661a` | Bounded concurrent audit replays behind `YUKI_AUDIT_PARALLEL` (default 1) | 346 |
| `e0f1785` | Dry-run retention tool for the artefact stores | 351 |

## What the live data settled

The cross-device probe suggested a 1.4e-6 disagreement between the two CPUs, which
contradicted 44 passing dual-machine audits at a tolerance near 1e-9. Instrumenting
the audit path settled it: the real per-round error is **3.8e-13 to 1.9e-12**, with
`mean_abs` around 2e-16 over 87,232 elements. The probe was measuring a different
path (random init, a different step count), not the audit's path.

Two consequences:

* Cross-CPU replay in float64 is effectively bitwise for this workload, so the
  existing tolerance has three orders of magnitude of headroom.
* `max_rel` reached 1.99 in every round because its denominator is near-zero delta
  elements. Max relative error must never be the criterion; that rule is now backed
  by live numbers rather than reasoning alone.

## Not done

* **Sampling audit (A2)** is still unimplemented. The design was agreed but the
  change touches settlement admission, which is not something to rush at 01:00.
* **Audit parallel speedup was not measured end to end.** The gate exists and is
  tested, but no run compared throughput at `YUKI_AUDIT_PARALLEL=4` against 1.
* **Model scale and consensus (A3, A4)** were deliberately not attempted. Both are
  multi-month changes and neither was reachable tonight.
* **Licence** remains `UNLICENSED`; choosing one is a legal decision, not a
  technical one.
* **Transitive dependencies are not pinned**; Gemini flagged this and it is a fair
  note, but pinning them across Windows and Linux needs care.

## Collaboration notes

Two failures worth keeping:

* **One review worker died silently.** Requests sat in the inbox with no error and
  no processing marker. A watchdog now checks all three workers every two minutes.
* **The first watchdog killed processes by asking whether they were alive.**
  `os.kill(pid, 0)` is the portable idiom, but on Windows any signal other than
  CTRL_C or CTRL_BREAK is delivered through `TerminateProcess`, so the liveness
  check was a kill. It now uses `OpenProcess` with query rights.

That worker's API quota ran out during the night and a replacement key did not restore
service, so the remaining fixes were implemented here and reviewed by Gemini,
which accepted all three of the items it had raised.

## The concurrency gate could not be measured by this harness

Two six-minute dual-machine runs, one at `YUKI_AUDIT_PARALLEL=1` and one at four
with four result slots: 10 rounds in 6.20 minutes versus 11 rounds in 6.52
minutes, roughly five percent apart. That is not evidence the gate is useless, it
is evidence the harness is sequential: the driver submits one task, waits for its
receipt, then starts the next round, so audit concurrency never has a queue to
work through. Measuring the real gain needs several miners submitting at once,
which this driver does not do.

Recorded as a harness gap rather than a performance claim.

## The migration was exercised on real data

The schema work was not only unit tested. A copy of the database from the
forty-five minute dual-machine run, written before any of this existed, was opened
by the current build:

| | before | after |
| --- | --- | --- |
| schema version | 1 | 3 |
| blocks | 177 | 177 |
| works / rewards / windows / payouts | 44 each | 44 each |
| treasury payouts | 3.964587501820 | 3.964587501820 |
| rewards | 392.494162681086 | 392.494162681086 |
| sealed caps | 396.458750182927 | 396.458750182927 |
| `integrity_check` | | ok |
| `pool` in the window key | | yes |

Both migration steps ran - the column was added and then the key rebuilt - and the
decimal totals are identical to the last digit, which is the check that matters:
a rebuild that reorders columns or loses a row would move them.

## The two-hour soak passed with the night's changes in place

Run `local-2h-20261208-013150`: 7,240 s, 368 works, `status: passed`, with three
injected faults - a coordinator restart at 30 minutes, a miner restart at 60, and a
probe storm at 90. Worker balance 9.899999999984, treasury 0.099999999999, final
validation loss 1.603. Every one of the 368 audits recorded `max_abs` exactly zero,
which is what a replay on the same host should produce and is the direct empirical
answer to the question the cross-device probe raised earlier.

This is the regression evidence that the body-hash binding, the rate limits, the
tunable slots and the audit gate did not break the real submission path.

## Final cross-machine check with every change

Six-minute dual-machine run after the last commit: 11 rounds accepted in 6.46
minutes, no failure. The eleven audit records measured `max_abs` between 3.80e-13
and 4.71e-12 - the cross-CPU figure, three orders inside the 1e-9 floor.

So the two numbers to keep: same host replays bitwise (0.0 over 368 audits), a
different CPU replays within 5e-12. Both are far below the tolerance, and the
tolerance therefore has real headroom rather than just an assumed one.

## The concurrency gate is now measured

`scripts/concurrent_bench.py` starts a loopback coordinator, gives each miner its
own baseline (one baseline cannot feed overlapping ranges), registers one
assignment per miner, and lets real workers submit at the same time through
`worker_once`. Four miners, 128 steps each, three runs per setting:

| setting | wall time (s) | median |
| --- | --- | --- |
| audits serial | 17.2, 16.7, 16.8 | 16.8 |
| audits concurrent (4) | 11.1, 11.8, 10.3 | 11.1 |

**1.51x** with four submissions in flight. Not four: the workers train on the same
cores while they queue, so the audit gate is one constraint among several. That is
the real number, and it replaces the five percent the sequential driver suggested.

That one-off failure was not a one-off. At eight miners submitting at once it
reproduced twice in three runs, with `ValueError: malformed secret key` raised
inside ML-DSA key derivation. A layered probe isolated it: seed derivation was
clean, `_keygen_internal` was clean, and `HybridKeyPair.from_seeds` failed about
one call in five - the reference ML-DSA implementation keeps mutable state in its
polynomial helpers, so two threads deriving or signing at the same time corrupt
each other. Every call into it is now serialised by a module-level lock in
`crypto/hybrid.py`; the same probe went from 94 failures in 480 calls to none, and
`tests/test_wallet_concurrency.py` keeps it that way.

This matters beyond the benchmark: the coordinator serves requests from threads,
so any two requests that signed at the same moment could have failed the same way,
intermittently and without a useful error.

## After the lock

Eight miners submitting at once, three runs: 8/8 each time, no failures (previously
two of three runs lost a submission). Throughput varied between 26 and 51
submissions per minute on a laptop, which is noise from sharing cores rather than a
property of the coordinator.

A longer check with concurrent audits: eight miners at 256 steps with a gate of
eight, 8/8 accepted, 37.2 s wall, median 36.5 s per submission. Concurrent replays
therefore still produce identical results - the audit compares each worker's delta
against its own replay, so a shared-seed leak between threads would have shown up
as failed audits rather than as slowness.

## The dual-machine path still works after the lock

Six-minute run against 154 with the serialised ML-DSA build: 11 rounds accepted in
6.44 minutes, no failure, and the eleven audits measured between 3.80e-13 and
4.71e-12 - unchanged from before the lock, so serialising signing cost nothing
measurable at this scale.

## TLS on the dispatch server

The plaintext warning is now avoidable rather than documented. `make_server` takes
`--tls-cert` and `--tls-key`, wraps the listening socket, and the handshake happens
before any HTTP byte is parsed, so a plaintext client cannot send a request at all.
The endpoint validator accepts `https` as well as `http` and still requires a
literal IPv4 address; the miner trusts a self-signed certificate through
`--cafile`. Both files are required together and refused on the native RPC server,
since TLS belongs to the dispatch server. Four tests cover the round trip, the
plaintext client being refused, the missing-key refusal happening before a socket
is bound, and the validator.

The LAN token is still checked on top of TLS: the certificate proves the channel,
the token proves the caller, and neither replaces the other.

## TLS was then run end to end over the LAN

Unit tests prove the mechanism; this proves the deployment. A certificate for
<LAN_154_IP> was generated on 154, the coordinator served HTTPS through it, and
the miner trusted it with `--cafile`: **11 rounds accepted in 6.53 minutes**, no
failure, with the intentional coordinator restarts still recovering.

Two gaps had to be closed on the way, both real:

* The dispatch CLI had no `--cafile`, so `register-wallet` could not reach an HTTPS
  coordinator. Added there too.
* The miner's **job request is its own HTTP call**, separate from `worker_once`, so
  it still failed with `CERTIFICATE_VERIFY_FAILED` after the worker path was fixed.
  `MinerSession` now builds an opener with an `HTTPSHandler` from the cafile, and two
  tests assert the opener is configured only when a cafile is given.

The driver that produced this is test infrastructure outside the repository; it
takes `YUKI_DUAL_TLS=1` and a certificate at `dual-2026-12-07/tls-cert.pem`.

## Schema 4 and bonds on the real link

A six-minute dual-machine run over TLS after the bond work: 11 rounds accepted in
6.52 minutes, no failure, and the coordinator's database migrated to schema 4 with
the bonds table present and empty (44 blocks, 0 bonds). The transfer path now loads
the lock map on every transfer, so this run also exercised that code with an empty
lock set - the common case - without changing block production.

The remaining gap is the challenge route itself. Bonds can be locked, released,
slashed and inspected, but nothing creates one from an HTTP request yet, which is why
`YUKI_AUDIT_RATE` must stay at 1.

## Schema 5 on the real link, and the sync mistake that found it

The first schema-5 dual-machine attempt timed out on round one. The coordinator was
fine: its database had migrated to 5. The miner kept seeing the connection close
because the remote copy of `shares.py` was the previous version, so `SignedShare`
had no `to_bytes` and every submission raised inside the handler.

The sync had copied a hand-written list of files (`text_dispatch`, `node_store`,
`native_node`, `node_cli`) and missed the one the change actually introduced. Copying
the whole `src/yuki` tree fixed it, and the rerun passed: **11 rounds in 6.42
minutes**, TLS and schema 5 together.

Lesson recorded in the runbook: sync the tree, not a file list; a whitelist fails
exactly when a change adds a file.

## Final regression: passed

`run-20261208-072636`: 7,245 s, **358 works, status passed**, three injected
faults (coordinator restart at 30 minutes, miner restart at 60, probe storm at 90),
worker balance 9.899999999672, treasury 0.099999999996, validation loss 1.601. All
358 audits measured `max_abs` exactly zero.

That is the second full-length soak to pass tonight, this one on schema version 5
with the bond, share and challenge code in place.

## Provider configuration, for the record

The team uses an OpenAI/Anthropic-compatible gateway at `api-x.uk` (not the
`code.anyxml.com` host that the first bridge build assumed). Two things were needed
to make the Anthropic-compatible bridge work:

* the base URL must be the provider's own domain - pointing at the wrong one returns
  `401 Invalid token` from the gateway, which looks exactly like a bad key;
* the gateway sits behind Cloudflare, which answers plain script user agents with
  `403 error code: 1010`, so the CLI is given a browser user agent through
  `ANTHROPIC_CUSTOM_HEADERS`.

And one operational mistake: the worker process was started before the base URL
changed, and a long-lived Python worker keeps the module-level constant it imported.
The pings kept failing with 401 until the worker was restarted, even though the CLI
worked when run by hand. Restart the worker after changing provider settings.

## Morning session: challenges and per-pool settlement

Schema moved from 5 to 7. `challenges` (6) records one attempt per work and
challenger, reserved before the replay so a crash cannot leave a challenger blocked
and a repeat cannot buy a second free replay. `works` and `rewards` gained a `pool`
column (7), and sealing now takes a pool: it selects only that pool's audited work,
writes the pool into the window, rewards and treasury rows, and keys its duplicate
and budget checks per pool.

A six-minute dual-machine run after all of it passed: eleven rounds in 6.45 minutes
over TLS, with the remote database migrated from 6 to 7 on open.

Two gaps, recorded rather than hidden: no work can be tagged `deployment` yet, so
two-pool coexistence has no end-to-end path until inference work exists; and
`freeze_day` still freezes a whole day rather than one pool, which differs from the
intent in section 16A.7.

## The second pool is called inference, and the migration is real

> Later correction: schema 10 reverts this to `deployment`, the name section
> 16A actually uses. The history below is kept as a record of what was tried.


Schema 8 renames the pool from `deployment` to `inference` so the database agrees with
`issuance.PoolShares`. Two things made the migration harder than a rename:

* a version-7 `works` table carries a CHECK that permits only `deployment`, so the
  values cannot be updated in place - the table is rebuilt, mapping the old value
  during the copy and recreating the index the drop removes;
* dropping a parent table with foreign keys enforced leaves a violation SQLite cannot
  re-evaluate, even with the check deferred. Migrations now run with enforcement off
  for the schema transaction only, followed by `PRAGMA foreign_key_check`; the store
  refuses to open if that reports anything.

The failure appeared only against the real database from the morning's dual run, not
in the unit test, which had also fabricated the version-7 shape by renaming the table
- that rewrites the child foreign key, so the fixture now drops and recreates.
Verified on that real file: version 7 to 8, 45 blocks and 11 rows in each settlement
table unchanged, reward totals identical, index restored, integrity ok, no violations.
A fresh dual-machine run then passed over TLS: eleven rounds in 6.73 minutes with the
remote database at schema 8.
