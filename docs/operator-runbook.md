# Operator runbook



What to check, what to run, and what each knob does. Written for one operator

running a single-coordinator testnet.



## Health



| Question | Command |

| --- | --- |

| Is the coordinator serving? | `curl -s http://HOST:PORT/health` |

| Is it on the expected chain? | the same response carries the height |

| Is work being accepted? | `SELECT COUNT(*) FROM works` and `audit-stats.jsonl` line count should both grow |

| How much headroom did audits have? | `tail -1 audit-stats.jsonl` |



`audit-stats.jsonl` is appended once per accepted submission:



```json

{"passed": true, "reason": "within tolerance",

 "stats": {"max_abs": "1.9e-12", "mean_abs": "3.0e-16", "max_rel": "1.99",

           "elements": 87232, "tensors": 18},

 "work_id": "wu-..."}

```



Read `max_abs` against the tolerance (`atol=1e-9 + rtol=1e-7 x scale`). Ignore

`max_rel`: its denominator is near-zero delta elements and it sits around 1.9 even

on a perfectly good round.



What to expect: a replay on the same host as the original returns exactly zero,

because the same binaries compute the same operations in the same order; a replay

on a different CPU returns about `1e-12` to `2e-12`. Both are far inside the

tolerance, and a value near `1e-9` means something changed and deserves a look.



```

python scripts/audit_summary.py path/to/audit-stats.jsonl

```



## TLS



The dispatch server can terminate TLS itself; the handshake happens before any

HTTP byte is parsed, so a plaintext client cannot even send a request.



```

yuki-node serve --text-dispatch --allow-lan --lan-token-file /etc/yuki/token \

    --host 192.0.2.10 --port 18472 \

    --tls-cert /etc/yuki/server.pem --tls-key /etc/yuki/server.key

yuki-miner --url https://192.0.2.10:18472 --wallet ... --cafile /etc/yuki/server.pem

```



`--tls-cert` and `--tls-key` must be given together and are refused on the native

RPC server (TLS applies to the dispatch server, so add `--text-dispatch`). The

certificate may be self-signed; the miner trusts it explicitly through `--cafile`

rather than a system bundle, and the endpoint validator still requires a literal

IPv4 address. TLS wraps the listener, so it protects bodies, headers and the LAN

token alike; the token check remains as a second factor.



## Knobs



| Variable | Default | Meaning |

| --- | --- | --- |

| `YUKI_AUDIT_PARALLEL` | 1 | concurrent audit replays, clamped to 1..32 |

| `YUKI_RESULT_SLOTS` | 2 | concurrent result uploads, clamped to 1..64 |

| `YUKI_CHALLENGE_SLOTS` | 2 | concurrent challenge replays, clamped to 1..16 |

| `YUKI_CHALLENGES_PER_DAY` | 8 | challenge replays one account may request per epoch |

| `YUKI_CHALLENGE_BAN_AFTER` | 5 | false challenges before the account is banned (0 disables) |
| `YUKI_NEW_CHALLENGES_PER_DAY` | 1 | challenge limit for accounts with fewer than 20 accepted works |
| `YUKI_AUDIT_BUDGET_SECONDS` | 3600 | CPU seconds one account may consume on replay per epoch (0 disables) |
| `YUKI_AUDIT_RATE` | 1.0 | fraction replayed when trust mode is on; 1.0 replays everything |
| `YUKI_TRUST_UNSAMPLED` | 0 | testnet trust mode: skip replay for unsampled results after commitment and shape checks; requires `YUKI_ALLOW_INSECURE_TRUST=1` |
| `YUKI_TRUST_CROSS_BACKEND` | 0 | testnet experiment: accept a backend-mismatched result as trusted, never as a replay verdict; requires `YUKI_ALLOW_INSECURE_TRUST=1` |
| `YUKI_REQUIRE_COMMITMENT` | 0 | require a signed `/text-commit` before a result (set 1 in production) |
| `YUKI_HTTP_MAX_CONCURRENCY` | 16 | concurrent HTTP request handlers per dispatch/RPC server, clamped to 1..256; excess connections get a retryable 503 without spawning a thread |
| `YUKI_PROMOTE_ACCOUNTS` | unset | comma/whitespace separated 32-byte hex accounts allowed to call `POST /promote-pending`; unset or empty disables the route (403) |
| `YUKI_TRUSTED_PROXY` | unset | comma-separated list of **IP literals** for reverse-proxy peers (e.g. `127.0.0.1`); when the TCP connection arrives from one of these addresses the dispatcher reads the real client IP from `X-Real-IP` (or the first entry of `X-Forwarded-For`) for per-IP rate limiting — headers from other connections are ignored to prevent spoofing |
| `YUKI_COMMIT_REVEAL` | 0 | require a `delta_commitment` field in `/text-commit`; mainnet forces this on unconditionally |
| `YUKI_V5_TLS` | 0 | set to `1` to use `https://` for all v5 consensus peer connections (`/v5/proposal`, `/v5/proposal/content`, `/v5/vote`); a warning is logged at startup when non-loopback peers are used without TLS |

| `YUKI_LAN_TOKEN_FILE` | unset | required for LAN mode; the server refuses to start without it |



Raise the two concurrency knobs together. A single submission holds one result

slot while it audits, so slots below the audit gate simply queue.



## Throughput



```

python scripts/concurrent_bench.py --miners 4 --steps 128 --parallel 1 --slots 4

python scripts/concurrent_bench.py --miners 4 --steps 128 --parallel 4 --slots 4

```



Four miners submitting at once: 16.8 s serial against 11.1 s with a gate of four,

about 1.5x. Use the same `--miners` and `--steps` when comparing, and note the

workers share the cores, so the gate is one constraint among several.



## Housekeeping



```

python scripts/prune_objects.py --root /srv/yuki/text-dispatch --db /srv/yuki/testnet.db

python scripts/prune_objects.py --root /srv/yuki/text-dispatch --db /srv/yuki/testnet.db --apply

```



The first run is a report; only `--apply` deletes. It refuses a threshold inside

the seven-day appeal window, never touches a digest the database still references

(baselines, corpora, evidence, audit records), and always keeps the newest two

files per directory so a checkpoint that is about to be submitted is safe.



## Bond ledger (not used by challenges)



Challenges no longer take a bond.  The `bonds` table remains as a generic ledger for

future mechanisms; it is not part of the challenge path.  A lock restricts spending

without moving coins: `lock_bond` inserts a row and

the transfer path subtracts open bonds before it accepts a spend, so the balance

itself stays untouched. That is deliberate - block validation rebuilds supply from

the block's state, which has no bonds table, so a debit at lock time would make every

later block fail `check_supply`.



* `slash_bond` moves the amount from the worker to the beneficiary in one registry

  call and mints nothing; `reconcile()` still balances and `total_supply` is

  unchanged.

* `reconcile()` reports `locked_bonds` on the side; the supply identity itself is

  unchanged, because locks are a restriction, not a bucket.

* `GET /bonds` lists the ledger (`?status=locked|released|slashed`) with a

  `locked_total`; it honours the LAN token like `/runtime`.

* Locks are local accounting, not consensus state: two nodes agree on balances but

  not on who has bonds locked. One coordinator is fine; a second independent node

  makes that a real divergence (see `bond-locked-balances-design.md`).

* The challenge route no longer calls `lock_bond` or `release_bond`.



## Challenges



`POST /challenge` with `{"work_id": "wu-..."}`, signed by a registered account over

`/challenge`, the work id and a timestamp (`X-Yuki-Account`, `X-Yuki-Time`,

`X-Yuki-Signature`). No deposit is taken. Abuse is bounded by

`YUKI_CHALLENGES_PER_DAY`, and an account with `YUKI_CHALLENGE_BAN_AFTER` false

challenges is refused.  The challenge clock starts when the work becomes auditable: a

`pending_review` result gets `accepted_height` reset on promotion, so its B+2 deadline

starts at promotion rather than at the original upload.  A window with any pending

challenge row cannot be sealed.



The coordinator reloads the recorded signed share, evidence and checkpoint from the

accepted store, verifies each against its digest, and replays the segment with the

same auditor used at submission:



* replay passes → the work holds (`status: upheld`); the false challenge counts

  toward the ban threshold

* replay fails → `status: mismatch`; the work is set to `reverted` and **nothing is

  paid out**, because paying a challenger from a confirmed reward is not implemented

* an error is reported as an error; there is no bond to get stuck

* a failed work is set to `reverted` and sealing only pays works that are still

  `audited`, so the worker loses exactly the reward it failed to earn



Sealing can also require a minimum age:



```

yuki-node seal-window --day 0 --window-id w0 --window-cap 10 --min-age-days 7

```



With `--min-age-days 7` a day cannot be sealed until the test clock is seven days

past it, which keeps its rewards pending - and therefore challengeable - for the

whole appeal window. Default is 0, which seals immediately.



## Cross-backend trust (testnet experiment)

`YUKI_TRUST_CROSS_BACKEND=1` is narrower than trust mode.  A result from the
coordinator's own backend is still replayed normally.  Only a result that raises
`BackendMismatch` is stored as audited with a `trusted-sample:` digest, after the
commitment, signature, evidence-shape and checkpoint-digest checks.  It is never
labelled as a replay pass, and since schema v15 such work carries
`audit_mode='trusted'` and `weight='0'`; seal/settlement selects only
`audit_mode='replayed'`, so a trusted result can never be paid.

This is how the 3070 coordinator accepted a 5060 result in the same settlement
window.  It is a testnet bridge for heterogeneous hardware, not proof of correct
training; a matching-backend replay or replica comparison is still required for a
real audit.

**Security gate:** both trust experiments require
`YUKI_ALLOW_INSECURE_TRUST=1` in addition to their own flag. Without it the
coordinator refuses to construct. A 2026-12-10 short test showed that a tampered
5060 evidence payload was accepted as `trusted-sample` under this mode; never
enable it on a settlement network.

## Trust mode (testnet only)

`YUKI_TRUST_UNSAMPLED=1` changes the coordinator from "replay every result" to
"replay the sampled results only".  `YUKI_AUDIT_RATE` is the sampling fraction;
for example `YUKI_AUDIT_RATE=0.01` replays about 1% and accepts the other 99% after:

* the signed checkpoint/evidence commitment matches;
* the evidence parses, binds to the assignment, has the model's tensor names and
  shapes, is finite and is not all-zero;
* the result checkpoint hash matches the signed evidence.

The unsampled work is stored as `audited` with `audit_mode='trusted'` and
**cannot settle**; seal/settlement selects only `audit_mode='replayed'`.  It is not proven to be
correct: a challenge still forces the full replay and can revert it.  This mode is for
testnet experiments under the "only do not submit false data" policy, not a production
verification claim.

## CPU referee (test/arbitration primitive)

`text_work.audit_worker_result(..., device_override="cpu", referee=True)` can
replay a backend-mismatched evidence on CPU with caller-supplied calibrated
tolerances. Default audit behavior still refuses a backend mismatch. This
primitive is not yet wired to replica-group arbitration or settlement.

Commitments and promotion

Before a worker uploads a result it signs `/text-commit` with the assignment digest and
the checkpoint and evidence digests.  The coordinator stores one commitment per
assignment; a result whose digests do not match it is rejected.  Set
`YUKI_REQUIRE_COMMITMENT=1` to reject results that have no commitment at all.

`POST /promote-pending` requires a signed header set from a **configured
operator account** (`X-Yuki-Account`, `X-Yuki-Time`, `X-Yuki-Signature` over
`/promote-pending`).  The account must be a registered coordinator account
listed in `YUKI_PROMOTE_ACCOUNTS` (comma or whitespace separated 32-byte hex);
an unset or empty list disables the route, and a malformed list refuses to
start the coordinator.  The LAN token still applies in LAN mode.  Unsigned
loopback calls get 401, registered accounts that are not listed get 403.
`GET /health` and `GET /network` return an O(1) view (height, day and scalar
identity fields) and do not scan the work/reward tables.

## Schema



The database carries `schema_version` in `meta` and migrates forward on open:



| Version | Change |

| --- | --- |

| 1 | baseline |

| 2 | `pool` column on `sealed_windows` and `treasury_payouts` |

| 3 | `pool` joins the primary and unique keys |

| 4 | `bonds` table (legacy challenge bonds; now a generic ledger) |

| 5 | `work_shares` table: which signed share settled each work |
| 6 | one challenge per (work, challenger) |
| 7 | `pool` column on `works` and `rewards` |
| 8 | second pool renamed inference |
| 9 | `pending_review` status for backend-mismatched results |
| 10 | second pool renamed back to deployment |
| 11 | `text_commitments`, `audit_pool`, `audit_rewards`, `audit_payouts`, `audit_usage`, `bans`, `devices` |



A database newer than the build is refused rather than downgraded. A file whose

shape is older than its version row claims is migrated from the shape, not the

row.



## Backups



```

python scripts/backup_node.py --data-dir /srv/yuki --out /backup/yuki-$(date +%F).db

```



Reads a consistent snapshot through SQLite's online backup API rather than copying

the file, refuses to call it a success unless `PRAGMA integrity_check` returns `ok`,

gzips the result and prints its SHA-256 and the block height it captured. Safe to run

while the node is serving; a test exercises exactly that with a writer running.



```

# hourly, keeping the newest 24

0 * * * * python scripts/backup_node.py --data-dir /srv/yuki \

    --out /backup/hourly-$(date +%Y%m%d%H).db --keep 24

# verify any archive without a node running

python scripts/backup_node.py --verify /backup/hourly-2026120801.db.gz

```



Rotation groups archives by the part of the name before the first dash, so stems

like `hourly-2026120801.db` prune together. `--verify` restores into a temporary

directory, runs the integrity check and prints the captured height; it exits

non-zero on a broken archive.



## Deploying a change to a remote node



Copy the whole `src/yuki` tree, not a list of the files you think changed:



```

tar -czf yuki-src.tgz -C src yuki

scp yuki-src.tgz host:/tmp/ && ssh host 'tar xzf /tmp/yuki-src.tgz -C /srv/yuki/src'

```



A whitelist fails exactly when a change adds a file - which is when it matters

most.



## Backups and migration



1. Pre-copy `text-dispatch/objects/` and `text-dispatch/accepted/` while serving.

   They are content addressed and never rewritten.

2. Stop and **disable** the unit, then rotate the token.

3. `Connection.backup` (not `cp`), gzip, transfer, `sha256` both sides.

4. Start the target and verify: `integrity_check`, height, tip hash, registry

   hash, state root, `reconcile()`.

5. Keep the old host disabled for 24 hours.



Measured on 2026-12-07: 4.06 MB database, 646 KB after gzip, 0.94 s to transfer

over a shaped 20 Mbps link, 19 ms to verify.



## Two things that will bite



* **`os.kill(pid, 0)` on Windows is not a liveness check.** It terminates the

  process. Use `OpenProcess` with query rights; see `collaboration/worker_watchdog.py`.

* **PowerShell piping to stdin adds a BOM.** A key stored that way is one byte

  longer and fails authentication. Pass secrets through an environment variable and

  strip `\ufeff`.



## When something is wrong



| Symptom | First check |

| --- | --- |

| Miners get 401 | clock skew above 120 s, or token/keys changed |

| Miners get 429 | `YUKI_RESULT_SLOTS` too low for the submission rate |

| `audit-stats.jsonl` empty | no submission has passed, or the runtime path moved |

| Coordinator refuses to open the database | schema newer than the build |

| Worker silent for minutes | `collaboration/watchdog.log`, then restart the worker |

