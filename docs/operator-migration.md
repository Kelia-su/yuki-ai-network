# Operator migration: moving the coordinator without losing state

A drill was run on 2026-12-07 against real state from the 45-minute dual-machine
run: source 154, target this host, link shaped to 40 ms one-way at 20 Mbps with
`scripts/latency_proxy.py` to imitate a remote server. Numbers below are measured,
not estimated. Scope: single operator, testnet, no value at stake.

## What actually has to move

| Path | Size | Nature |
| --- | --- | --- |
| `node/testnet.db` | 4.06 MB | mutable, single writer |
| `node/text-dispatch/accepted/` | 120 MB | content addressed, immutable |
| `node/text-dispatch/objects/` | 90 MB | content addressed, immutable |
| `node/producer.yukibak` | 387 B | encrypted key, needs its password |
| `node/node-config.json`, `node.lock` | small | configuration |
| LAN token file | small | must match what miners hold |

The database is **4 MB, not the 100+ MB that the run directory suggests**. The
bulk is the immutable artefact store. That distinction decides the procedure: the
immutable part is copied while the coordinator is still serving, and only the
4 MB database moves inside the outage.

## Measured

| Step | Time |
| --- | --- |
| `sqlite3.backup` equivalent (Python `Connection.backup`) | < 1 s |
| gzip -9 | 4.06 MB -> 646 KB in under 1 s |
| SSH connect through the shaped link | 0.49 s |
| Transfer 646 KB at 20 Mbps shaped | 0.94 s |
| Decompress | < 1 s |
| Integrity check plus six-way verification | **19 ms** |

Verification on the target matched the source exactly:

```
integrity_check   ok
height            176            (source 176)
block hash        d3f13acf...    (source d3f13acf...)
registry sha256   a63d93f6...    (source a63d93f6...)
state root        fed57d47...    (source fed57d47...)
rows              blocks 177, works 44, rewards 44, sealed_windows 44
```

## Procedure

### Before the window (no service impact)

1. Deploy the code and the virtual environment to the target, run its tests, and
   install the unit file. **Do not start it yet.**
2. Copy the immutable store while the coordinator runs:

   ```
   rsync -a --partial --append-verify \
     coordinator:/srv/yuki/node/text-dispatch/objects/  target:/srv/yuki/node/text-dispatch/objects/
   rsync -a --partial --append-verify \
     coordinator:/srv/yuki/node/text-dispatch/accepted/ target:/srv/yuki/node/text-dispatch/accepted/
   ```

   These files are content addressed and never rewritten, so a repeat simply
   confirms what is already there.
3. Copy `producer.yukibak`, `node-config.json` and the LAN token file, and
   confirm the miners will still hold the same token.
4. Confirm both hosts agree on the wall clock. Signatures are rejected outside a
   120 s window, so a clock skew after cutover rejects every request.

### In the window

1. Stop dispatching new work and let in-flight tasks finish.
2. Stop the coordinator **and disable its unit**. `stop` alone is not enough:

   ```
   systemctl stop yuki-coordinator
   systemctl disable yuki-coordinator
   ```

   A disabled unit cannot be pulled back up by `Restart=always` or by a reboot, and
   two coordinators writing the same state is the one failure this procedure
   cannot recover from.
3. Remove or rotate the token the old host accepts, so a miner that still resolves
   to the old address cannot succeed.
4. Take the snapshot **after** the service is down:

   ```
   python3 - <<'PY'
   import sqlite3
   src = sqlite3.connect("/srv/yuki/node/testnet.db")
   dst = sqlite3.connect("/tmp/migrate.db")
   src.backup(dst)
   dst.close(); src.close()
   PY
   gzip -9 -f /tmp/migrate.db
   sha256sum /tmp/migrate.db.gz
   ```

   `Connection.backup` is the online backup API: it includes committed WAL pages
   and needs no separate `wal_checkpoint`. Copying the file with `cp` while WAL is
   active can produce a torn copy; shipping a WAL file on its own is worse, because
   a checkpoint on the source resets the frame sequence and the target ends up
   with a file that opens but is inconsistent.
5. Transfer the 646 KB archive, compare `sha256` on both sides, decompress on the
   target.
6. Start the target and run the verification below before switching traffic.
7. Switch the miners (DNS or their configured URL) and watch one full block.
8. Keep the old host powered down but intact for 24 hours. It is disabled, so it
   cannot accept work by accident.

### Verification checklist

```
PRAGMA integrity_check                     -> ok
SELECT MAX(height) FROM blocks             -> equals the height recorded at stop
SELECT hash FROM blocks WHERE height=...   -> equals the recorded hash
row counts for blocks/works/rewards/sealed_windows
sha256(node_state.registry_json)           -> equals the source
state root at the tip                      -> equals the source
reconcile()                                -> reconciled true, mint sources true
```

Record the height and hash **before** stopping; without them the target cannot be
proven to be the same chain.

### Rollback

Re-enable and start the old unit, restore the token, point miners back. The old
database was not modified after the snapshot, so no merge is needed. This is why
the old unit is disabled rather than deleted.

## Failure modes this is designed against

| Failure | Prevention |
| --- | --- |
| Two coordinators accepting results | `disable`, token rotation, port closed |
| Torn or inconsistent database copy | `Connection.backup` after stop, not `cp`, not WAL shipping |
| Missing artefacts after cutover | rsync the immutable store before the window |
| All requests rejected after cutover | clock skew check, same token file |
| Miners stuck on the old address | DNS cache shorter than the announcement window |

## Not yet proven

* The coordinator was **not started** on the migrated state during the drill: the
  producer key password was generated randomly by the driver and is not known, so
  the six-way check ran against the database directly instead of a live node.
* The 209 MB artefact rsync was measured in size but not timed end to end.
* No miners were running during the cutover, so their reconnect behaviour across a
  migration was not observed. The 45-minute run did observe them across 44
  restarts of 8-15 s each, all recovered.
* A single-phase move of a much larger database was not tested. At 4 MB the
  database is not the constraint; the artefact store is, and it moves beforehand.

## If this is published

Remove: internal addresses and ports, the account and password used for SSH, the
token file path and contents, host names, and any monitoring service names.
Replace addresses with documentation ranges such as `192.0.2.10`. State the scope
plainly: testnet, one operator, no SLA, no value.
