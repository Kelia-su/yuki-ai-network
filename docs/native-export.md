# NativeNode deterministic export

`src/yuki/native_export.py` reads a node database with SQLite `mode=ro` and emits
canonical JSON for:

```text
accounts
replica groups and slots
replica challenges
referee attestations
beacons
assignment envelopes
```

The top-level digest is:

```text
sha256(tagged("YUKI/native-export/v1", canonical_json(document)))
```

This is a **bridge input**, not a ConsensusNode execution result and not an
app_hash. Adding a transaction executor that consumes the same normalized
records is still required before NativeNode writes can be called consensus
state.

```bash
python scripts/export_native_state.py --db /var/lib/yuki/node.db --out export.json
```
