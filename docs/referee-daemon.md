# Referee daemon

`src/yuki/referee_daemon.py` polls disputed replica groups and drives the
signed CPU-replay path:

1. `NativeNode.disputed_replica_groups()`
2. resolver returns the `TextWorkAssignment` and replay input paths for each slot
3. `NativeNode.replay_referee_slot()` runs the CPU replay and records a signed attestation
4. `NativeNode.apply_referee_attestations()` applies a distinct-referee threshold

`scripts/referee_daemon.py` is the long-running entry point. The resolver is
loaded as `module:function`; it must return a dict with:

```text
assignment
baseline_path
corpus_path
result_checkpoint_path
auditor_dir
rtol (optional)
atol (optional)
```

The daemon deliberately does not guess assignment paths. The operator must supply
the resolver and the replay artifacts. It is an operational component, not a
replacement for an independent referee.

Reveal deadlines and missed-reveal operator-bond slashing are in
`NativeNode.expire_replica_group()`. The daemon itself does not advance block
height or UTC settlement time.
