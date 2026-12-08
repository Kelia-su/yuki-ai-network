> Superseded for challenges: the 1-YUKI challenge deposit was removed and the
> challenge route no longer calls lock_bond/release_bond. This document is kept
> for the generic bond ledger and the local-vs-consensus trade-off.

# Locked balances: the design that bonds need

A challenge bond is coins a worker cannot spend until the dispute resolves. The
accounting question is where "cannot spend" is enforced, and the answer decides
whether this is a small change or a protocol change.

## The invariant that blocks the simple version

The registry enforces

```
sum(account balances) + fees_collected == minted - burned
```

in three places (`native_node.py:399`, `native_node.py:1737`, `cli.py:147`). Moving
coins from a balance into a bond makes the left side too small, so either the sum
learns about locked coins or the coins must not leave the balance. Leaving them in
place is not safe: a worker could transfer bonded coins and then have nothing to
slash.

## Option A: locked is consensus state

The registry gains `locked` per account, `check_supply` becomes
`balances + locked + fees == minted - burned`, and the canonical serialization
includes the new field.

**Cost.** The registry is hashed into the state root, which is committed inside
signed block headers. Adding a field changes every state root computed after the
change, so:

* old blocks can only be verified by the rules in force at their height - the node
  needs a protocol version per height and two serializers;
* an existing chain cannot be "migrated" without either re-signing history or
  pinning the version at a height boundary and never recomputing below it.

That is a protocol change with a migration plan, not a refactor.

## Option B: locked is local accounting

A `bonds` table holds the locked amounts and the balance is debited through the
existing registry path. `check_supply` takes the locked total as a parameter, and
`reconcile()` reports it:

```
available_balances + locked_bonds + fees_collected == total_supply
```

The state root does **not** commit to locked amounts.

**A trap found while implementing it.** Debiting the balance at lock time does not
work even under Option B. Block validation rebuilds the registry from the block's
state and runs `check_supply`; the bonds table is not part of that state, so a
debit with no matching entry makes every subsequent block fail the supply check.
The lock therefore **must not move balance**: it is an admission-time restriction
(available = balance - open bonds) enforced when a transfer is accepted, and coins
move only when the bond resolves. That also means a block produced by another node
could spend coins this node considers bonded, which is the same local-vs-consensus
caveat below, now with a concrete example.

**Consequence, stated plainly.** Two nodes replaying the same blocks agree on
balances, fees, minted and burned, but not on who has bonds locked. A transfer that
spends coins which a *different* node considers bonded would be valid under Option B
and invalid under Option A, and nothing in the block hash would reveal the
disagreement. For one operator with one coordinator that cannot happen today,
because there is one ledger. It becomes a real divergence the moment a second
independent node exists.

## Recommendation

**Option B now, Option A when consensus exists.** The bond mechanism is needed to
lower the audit rate, and the audit rate matters only at a scale where there is more
than one operator. Restricting B to that scope - one coordinator, one ledger, locks
local - is honest about what it does and does not prove.

Option B needs, in order:

1. Migration 4: `bonds(id, account, work_id, amount, status, created_height,
   resolved_height)` with `status in ('locked','released','slashed')` and a unique
   index on an open bond per `(work_id, account)`.
2. `lock_bond`: require an open bond to be unique, require
   `balance - open bonds >= amount`, insert the row. **No balance change.**
3. `release_bond` (nothing to move) and `slash_bond` (move the amount from the
   worker to the beneficiary at resolution, through one registry call, never mint).
4. `reconcile()` reports `locked_bonds` and the widened identity; a test asserts the
   identity holds after lock, release and slash.
5. Only then a challenge route, and only after that may `YUKI_AUDIT_RATE` drop below
   1.

Nothing above exists yet; this document is the plan for the next implementation, not
a description of the code.
