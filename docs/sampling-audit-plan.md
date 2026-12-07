# Sampling audit: the plan, and why it is not implemented yet

The training path currently replays every submission in full. Measured on this
machine, a 1024-step segment trains in about 42 s and replays in about 13 s, so
verification costs roughly a third of the work it verifies. That ratio is the one
number that decides whether a network of independent miners is viable: if a
coordinator must spend 0.3 cores per worker core, it stops being a coordinator and
becomes a bottleneck with a settlement table.

This document records the intended fix so the next implementation is not invented
from scratch. Nothing here is active.

## What must not change

* **Only audited work settles.** Downgrading that rule is not sampling, it is
  paying on trust.
* **The replay is exact.** Any sampling scheme that weakens the per-element check
  also weakens the reason to audit at all.
* **A dispute must always be answerable.** If a settlement can no longer be
  replayed because the input was pruned, the retention tool already refuses to
  delete referenced artefacts; the same rule applies here.

## Three candidate designs

**A. Sample and pay only what is sampled.** A miner's work is audited with
probability *r*; unsampled work earns nothing. Simple, sound, and unacceptable:
it converts verification cost into payout lottery, and honest miners pay the price
of the coordinator's budget.

**B. Deferred sampling at seal time.** Submissions are accepted and stored; at the
moment a settlement window is sealed, a subset is chosen by a hash of the window
digest and replayed. Unchosen work settles at that seal. A wrong model is caught
only if the hash picks it, so *r* must be high enough that the expected gain from
cheating is below the stake.

**C. Audit one, challenge any.** Every submission carries a cheap check (the
checkpoint digest chain and the evidence digest, which are already verified), and
the coordinator replays a random subset fully. Anyone may then post a bond to
demand a full replay of any work inside the appeal window; a replay that
disagrees slashes the submission and pays the bond.

## Recommendation

**C, with *r* = 1.0 until there is a stake.** Sampling without a credible
forfeiture is just a smaller audit. The bond is what makes the smaller number
safe, and the bond needs something valuable to forfeit, which this testnet does
not have.

Concretely, in order:

1. **Done, recording only.** `audit_rate` exists (`YUKI_AUDIT_RATE`, default 1.0,
   validated to `(0, 1]`) and `would_sample()` is a pure function of the assignment
   digest, so two coordinators would agree without coordinating. Each audit record
   now carries the decision. **It is not enforced**: every submission is still
   replayed in full, because sampling without a challenge path would silently move
   the network from "only audited work settles" to "some work settles unverified".
2. **Route done, settlement not.** `POST /challenge` authenticates a challenger, locks a bond equal to the work's weight, replays from stored state and releases the bond when the work holds. A mismatch keeps the bond locked and pays nobody.

   **The rate still cannot drop below 1.** A successful challenge punishes
   no one: the worker keeps the reward, so cheating is free while honest work
   pays the cost of being challenged. Closing that needs a rule for reverting a
   reward that is already confirmed, which is the open question below.
   makes a rate below 1 defensible.
3. Only then lower the default rate, and only with a measured cost per replay on
   the target hardware — which the concurrency gate now allows but does not yet
   measure.

## Parameters that need calibration

| Parameter | Guess | Blocked on |
| --- | --- | --- |
| `audit_rate` | 0.1 for deployment, 1.0 for training | bond size |
| bond size | ≥ expected gain from one unreplayed task | token value (none yet) |
| epsilon tiers | 0 same host, 1e-8 wide matmul, 1e-3 split-K | per-workload measurement |
| dispute window | 7 days, same as settlement | already decided |

The epsilon table above is now backed by live numbers: same-host replay measures
exactly zero, cross-CPU replay about 1e-12, and the 1e-3 tier exists only as a
precaution for split-K reductions that have not been observed in this workload.

## Why not now

The first item is small, but it is only useful together with the second, and the
second needs a stake that does not exist. Implementing item 1 alone would add a
knob that can be set below 1.0 and would silently convert the network from
"only audited work settles" into "some work settles unverified" — the exact
failure this document exists to prevent.

## Bond and challenge design, decided but not implemented

Four questions had to be answered before any challenge code could be written.

**Where the bond lives: a dedicated `bonds` table, with the amount moved out of the
available balance and into a locked total** (`supply = available + locked`). Reusing
`transactions` would mix bond state with nonces and make refund-versus-forfeit hard
to express; leaving the balance untouched would let a worker spend the same coins
twice and be unable to pay a lost challenge.

**Size: one segment's reward.** Zero is not acceptable even while the token has no
market value: a free challenge lets anyone force a full replay of every work item,
which turns a sampled audit back into a full one through the front door. During the
zero-value period the rate limiter has to carry that load instead of the bond.

**Where the slash comes from.** Rewards are frozen for the seven-day appeal window,
so a worker cannot move them before a dispute resolves. A successful challenge
reverts the still-unconfirmed reward and pays the challenger out of the submitter's
locked bond. Nothing is minted, so conservation still holds.

**Coordinator-only accounting is not a security boundary.** It exercises the state
machine, and it leaves a trace an outsider could later use to prove misbehaviour,
but it is still trust: a coordinator that chooses not to open a challenge is
indistinguishable from one that found nothing wrong. The mechanism is worth building
only together with a rule that the coordinator cannot silently drop a challenge.

This is recorded so the next implementation does not relitigate the choices; no
`bonds` table exists yet.

### Why the table is not being added tonight

Locking coins outside the account balance breaks the registry's own invariant:

```
check_supply():  sum(balances) + fees == minted - burned
```

Three call sites enforce it (`native_node.py:399`, `native_node.py:1737`,
`cli.py:147`). A bond that removes coins from a balance makes that sum too small
until "locked" is counted, and the fix is not local: the registry has to carry a
per-account locked amount, which changes its canonical serialization, which changes
the state root, which is committed inside signed block headers. Doing that correctly
means a migration plan for existing chains and a re-derivation check against stored
block roots - not a schema line added at six in the morning.

Two smaller ways out were rejected. Leaving balances untouched would let a worker
transfer coins that are also bonded, so a lost challenge would have nothing to
slash. Holding the total outside the registry while `check_supply` subtracts it
would paper over the invariant rather than satisfy it, and every future caller would
have to remember the extra term.

The next piece of work is therefore a design for locked balances in the registry
with an explicit answer for state roots, not a bonds table bolted onto the side.

## Where a penalty can actually land

Following the reward machinery to its end produced a constraint the earlier plan did
not account for.

| Reward state | Created by | Withdrawable? |
| --- | --- | --- |
| `pending` | `claim_reward`, before the day is frozen | **yes** - not supply, no balance minted |
| `frozen` | sealing a window; the manifest already commits the amount | no |
| `confirmed` | four blocks after freezing; the coins are minted into the balance | no |

So a failed challenge can only be punished while the reward is pending, which means
**before its settlement window is sealed**. The route now does exactly that: on a
mismatch it releases the challenger's bond and reverts the pending reward, and when
the reward is already frozen or confirmed it reports `punished: false` with the
reason instead of pretending.

This conflicts with the seven-day appeal window in Section 16A.5. An appeal after
sealing can still be *heard* - the replay works, the verdict is honest - but it
cannot be *punished*, because the sealed manifest and the confirmed balance are
committed facts. Two ways forward, neither free:

1. Shorten the challenge deadline to the freeze boundary and accept that late
   evidence cannot revoke a payout.
2. Make sealing reversible by re-deriving the manifest, which means the sealed digest
   stops being final and every confirmation must re-check it - a protocol change.

Until one of those is chosen, **sampling cannot become safe** and `YUKI_AUDIT_RATE`
stays at 1. This table is the reason, not a preference.

### Decision: sealing stays irreversible

Reviewing the two options, the irreversible one wins: re-deriving a sealed manifest
after four-block confirmation would mean withdrawing a payout the worker may already
have transferred, which breaks historical Merkle proofs and, once an exchange is
involved, its books.

Two regimes make a penalty possible without touching that:

1. **Seal late.** Keep rewards `pending` until the appeal period ends, then seal.
   Revocation stays possible for the whole window, and nothing about the manifest
   changes - the cost is that workers wait longer for payment.
2. **Seal early, punish by stake.** Keep the sealed manifest final and make a
   post-seal failure slash a long-lived worker bond instead of the reward. This
   needs the bond to outlive the individual work, which the current bonds table does
   not express.

The first is already compatible with the code: a reward is only frozen when its day
is frozen, and `freeze_day` refuses while disputes are open. The second is a
protocol addition and is not scheduled.

Deferred deliberately: with one coordinator, no token value and the rate pinned at
1, neither regime changes today's behaviour. Recorded so the next implementer does
not rediscover the constraint.

### The penalty that works: exclude the work

Chasing the reward machinery produced a better answer than reverting money. Sealing
now pays only works whose status is still `audited`, and a failed challenge sets the
work to `reverted`. The work therefore never enters a manifest, no reward is created
for it, and nothing has to be clawed back.

That also closed a latent hole: the sealing query used to select every work for the
day and window regardless of status, so a reverted work would have been paid anyway.
Nothing wrote `reverted` before, which is why it had never shown up.

Remaining limits, stated plainly:

* the challenge must still happen **before the window is sealed**, because afterwards
  the work is inside a committed manifest;
* a successful challenge currently costs the worker nothing more than the reward it
  never earned, and pays the challenger nothing - there is no bounty, because a
  bounty needs a mint source and that is a monetary decision, not a bug fix.

Both are recorded here rather than papered over. `YUKI_AUDIT_RATE` stays at 1.
