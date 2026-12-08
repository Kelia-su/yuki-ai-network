# Credit reputation instead of an upfront bond

## The request

A new miner should not have to hold YUKI before earning any.  Instead:

* a settled reward is **held for five blocks**; fraud found inside the window is taken
  back and goes to a reward pool for challengers;
* a proven fraud also **reduces future rewards**: 0.9 for the first offence,
  0.9 x 0.9 for the second, and so on;
* the withheld share goes to the same pool;
* the account **removes one penalty level after 700 consecutive blocks of clean work**.

## What is implemented

`src/yuki/reputation.py`:

| Piece | Behaviour |
| --- | --- |
| `Reputation.multiplier()` | `max(0.1, 0.9 ** strikes)`, floors at 12 decimals |
| `Reputation.penalize()` | one more strike, clean counter reset |
| `Reputation.record_good_block()` | one block of clean work; removes one strike at 700 |
| `split_reward(base, reputation)` | `(paid, withheld)` with exact 12-decimal arithmetic |
| `EscrowBook.hold()` | holds a work's reward, unlocking at `block + 5` |
| `EscrowBook.mature(height)` | releases everything whose unlock block has arrived |
| `EscrowBook.slash(work)` | moves a **held** reward into the pool |
| `EscrowBook.exposure(account)` | total still held, the bound on a one-shot attack |
| `EscrowBook.claim(amount)` | challenger payment, bounded by the pool |

Fourteen tests cover the multiplier sequence, the 700-block recovery, exact splitting,
the hold window, the finality of a release, the pool and the duplicate-work guard.

## The two holes that must be closed before this replaces a bond

### 1. Five blocks is probably shorter than the discovery window

The whitepaper gives a **four-block confirmation and a seven-day appeal**: the appeal
window governs when a claim can be heard, not when a payout happens.  Five blocks pass in
minutes, so a fraud discovered during an appeal would find the reward already released,
and `EscrowBook` cannot claw a released entry back (deliberately: a released payout must
not be reversible).

Options, in increasing strength:

* hold until the appeal window closes for accounts with little history, and only then
  shorten to five blocks;
* keep five blocks but make the **exposure cap** small enough that a released fraud is
  bounded;
* add a small bond on top for high-value segments only.

### 2. An attacker who plans to leave does not care about the multiplier

The 0.9 penalty is a cost on **future** earnings.  It deters a miner who wants to keep
working; it does not deter "earn the maximum, then burn the account".  The defence has to
be structural:

* cap the total held per account (`EscrowBook.exposure`) so the one-shot gain is bounded;
* make identity expensive (registration deposit or device binding), otherwise the
  attacker simply rotates wallets;
* keep the random CPU spot-check and make the detection probability explicit in the
  arithmetic.

A simple bound: if the maximum held is `C`, the detection probability is `q`, and the
bond-equivalent is the loss of future multiplier value `V`, the attack is unprofitable
when `q * C > (1 - q) * (reward extracted)`.  Multiplier value only counts for accounts
that intend to stay.

## Why 0.9 and 700 blocks

`0.9 ** n` reaches the 0.1 floor after 22 strikes; without the floor a long-lived bad
actor converges to zero rewards, which destroys the incentive to recover and makes the
account worthless to keep.  Seven hundred blocks per level means a single offence costs
about 700 blocks of reduced pay, and ten offences cost 7,000 - long enough to matter,
short enough that a genuinely repaired worker can recover.

## What "one clean block" means

The current prototype counts a block passed to `record_good_block`.  The caller must
decide which blocks count for an account: every block (so idle accounts recover too),
only blocks where the account had audited work, or only blocks with no open challenge.
The strictest sensible rule is "blocks in which the account had at least one accepted,
unchallenged result"; otherwise an attacker farms recovery by simply not working.

## Integration plan

1. settlement: `split_reward` before crediting, withheld share into the pool;
2. escrow: `hold` at credit time, `mature` on each block, `slash` on an upheld challenge;
3. challenge verdict: penalise the account, then release or slash its escrow;
4. per-block reputation update for eligible accounts;
5. exposure cap and registration deposit before this replaces the bond entirely.

## Status

Prototype and tests only.  Not wired into `native_node`, `settlement`, `credits` or the
challenge path, and the five-block window is not yet reconciled with the seven-day appeal.
