# Audit economy and recovery: proposed rules

Status: **proposal with a partial implementation.**  The settlement split (1% protocol,
1% audit, 4% new-account surcharge), audit-pool payouts, the 256-step limit, the
challenge deadline, bans and device binding are implemented and tested.  Coordinator
pairing, automatic audit assignment and the full timing state machine remain proposed.

## 1. Chain time

| Rule | Value |
| --- | --- |
| Epoch (the unit called "day") | **exactly 100 blocks**: `epoch = floor((height - 1) / 100)` |
| Target block interval | 864 seconds (14 min 24 s) |
| Block interval range | dynamically adjusted, e.g. 600-1200 seconds |
| Issuance cap | `D(m) = max(1000 × 0.98^(m-1), 50)` per **epoch** |
| Month | 30 epochs = **3000 blocks** |
| Enforcement | the sum of an epoch's sealed windows may not exceed `D(m)` |

An epoch is a block window, not a 24-hour interval.  The producer targets 864 seconds per
block and may shorten or lengthen the interval inside the allowed range so that an epoch
normally finishes near 24 hours, but the epoch ends after 100 blocks either way.  If the
producer is offline, the epoch simply takes longer; blocks are never backfilled and the
issuance of that epoch is not moved to another one.

Timestamps record real time, must increase monotonically and may not be far in the
future, but the epoch is **not** derived from the timestamp.  This removes the 80-versus-
130-block ambiguity and makes `D(m)/100` an exact per-block budget.

## 2. Recovery window: four blocks

This replaces the earlier 700-block idea.  Rewards are credited **pending** and become
spendable after four blocks, which already matches `credits.CONFIRMATIONS = 4`.

```
block B     result submitted, reward credited as pending
block B+1   audit assignment and challenge window open
block B+2   challenge deadline
block B+3   audit / canonical replay deadline, verdict recorded
block B+4   reward unlocks; a proven fraud is slashed before unlocking
```

* the maximum segment for four-block recovery is **256 steps**. A 256-step replay costs
  about 18.8 CPU-minutes, while B+1 to B+3 is 22.1 minutes at 130 blocks per day and 28.8
  at 100. A 512-step task is split into two 256-step units, each with its own audit and
  unlock; a 512-step replay would need 37.5 minutes and does not fit;
* the audit deadline is `max(B+3, assignment + 25 minutes)` and the unlock is
  `max(B+4, verdict)`. Four blocks is the target, but a fast producer must not truncate the
  replay: at 300 blocks per day three blocks are only 17.3 minutes;
* Fraud discovered **after** the unlock cannot claw the money back.  The account is still
  banned and its unvested rewards forfeited.  This is the deliberate cost of the short
  window and must be stated in the whitepaper.
* The seven-epoch appeal remains a **hearing** window for disputes; it does not extend the
  monetary recovery window.  A successful late appeal can punish the account but not
  reverse a released payout.

## 3. Fee split and pools

Gross issuance is split before distribution:

```
1%  protocol fee      -> treasury
1%  audit pool         -> auditors, per block, surplus pro rata at epoch end
98% work pool         -> training and inference, split dynamically
```

The work pool is one pool, not a separate solo pool.  Its training/inference split is
frozen at the start of each UTC day from the previous seven days:

```
inference_share = clamp(base + k1 × training_queue_pressure + k2 × inference_latency_pressure,
                        min_share, max_share)
training_share  = 1 - inference_share
```

* shares are frozen before the epoch and never changed retroactively;
* bounds and coefficients are governance parameters (starting band 5%–20% inference);
* metrics come from coordinator observations, never from miner self-reports;
* a single inference request is still served by one node; "no solo" means there is no
  separate solo pool or solo allocation, not that a request is split across nodes.

### Per-block audit budget, carry and pro-rata distribution

The audit pool is spent **per block**, not reconciled at the end of the day:

```
A_block = D(epoch) × 1% / 100
        + unspent audit budget carried in from previous blocks

P_unit(block) = A_block / audit_CU_assigned_to_that_block
```

* an audit task is attached to the block in which it is **assigned**, so the price is
  known before the replay and an auditor cannot delay completion to a quieter block for
  a better rate;
* if a block has less audit demand than budget, the remainder is carried forward, never
  returned to workers and never re-minted;
* if demand exceeds the budget, every task in that block is paid pro rata at the lower
  `P_unit`; nothing is minted to cover the shortfall;
* unspent carry is a protocol reserve.  At the end of the epoch, remaining carry is
  distributed pro rata to that epoch's work rewards and never re-minted;
* only redemption burns under the whitepaper's Section 17.3 reduce total supply; the
  audit pool itself is never burned.

Because an epoch is exactly 100 blocks, `D(epoch)/100` is exact and the audit budget can
no longer over- or under-allocate on long and short days.  A block whose issuance is zero
still carries the per-block audit budget, so auditing does not depend on whether that
block happened to settle work.

## 4. Compute unit (CU)

Training and auditing need one accounting unit:

```
1 CU = 1 reference GPU-second of canonical training
training CU = measured GPU seconds
audit CU    = measured audit CPU seconds / 63
```

The divisor 63 is the measured ratio for the Python reference implementation
(141 CPU-seconds to replay a 32-step segment against 2.24 GPU-seconds to train it).  It is
**versioned with the specification**; a faster canonical kernel changes the divisor and
therefore a new spec version, never a silent retune.

Reference capacity: one fully auditing 8-core CPU produces about 10,980 CU/day, roughly
3.05 GPU-hours; one GPU-day is 24 GPU-hours.  Auditing cannot replace training at scale,
which is why it is paid from a 1% pool rather than from the training pool.

## 5. Audit demand and duty

```
W_mature, W_new : work CU accepted in the day
q               : mature spot-check rate, 1%
D_audit         = q × W_mature + 1.0 × W_new + dispute_replays
```

* every audit task is priced in CU, not in "one task";
* a new account's work is fully replayed (`q = 1`) until it matures;
* disputes add replay demand and are paid from the same pool at the same task price.

### Duty by phase

| Phase | Own results | Audit duty |
| --- | --- | --- |
| New (first 20 accepted works) | `q = 1` | 3 tasks/day fixed, concurrency 1 |
| Growing (20–100 works) | `q = 10%` | `max(1, work_cu / 10)` tasks/day |
| Mature | `q = 1%` | proportional share of `D_audit`, minimum 3/day |

Only mature accounts accrue proportional debt.  New-account demand is carried by mature
accounts through the `D_audit` formula, which is why the audit fee for a new account is
higher (5% instead of 1% for its first 20 works) until it matures.  The 5% is the base 1%
plus a 4% surcharge; it is not a second charge on top of 1% and it is not extra issuance.
For an accepted work with gross share `g`:

| Recipient | New account | Mature account |
| --- | --- | --- |
| Protocol fee | 0.01 g | 0.01 g |
| Base audit pool | 0.01 g | 0.01 g |
| New-account surcharge | 0.04 g | 0 |
| Work reward | 0.94 g | 0.98 g |

The surcharge is moved out of the work pool.  The epoch identity remains
`D = work rewards + audit rewards + treasury + unissued`, with
`audit rewards = 0.01 D + surcharges`.

The 4% is charged per work: the first 20 accepted works in an account's lifetime pay
5%, and the 21st work pays 1% even when it lands in the same window as the first 20.

Audit rewards are issued as task-level vouchers: one `audit_task_id`, CU measured from
the replay, price `CU x rate`, split by `alpha` for a junior/senior pair.  The voucher is
frozen for four blocks and is confined to the `(day, window, pool)` audit pool it
audits; a forfeited unconfirmed voucher returns to that window.

### Duty ledger

```
audit_debt += accepted_work_cu × q_effective
audit_debt -= audited_work_cu
```

Debt carries across days, has a cap, and blocks new training assignments when exceeded.
The per-day minimum (3 tasks) is a floor, not a ceiling: a miner producing 38,500 work
units/day owes about 385 audit units/day even though that costs only 0.63 CPU-cores.

## 6. Pairing model A: junior primary, mature reviewer

Every audit task assigned to a new/growing account is paired with a mature reviewer.

```
junior performs the replay
senior reviews at least 20% of the junior's tasks and attests
junior receives α × P
senior receives (1 - α) × P
```

`P` is the task price in YUKI: `P = audit_pool / D_audit` (CU-normalised, with a floor and
a cap).  A mature auditor working alone receives `P`.

### Dynamic share α

```
α = clamp(0.2 + 0.6 × accuracy × min(1, audits / 50), 0.2, 0.8)
```

| Variable | Meaning |
| --- | --- |
| `accuracy` | correct verdicts in the last 50 reviewed audits |
| `audits` | completed audits |
| `0.2` / `0.8` | floor and ceiling |
| `50` | audits needed to reach the ceiling at 100% accuracy |

Examples at `P = 0.5`:

| Junior state | α | Junior gets | Reviewer gets |
| --- | --- | --- | --- |
| new | 0.20 | 0.10 | 0.40 |
| 17 audits, 100% | 0.40 | 0.20 | 0.30 |
| 25 audits, 100% | 0.50 | 0.25 | 0.25 |
| 50 audits, 100% | 0.80 | 0.40 | 0.10 |
| 50 audits, 90% | 0.74 | 0.37 | 0.13 |

The owner's example is reproduced at α = 0.4: a 1 YUKI pool, two tasks at `P = 0.5`,
junior gets 0.2 and the senior gets 0.3 (review) + 0.5 (solo task) = 0.8.

### Identity and sybil resistance

Multiple wallets are not multiple miners, and replica count is not independence:

* registration binds a device attestation (GPU UUID or TPM) or a short proof-of-work
  challenge; there is no monetary deposit;
* an account that cannot attest is capped to a small daily quota until its history is
  established;
* the coordinator caps accounts per device, IP and payout address and applies a velocity
  limit to new accounts;
* assignment seeds come from a future block hash, so a miner cannot grind addresses until
  a task lands on its own cluster;
* every new-account task needs a mature reviewer; the senior's liability is what prices
  collusion, not the number of replicas;
* deliberate collusion forfeits the senior's unvested rewards and bans both accounts.

### Senior obligations

| Obligation | Requirement |
| --- | --- |
| Review | at least 20% of the junior's tasks, random selection |
| Liability | a junior error the senior attested costs the senior its share and doubles its `q` |
| Deadline | review finished by block B+3 |
| Pairing | random; no self-pairing, no same device or IP |

### Penalties

| Event | Junior | Senior |
| --- | --- | --- |
| audit verdict wrong | α reset to 0.2; second error bans | share forfeited; `q` doubled |
| review rate below 20% | — | share forfeited; three misses suspend |
| collusion | ban and forfeit unvested rewards | ban and forfeit unvested rewards |
| task incomplete by B+3 | task reassigned, no pay | — |

## 7. Reference code mapping

| Rule | Existing code | Change needed |
| --- | --- | --- |
| four-block unlock | `credits.CONFIRMATIONS = 4` | keep; wire credits into node reconciliation |
| day = timestamp // 864 | `chain.BLOCKS_PER_DAY`, `chain.SECONDS_PER_BLOCK` | already present |
| fee split 1% + 1% | `issuance`, `settlement` | add audit-pool account and split |
| audit units | `text_work` work units | add CU conversion and versioned divisor |
| pairing / α | `replica_protocol`, new module | implement ledger and assignment |
| duty ledger | new | implement debt accrual and cap |

The earlier `reputation.py` (0.9^n strikes, 700-block recovery, 5-block escrow) is
**superseded** by this document and should not be wired into settlement.

## 8. Whitepaper changes required

1. §14.5: fee becomes 1% protocol + 1% audit (98% work pool), with unused audit balance
   returned.
2. §16.4: add the audit-pool line, the per-block budget and the no-refund/carry rule to
   the distribution and reconciliation formula.
3. §16A: remove the solo deployment pool; replace with one work pool and a dynamic
   training/inference share.
4. §16A.5: state that monetary recovery is four blocks, while the seven-day appeal is a
   hearing window that cannot reverse a released payout.
5. Replace "UTC settlement day" with "100-block epoch" wherever it appears, and change
   the protocol month from 30 wall-clock days to 30 epochs (3000 blocks); the theoretical
   181-month schedule becomes 543,000 blocks.
6. Add the CU definition and the versioned audit/GPU divisor.
7. Add the junior/senior pairing, α formula and penalties.
8. Remove any wording that returns unused audit fees to workers.

## 9. Open parameters

| Parameter | Starting value |
| --- | --- |
| `alpha_min` / `alpha_max` | 0.2 / 0.8 |
| `ramp_audits` | 50 |
| `accuracy_window` | 50 |
| `senior_review_rate` | 0.2 |
| minimum mature duty | 3 tasks/day |
| new-account audit fee | 5% for first 20 works |
| inference share band | 5%–20% |
| max segment for four-block recovery | 256 steps |
| target block interval | 864 seconds |
| audit deadline floor | 25 minutes after assignment |
| block interval bounds | 600-1200 seconds |
| audit divisor (spec v1) | 63 |

Every parameter above is a governance value, not a constant of the code.
