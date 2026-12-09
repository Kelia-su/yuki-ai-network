# Founder Reserve and Miner Subsidy (v0.8 proposal)

Status: **draft, not active**. This document specifies the proposed founder
reserve and an unconditional trigger followed by a founder-signed miner subsidy.
It does not change the current
testnet code or any settled balance.

## 1. Allocation is unchanged

Gross issuance is split as follows:

```text
Miner pool                 99.0%
  ├─ work rewards          98.0%
  └─ audit pool             1.0%

Public treasury             0.9%
Founder                     0.1%
```

The audit pool is carved **out of the 99% miner pool**, not out of the treasury.
The treasury's former 1% is split into 0.9% treasury and 0.1% founder. No
additional issuance is created.

For an account's first 20 accepted works, the existing 4% audit surcharge
remains:

```text
Miner pool 99% = work 94% + audit 5%
Treasury 0.9%
Founder 0.1%
```

## 2. Founder reward

- 0.1% of gross issuance, with no expiry.
- No premine. The founder starts at zero.
- Paid from the treasury's former 1% share, not from the miner or audit pool.
- Personal asset, publicly identifiable reserve address and balance.
- No governance right, no additional minting right, no control of the public
  treasury.
- The 0.1% rate is a protocol constant for this version. It can only change by
  an explicit hard fork; "permanent" means no automatic expiry, not
  unchangeable code.

## 3. Founder Reserve

The founder designates a public **Founder Reserve** address. It is a personal
account, not a protocol vault and not a second public treasury.

- Balance and historical balance changes are published.
- Private consumption does not need itemised disclosure.
- Obligated spending publishes the event, amount, recipient and transaction.
- The obligation is limited to the reserve and unclaimed founder rewards.
- Already received and legally spent founder rewards are not clawed back.
- Other personal assets are not liable for network debts.
- If the reward right is inherited, the reserve obligation passes with it.

### Execution model: public covenant plus manual signature

This proposal deliberately does **not** give the protocol a standing right to
debit the founder's wallet. There is no pre-authorised vault, no automatic
withdrawal and no multisig over personal funds.

The binding model is:

1. The oracle and formula produce a public trigger and payment amount.
2. The founder signs an ordinary transfer from the Founder Reserve to the Miner
   Subsidy Pool.
3. The transfer transaction and the distribution manifest are published.
4. If the founder does not sign, the event is recorded as `default`; the
   protocol does not seize funds and no new tokens are minted.

"Unconditional" therefore means:

- the trigger cannot be vetoed by the founder or by a community vote;
- the amount is calculated by a fixed formula;
- the founder has no discretion to reduce a correctly calculated amount.

It does **not** mean the protocol can move personal funds without a signature.
The ultimate enforcement is a public covenant, a published track record and any
separate legal agreement, not consensus code.

The founder must sign a correctly calculated transfer within the published
execution window (recommended: 72 hours after the trigger manifest is final).
Failure to sign is a public default. It does not create a claim on other assets
and does not authorise anyone else to sign for the founder.

## 4. Trigger: 15% drawdown, no compute condition

The subsidy is triggered by price alone:

- Observation window: rolling 48 hours.
- Price input: hourly TWAP from at least three independent venues, aggregated
  by median. A single venue or a single candle is never sufficient.
- Drawdown:

```text
D = max(0, (P_high - P_low) / P_high)
```

`P_high` is the highest valid hourly TWAP in the window; `P_low` is the lowest
valid TWAP **after** that high. This is a peak-to-trough drawdown, not a
single-candle drop.

- Trigger: `D >= 0.15`.
- No minimum compute loss, no hash-rate condition, no discretionary vote.
- If fewer than three valid venues exist, or data is missing/manipulated, no
  trigger occurs and the missing data is published.
- Evaluation cadence: once per Yuki block, using the latest complete hourly
  TWAP set.

## 5. Subsidy formula

Let:

```text
E = daily gross issuance at the trigger (YUKI/day)
D = 48-hour peak-to-trough drawdown (0..1)
R = available Founder Reserve at the trigger (YUKI)
A = remaining annual subsidy budget (YUKI)
```

Day 1:

```text
B1 = min(5 × D, 0.08 × E, 0.02 × R, A)
```

Day 2:

```text
B2 = 0.5 × B1
```

All amounts are rounded down to 12 decimals before transfer.

### Why 5 × D

At the tail `E = 50`:

```text
D = 15% -> B1 = 0.75, B2 = 0.375, total = 1.125
D = 20% -> B1 = 1.00, B2 = 0.50,  total = 1.50
D = 30% -> B1 = 1.50, B2 = 0.75,  total = 2.25
D = 50% -> B1 = 2.50, B2 = 1.25,  total = 3.75
D = 80% -> B1 = 4.00, B2 = 2.00,  total = 6.00
D = 100% -> B1 = 5.00, B2 = 2.50, total = 7.50
```

The earlier coefficient form can be retained for presentation:

```text
k(E) = 5 / E
B1 = E × D × k(E) = 5D
```

Do **not** write `B1 = 50 × D × 0.1` unless `E = 50`. The general formula is
`E × D × k(E)`, which simplifies to `5D`.

## 6. Caps and solvency

The trigger and the formula are unconditional; the payment is limited by the
reserve and is executed by the founder's manual signature. There is no debt, no
future claim on other assets and no additional minting.

Annual budget:

```text
F_year = founder rewards received in the trailing 365 days
A_year = min(0.10 × R_year_start, 0.50 × F_year)
```

- `R_year_start` is the reserve balance at the start of the protocol year.
- `F_year` uses actual received founder rewards; if less than one year exists,
  use `0.001 × E × 365` as the prospective estimate, clearly labelled.
- Unspent annual budget returns to the reserve.
- A trigger that exceeds the remaining annual budget pays only the remainder.
- A trigger that exceeds `R` pays only `R`; the shortfall is recorded as
  `unfunded` and creates no debt.
- The reserve balance can never go below zero.

A single event is also capped at 2% of the reserve and 8% of daily issuance, so
a manipulated or erroneous price print cannot drain the reserve.

## 7. Cooldown and maximum frequency

- Cooldown starts after the second subsidy day ends.
- Cooldown length: 14 days.
- No new trigger during payout or cooldown, even if the price falls further.
- The next trigger is evaluated after the cooldown ends.
- The annual budget is the hard limit even if the 14-day cooldown would allow
  more events.

At the tail, the founder receives about:

```text
50 × 0.1% × 365 = 18.25 YUKI/year
```

The recommended annual subsidy cap is therefore at most:

```text
min(10% of reserve, 9.125 YUKI)
```

This is deliberately conservative: a 15% event costs 1.125 YUKI, so the annual
budget permits at most eight such events even before the reserve cap.

## 8. Distribution to miners

The subsidy is transferred to a dedicated **Miner Subsidy Pool**, not mixed with
the audit pool or treasury.

Distribution:

1. Snapshot accepted work weights for the 48-hour trigger window.
2. Exclude banned accounts, duplicate work, zero-weight work and work already
   reverted.
3. Build a frozen subsidy manifest: account, weight, amount, work ids.
4. Publish the manifest and its Merkle root.
5. The founder signs the transfer of the total from the Founder Reserve to the
   subsidy pool.
6. After the transfer is confirmed, distribute pro rata to the manifest;
   unclaimed dust returns to the reserve.

If the founder does not sign, no distribution occurs and the manifest remains
`pending_default`. The subsidy is not paid from the audit pool, the treasury or
new issuance.

### Execution and default

- The trigger manifest is final after the 48-hour oracle window and a short
  publication delay (recommended: 6 hours) for data correction.
- The founder's signature window is 72 hours after finalisation.
- A confirmed transfer is final. A later audit error corrects the next event; it
  does not reverse an already confirmed ordinary transfer.
- A missed signature is published as a default with the amount that should have
  been paid.
- Default does not create a protocol debt, seize other assets or give the founder
  extra governance rights.
- The founder may publish a voluntary cure transfer later; if accepted, it is
  recorded against the original event.
- If the founder is incapacitated or deceased, the legal executor or heir must
  sign. The protocol has no automatic heir key.

The subsidy:

- does not change the 98/1/0.9/0.1 split;
- is not new issuance;
- does not increase the audit pool;
- does not give the founder governance rights;
- does not create a price floor or a guaranteed miner return.

## 9. Activation

The price-based subsidy activates at mainnet protocol month 108 (nine protocol
years), or the corresponding mainnet block height published before launch.

Before activation:

- The founder still has the stated emergency infrastructure and security
  support obligations.
- No price-based miner subsidy is mandatory.
- Any voluntary support is a transfer from the Founder Reserve and is published
  as such.

The activation height must be fixed in the v0.8 genesis or activation
configuration. It cannot be changed retroactively for an already-started
protocol year.

## 10. Transparency and disputes

Publish for every trigger:

- the 48-hour TWAP observations and venue names;
- the computed `D`, `E`, `R`, `A` and each cap;
- the trigger block and timestamp;
- the reserve transfer transaction;
- the subsidy manifest and Merkle root;
- the per-account distribution and any unfunded amount.

The trigger and formula are automatic; a governance vote is not required to
trigger them. Anyone may publish a verification failure. A verified error
corrects the next payment; it does not create a second payment for the same
event.

The founder's manual signature is part of the public record. A missing signature
is reported as `default`, not as a community-authorised seizure. Any legal
enforcement of the covenant is separate from the protocol.

## 11. Legal boundary

This is not:

- a token price guarantee;
- a miner revenue guarantee;
- an investment return;
- a claim on the founder's other personal assets;
- a promise that the reserve will always be sufficient.

The founder's obligation is limited to the Founder Reserve and unclaimed founder
rewards. It is a public covenant and, where applicable, a separate legal
agreement; it is not a protocol-enforced debit of a personal wallet.

Legal enforceability, inheritance, execution authority, tax and securities
treatment require separate advice before mainnet. An heir who accepts the reward
right must also accept the reserve obligation in the applicable legal
instrument; the protocol cannot force an heir to sign.

## 12. Worked example at tail

Assuming `E = 50`, `R` is sufficient and the annual budget is available:

```text
Normal daily miner work reward: 50 × 98% = 49.0
Normal daily audit pool:        50 × 1%  = 0.5
Normal daily treasury:          50 × 0.9% = 0.45
Normal daily founder:           50 × 0.1% = 0.05
```

A 15% trigger:

```text
Day 1 subsidy: 0.75
Day 2 subsidy: 0.375

Work reward only:
  Day 1: 49.0 + 0.75 = 49.75
  Day 2: 49.0 + 0.375 = 49.375

Miner-side pool (work + audit):
  Normal: 49.0 + 0.5 = 49.5
  Day 1:  49.5 + 0.75 = 50.25
  Day 2:  49.5 + 0.375 = 49.875
  Cooldown day: 49.5
```

The audit share is carved from the 99% miner pool and is not changed by the
subsidy. The subsidy increases the miner-side total for the two payout days; it
does not change the base split or mint new tokens.
