# Burn and recovery: what the whitepaper actually says

Two requests were considered together: no mnemonic (so a forgotten password cannot be
reset) and "deflation through lost keys". The whitepaper answers both, and the answers
are narrower than they first appear.

## Recovery (Section 20.7)

The wallet keeps the checksummed recovery code and does not ship a mnemonic. The code is
the documented recovery format, it predates this discussion (`ec41499`), and
`wallet create` prints it while `wallet restore --code` consumes it with a new password.
That means:

* forgetting the password, with the recovery code kept, is recoverable by design;
* forgetting it without the code is a permanent loss;
* a mnemonic would have been a second spelling of the same seed, not a new capability,
  which is why removing it changes nothing about recoverability.

Deleting the recovery code as well would make password loss final, but it contradicts
Section 20.7 and turns a lost disk into a lost account. That is a product decision, not
a cleanup, and it is not taken here.

## Burning (Sections 17.3 and 14.5)

The whitepaper defines burning in exactly one place: **redemption**. A user burns YUKI
to obtain a service authorization, through a recoverable sequence:

```
reserve capacity -> confirm quote -> submit burn -> await finality ->
issue authorization idempotently
```

with two hard rules: the burn must demonstrably reduce total supply (sending to a "burn
address" is not proof), and a confirmed burn whose authorization write fails must have
the same authorization restored, never silently reminted.

It does **not** define fee burning, and it does **not** treat lost keys as deflation:

* the 1% protocol fee is issuance accounting, not a burn candidate; burning it would
  remove operator funding that Section 14.5 already restricts;
* a lost key does not reduce `total_supply`; it makes coins unspendable, and the ledger
  cannot distinguish that from long-term holding;
* under the current zero-premine rule the reference supply upper bound is
  1,474,077.51850486 (contribution issuance only, with no genesis term), explicitly
  stated "with no burns"; any burn changes the reconciliation identity rather than a
  target.

## What the code does today

`AccountRegistry.burn` already subtracts from supply and `reconcile` enforces
`balances + fees == minted - burned`. The only caller is the settlement reorg path
(`ExecutionEngine.revert`), which burns a mint that a reorganisation is undoing. That is
an accounting correction, not a deflation policy.

## Consequence

* No fee burn, no "lost coin" burn, no arbitrary burn endpoint.
* If deflation is wanted, the whitepaper-compliant route is the Section 17.3 redemption
  flow, which requires a service, capacity reservation and an authorization record — and
  that service does not exist yet.
* Until then the honest statement is: issuance is capped and unissued budget simply is
  not minted, which is scarcity without burning.

Recorded so the next person does not "add deflation" by burning fees and quietly break
the reconciliation identity the whitepaper relies on.
