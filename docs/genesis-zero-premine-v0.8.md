# Genesis redefinition: zero premine (v0.8)

Status: **draft amendment to v0.7, not active on mainnet**. The testnet remains
valueless and may be reset.

## Definition

Genesis is the state at chain height 0. Under v0.8:

- The genesis registry contains **no accounts**.
- The genesis supply is **0 YUKI**.
- There is no team allocation.
- There is no adviser allocation.
- There is no ecosystem allocation.
- There is no liquidity allocation.
- There is no compliance or emergency reserve allocation.
- There is no token sale, airdrop, claim, retroactive credit or convertible
  testnet balance.

The first YUKI that can exist is issued by a future accepted contribution and
settlement. Founder and treasury rewards are paid only from that future
issuance.

## v0.7 allocation removed

| Item | v0.7 proposal | v0.8 |
|---|---:|---:|
| Team and advisers | 120,000.00 | 0 |
| Ecosystem/community | 120,000.00 | 0 |
| Proposed liquidity | 40,000.00 | 0 |
| Compliance/emergency reserve | 26,300.00 | 0 |
| **Genesis total** | **306,300.00** | **0** |
| Contribution upper bound, 181 months | 1,474,077.51850486 | 1,474,077.51850486 |
| Reference supply upper bound | 1,780,377.51850486 | **1,474,077.51850486** |

"Upper bound" is not a promise of issuance. It assumes full pools, all eligible,
before rounding, and no burns. Actual issuance can be lower.

## What replaces the removed allocations

The team, ecosystem, liquidity and emergency functions do not receive genesis
tokens. They may receive **future** funding only through:

- the 0.9% public treasury, under its published budget and approval rules;
- the 0.1% founder reward, which is the founder's personal asset and is subject
  to the published reserve covenant;
- voluntary donations or loans that are separately disclosed and are not token
  premine.

A future treasury grant is not a genesis allocation. It must be proposed,
approved and recorded under the treasury rules in force at that time.

## Bootstrap funding

With zero premine, the founder and treasury start with zero YUKI. Early VPS,
storage, bandwidth, audit and legal costs cannot be paid from a genesis token
balance.

Permitted bootstrap methods:

- founder cash or personally owned YUKI donated to the project;
- a disclosed loan to the project, repaid from future treasury revenue under a
  published agreement;
- donated infrastructure or services, with the donor and value disclosed;
- testnet-only valueless tokens that cannot be converted to mainnet YUKI.

Not permitted:

- minting mainnet YUKI to the founder, team, treasury or any insider before the
  first accepted contribution settlement;
- claiming that testnet YUKI will convert;
- a hidden genesis key, pre-signed allocation or off-chain claim.

## Founder reward is not premine

The founder's 0.1% is a share of **future gross issuance**. It does not exist at
genesis. At height 0:

```text
founder balance = 0
treasury balance = 0
team balance = 0
total supply = 0
```

The 0.1% begins to accrue only when a settlement actually issues YUKI. The
Founder Reserve starts at zero and can only be funded by those future rewards or
by a separately disclosed personal contribution.

## Testnet separation

The public testnet may mint valueless test YUKI for testing. Test balances:

- have no mainnet mapping;
- create no claim, airdrop or redemption right;
- may be reset, paused or cleared;
- must be labelled as test YUKI in every UI and export.

A production database must never import a testnet registry or treat a test
balance as a genesis allocation.

## Genesis state commitment

The mainnet genesis block must commit to the empty registry and zero supply:

```text
height = 0
accounts = []
total supply = 0
genesis allocation = 0
mint events = []
```

The state root is the canonical hash of the empty v0.8 registry, not the v0.7
306,300 allocation. The exact chain ID, network name and genesis hash must be
published and frozen before mainnet.

## Migration

- Existing testnet databases are not migrated to mainnet.
- No v0.7 genesis allocation is reserved, promised or converted.
- Any prior public statement about the 306,300 allocation is superseded.
- A mainnet launch starts from a new genesis; it does not inherit testnet
  balances, work, rewards or identities.
- Genesis-related code constants and tests must be updated before any mainnet
  candidate is tagged.

## Accounting and reconciliation

At genesis:

```text
genesis allocation = 0
minted = 0
confirmed issuance = 0
founder rewards = 0
treasury balance = 0
audit pool = 0
```

For every later epoch:

```text
total supply = cumulative contribution minting - confirmed burns
```

There is no `genesis` term to add. The reference upper bound over 181 protocol
months is the contribution upper bound only, not contribution plus 306,300.

## Legal and disclosure

Zero premine reduces, but does not eliminate, legal risk. Future founder and
treasury rewards, treasury grants, loans, donations and any token distribution
still require separate legal, tax and securities review.

The project must not describe zero premine as a guarantee of price, liquidity,
listing, redemption or profit. It only means no YUKI is created at genesis.

## Code changes

This amendment requires:

- `issuance.GENESIS_ALLOCATION = 0`
- `issuance.TOTAL_SUPPLY_UPPER_BOUND = issuance.CONTRIBUTION_UPPER_BOUND`
- CLI output for genesis allocation = 0
- a native-node test asserting the height-0 registry is empty and minted = 0
- removal of the v0.7 306,300 table from the active v0.8 whitepaper
- no import or conversion of testnet balances

The current code is updated separately; this document does not claim that the
v0.7 whitepaper text has already been fully replaced.
