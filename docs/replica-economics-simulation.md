# Replica economics: what a fabricated group has to beat

`scripts/replica_economics_sim.py` is a small Monte Carlo model of one attack against the
replica path. The attacker fabricates a replica group: every slot reports the same result,
and the result was never computed. The protocol accepts the group unless an independent
spot-check replays it, so the group earns its settlement weight when it escapes and
forfeits a bond when it is caught.

**This is a model, not a production calibration.** It does not read chain state, does not
change the protocol, and none of its numbers are measured on a real network. It exists to
answer one question with arithmetic instead of intuition: *for a given audit rate and
slash bond, is fabricating a group profitable?*

## Notation

| Symbol | CLI flag | Meaning |
| --- | --- | --- |
| `R` | `--replicas` | group reward in weight units; the model normalises one settlement weight unit per replica slot, so `R = replicas` |
| `C` | `--cheat-cost` | decimal cost of fabricating one group, paid on every attempt |
| `a` | `--audit-rate` | probability that an accepted group is independently spot-checked |
| `B` | `--slash-bond` | decimal bond forfeited when a group is caught |

The absolute size of the unit does not matter: the break-even rate is a ratio of two
amounts, so quoting everything in weight units is enough. Amounts are parsed with
`yuki.units` and are exact `Decimal` values; only the audit probability and the
`random()` spot-check draw are floating point.

## Per-group cash flows

One trial is one fabricated group. The accounting is:

| Outcome | Probability | Profit |
| --- | --- | --- |
| Group escapes the spot-check | `1 - a` | `R - C` |
| Group is caught by the spot-check | `a` | `-B - C` |

The fabrication cost is paid on both branches: an attacker who is caught has already
spent it. So

```
cheat_expected  = (1 - audit_rate) * group_reward - cheat_cost
expected_profit = cheat_expected - audit_rate * slash_bond
```

which expands to the same expectation as the table above:

```
expected_profit = (1 - a) * (R - C) + a * (-B - C)
                = (1 - a) * R - C - a * B
```

`cheat_expected` is the attacker's expected profit from the attempt *before* the bond is
forfeited: the expected reward net of the fabrication cost. Deterrence therefore needs the
expected bond loss to exceed it:

```
cheat_expected < audit_rate * slash_bond
```

`expected_profit < 0` and that inequality are the same statement. The script prints both
so a reader cannot mistake a display rounding for the decision.

## Break-even audit rate

Setting `expected_profit = 0`:

```
(1 - a) * R - C - a * B = 0
a * (R + B) = R - C
a_break_even = (R - C) / (R + B)
```

When `R <= C`, cheating loses money even with no audit at all, and the script reports a
break-even rate of zero by convention. When `B = 0` and `R > C`, the break-even rate is
`(R - C) / R`, which is below 1: a full audit loses the attacker only the fabrication cost,
so the audit still has to be high. For a positive bond the break-even rate falls as the
bond rises, which is the monotonicity the tests pin.

The "minimum audit rate vs bond" table in the script compares the given `--slash-bond` with
0.5x, 1x, 2x, 5x, 10x and 100x of itself. The displayed rate is rounded **up** to six
decimal places, so configuring exactly the shown rate cannot leave a positive expectation.
The header note says the expected profit column is per group at the current `--audit-rate`.

## Arguments

| Flag | Default | Validation |
| --- | --- | --- |
| `--cheat-cost` | `0.5` | decimal string, non-negative, at most 12 decimals |
| `--audit-rate` | `0.05` | finite number in `[0, 1]` |
| `--slash-bond` | `10` | decimal string, non-negative, at most 12 decimals |
| `--replicas` | `3` | integer in `[2, 8]`, the protocol's replica-group slot range |
| `--trials` | `10000` | integer in `[1, 1000000]` |
| `--seed` | `20261211` | signed 64-bit integer for a local `random.Random` |

Same arguments always produce the same run: the simulation uses its own
`random.Random(seed)` and never touches global random state. Production spot-check
selection is not random in this way - the coordinator hashes the seed and the work key in
`replica_protocol.spot_check_selected` - but a seeded Bernoulli sequence is the right shape
for a model, and it keeps the output reproducible.

## Sample output

```
$ python scripts/replica_economics_sim.py

replica economics model - fabricated groups vs independent spot-check
(a model, not a production calibration; amounts are exact decimals)

inputs
  replicas            3 slots, one weight unit per slot -> group reward 3.000000
  cheat cost          0.500000 per fabricated group
  slash bond          10.000000 per caught group
  audit rate          0.050000 (5.0000%), independent per group
  trials              10000
  seed                20261211

monte carlo
  fabricated groups   10000
  spot-checked        484 (4.8400%)
  escaped             9516
  rewards earned      28548.000000
  cheat costs paid    5000.000000
  bonds forfeited     4840.000000
  net profit          18708.000000
  mean per group      1.870800

analytic
  cheat_expected      = (1 - 0.050000) * 3.000000 - 0.500000 = 2.350000
  expected_profit     = 2.350000 - 0.050000 * 10.000000 = 1.850000 per group
  expected net        = 18500.000000 over 10000 groups
  break-even rate     = (3.000000 - 0.500000) / (3.000000 + 10.000000) = 0.192308

  condition           2.350000 < 0.500000? -> PROFITABLE: cheat_expected > audit_rate * slash_bond
  current rate        a bond above 47.000000 would deter at 0.050000

minimum audit rate vs slash bond
  (rates at or above the listed value keep expected profit non-positive;
   profit is per group at the current rate of 5.0000%)
          bond  min audit rate  profit at current rate  status
      5.000000        0.312500                2.100000  profitable
     10.000000        0.192308                1.850000  profitable
     20.000000        0.108696                1.350000  profitable
     50.000000        0.047170               -0.150000  deterred
    100.000000        0.024272               -2.650000  deterred
   1000.000000        0.002493              -47.650000  deterred

seeded monte carlo vs analytic
  simulated net       18708.000000
  expected net        18500.000000
  difference          208.000000 (3-sigma bound 849.985294) -> consistent
```

The defaults are deliberately a case where the attack pays: 5% audit against a 10-unit
bond leaves 1.85 per group. Raising `--audit-rate` to 0.2 with the same bond flips the
verdict (`1.900000 < 2.000000`, expected profit `-0.1` per group). That last comparison is
the whole point of the tool: it says which side of the formula a policy is on, not what a
real deployment costs.

## Assumptions

1. **One attack per attempt.** Each trial fabricates one group; attempts are independent
   and unlimited. There is no learning by the coordinator or the attacker.
2. **Independent Bernoulli spot-check.** The group is replayed with probability `a`,
   independent of every other group, with no correlation between groups and no adversary
   knowledge of the draw beforehand.
3. **Perfect detection.** A spot-checked fabricated group is always caught. Tolerance
   drift, false negatives and honest bugs are out of scope.
4. **All replicas collude.** The all-agree rule needs every slot to report the fabricated
   value, so the attacker controls the whole group. The model does not simulate partial
   collusion or the `p^k` residual that partial collusion would leave.
5. **Fixed group reward.** An escaped group earns one weight unit per slot
   (`R = replicas`); a caught group earns nothing. The reward is not reduced by dispute
   cost or arbitration.
6. **Cost on every attempt.** `--cheat-cost` is paid once per fabricated group whether or
   not the group is caught. It is a flat per-group cost, not per slot.
7. **One forfeiture per caught group.** `--slash-bond` is the total amount the attacker
   loses when a group is caught - one operator bond, or the aggregated slot bonds, the
   model does not care which. If the deployed bond is *per slot*, use
   `replicas * slash_bond` as the value of `B`; the formula is unchanged.
8. **No other penalties.** Reputation loss, escrow of unvested rewards, lost future
   income, identity-registration cost and the sybil cost of running several accounts are
   all zero here. Adding any of them can only make the attack less attractive, so the
   formula is a lower bound on the audit needed for those mechanisms, not an upper bound.
9. **No time value.** Future rewards are not discounted and the model has no block height,
   so a bond that takes a day to resolve is the same as one that resolves immediately.

Any of assumptions 1-9 can be wrong in a real deployment. In particular, correlated audit
selection, a spot-check that misses a near-tolerance fabrication, or a cheap sybil identity
would each break the formula in the attacker's favour; the model must not be read as proof
that those risks are covered.

## What it does not prove

- **Not a production calibration.** It does not measure the cost of a spot-check, the
  value of a token, or the real cost of fabricating a group. `--cheat-cost` and
  `--slash-bond` are inputs to a what-if question, not estimates from this machine.
- **Not a protocol change.** No bond, slashing path or audit-rate default is added or
  modified. The node's optional operator admission bond and the replica-group challenge
  ledger are separate mechanisms; this script does not wire the model into either.
- **Not a complete security argument.** It models deterrence for one attack strategy. It
  says nothing about collusion detection, challenge-window timing, arbitration cost,
  adaptive adversaries who switch strategies, or the case where honest work is more
  expensive than the modelled cost.

Use the model to explore the shape of the trade-off - which side of the
`cheat_expected < audit_rate * slash_bond` line a policy sits on and how the required rate
moves with the bond - and only after that decide whether the inputs deserve to be
calibrated against a real deployment.

## Tests

`tests/test_replica_economics_sim.py` pins the reproducible seed, the zero and one audit
boundaries, exact Decimal conservation with no NaNs, the Monte Carlo/analytic agreement,
validation errors, and the monotonic relationship between bond size and required audit
rate. Run it with the repository's suite; the full suite the script is exercised by is

```
$env:PYTHONUTF8='1'; $env:PYTHONPATH="$PWD\src"
python -m pytest -q -o addopts= -p no:cacheprovider tests/test_replica_economics_sim.py
```
