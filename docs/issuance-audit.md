# Issuance Schedule Audit — Whitepaper v0.8 vs Code

> Generated: 2026-12-17  
> Whitepaper: `docs/whitepaper-v0.8-en.md` (Section 16, Table 6)  
> Code: `src/yuki/issuance.py`

---

## Parameter Cross-Reference Table

| Whitepaper Parameter | Whitepaper Value | Code Constant | Code Value | File:Line | Status |
|---|---|---|---|---|---|
| Initial epoch gross cap | 1,000 YUKI | `INITIAL_DAILY_CAP` | `Decimal("1000")` | issuance.py:22 | ✅ Match |
| Monthly decay rate | 2% (factor 0.98) | `MONTHLY_DECAY` | `Decimal("0.98")` | issuance.py:23 | ✅ Match |
| Tail / floor cap | 50 YUKI per epoch | `TAIL_DAILY_CAP` | `Decimal("50")` | issuance.py:24 | ✅ Match |
| Tail binds at month | 150 | `first_tail_month()` | 150 (computed) | issuance.py:107 | ✅ Match |
| Schedule length | 181 protocol months | `SCHEDULE_MONTHS` | 181 | issuance.py:25 | ✅ Match |
| Schedule days | 5,430 | `SCHEDULE_DAYS` | 5430 | issuance.py:26 | ✅ Match |
| Contribution upper bound | 1,474,077.51850486 | `CONTRIBUTION_UPPER_BOUND` | `Decimal("1474077.51850487")` | issuance.py:46 | ✅ Fixed (see D-1) |
| Genesis allocation | 0 YUKI (zero-premine) | `GENESIS_ALLOCATION` | `Decimal("0")` | issuance.py:50 | ✅ Match |
| Total supply upper bound | 1,474,077.51850486 | `TOTAL_SUPPLY_UPPER_BOUND` | `= CONTRIBUTION_UPPER_BOUND` | issuance.py:53 | ✅ Match (see D-1) |
| Protocol fee | 1% | `PROTOCOL_FEE_RATE` | `Decimal("0.01")` | issuance.py:30 | ✅ Match |
| Treasury fee | 1% (of protocol fee = 0.9% gross?) | `TREASURY_FEE_RATE` | `Decimal("0.009")` | issuance.py:30 | ✅ Code correct (see D-2: whitepaper footnote pending) |
| Founder fee | — (not stated explicitly in v0.8) | `FOUNDER_FEE_RATE` | `Decimal("0.001")` | issuance.py:31 | ✅ Code correct (see D-3 = D-2: whitepaper footnote pending) |
| Audit fee | 1% | `AUDIT_FEE_RATE` | `Decimal("0.01")` | issuance.py:31 | ✅ Match |
| Work reward share | 98% | `USER_SHARE` | `Decimal("0.98")` | issuance.py:33 | ✅ Match |
| New-account surcharge | 4% (first 20 works, 5% base → 4% net?) | `NEW_ACCOUNT_SURCHARGE_RATE` | `Decimal("0.04")` | issuance.py:32 | ✅ Closed (D-4: whitepaper states net surcharge explicitly) |
| L0 pool split (training) | 100% training | `PoolShares.l0().training` | `Decimal("1")` | issuance.py:142 | ✅ Match |
| Post-deployment split | 85% training / 15% deployment | `PoolShares.post_deployment()` | 0.85 / 0.15 | issuance.py:146 | ✅ Match |

---

## DISCREPANCY Section

### DISCREPANCY-1: Contribution upper bound precision — RESOLVED
**Whitepaper v0.8 Table 6:** `1,474,077.51850486`  
**Code `CONTRIBUTION_UPPER_BOUND` (old):** `Decimal("1474077.52")` (rounded up at 2 dp)  
**Code `CONTRIBUTION_UPPER_BOUND` (fixed):** `Decimal("1474077.51850487")` (8-dp ceiling)  
**Computed value from schedule:** `1474077.518504865599…`

The constant is now the 8-decimal-place ceiling of the exact schedule sum — the tightest valid upper bound at this precision. It matches the whitepaper's cited figure to all 8 decimal places (whitepaper cites the floor `…486`, code uses the ceiling `…487` as required for a valid upper bound). A comment in `issuance.py` records the full-precision value.

Display strings (`"1474077.52"`) in the CLI, dashboard, and snapshot files are correct 2-dp displays of the exact floor-8 cumulative sum and do not need to change.

---

### DISCREPANCY-2: Treasury fee split — documentation gap
**Whitepaper v0.8 Table 6:** "treasury 1%" (no founder breakdown)  
**Code:** `TREASURY_FEE_RATE = 0.009` + `FOUNDER_FEE_RATE = 0.001` = 1% total  
**Behaviour when `founder_account = None`:** the 0.1% reverts to treasury (settlement.py:775), so externally the full 1% still goes to treasury.

No code change needed. **Whitepaper action:** add a footnote to Table 6 — "Protocol fee 1% = treasury 0.9% + founder 0.1%; founder share reverts to treasury when no founder account is configured."

---

### DISCREPANCY-3: Founder fee not in v0.8 Table 6 — same documentation gap as D-2
Folded into D-2: `FOUNDER_FEE_RATE = 0.001` is wired in code (settlement.py, native_node.py), invisible in v0.8 Table 6. Covered by the same whitepaper footnote proposed above.

---

### DISCREPANCY-4: Surcharge rate description — CLOSED (no discrepancy)
Whitepaper v0.7 Section 16A (carried forward by v0.8) already states explicitly: "The 5% is the **base 1% plus a 4% surcharge**, not a second charge on top of it." Code uses `NEW_ACCOUNT_SURCHARGE_RATE = 0.04` (additional surcharge), and settlement.py carries a matching comment. Code and whitepaper agree; nothing to change.

---

## Verification Summary

```
total_scheduled_cap()      = 1,474,077.5185 YUKI  ≤ CONTRIBUTION_UPPER_BOUND ✅
CONTRIBUTION_UPPER_BOUND   = 1474077.51850487 (8-dp ceiling; whitepaper cites the floor …486) ✅
first_tail_month()         = 150                                               ✅
daily_cap(1)               = 1,000.000000000000                                ✅
daily_cap(2)               = 980.000000000000  (= 1000 × 0.98)                ✅
daily_cap(150)             = 50.000000000000                                   ✅
PROTOCOL_FEE_RATE          = 0.01  (treasury 0.009 + founder 0.001)            ✅
AUDIT_FEE_RATE             = 0.01                                              ✅
USER_SHARE + fees          = 0.98 + 0.01 + 0.01 = 1.00                        ✅
GENESIS_ALLOCATION         = 0 (zero-premine confirmed)                        ✅
```

All 26 `tests/test_issuance_schedule.py` and 15 `tests/test_issuance.py` tests pass
against this analysis, including the updated upper-bound assertions.

Outcome: D-1 fixed in code; D-2/D-3 are whitepaper footnote actions (code correct,
founder share reverts to treasury when unconfigured); D-4 closed as a non-discrepancy.
