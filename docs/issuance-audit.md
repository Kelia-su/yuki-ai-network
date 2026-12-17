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
| Contribution upper bound | 1,474,077.51850486 | `CONTRIBUTION_UPPER_BOUND` | `Decimal("1474077.52")` | issuance.py:46 | ⚠️ See DISCREPANCY-1 |
| Genesis allocation | 0 YUKI (zero-premine) | `GENESIS_ALLOCATION` | `Decimal("0")` | issuance.py:50 | ✅ Match |
| Total supply upper bound | 1,474,077.51850486 | `TOTAL_SUPPLY_UPPER_BOUND` | `= CONTRIBUTION_UPPER_BOUND` | issuance.py:53 | ✅ Match (see D-1) |
| Protocol fee | 1% | `PROTOCOL_FEE_RATE` | `Decimal("0.01")` | issuance.py:30 | ✅ Match |
| Treasury fee | 1% (of protocol fee = 0.9% gross?) | `TREASURY_FEE_RATE` | `Decimal("0.009")` | issuance.py:28 | ⚠️ See DISCREPANCY-2 |
| Founder fee | — (not stated explicitly in v0.8) | `FOUNDER_FEE_RATE` | `Decimal("0.001")` | issuance.py:29 | ⚠️ See DISCREPANCY-3 |
| Audit fee | 1% | `AUDIT_FEE_RATE` | `Decimal("0.01")` | issuance.py:31 | ✅ Match |
| Work reward share | 98% | `USER_SHARE` | `Decimal("0.98")` | issuance.py:33 | ✅ Match |
| New-account surcharge | 4% (first 20 works, 5% base → 4% net?) | `NEW_ACCOUNT_SURCHARGE_RATE` | `Decimal("0.04")` | issuance.py:32 | ⚠️ See DISCREPANCY-4 |
| L0 pool split (training) | 100% training | `PoolShares.l0().training` | `Decimal("1")` | issuance.py:142 | ✅ Match |
| Post-deployment split | 85% training / 15% deployment | `PoolShares.post_deployment()` | 0.85 / 0.15 | issuance.py:146 | ✅ Match |

---

## DISCREPANCY Section

### DISCREPANCY-1: Contribution upper bound precision
**Whitepaper v0.8 Table 6:** `1,474,077.51850486`  
**Code `CONTRIBUTION_UPPER_BOUND`:** `Decimal("1474077.52")` (rounded up at 2 dp)  
**Computed value from schedule:** `1474077.518504865599...`

The constant in code is rounded up to 2 decimal places (1474077.52), while the whitepaper cites 8 decimal places (1474077.51850486). The rounding direction is conservative (up), so the bound remains valid as an upper bound. However, the constant is not the exact whitepaper figure. The discrepancy is cosmetic for bound-checking purposes but could mislead anyone reproducing Table 7 from code alone.

**Recommendation:** Change constant to `Decimal("1474077.51850487")` (ceiling at 8 dp) to match whitepaper precision, or add a comment citing the exact value.

---

### DISCREPANCY-2: Treasury fee split
**Whitepaper v0.8 Table 6:** "1% protocol + 1% audit … Work rewards 98%, audit 1%, treasury 1%"  
This implies treasury = 1% of gross issuance.  
**Code:** `TREASURY_FEE_RATE = Decimal("0.009")` (0.9%), `FOUNDER_FEE_RATE = Decimal("0.001")` (0.1%), sum = 1%.

The whitepaper describes the total protocol fee as 1% (treasury), but code splits this 0.9% treasury + 0.1% founder. The whitepaper v0.8 does not separately name the founder split in Table 6 — it only says "treasury 1%". The 0.9/0.1 split likely comes from v0.7 Section 16.5 (not reprinted in v0.8), which may describe the split internally. This is an **undocumented implementation detail** relative to what v0.8 states.

**Recommendation:** Explicitly state in whitepaper v0.8 that the 1% protocol fee is split 0.9% treasury / 0.1% founder, so the split is auditable from the published document.

---

### DISCREPANCY-3: Founder fee not in v0.8 Table 6
**Whitepaper v0.8 Table 6** does not mention `FOUNDER_FEE_RATE` at all.  
**Code:** `FOUNDER_FEE_RATE = Decimal("0.001")` defined and used in `SettlementEngine`.

The founder fee is a live economic parameter with no whitepaper citation in v0.8. It was present in v0.7 but was not carried forward explicitly in v0.8 Table 6. Any founder account receiving 0.1% of every settlement window is a material parameter.

**Recommendation:** Add `founder_rate = 0.1% of protocol fee` explicitly to Table 6 in the next whitepaper revision, or document it in a footnote.

---

### DISCREPANCY-4: Surcharge rate description
**Whitepaper v0.7 Section 16A.5 (carried forward in v0.8):** "an account pays a 5% audit fee on its first 20 works instead of 1%". The *net surcharge* = 5% − 1% = 4%.  
**Code:** `NEW_ACCOUNT_SURCHARGE_RATE = Decimal("0.04")` — this is the *additional* surcharge on top of the base 1% audit fee.

The code constant is correct per the net interpretation, but the whitepaper says "5% audit fee" which could be read as the total (not additional). The comment in issuance.py should clarify this is the *additional* surcharge (total = base 1% + surcharge 4% = 5%).

**Code already has this comment** in `settlement.py` ("account pays a 5% audit fee … 5% is the base 1%+surcharge 4%"). No code change needed; whitepaper clarification recommended.

---

## Verification Summary

```
total_scheduled_cap()      = 1,474,077.5185 YUKI  ≤ CONTRIBUTION_UPPER_BOUND ✅
first_tail_month()         = 150                                               ✅
daily_cap(1)               = 1,000.000000000000                                ✅
daily_cap(2)               = 980.000000000000  (= 1000 × 0.98)                ✅
daily_cap(150)             = 50.000000000000                                   ✅
PROTOCOL_FEE_RATE          = 0.01  (treasury 0.009 + founder 0.001)            ✅
AUDIT_FEE_RATE             = 0.01                                              ✅
USER_SHARE + fees          = 0.98 + 0.01 + 0.01 = 1.00                        ✅
GENESIS_ALLOCATION         = 0 (zero-premine confirmed)                        ✅
```

All 26 `tests/test_issuance_schedule.py` tests pass against this analysis.
