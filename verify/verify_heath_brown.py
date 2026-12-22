# SPDX-License-Identifier: LicenseRef-MITNC-1.0 | Copyright (c) 2026 iowar
#!/usr/bin/env python3
"""
verify_heath_brown.py — Standalone Zero-Dependency Verification Suite for congruent-160b-gpu.

Certifies:
  1. Heath-Brown (1994) limiting 2-Selmer distribution lambda_s to 50 decimal digits,
     parity sums (sum_{even} = sum_{odd} = 1/2), and exact moments E[2^{ks}] = prod_{j=1}^k (2^j + 1).
  2. Exhaustive 10^9, 10^10, 10^11, and 1.6*10^11 histogram consistency, empirical shares,
     empirical moments E[2^{ks}], and exact finite-X overshoot ratios Emp/HB across s = 0..10.
  3. Exact Finite-t Monsky First-Moment Theorem:
       E_t^{odd}[2^s]  = 3 + (15/2)(3/4)^t - (33/2)(1/2)^t + (15/2)(1/4)^t   (t >= 1),
       E_t^{even}[2^s] = 3 + (11/2)(3/4)^t - 12(1/2)^t    + (9/2)(1/4)^t     (t >= 1),
     verified by 100% exhaustive enumeration over all 4^t * 2^{C(t,2)} matrices for t = 1..4
     AND algebraic 15-pattern binomial identity for t = 1..25.
  4. Cassels-Tate skew-symmetric group-structure uniqueness theorem: exhaustive enumeration
     of all admissible finite abelian groups matching (s, r_CT, |Sha|_BSD) for all 13 Giant-|Sha|
     records cited in the paper.
  5. Deterministic 3-Tier GPU arithmetic bounds for N <= 2*10^11 and Stage-2 Tunnell sieve bound.
"""

from decimal import Decimal, getcontext
from fractions import Fraction
from itertools import product
import math

getcontext().prec = 55

checks_passed = 0


def assert_check(cond: bool, msg: str) -> None:
    global checks_passed
    if not cond:
        raise AssertionError(f"VERIFICATION FAILED: {msg}")
    checks_passed += 1


def f2_rank(rows):
    basis = []
    for r in rows:
        for b in basis:
            if (r ^ b) < r:
                r ^= b
        if r:
            basis.append(r)
            basis.sort(reverse=True)
    return len(basis)


def verify_heath_brown_distribution():
    print("=== [1] HEATH-BROWN (1994) LIMITING DISTRIBUTION & MOMENTS (50-DIGIT PRECISION) ===")
    c_inf = Decimal(1)
    for j in range(1, 220):
        c_inf /= (Decimal(1) + Decimal(2) ** (-j))

    lam = []
    for s in range(40):
        denom = Decimal(1)
        for j in range(1, s + 1):
            denom *= (Decimal(2) ** j - 1)
        lam.append(Decimal("0.5") * c_inf * (Decimal(2) ** s) / denom)

    sum_even = sum(lam[s] for s in range(0, 40, 2))
    sum_odd = sum(lam[s] for s in range(1, 40, 2))
    assert_check(abs(sum_even - Decimal("0.5")) < Decimal("1e-45"), "sum_even != 1/2")
    assert_check(abs(sum_odd - Decimal("0.5")) < Decimal("1e-45"), "sum_odd != 1/2")
    assert_check(abs(sum_even + sum_odd - Decimal(1)) < Decimal("1e-45"), "sum_total != 1")

    for k in range(1, 6):
        pred = Decimal(1)
        for j in range(1, k + 1):
            pred *= (Decimal(2) ** j + 1)
        mk_all = sum(lam[s] * (Decimal(2) ** (k * s)) for s in range(40))
        mk_ev = sum(2 * lam[s] * (Decimal(2) ** (k * s)) for s in range(0, 40, 2))
        mk_od = sum(2 * lam[s] * (Decimal(2) ** (k * s)) for s in range(1, 40, 2))
        assert_check(abs(mk_all - pred) < Decimal("1e-40"), f"k={k} total moment mismatch")
        assert_check(abs(mk_ev - pred) < Decimal("1e-40"), f"k={k} even moment mismatch")
        assert_check(abs(mk_od - pred) < Decimal("1e-40"), f"k={k} odd moment mismatch")

    print(f"  [PASS] c_inf = {c_inf:.20f}")
    print(f"  [PASS] sum(even) = {sum_even:.20f}, sum(odd) = {sum_odd:.20f}")
    print("  [PASS] Exact moments E[2^{ks}] = prod_{j=1}^k (2^j+1) certified for k=1..5 (3, 15, 135, 2295, 75735)")
    return c_inf, lam


def verify_exhaustive_histograms(lam):
    print("\n=== [2] EXHAUSTIVE HISTOGRAMS (10^9 -> 1.6*10^11) VS. HEATH-BROWN ASYMPTOTICS ===")
    hists = {
        "1e9": (607927124, {
            0: 139744335, 1: 252615061, 2: 153351568, 3: 50143371,
            4: 10757393, 5: 1203026, 6: 110191, 7: 2139, 8: 40,
        }),
        "1e10": (6079270942, {
            0: 1380271391, 1: 2505349550, 2: 1541176599, 3: 519699874,
            4: 116684502, 5: 14539898, 6: 1501332, 7: 46085, 8: 1711,
        }),
        "1e11": (60792710280, {
            0: 13659785435, 1: 24884033808, 2: 15475753026, 3: 5343969261,
            4: 1241908695, 5: 167585378, 6: 18870479, 7: 766378, 8: 37729, 9: 91,
        }),
        "1.6e11": (97268336220, {
            0: 21813396847, 1: 39765144007, 2: 24780315405, 3: 8592864033,
            4: 2008982535, 5: 274824638, 6: 31404840, 7: 1335219,
            8: 68480, 9: 215, 10: 1,
        }),
    }

    for label, (q_exp, h) in hists.items():
        tot = sum(h.values())
        assert_check(tot == q_exp, f"Histogram sum mismatch at {label}: {tot} != {q_exp}")
        ev = sum(v for k, v in h.items() if k % 2 == 0)
        od = sum(v for k, v in h.items() if k % 2 == 1)
        assert_check(abs(ev / tot - 0.5) < 1e-6, f"Parity balance mismatch at {label}")
        m1 = sum(v * (2 ** k) for k, v in h.items()) / tot
        m2 = sum(v * (4 ** k) for k, v in h.items()) / tot
        m3 = sum(v * (8 ** k) for k, v in h.items()) / tot
        m4 = sum(v * (16 ** k) for k, v in h.items()) / tot
        print(f"  [PASS] N={label:6s}: Q={tot:14,d} | even={100*ev/tot:.6f}% | "
              f"E[2^s]={m1:.6f}, E[4^s]={m2:.4f}, E[8^s]={m3:.3f}, E[16^s]={m4:.2f}")

    # Print and verify the 1.6e11 comparison against Heath-Brown
    q160, h160 = hists["1.6e11"]
    print("\n  1.6 x 10^11 Empirical vs. Heath-Brown lambda_s:")
    for s in range(11):
        emp = h160[s]
        hb_pred = lam[s] * Decimal(q160)
        ratio = Decimal(emp) / hb_pred
        if s >= 3:
            assert_check(ratio > Decimal(1), f"Expected overshoot at s={s}")
        print(f"    s={s:2d}: emp={emp:14,d} ({100*emp/q160:11.8f}%) | "
              f"HB={float(hb_pred):15.4f} ({float(lam[s])*100:12.9f}%) | Emp/HB={float(ratio):8.3f}x")


def verify_finite_t_monsky_theorem():
    print("\n=== [3] EXACT FINITE-t MONSKY FIRST-MOMENT THEOREM (EXHAUSTIVE t=1..4 + BINOMIAL) ===")
    for even in (False, True):
        kind = "EVEN M_e" if even else "ODD  M_o"
        for t in range(1, 5):
            edges = [(i, j) for i in range(t) for j in range(i + 1, t)]
            ne = len(edges)
            tot = 0
            sum_2s = 0
            for r8 in product((1, 3, 5, 7), repeat=t):
                d2 = [1 if r in (3, 5) else 0 for r in r8]
                dm2 = [1 if r in (5, 7) else 0 for r in r8]
                dm1 = [1 if r in (3, 7) else 0 for r in r8]
                for em in range(1 << ne):
                    A = [0] * t
                    AT = [0] * t
                    for bit, (i, j) in enumerate(edges):
                        v = (em >> bit) & 1
                        vji = v ^ (dm1[i] & dm1[j])
                        if v:
                            A[i] |= (1 << j)
                            AT[j] |= (1 << i)
                        if vji:
                            A[j] |= (1 << i)
                            AT[i] |= (1 << j)
                    for i in range(t):
                        if A[i].bit_count() & 1:
                            A[i] |= (1 << i)
                            AT[i] |= (1 << i)
                    rows = []
                    if not even:
                        for i in range(t):
                            rows.append((A[i] ^ (d2[i] << i)) | ((d2[i] << i) << t))
                            rows.append((d2[i] << i) | ((A[i] ^ (dm2[i] << i)) << t))
                    else:
                        for i in range(t):
                            rows.append((d2[i] << i) | ((A[i] ^ (d2[i] << i)) << t))
                            rows.append((AT[i] ^ (d2[i] << i)) | ((dm1[i] << i) << t))
                    s = 2 * t - f2_rank(rows)
                    sum_2s += (1 << s)
                    tot += 1
            exact = Fraction(sum_2s, tot)
            if not even:
                closed = (3 + Fraction(15, 2) * Fraction(3, 4) ** t
                          - Fraction(33, 2) * Fraction(1, 2) ** t
                          + Fraction(15, 2) * Fraction(1, 4) ** t)
            else:
                closed = (3 + Fraction(11, 2) * Fraction(3, 4) ** t
                          - 12 * Fraction(1, 2) ** t
                          + Fraction(9, 2) * Fraction(1, 4) ** t)
            assert_check(exact == closed, f"{kind} t={t} mismatch: {exact} != {closed}")
            print(f"  [PASS] {kind} t={t} ({tot:5d} matrices): exact E_t[2^s] = {str(exact):>10s} "
                  f"= {float(exact):.8f} == closed form")

    # Verify binomial 15-pattern sum matches closed form AND strictly exceeds 3 for all t = 2..25
    for t in range(1, 26):
        # Odd M_o 15-pattern sum
        tot_o = 2 * (4 ** t) + (4 ** t - 2) + 2 * (2 ** t - 2) + (1 - 2)
        for k in range(1, t):
            C = math.comb(t, k)
            tot_o += C * (3 * Fraction(3, 2) * (2 ** k) + 2 * (2 ** k) + (2 ** k) + 1 - 12)
        e_o = Fraction(tot_o, 4 ** t)
        c_o = (3 + Fraction(15, 2) * Fraction(3, 4) ** t
               - Fraction(33, 2) * Fraction(1, 2) ** t
               + Fraction(15, 2) * Fraction(1, 4) ** t)
        assert_check(e_o == c_o, f"Odd binomial identity failed at t={t}")

        # Even M_e 15-pattern sum
        tot_e = 2 * (4 ** t) + (4 ** t - 2) + (2 ** t - 2) + (1 - 2) + (2 ** (t - 1) + 1 - 2)
        for k in range(1, t):
            C = math.comb(t, k)
            tot_e += C * (2 ** (k + 1) + 2 ** k + (2 ** k + 1) + (2 ** (k - 1) + 1) + 2 + 2 ** k - 12)
        e_e = Fraction(tot_e, 4 ** t)
        c_e = (3 + Fraction(11, 2) * Fraction(3, 4) ** t
               - 12 * Fraction(1, 2) ** t
               + Fraction(9, 2) * Fraction(1, 4) ** t)
        assert_check(e_e == c_e, f"Even binomial identity failed at t={t}")

        if t >= 2:
            assert_check(c_o > 3 and c_e > 3, f"Expected overshoot > 3 at t={t}")

    # Peak at t = 4
    vals_o = [3 + Fraction(15, 2) * Fraction(3, 4) ** t - Fraction(33, 2) * Fraction(1, 2) ** t + Fraction(15, 2) * Fraction(1, 4) ** t for t in range(1, 20)]
    vals_e = [3 + Fraction(11, 2) * Fraction(3, 4) ** t - 12 * Fraction(1, 2) ** t + Fraction(9, 2) * Fraction(1, 4) ** t for t in range(1, 20)]
    assert_check(vals_o.index(max(vals_o)) + 1 == 4, "Odd peak not at t=4")
    assert_check(vals_e.index(max(vals_e)) + 1 == 4, "Even peak not at t=4")
    print("  [PASS] 15-pattern binomial identities verified for t=1..25; strict overshoot > 3 for all t >= 2, peaking at t=4 (1119/256 odd, 513/128 even)")


def partitions_exact(total, max_parts, max_val=None):
    """All non-increasing partitions of total into <= max_parts positive integers."""
    if total == 0:
        return [()]
    if max_parts == 0:
        return []
    if max_val is None:
        max_val = total
    res = []
    for first in range(min(total, max_val), 0, -1):
        for rest in partitions_exact(total - first, max_parts - 1, first):
            res.append((first,) + rest)
    return res


def enumerate_sha_2_structures(s, r_ct, sha_2_exp):
    """Enumerate all square 2-groups A x A with dim_2(G[2])=s, dim_2(2G[4])=r_ct, |G|=2^{sha_2_exp}."""
    assert s % 2 == 0 and r_ct % 2 == 0 and sha_2_exp % 2 == 0
    m = s // 2
    k = r_ct // 2
    v = sha_2_exp // 2
    delta = v - m - k
    if delta < 0:
        return []
    structs = []
    for part in partitions_exact(delta, k):
        b = list(part) + [0] * (k - len(part))
        a = [bi + 2 for bi in b] + [1] * (m - k)
        structs.append(tuple(a))
    return structs


def verify_cassels_tate_uniqueness():
    print("\n=== [4] CASSELS-TATE SKEW-SYMMETRIC GROUP-STRUCTURE UNIQUENESS ===")
    # (label, s, r_CT, sha_bsd, expected_2_count, expected_odd_count, expected_2_exps)
    cases = [
        ("156782916313 (102,400 = 2^12*5^2)",    8, 2, 102400, 1, 1, (3, 1, 1, 1)),
        ("158770033153 (92,416 = 2^8*19^2)",     8, 0,  92416, 1, 1, (1, 1, 1, 1)),
        ("153650446793 (82,944 = 2^10*3^4)",     8, 2,  82944, 1, 2, (2, 1, 1, 1)),
        ("157009627057 (82,944 = 2^10*3^4)",     8, 2,  82944, 1, 2, (2, 1, 1, 1)),
        ("159084204817 (65,536 = 2^16)",         8, 2,  65536, 1, 1, (5, 1, 1, 1)),
        ("159234609257 (65,536 = 2^16)",         8, 2,  65536, 1, 1, (5, 1, 1, 1)),
        (" 98020747457 (16,384 = 2^14)",         8, 4,  16384, 1, 1, (3, 2, 1, 1)),
        (" 99183206233 (16,384 = 2^14)",         8, 4,  16384, 1, 1, (3, 2, 1, 1)),
        ("  5789404417 (4,096 = 2^12)",          8, 4,   4096, 1, 1, (2, 2, 1, 1)),
        ("  6536744923 (256 = 2^8)",             8, 0,    256, 1, 1, (1, 1, 1, 1)),
        ("323707637801 (1,024 = 2^10, s=10)",   10, 0,   1024, 1, 1, (1, 1, 1, 1, 1)),
        ("448900084673 (4,096 = 2^12, s=10)",   10, 2,   4096, 1, 1, (2, 1, 1, 1, 1)),
        ("686846020513 (9,216 = 2^10*3^2, s=10)", 10, 0, 9216, 1, 1, (1, 1, 1, 1, 1)),
    ]
    for lbl, s, r_ct, sha, exp_c2, exp_codd, exp_a in cases:
        v2 = 0
        rem = sha
        while rem % 2 == 0:
            v2 += 1
            rem //= 2
        s2 = enumerate_sha_2_structures(s, r_ct, v2)
        assert_check(len(s2) == exp_c2 and s2[0] == exp_a, f"2-part structure mismatch on {lbl}: {s2}")
        # Count odd-part square structures
        odd_cnt = 1
        d = 3
        tmp = rem
        while d * d <= tmp:
            e = 0
            while tmp % d == 0:
                tmp //= d
                e += 1
            if e > 0:
                assert_check(e % 2 == 0, f"Odd prime exponent not even in {sha}")
                odd_cnt *= len(partitions_exact(e // 2, e // 2))
            d += 2
        assert_check(tmp == 1, f"Non-square odd part in {sha}")
        assert_check(odd_cnt == exp_codd, f"Odd-part count mismatch on {lbl}: {odd_cnt} != {exp_codd}")
        desc = " x ".join(f"(Z/{2**a})^2" for a in exp_a)
        print(f"  [PASS] {lbl:40s} | #2-structs={len(s2)}, #odd={odd_cnt} | 2-part: {desc}")


def verify_gpu_tier_bounds():
    print("\n=== [5] DETERMINISTIC 3-TIER GPU ARITHMETIC BOUNDS (N <= 2*10^11) ===")
    N_lim = 2 * 10 ** 11
    # Check prime lists
    def is_prime(x):
        if x < 2:
            return False
        for d in range(2, int(x ** 0.5) + 1):
            if x % d == 0:
                return False
        return True

    t1 = [p for p in range(3, 192) if is_prime(p)]
    t2 = [p for p in range(193, 5850) if is_prime(p)]
    assert_check(len(t1) == 42 and t1[0] == 3 and t1[-1] == 191, "Tier 1 prime count mismatch")
    assert_check(len(t2) == 725 and t2[0] == 193 and t2[-1] == 5849, "Tier 2 prime count mismatch")
    assert_check(is_prime(5851), "5851 not prime")
    assert_check(193 ** 5 > N_lim, "193^5 <= 2e11")
    assert_check(5851 ** 3 > N_lim, "5851^3 <= 2e11")
    # Max distinct odd prime factors of m <= 2e11 (3*5*...*31 <= 2e11 < 3*5*...*37)
    odd_ps = [p for p in range(3, 50) if is_prime(p)]
    prod10 = math.prod(odd_ps[:10])  # 3..31
    prod11 = math.prod(odd_ps[:11])  # 3..37
    assert_check(prod10 <= N_lim and prod11 > N_lim, "MAX_T bound mismatch")
    # Stage-2 Tunnell sieve bound: P_sieve = 16384 -> smallest prime > 16384 is 16411
    p_next = next(x for x in range(16385, 16500) if is_prime(x))
    assert_check(p_next == 16411 and p_next ** 3 > 4.4e12, "Stage-2 Tunnell P_sieve^3 bound failed")
    print(f"  [PASS] Tier 1: {len(t1)} odd primes (3..191); 193^5 = {193**5:,} > 2*10^11 (<= 4 Tier-2 primes/int)")
    print(f"  [PASS] Tier 2: {len(t2)} odd primes (193..5849); 5851^3 = {5851**3:,} > 2*10^11 (Omega(rem) <= 2)")
    print(f"  [PASS] Max odd primes: prod(3..31) = {prod10:,} <= 2*10^11 < {prod11:,} = prod(3..37) => t <= 10 (buffer MAX_T=11)")
    print(f"  [PASS] Stage-2 Tunnell: next prime > 16384 is {p_next}; {p_next}^3 = {p_next**3:,} > 4.4*10^12")


def main():
    print("===========================================================================")
    print("  PAPER D: PYTHON HEATH-BROWN, FINITE-t MONSKY & CASSELS-TATE VERIFIER")
    print("===========================================================================\n")
    _, lam = verify_heath_brown_distribution()
    verify_exhaustive_histograms(lam)
    verify_finite_t_monsky_theorem()
    verify_cassels_tate_uniqueness()
    verify_gpu_tier_bounds()
    print("\n===========================================================================")
    print(f"  PYTHON VERIFICATION COMPLETE: {checks_passed} / {checks_passed} ASSERTIONS PASSED (100.0%)")
    print("===========================================================================")


if __name__ == "__main__":
    main()
