/*
 * SPDX-License-Identifier: LicenseRef-MITNC-1.0
 * Copyright (c) 2026 iowar (https://github.com/iowar/congruent-160b-gpu)
 *
 * arith_dev.cuh — Header-only zero-spill CUDA device arithmetic helpers:
 *                 Granlund-Montgomery exact division, 32-bit Barrett mod,
 *                 Jacobi symbol, 64-bit modular arithmetic, deterministic
 *                 Miller-Rabin, Brent-Pollard Rho, Tonelli-Shanks, and
 *                 SMEM-backed F_2 Gaussian elimination for Monsky rank.
 */

#pragma once

#include <cmath>
#include <cstdint>

namespace congruent {

// ----------------------------------------------------------------------------
// Granlund-Montgomery Exact Division & Barrett Reduction
// ----------------------------------------------------------------------------

__device__ __forceinline__ bool gm_divides64(uint64_t x, uint64_t inv, uint64_t lim,
                                             uint64_t &out_q) {
    uint64_t q = x * inv;
    out_q = q;
    return q <= lim;
}

__device__ __forceinline__ bool gm_is_divisible64(uint64_t x, uint64_t inv, uint64_t lim) {
    return (x * inv) <= lim;
}

__device__ __forceinline__ uint32_t barrett_mod32(uint32_t x, uint32_t p, uint32_t m) {
    uint32_t q = __umulhi(x, m);
    uint32_t r = x - q * p;
    if (r >= p) r -= p;
    return r;
}

__device__ __forceinline__ uint32_t first_odd_hit_idx(uint64_t L_seg, uint32_t q) {
    uint32_t r = (uint32_t)(L_seg % (uint64_t)q);
    if (r == 0u) return 0u;
    uint32_t d = q - r;
    return (d & 1u) ? ((d + q) >> 1) : (d >> 1);
}

// ----------------------------------------------------------------------------
// 64-bit Modular Arithmetic, Primality & Factorization
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint64_t mulmod64(uint64_t a, uint64_t b, uint64_t m) {
    if (m < (1ULL << 51)) {
        uint64_t lo = a * b;
        double prod = __ull2double_rn(a) * __ull2double_rn(b);
        uint64_t q = (uint64_t)(prod / __ull2double_rn(m));
        int64_t r = (int64_t)(lo - q * m);
        while (r < 0) r += (int64_t)m;
        while ((uint64_t)r >= m) r -= (int64_t)m;
        return (uint64_t)r;
    }
    uint64_t res = 0ULL;
    a %= m;
    #pragma unroll 1
    while (b > 0ULL) {
        if (b & 1ULL) res = (res >= m - a) ? (res - (m - a)) : (res + a);
        a = (a >= m - a) ? (a - (m - a)) : (a + a);
        b >>= 1;
    }
    return res;
}

__device__ __forceinline__ uint64_t powmod64(uint64_t a, uint64_t e, uint64_t m) {
    uint64_t res = 1ULL;
    a %= m;
    #pragma unroll 1
    while (e > 0ULL) {
        if (e & 1ULL) res = mulmod64(res, a, m);
        a = mulmod64(a, a, m);
        e >>= 1;
    }
    return res;
}

__device__ __forceinline__ bool is_prime64(uint64_t n) {
    if (n < 2ULL) return false;
    if (n == 2ULL || n == 3ULL || n == 5ULL || n == 7ULL) return true;
    if ((n & 1ULL) == 0ULL || (n % 3ULL) == 0ULL || (n % 5ULL) == 0ULL) return false;
    uint64_t d = n - 1ULL;
    int s = __ffsll((long long)d) - 1;
    d >>= s;
    // Packed deterministic Miller-Rabin bases {2, 3, 5, 7, 11, 13, 17} (0 B .local stack).
    constexpr uint64_t k_mr_bases_packed =
        (2ULL << 0) | (3ULL << 8) | (5ULL << 16) | (7ULL << 24) |
        (11ULL << 32) | (13ULL << 40) | (17ULL << 48);
    #pragma unroll 1
    for (uint64_t bases = k_mr_bases_packed; bases != 0ULL; bases >>= 8) {
        uint64_t a = bases & 0xFFULL;
        if (a >= n) break;
        uint64_t x = powmod64(a, d, n);
        if (x == 1ULL || x == n - 1ULL) continue;
        bool composite = true;
        #pragma unroll 1
        for (int r = 1; r < s; ++r) {
            x = mulmod64(x, x, n);
            if (x == n - 1ULL) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

__device__ __forceinline__ int jacobi32(uint32_t a, uint32_t b) {
    a %= b;
    int t = 1;
    #pragma unroll 1
    while (a != 0u) {
        int tz = __ffs(a) - 1;
        a >>= tz;
        if ((tz & 1) && ((b & 7u) == 3u || (b & 7u) == 5u)) t = -t;
        if ((a & 3u) == 3u && (b & 3u) == 3u) t = -t;
        uint32_t tmp = a;
        a = b % a;
        b = tmp;
    }
    return (b == 1u) ? t : 0;
}

__device__ __forceinline__ uint64_t gcd64(uint64_t a, uint64_t b) {
    if (a == 0ULL) return b;
    if (b == 0ULL) return a;
    int sh = min(__ffsll((long long)a) - 1, __ffsll((long long)b) - 1);
    a >>= (__ffsll((long long)a) - 1);
    #pragma unroll 1
    do {
        b >>= (__ffsll((long long)b) - 1);
        if (a > b) {
            uint64_t t = a;
            a = b;
            b = t;
        }
        b -= a;
    } while (b != 0ULL);
    return a << sh;
}

__device__ __forceinline__ uint64_t isqrt64(uint64_t n) {
    uint64_t x = (uint64_t)sqrt((double)n);
    while ((x + 1ULL) <= (1ULL << 32) && (x + 1ULL) * (x + 1ULL) <= n) x++;
    while (x * x > n) x--;
    return x;
}

__device__ __forceinline__ int tunnell_chi(uint64_t p, int is_even) {
    if (is_even) return ((p & 3ULL) == 1ULL) ? 1 : -1;
    uint32_t r8 = (uint32_t)(p & 7ULL);
    return (r8 == 1u || r8 == 3u) ? 1 : -1;
}

__device__ __forceinline__ uint64_t brent_rho64(uint64_t n) {
    if ((n & 1ULL) == 0ULL) return 2ULL;
    #pragma unroll 1
    for (uint64_t c = 1ULL; c <= 128ULL; ++c) {
        uint64_t y = 2ULL, m = 64ULL;
        uint64_t g = 1ULL, r = 1ULL, q = 1ULL;
        uint64_t x = 2ULL, ys = 2ULL;
        #pragma unroll 1
        while (g == 1ULL) {
            x = y;
            for (uint64_t i = 0; i < r; ++i) {
                y = mulmod64(y, y, n) + c;
                if (y >= n) y -= n;
            }
            uint64_t k = 0ULL;
            #pragma unroll 1
            while (k < r && g == 1ULL) {
                ys = y;
                uint64_t lim = (m < (r - k)) ? m : (r - k);
                for (uint64_t i = 0; i < lim; ++i) {
                    y = mulmod64(y, y, n) + c;
                    if (y >= n) y -= n;
                    uint64_t diff = (x > y) ? (x - y) : (y - x);
                    q = mulmod64(q, diff, n);
                }
                g = gcd64(q, n);
                k += m;
            }
            r <<= 1;
        }
        if (g == n) {
            #pragma unroll 1
            do {
                ys = mulmod64(ys, ys, n) + c;
                if (ys >= n) ys -= n;
                uint64_t diff = (x > ys) ? (x - ys) : (ys - x);
                g = gcd64(diff, n);
            } while (g == 1ULL);
        }
        if (g > 1ULL && g < n) return g;
    }
    return 1ULL;
}

__device__ __forceinline__ uint32_t tonelli_shanks32(uint32_t a, uint32_t p) {
    if (a == 0u) return 0u;
    if ((p & 3u) == 3u) return (uint32_t)powmod64(a, (p + 1u) >> 2, p);
    uint32_t q = p - 1u;
    int s = __ffs(q) - 1;
    q >>= s;
    uint32_t z = 2u;
    #pragma unroll 1
    while (jacobi32(z, p) != -1) z++;
    uint32_t m = (uint32_t)s;
    uint32_t c = (uint32_t)powmod64(z, q, p);
    uint32_t t = (uint32_t)powmod64(a, q, p);
    uint32_t r = (uint32_t)powmod64(a, (q + 1u) >> 1, p);
    #pragma unroll 1
    while (t != 1u) {
        uint32_t tt = t, i = 0u;
        while (tt != 1u) {
            tt = (uint32_t)(((uint64_t)tt * tt) % p);
            i++;
        }
        uint32_t b = c;
        for (uint32_t j = 0u; j < m - i - 1u; ++j) b = (uint32_t)(((uint64_t)b * b) % p);
        m = i;
        c = (uint32_t)(((uint64_t)b * b) % p);
        t = (uint32_t)(((uint64_t)t * c) % p);
        r = (uint32_t)(((uint64_t)r * b) % p);
    }
    return r;
}

// ----------------------------------------------------------------------------
// Monsky F_2 Rank Engine Helper (SMEM-Backed Pivots)
// ----------------------------------------------------------------------------

__device__ __forceinline__ int f2_insert_smem(uint32_t *sm_basis, int stride, int tid,
                                              uint32_t row) {
    #pragma unroll 1
    while (row != 0u) {
        int b = 31 - __clz(row);
        uint32_t cur = sm_basis[b * stride + tid];
        if (cur == 0u) {
            sm_basis[b * stride + tid] = row;
            return 1;
        }
        row ^= cur;
    }
    return 0;
}

} // namespace congruent
