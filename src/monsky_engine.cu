/*
 * SPDX-License-Identifier: LicenseRef-MITNC-1.0
 * Copyright (c) 2026 iowar (https://github.com/iowar/congruent-160b-gpu)
 *
 * monsky_engine.cu — 100%-GPU 3-Tier Segmented 64-bit Monsky 2-Selmer Engine
 *                    (N <= 2e11, zero CPU sieve, 0 B .local spills on sm_86).
 */

#include "congruent/monsky.cuh"
#include "congruent/arith_dev.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using congruent::BLK_DIM;
using congruent::MAX_T;
using congruent::N_T1;
using congruent::N_T2;
using congruent::SelmerCand;
using congruent::TILE_ODD;
using congruent::W_SEG;
using congruent::barrett_mod32;
using congruent::f2_insert_smem;
using congruent::first_odd_hit_idx;
using congruent::gm_divides64;
using congruent::gm_is_divisible64;
using congruent::jacobi32;

// ============================================================================
// Constant-Memory Tier-1 & Tier-2 Tables (private to this CUDA TU, no -rdc)
// ============================================================================

__constant__ uint16_t c_t1_p[N_T1];
__constant__ uint64_t c_t1_inv[N_T1];
__constant__ uint64_t c_t1_lim[N_T1];

__constant__ uint32_t c_t2_p[N_T2];
__constant__ uint32_t c_t2_barrett[N_T2];
__constant__ uint32_t c_t2_k0[N_T2];
__constant__ uint64_t c_t2_inv[N_T2];
__constant__ uint64_t c_t2_lim[N_T2];

// ============================================================================
// Stage 1 CUDA Kernels (100% bit-identical zero-spill device logic)
// ============================================================================

// Tier 3A: 1 warp (32 threads) per medium prime (5851 <= q < 65536)
__global__ void tier3_scatter_warp_kernel(
    const uint32_t * __restrict__ d_primes,
    uint32_t n_primes,
    uint64_t L_seg,
    uint32_t seg_odd_cnt,
    uint32_t * __restrict__ d_med_p
) {
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane    = threadIdx.x & 31u;
    if (warp_id >= n_primes) return;

    uint32_t q = d_primes[warp_id];
    uint32_t k0 = first_odd_hit_idx(L_seg, q);
    uint32_t step = 32u * q;
    uint32_t k = k0 + lane * q;
    #pragma unroll 1
    while (k < seg_odd_cnt) {
        atomicMax(&d_med_p[k], q); // compiles to fire-and-forget red.global.max.u32 on sm_86
        k += step;
    }
}

// Tier 3B: 4 threads per larger prime (q >= 65536)
__global__ void tier3_scatter_quad_kernel(
    const uint32_t * __restrict__ d_primes,
    uint32_t n_primes,
    uint64_t L_seg,
    uint32_t seg_odd_cnt,
    uint32_t * __restrict__ d_med_p
) {
    uint32_t gid  = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t pid  = gid >> 2;
    uint32_t lane = gid & 3u;
    if (pid >= n_primes) return;

    uint32_t q = d_primes[pid];
    uint32_t k0 = first_odd_hit_idx(L_seg, q);
    uint32_t step = 4u * q;
    uint32_t k = k0 + lane * q;
    #pragma unroll 1
    while (k < seg_odd_cnt) {
        atomicMax(&d_med_p[k], q);
        k += step;
    }
}

__global__ void __launch_bounds__(128, 3) monsky_seg64_kernel(
    const uint32_t * __restrict__ d_med_p,
    uint64_t L_seg,
    uint32_t seg_odd_cnt,
    uint64_t N_max,
    uint64_t dump_lo,           // if dump_lo <= n <= dump_hi, record into d_dump
    uint64_t dump_hi,
    uint64_t * __restrict__ d_hist,
    uint64_t * __restrict__ d_sqfree_cnt,
    SelmerCand * __restrict__ d_cands_s9,
    uint32_t * __restrict__ d_cnt_s9,
    uint32_t max_cands_s9,
    SelmerCand * __restrict__ d_cands_s8,
    uint32_t * __restrict__ d_cnt_s8,
    uint32_t max_cands_s8,
    SelmerCand * __restrict__ d_dump,
    uint32_t * __restrict__ d_cnt_dump,
    uint32_t max_dump
) {
    __shared__ unsigned long long sm_pf64[TILE_ODD];        // 8,192 B
    __shared__ uint32_t sm_p[MAX_T * BLK_DIM];              // 5,632 B
    __shared__ uint16_t sm_a[MAX_T * BLK_DIM];              // 2,816 B
    __shared__ uint32_t sm_basis[(2 * MAX_T) * BLK_DIM];    // 11,264 B
    __shared__ uint32_t sm_hist[16];                        // 64 B
    __shared__ uint32_t sm_sqcnt;                           // 4 B

    uint32_t tid = threadIdx.x;
    uint32_t base_k = blockIdx.x * TILE_ODD;
    if (base_k >= seg_odd_cnt) return;
    uint32_t tile_len = min(TILE_ODD, seg_odd_cnt - base_k);

    if (tid < 16u) sm_hist[tid] = 0u;
    if (tid == 0u) sm_sqcnt = 0u;

    #pragma unroll
    for (uint32_t k = tid; k < TILE_ODD; k += BLK_DIM) {
        sm_pf64[k] = 0ULL;
    }
    __syncthreads();

    // Tier-2 SMEM Sieve (725 odd primes 193..5849)
    #pragma unroll 1
    for (uint32_t pi = tid; pi < (uint32_t)N_T2; pi += BLK_DIM) {
        uint32_t p = c_t2_p[pi];
        uint32_t rem_base = barrett_mod32(base_k, p, c_t2_barrett[pi]);
        uint32_t k0 = c_t2_k0[pi];
        uint32_t k = (k0 >= rem_base) ? (k0 - rem_base) : (p - rem_base + k0);
        unsigned long long code = (unsigned long long)(pi + 1u);
        #pragma unroll 1
        while (k < tile_len) {
            unsigned long long *ptr = &sm_pf64[k];
            unsigned long long old = *ptr;
            #pragma unroll 1
            while (true) {
                unsigned long long nxt = (old << 16) | code;
                unsigned long long prev = atomicCAS(ptr, old, nxt);
                if (prev == old) break;
                old = prev;
            }
            k += p;
        }
    }
    __syncthreads();

    // Process 8 odd integers per thread (and their even partners 2*m <= N_max)
    uint32_t loc_sq = 0u;
    #pragma unroll 1
    for (uint32_t lk = tid; lk < tile_len; lk += BLK_DIM) {
        uint32_t gk = base_k + lk;
        uint64_t m = L_seg + 2ULL * (uint64_t)gk;
        if (m > N_max) break;

        uint64_t rem = m;
        bool sqfree = true;
        int t = 0;

        // Tier 1: Exact Granlund-Montgomery divisibility for 3..191
        #pragma unroll 1
        for (int i = 0; i < N_T1; ++i) {
            uint64_t inv = c_t1_inv[i];
            uint64_t q = 0ULL;
            if (gm_divides64(rem, inv, c_t1_lim[i], q)) {
                if (gm_is_divisible64(q, inv, c_t1_lim[i])) {
                    sqfree = false;
                    break;
                }
                sm_p[t * BLK_DIM + tid] = (uint32_t)c_t1_p[i];
                t++;
                rem = q;
                if (rem == 1ULL) break;
            }
        }
        if (!sqfree) continue;

        // Tier 2: Unpack primes 193..5849 from sm_pf64[lk]
        unsigned long long packed = sm_pf64[lk];
        #pragma unroll 1
        while (packed != 0ULL) {
            uint32_t idx = (uint32_t)(packed & 0xFFFFULL) - 1u;
            packed >>= 16;
            uint64_t inv = c_t2_inv[idx];
            uint64_t q = rem * inv;
            if (gm_is_divisible64(q, inv, c_t2_lim[idx])) {
                sqfree = false;
                break;
            }
            sm_p[t * BLK_DIM + tid] = c_t2_p[idx];
            t++;
            rem = q;
        }
        if (!sqfree) continue;

        // Tier 3: Combine with d_med_p[gk] (guaranteed Omega(rem) <= 2 for N <= 2e11)
        uint64_t p_last = 0ULL;
        if (rem == 1ULL) {
            if (t > 0) p_last = (uint64_t)sm_p[(t - 1) * BLK_DIM + tid];
        } else {
            uint32_t q = d_med_p[gk];
            if (q == 0u) {
                p_last = rem;
                t++;
            } else {
                uint64_t q2 = rem / (uint64_t)q;
                if (q2 == 1ULL) {
                    p_last = (uint64_t)q;
                    t++;
                } else if (q2 == (uint64_t)q) {
                    sqfree = false;
                } else {
                    sm_p[t * BLK_DIM + tid] = q;
                    t++;
                    p_last = q2;
                    t++;
                }
            }
        }
        if (!sqfree) continue;

        bool do_even = (2ULL * m <= N_max);
        uint32_t s_odd = 0u, s_even = 0u;

        if (t == 0) {
            s_odd = 0u;
            s_even = 0u;
        } else if (t == 1) {
            uint32_t r8 = (uint32_t)(p_last & 7ULL);
            s_odd  = (r8 == 1u) ? 2u : ((r8 == 3u) ? 0u : 1u);
            s_even = (r8 == 1u) ? 2u : ((r8 == 5u) ? 0u : 1u);
        } else {
            uint32_t d2_mask = 0u, dm2_mask = 0u, m3_mask = 0u;
            #pragma unroll 1
            for (int i = 0; i < t; ++i) {
                uint32_t r8 = (i < t - 1) ? (sm_p[i * BLK_DIM + tid] & 7u) : (uint32_t)(p_last & 7ULL);
                if (r8 == 3u || r8 == 5u) d2_mask  |= (1u << i);
                if (r8 == 5u || r8 == 7u) dm2_mask |= (1u << i);
                if (r8 == 3u || r8 == 7u) m3_mask  |= (1u << i);
                sm_a[i * BLK_DIM + tid] = 0u;
            }

            // Compute upper triangle of Legendre matrix A via Quadratic Reciprocity
            #pragma unroll 1
            for (int i = 0; i < t - 1; ++i) {
                uint32_t pi = sm_p[i * BLK_DIM + tid];
                uint32_t pi3 = (m3_mask >> i) & 1u;
                uint32_t ai = (uint32_t)sm_a[i * BLK_DIM + tid];
                #pragma unroll 1
                for (int j = i + 1; j < t; ++j) {
                    uint32_t pj_mod_pi = (j < t - 1) ? sm_p[j * BLK_DIM + tid]
                                                     : (uint32_t)(p_last % (uint64_t)pi);
                    uint32_t v = (jacobi32(pj_mod_pi, pi) == -1) ? 1u : 0u;
                    ai |= (v << j);
                    uint32_t pj3 = (m3_mask >> j) & 1u;
                    if (v ^ (pi3 & pj3)) {
                        sm_a[j * BLK_DIM + tid] |= (uint16_t)(1u << i);
                    }
                }
                sm_a[i * BLK_DIM + tid] = (uint16_t)ai;
            }

            // Odd m Monsky F_2 rank
            int dim = 2 * t;
            #pragma unroll 1
            for (int b = 0; b < dim; ++b) sm_basis[b * BLK_DIM + tid] = 0u;
            int rank_odd = 0;
            #pragma unroll 1
            for (int i = 0; i < t; ++i) {
                uint32_t a_off = (uint32_t)sm_a[i * BLK_DIM + tid];
                uint32_t diag = __popc(a_off) & 1u;
                uint32_t a_row = a_off | (diag << i);
                sm_a[i * BLK_DIM + tid] = (uint16_t)a_row;
                uint32_t d2_i  = (d2_mask  >> i) & 1u;
                uint32_t dm2_i = (dm2_mask >> i) & 1u;
                uint32_t row_top = (a_row ^ (d2_i << i)) | ((d2_i << i) << t);
                uint32_t row_bot = (d2_i << i) | ((a_row ^ (dm2_i << i)) << t);
                rank_odd += f2_insert_smem(sm_basis, (int)BLK_DIM, (int)tid, row_top);
                rank_odd += f2_insert_smem(sm_basis, (int)BLK_DIM, (int)tid, row_bot);
            }
            s_odd = (uint32_t)(dim - rank_odd);

            // Even 2*m Monsky F_2 rank (reusing sm_a with ZERO extra Jacobi calls)
            if (do_even) {
                #pragma unroll 1
                for (int b = 0; b < dim; ++b) sm_basis[b * BLK_DIM + tid] = 0u;
                int rank_even = 0;
                #pragma unroll 1
                for (int i = 0; i < t; ++i) {
                    uint32_t a_row = (uint32_t)sm_a[i * BLK_DIM + tid];
                    uint32_t d2_i  = (d2_mask >> i) & 1u;
                    uint32_t dm1_i = (m3_mask >> i) & 1u;
                    uint32_t at_row = dm1_i ? (a_row ^ (m3_mask & ~(1u << i))) : a_row;
                    uint32_t row_top = (d2_i << i) | ((a_row ^ (d2_i << i)) << t);
                    uint32_t row_bot = (at_row ^ (d2_i << i)) | ((dm1_i << i) << t);
                    rank_even += f2_insert_smem(sm_basis, (int)BLK_DIM, (int)tid, row_top);
                    rank_even += f2_insert_smem(sm_basis, (int)BLK_DIM, (int)tid, row_bot);
                }
                s_even = (uint32_t)(dim - rank_even);
            }
        }

        // Record odd m
        loc_sq++;
        if (s_odd < 16u) atomicAdd(&sm_hist[s_odd], 1u);
        if (s_odd >= 9u) {
            uint32_t pos = atomicAdd(d_cnt_s9, 1u);
            if (pos < max_cands_s9) d_cands_s9[pos] = { m, s_odd, (uint32_t)t };
        } else if (s_odd == 8u) {
            uint32_t pos = atomicAdd(d_cnt_s8, 1u);
            if (pos < max_cands_s8) d_cands_s8[pos] = { m, s_odd, (uint32_t)t };
        }
        if (d_dump != nullptr && m >= dump_lo && m <= dump_hi) {
            uint32_t pos = atomicAdd(d_cnt_dump, 1u);
            if (pos < max_dump) d_dump[pos] = { m, s_odd, (uint32_t)t };
        }

        // Record even 2*m
        if (do_even) {
            uint64_t n2 = 2ULL * m;
            loc_sq++;
            if (s_even < 16u) atomicAdd(&sm_hist[s_even], 1u);
            if (s_even >= 9u) {
                uint32_t pos = atomicAdd(d_cnt_s9, 1u);
                if (pos < max_cands_s9) d_cands_s9[pos] = { n2, s_even, (uint32_t)t };
            } else if (s_even == 8u) {
                uint32_t pos = atomicAdd(d_cnt_s8, 1u);
                if (pos < max_cands_s8) d_cands_s8[pos] = { n2, s_even, (uint32_t)t };
            }
            if (d_dump != nullptr && n2 >= dump_lo && n2 <= dump_hi) {
                uint32_t pos = atomicAdd(d_cnt_dump, 1u);
                if (pos < max_dump) d_dump[pos] = { n2, s_even, (uint32_t)t };
            }
        }
    }

    if (loc_sq > 0u) atomicAdd(&sm_sqcnt, loc_sq);
    __syncthreads();
    if (tid == 0u && sm_sqcnt > 0u) {
        atomicAdd((unsigned long long *)d_sqfree_cnt, (unsigned long long)sm_sqcnt);
    }
    if (tid < 16u && sm_hist[tid] > 0u) {
        atomicAdd((unsigned long long *)&d_hist[tid], (unsigned long long)sm_hist[tid]);
    }
}

// ============================================================================
// Host Sieve Helpers, CUDA Device Setup & Segmented Scan Driver
// ============================================================================

namespace congruent {

std::vector<uint32_t> build_small_primes(uint32_t limit) {
    std::vector<uint8_t> comp(limit + 1u, 0u);
    std::vector<uint32_t> ps;
    for (uint32_t i = 2u; i <= limit; ++i) {
        if (!comp[i]) {
            ps.push_back(i);
            if ((uint64_t)i * i <= (uint64_t)limit) {
                for (uint32_t j = i * i; j <= limit; j += i) comp[j] = 1u;
            }
        }
    }
    return ps;
}

uint64_t modinv64(uint64_t p) {
    uint64_t inv = 1ULL;
    for (int i = 0; i < 6; ++i) inv *= (2ULL - p * inv);
    return inv;
}

uint32_t host_first_odd_hit(uint64_t L_seg, uint32_t p) {
    uint32_t r = (uint32_t)(L_seg % (uint64_t)p);
    if (r == 0u) return 0u;
    uint32_t d = p - r;
    return (d & 1u) ? ((d + p) >> 1) : (d >> 1);
}

bool init_cuda_device(int device_id, GpuDeviceInfo &info) {
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0 || device_id < 0 || device_id >= dev_count) {
        fprintf(stderr, "ERROR: Invalid CUDA device %d (available devices: %d)\n",
                device_id, dev_count);
        return false;
    }
    CUDA_CHECK(cudaSetDevice(device_id));

    cudaDeviceProp prop = {};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    info.device_id = device_id;
    info.major = prop.major;
    info.minor = prop.minor;
    info.sm_count = prop.multiProcessorCount;
    info.name = prop.name;
    return true;
}

bool run_monsky_scan(const ScanConfig &cfg, ScanResult &out) {
    out = ScanResult{};
    out.N_max = cfg.N_max;

    // Build all primes up to sqrt(N_max) + 100
    uint32_t sq_lim = (uint32_t)floor(sqrt((double)cfg.N_max)) + 100u;
    if (sq_lim < 6000u) sq_lim = 6000u;
    auto all_primes = build_small_primes(sq_lim);

    std::vector<uint16_t> h_t1_p;
    std::vector<uint64_t> h_t1_inv, h_t1_lim;
    std::vector<uint32_t> h_t2_p, h_t2_barrett;
    std::vector<uint64_t> h_t2_inv, h_t2_lim;
    std::vector<uint32_t> h_t3_warp, h_t3_quad;

    for (uint32_t p : all_primes) {
        if (p == 2u) continue;
        if (p <= 191u) {
            h_t1_p.push_back((uint16_t)p);
            h_t1_inv.push_back(modinv64(p));
            h_t1_lim.push_back((~0ULL) / (uint64_t)p);
        } else if (p <= 5849u) {
            h_t2_p.push_back(p);
            h_t2_barrett.push_back((uint32_t)((1ULL << 32) / (uint64_t)p));
            h_t2_inv.push_back(modinv64(p));
            h_t2_lim.push_back((~0ULL) / (uint64_t)p);
        } else {
            if (p < 65536u) h_t3_warp.push_back(p);
            else h_t3_quad.push_back(p);
        }
    }
    if ((int)h_t1_p.size() != N_T1 || (int)h_t2_p.size() != N_T2) {
        fprintf(stderr, "Prime table mismatch: T1=%zu (exp %d), T2=%zu (exp %d)\n",
                h_t1_p.size(), N_T1, h_t2_p.size(), N_T2);
        return false;
    }
    printf("Primes: T1=%zu (3..%u) | T2=%zu (%u..%u) | T3_warp=%zu | T3_quad=%zu (max_q=%u)\n",
           h_t1_p.size(), (unsigned int)h_t1_p.back(),
           h_t2_p.size(), h_t2_p.front(), h_t2_p.back(),
           h_t3_warp.size(), h_t3_quad.size(), all_primes.back());
    fflush(stdout);

    CUDA_CHECK(cudaMemcpyToSymbol(c_t1_p, h_t1_p.data(), N_T1 * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_t1_inv, h_t1_inv.data(), N_T1 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_t1_lim, h_t1_lim.data(), N_T1 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_t2_p, h_t2_p.data(), N_T2 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_t2_barrett, h_t2_barrett.data(), N_T2 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_t2_inv, h_t2_inv.data(), N_T2 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_t2_lim, h_t2_lim.data(), N_T2 * sizeof(uint64_t)));

    // Prefer max shared memory carveout (100 KB on sm_86 -> 3 blocks/SM)
    CUDA_CHECK(cudaFuncSetAttribute(monsky_seg64_kernel,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, 100));

    uint32_t *d_t3_warp = nullptr, *d_t3_quad = nullptr, *d_med_p = nullptr;
    if (!h_t3_warp.empty()) {
        CUDA_CHECK(cudaMalloc(&d_t3_warp, h_t3_warp.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_t3_warp, h_t3_warp.data(),
                              h_t3_warp.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    if (!h_t3_quad.empty()) {
        CUDA_CHECK(cudaMalloc(&d_t3_quad, h_t3_quad.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_t3_quad, h_t3_quad.data(),
                              h_t3_quad.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&d_med_p, (size_t)W_SEG * sizeof(uint32_t)));

    uint64_t *d_hist = nullptr, *d_sqcnt = nullptr;
    SelmerCand *d_cands_s9 = nullptr, *d_cands_s8 = nullptr, *d_dump = nullptr;
    uint32_t *d_cnt_s9 = nullptr, *d_cnt_s8 = nullptr, *d_cnt_dump = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hist, 16 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_sqcnt, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_cands_s9, (size_t)cfg.max_cands_s9 * sizeof(SelmerCand)));
    CUDA_CHECK(cudaMalloc(&d_cands_s8, (size_t)cfg.max_cands_s8 * sizeof(SelmerCand)));
    CUDA_CHECK(cudaMalloc(&d_cnt_s9, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt_s8, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_hist, 0, 16 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(d_sqcnt, 0, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(d_cnt_s9, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_cnt_s8, 0, sizeof(uint32_t)));

    const bool do_dump = (cfg.dump_lo > 0ULL && cfg.dump_hi >= cfg.dump_lo);
    if (do_dump) {
        CUDA_CHECK(cudaMalloc(&d_dump, (size_t)cfg.max_dump * sizeof(SelmerCand)));
        CUDA_CHECK(cudaMalloc(&d_cnt_dump, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_cnt_dump, 0, sizeof(uint32_t)));
    }

    uint64_t total_odd = (cfg.N_max + 1ULL) / 2ULL;
    uint64_t n_segs = (total_odd + W_SEG - 1ULL) / W_SEG;
    uint32_t h_t2_k0[N_T2];

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    double t_wall0 = wall_sec();
    CUDA_CHECK(cudaEventRecord(ev_start));

    for (uint64_t seg = 0ULL; seg < n_segs; ++seg) {
        uint64_t L_seg = 1ULL + 2ULL * seg * (uint64_t)W_SEG;
        uint64_t rem_odd = total_odd - seg * (uint64_t)W_SEG;
        uint32_t seg_odd_cnt = (rem_odd < (uint64_t)W_SEG) ? (uint32_t)rem_odd : W_SEG;
        uint64_t seg_max_m = L_seg + 2ULL * (uint64_t)(seg_odd_cnt - 1u);
        uint32_t seg_sq = (uint32_t)floor(sqrt((double)seg_max_m)) + 1u;

        // 1. Update Tier-2 segment offsets
        for (int i = 0; i < N_T2; ++i) {
            h_t2_k0[i] = host_first_odd_hit(L_seg, h_t2_p[i]);
        }
        CUDA_CHECK(cudaMemcpyToSymbol(c_t2_k0, h_t2_k0, N_T2 * sizeof(uint32_t)));

        // 2. Clear d_med_p for this segment
        CUDA_CHECK(cudaMemset(d_med_p, 0, (size_t)seg_odd_cnt * sizeof(uint32_t)));

        // 3. Tier-3 Scatter (only primes <= sqrt(seg_max_m))
        if (!h_t3_warp.empty() && seg_sq >= h_t3_warp.front()) {
            uint32_t n_w = (uint32_t)(std::upper_bound(h_t3_warp.begin(), h_t3_warp.end(), seg_sq) -
                                      h_t3_warp.begin());
            if (n_w > 0u) {
                uint32_t threads_tot = n_w * 32u;
                tier3_scatter_warp_kernel<<<(threads_tot + 255u) / 256u, 256u>>>(
                    d_t3_warp, n_w, L_seg, seg_odd_cnt, d_med_p
                );
            }
        }
        if (!h_t3_quad.empty() && seg_sq >= h_t3_quad.front()) {
            uint32_t n_q = (uint32_t)(std::upper_bound(h_t3_quad.begin(), h_t3_quad.end(), seg_sq) -
                                      h_t3_quad.begin());
            if (n_q > 0u) {
                uint32_t threads_tot = n_q * 4u;
                tier3_scatter_quad_kernel<<<(threads_tot + 255u) / 256u, 256u>>>(
                    d_t3_quad, n_q, L_seg, seg_odd_cnt, d_med_p
                );
            }
        }

        // 4. Fused Tier-1 + Tier-2 + Monsky F_2 Kernel
        uint32_t n_tiles = (seg_odd_cnt + TILE_ODD - 1u) / TILE_ODD;
        monsky_seg64_kernel<<<n_tiles, BLK_DIM>>>(
            d_med_p, L_seg, seg_odd_cnt, cfg.N_max,
            cfg.dump_lo, cfg.dump_hi,
            d_hist, d_sqcnt,
            d_cands_s9, d_cnt_s9, cfg.max_cands_s9,
            d_cands_s8, d_cnt_s8, cfg.max_cands_s8,
            d_dump, d_cnt_dump, cfg.max_dump
        );

        if (n_segs >= 40ULL && ((seg + 1ULL) % 50ULL == 0ULL || seg + 1ULL == n_segs)) {
            CUDA_CHECK(cudaDeviceSynchronize());
            uint32_t c8 = 0u, c9 = 0u;
            CUDA_CHECK(cudaMemcpy(&c8, d_cnt_s8, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&c9, d_cnt_s9, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            double el = std::max(wall_sec() - t_wall0, 1e-9);
            double pct = 100.0 * (double)(seg + 1ULL) / (double)n_segs;
            double done_ints = std::min<double>((double)cfg.N_max, (double)seg_max_m);
            printf("  Seg %4llu/%4llu (%5.1f%% | m<=%12llu) | wall=%6.2fs | rate=%.2f G ints/s | s8=%u, s>=9=%u\n",
                   (unsigned long long)(seg + 1ULL), (unsigned long long)n_segs, pct,
                   (unsigned long long)seg_max_m, el, done_ints / (el * 1e9), c8, c9);
            fflush(stdout);
        }
    }

    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float gpu_ms_f = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms_f, ev_start, ev_stop));
    out.gpu_ms = (double)gpu_ms_f;
    out.wall_s = std::max(wall_sec() - t_wall0, 1e-9);
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    CUDA_CHECK(cudaMemcpy(out.hist.data(), d_hist, 16 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&out.sqfree_count, d_sqcnt, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&out.total_s9_captured, d_cnt_s9, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&out.total_s8_captured, d_cnt_s8, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    printf("\n=== STAGE 1 COMPLETE: MONSKY F_2 2-SELMER SCAN [1, %llu] ===\n",
           (unsigned long long)cfg.N_max);
    printf("Squarefree curves: %llu | Wall: %.3f s | GPU: %.2f ms (%.3f G ints/s, %.3f G sqfree-curves/s)\n",
           (unsigned long long)out.sqfree_count, out.wall_s, out.gpu_ms,
           (double)cfg.N_max / (out.wall_s * 1e9),
           (double)out.sqfree_count / (out.wall_s * 1e9));
    for (int s = 0; s < 16; ++s) {
        if (out.hist[s] > 0ULL) {
            printf("  s = %2d (dim_2 Sel_2 = %2d): %14llu (%.9f%%)\n",
                   s, s + 2, (unsigned long long)out.hist[s],
                   100.0 * (double)out.hist[s] / (double)out.sqfree_count);
        }
    }
    printf("Captured s >= 9: %u (cap %u) | Captured s == 8: %u (cap %u)\n",
           out.total_s9_captured, cfg.max_cands_s9,
           out.total_s8_captured, cfg.max_cands_s8);
    fflush(stdout);

    if (out.total_s9_captured > cfg.max_cands_s9) {
        fprintf(stderr, "WARNING: s>=9 buffer overflowed (%u > %u)!\n",
                out.total_s9_captured, cfg.max_cands_s9);
    }
    if (out.total_s8_captured > cfg.max_cands_s8) {
        fprintf(stderr, "WARNING: s==8 buffer overflowed (%u > %u)!\n",
                out.total_s8_captured, cfg.max_cands_s8);
    }

    uint32_t n_s9 = std::min(out.total_s9_captured, cfg.max_cands_s9);
    out.cands_s9.resize(n_s9);
    if (n_s9 > 0u) {
        CUDA_CHECK(cudaMemcpy(out.cands_s9.data(), d_cands_s9,
                              (size_t)n_s9 * sizeof(SelmerCand), cudaMemcpyDeviceToHost));
    }
    std::sort(out.cands_s9.begin(), out.cands_s9.end(),
              [](const SelmerCand &a, const SelmerCand &b) {
                  if (a.s_rank != b.s_rank) return a.s_rank > b.s_rank;
                  return a.n < b.n;
              });

    uint32_t n_s8 = std::min(out.total_s8_captured, cfg.max_cands_s8);
    out.cands_s8.resize(n_s8);
    if (n_s8 > 0u) {
        CUDA_CHECK(cudaMemcpy(out.cands_s8.data(), d_cands_s8,
                              (size_t)n_s8 * sizeof(SelmerCand), cudaMemcpyDeviceToHost));
    }
    std::sort(out.cands_s8.begin(), out.cands_s8.end(),
              [](const SelmerCand &a, const SelmerCand &b) { return a.n < b.n; });

    if (d_dump != nullptr) {
        uint32_t h_cd = 0u;
        CUDA_CHECK(cudaMemcpy(&h_cd, d_cnt_dump, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        uint32_t nd = std::min(h_cd, cfg.max_dump);
        out.dumps.resize(nd);
        if (nd > 0u) {
            CUDA_CHECK(cudaMemcpy(out.dumps.data(), d_dump,
                                  (size_t)nd * sizeof(SelmerCand), cudaMemcpyDeviceToHost));
        }
        std::sort(out.dumps.begin(), out.dumps.end(),
                  [](const SelmerCand &a, const SelmerCand &b) { return a.n < b.n; });
        cudaFree(d_dump);
        cudaFree(d_cnt_dump);
    }

    // Free Stage 1 buffers before returning
    cudaFree(d_med_p);
    if (d_t3_warp) cudaFree(d_t3_warp);
    if (d_t3_quad) cudaFree(d_t3_quad);
    cudaFree(d_hist);
    cudaFree(d_sqcnt);
    cudaFree(d_cands_s9);
    cudaFree(d_cands_s8);
    cudaFree(d_cnt_s9);
    cudaFree(d_cnt_s8);

    return true;
}

} // namespace congruent
