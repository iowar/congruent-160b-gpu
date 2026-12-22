/*
 * SPDX-License-Identifier: LicenseRef-MITNC-1.0
 * Copyright (c) 2026 iowar (https://github.com/iowar/congruent-160b-gpu)
 *
 * tunnell_engine.cu — Exact 64-bit GPU Tunnell (Cor. 16.7) Evaluator
 *                     (N <= 4.3e12+, strict d_rho_fail == 0 verification).
 */

#include "congruent/tunnell.cuh"
#include "congruent/arith_dev.cuh"
#include "congruent/monsky.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using congruent::brent_rho64;
using congruent::is_prime64;
using congruent::isqrt64;
using congruent::jacobi32;
using congruent::tonelli_shanks32;
using congruent::tunnell_chi;

// ============================================================================
// Device Structs & Constant Table (private to this CUDA TU, no -rdc)
// ============================================================================

struct SievePrimeRoot {
    uint32_t p, r1, r2;
    int32_t  chi;
};

struct SemiprimeTask {
    uint64_t rem;
    int64_t  signed_weight;
};

__constant__ uint32_t c_small_p[15] = {
    3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53
};

static constexpr uint32_t TUNNELL_TILE = 1024u;

// ============================================================================
// Stage 2 CUDA Kernels (100% bit-identical zero-spill device logic)
// ============================================================================

__global__ void tunnell_roots_kernel(
    const uint32_t * __restrict__ d_primes,
    uint32_t n_primes,
    uint64_t M,
    int is_even,
    SievePrimeRoot * __restrict__ d_active,
    uint32_t * __restrict__ d_active_cnt
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_primes) return;
    uint32_t p = d_primes[idx];
    uint32_t rhs = (uint32_t)(M % (uint64_t)p);
    for (int k = 0; k < 3; ++k) rhs = (rhs & 1u) ? ((rhs + p) >> 1) : (rhs >> 1);
    if (rhs == 0u) {
        uint32_t pos = atomicAdd(d_active_cnt, 1u);
        d_active[pos] = { p, 0u, 0xFFFFFFFFu, tunnell_chi(p, is_even) };
        return;
    }
    if (jacobi32(rhs, p) != 1) return;
    uint32_t r = tonelli_shanks32(rhs, p);
    uint32_t pos = atomicAdd(d_active_cnt, 1u);
    d_active[pos] = { p, r, p - r, tunnell_chi(p, is_even) };
}

__global__ void tunnell_sieve_tile_kernel(
    uint64_t M, uint64_t Z_max, int is_even,
    const SievePrimeRoot * __restrict__ d_active, uint32_t n_active,
    SemiprimeTask * __restrict__ d_semi_q, uint32_t * __restrict__ d_semi_cnt, uint32_t max_semi,
    int64_t * __restrict__ d_total_c
) {
    __shared__ uint64_t sm_rem[TUNNELL_TILE];
    __shared__ uint32_t sm_mult[TUNNELL_TILE];

    uint64_t z_base = (uint64_t)blockIdx.x * TUNNELL_TILE;
    if (z_base > Z_max) return;
    uint64_t rem_z = Z_max - z_base + 1ULL;
    uint32_t tile_len = (rem_z < (uint64_t)TUNNELL_TILE) ? (uint32_t)rem_z : TUNNELL_TILE;
    uint32_t tid = threadIdx.x;

    #pragma unroll 1
    for (uint32_t zi = tid; zi < tile_len; zi += blockDim.x) {
        uint64_t z = z_base + zi;
        uint64_t N = M - 8ULL * z * z;
        uint32_t mult = 2u;
        #pragma unroll 1
        for (int k = 0; k < 15; ++k) {
            uint32_t p = c_small_p[k];
            if (N % p == 0ULL) {
                uint32_t e = 0u;
                do { N /= p; e++; } while (N % p == 0ULL);
                if (tunnell_chi(p, is_even) == -1) {
                    if (e & 1u) { mult = 0u; break; }
                } else {
                    mult *= (e + 1u);
                }
            }
        }
        sm_rem[zi]  = N;
        sm_mult[zi] = mult;
    }
    __syncthreads();

    #pragma unroll 1
    for (uint32_t pi = tid; pi < n_active; pi += blockDim.x) {
        SievePrimeRoot sp = d_active[pi];
        uint32_t p = sp.p;
        uint32_t rem_base = (uint32_t)(z_base % (uint64_t)p);
        for (int r_idx = 0; r_idx < 2; ++r_idx) {
            uint32_t root = (r_idx == 0) ? sp.r1 : sp.r2;
            if (root == 0xFFFFFFFFu) break;
            uint32_t start = (root >= rem_base) ? (root - rem_base) : (p - rem_base + root);
            #pragma unroll 1
            for (uint32_t zi = start; zi < tile_len; zi += p) {
                if (sm_mult[zi] == 0u) continue;
                uint64_t cur = sm_rem[zi];
                if (cur % p != 0ULL) continue;
                uint32_t e = 0u;
                uint64_t ppow = 1ULL, tmp = cur;
                do { tmp /= p; ppow *= p; e++; } while (tmp % p == 0ULL);

                if (sp.chi == -1 && (e & 1u)) {
                    atomicExch(&sm_mult[zi], 0u);
                    continue;
                }
                if (sp.chi == 1) {
                    uint32_t old_m = sm_mult[zi];
                    while (old_m != 0u) {
                        uint32_t prev = atomicCAS(&sm_mult[zi], old_m, old_m * (e + 1u));
                        if (prev == old_m) break;
                        old_m = prev;
                    }
                }
                unsigned long long *rem_ptr = (unsigned long long *)&sm_rem[zi];
                unsigned long long old_r = *rem_ptr;
                while (old_r % ppow == 0ULL) {
                    unsigned long long prev = atomicCAS(rem_ptr, old_r, old_r / ppow);
                    if (prev == old_r) break;
                    old_r = prev;
                }
            }
        }
    }
    __syncthreads();

    int64_t loc_sum = 0LL;
    #pragma unroll 1
    for (uint32_t zi = tid; zi < tile_len; zi += blockDim.x) {
        uint32_t mult = sm_mult[zi];
        if (mult == 0u) continue;
        uint64_t rem = sm_rem[zi];
        uint64_t z = z_base + zi;
        int64_t sgn = (z & 1ULL) ? 1LL : -1LL;
        int64_t wz  = (z == 0ULL) ? 1LL : 2LL;
        if (rem == 1ULL) {
            loc_sum += sgn * wz * (int64_t)mult;
        } else if (is_prime64(rem)) {
            if (tunnell_chi(rem, is_even) == 1) loc_sum += sgn * wz * (int64_t)(mult * 2u);
        } else {
            uint64_t sq = isqrt64(rem);
            if (sq * sq == rem) {
                uint32_t fac = (tunnell_chi(sq, is_even) == 1) ? 3u : 1u;
                loc_sum += sgn * wz * (int64_t)(mult * fac);
            } else if (tunnell_chi(rem, is_even) == 1) {
                uint32_t pos = atomicAdd(d_semi_cnt, 1u);
                if (pos < max_semi) d_semi_q[pos] = { rem, sgn * wz * (int64_t)mult };
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc_sum += __shfl_down_sync(0xFFFFFFFFu, loc_sum, off);
    }
    if ((tid & 31u) == 0u && loc_sum != 0LL) {
        atomicAdd((unsigned long long *)d_total_c, (unsigned long long)loc_sum);
    }
}

__global__ void tunnell_semiprime_rho_kernel(
    const SemiprimeTask * __restrict__ d_semi_q, uint32_t n_semi, int is_even,
    int64_t * __restrict__ d_total_c, uint32_t * __restrict__ d_rho_fail
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t contrib = 0LL;
    if (idx < n_semi) {
        uint64_t rem = d_semi_q[idx].rem;
        int64_t sw   = d_semi_q[idx].signed_weight;
        uint64_t q1  = brent_rho64(rem);
        if (q1 <= 1ULL || q1 >= rem || (rem % q1) != 0ULL) {
            atomicAdd(d_rho_fail, 1u);
        } else if (tunnell_chi(q1, is_even) == 1) {
            contrib = sw * 4LL;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        contrib += __shfl_down_sync(0xFFFFFFFFu, contrib, off);
    }
    if ((threadIdx.x & 31u) == 0u && contrib != 0LL) {
        atomicAdd((unsigned long long *)d_total_c, (unsigned long long)contrib);
    }
}

// ============================================================================
// TunnellWorkspace PIMPL & High-Level Host Runners
// ============================================================================

namespace congruent {

struct TunnellWorkspace::Impl {
    uint32_t *d_sieve_p = nullptr;
    uint32_t n_sieve_p = 0u;
    SievePrimeRoot *d_active = nullptr;
    uint32_t *d_active_cnt = nullptr;
    SemiprimeTask *d_semi_q = nullptr;
    uint32_t *d_semi_cnt = nullptr;
    int64_t *d_total_c = nullptr;
    uint32_t *d_rho_fail = nullptr;
    uint32_t max_semi = 2000000u;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    bool initialized = false;
};

TunnellWorkspace::TunnellWorkspace() : impl_(new Impl()) {}

TunnellWorkspace::~TunnellWorkspace() {
    destroy();
    delete impl_;
    impl_ = nullptr;
}

TunnellWorkspace::TunnellWorkspace(TunnellWorkspace &&other) noexcept : impl_(other.impl_) {
    other.impl_ = nullptr;
}

TunnellWorkspace &TunnellWorkspace::operator=(TunnellWorkspace &&other) noexcept {
    if (this != &other) {
        destroy();
        delete impl_;
        impl_ = other.impl_;
        other.impl_ = nullptr;
    }
    return *this;
}

bool TunnellWorkspace::is_initialized() const noexcept {
    return impl_ != nullptr && impl_->initialized;
}

void TunnellWorkspace::init(const std::vector<uint32_t> &sieve_p) {
    if (impl_ == nullptr) impl_ = new Impl();
    if (impl_->initialized) destroy();

    impl_->n_sieve_p = (uint32_t)sieve_p.size();
    CUDA_CHECK(cudaMalloc(&impl_->d_sieve_p, impl_->n_sieve_p * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(impl_->d_sieve_p, sieve_p.data(),
                          impl_->n_sieve_p * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&impl_->d_active, impl_->n_sieve_p * sizeof(SievePrimeRoot)));
    CUDA_CHECK(cudaMalloc(&impl_->d_active_cnt, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_semi_q, (size_t)impl_->max_semi * sizeof(SemiprimeTask)));
    CUDA_CHECK(cudaMalloc(&impl_->d_semi_cnt, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_total_c, sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_rho_fail, sizeof(uint32_t)));
    CUDA_CHECK(cudaEventCreate(&impl_->ev0));
    CUDA_CHECK(cudaEventCreate(&impl_->ev1));
    impl_->initialized = true;
}

int64_t TunnellWorkspace::eval(uint64_t n, double &elapsed_ms, uint32_t &out_n_semi) {
    int is_even = ((n & 1ULL) == 0ULL) ? 1 : 0;
    uint64_t M = is_even ? (n >> 1) : n;
    uint64_t Z_max = (uint64_t)floor(sqrt((double)M / 8.0));
    while (8ULL * (Z_max + 1ULL) * (Z_max + 1ULL) < M) Z_max++;
    while (8ULL * Z_max * Z_max >= M) Z_max--;

    CUDA_CHECK(cudaMemset(impl_->d_active_cnt, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(impl_->d_semi_cnt, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(impl_->d_total_c, 0, sizeof(int64_t)));
    CUDA_CHECK(cudaMemset(impl_->d_rho_fail, 0, sizeof(uint32_t)));

    CUDA_CHECK(cudaEventRecord(impl_->ev0));
    tunnell_roots_kernel<<<(impl_->n_sieve_p + 255u) / 256u, 256u>>>(
        impl_->d_sieve_p, impl_->n_sieve_p, M, is_even, impl_->d_active, impl_->d_active_cnt
    );
    uint32_t n_active = 0u;
    CUDA_CHECK(cudaMemcpy(&n_active, impl_->d_active_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    uint64_t n_tiles = (Z_max + 1ULL + TUNNELL_TILE - 1ULL) / TUNNELL_TILE;
    tunnell_sieve_tile_kernel<<<(uint32_t)n_tiles, 256u>>>(
        M, Z_max, is_even, impl_->d_active, n_active,
        impl_->d_semi_q, impl_->d_semi_cnt, impl_->max_semi, impl_->d_total_c
    );
    uint32_t n_semi = 0u;
    CUDA_CHECK(cudaMemcpy(&n_semi, impl_->d_semi_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    out_n_semi = n_semi;
    if (n_semi > impl_->max_semi) {
        fprintf(stderr, "Semiprime overflow (%u > %u) for n=%llu\n",
                n_semi, impl_->max_semi, (unsigned long long)n);
        exit(1);
    }
    if (n_semi > 0u) {
        tunnell_semiprime_rho_kernel<<<(n_semi + 255u) / 256u, 256u>>>(
            impl_->d_semi_q, n_semi, is_even, impl_->d_total_c, impl_->d_rho_fail
        );
    }
    CUDA_CHECK(cudaEventRecord(impl_->ev1));
    CUDA_CHECK(cudaEventSynchronize(impl_->ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, impl_->ev0, impl_->ev1));
    elapsed_ms = (double)ms;

    uint32_t rho_fail = 0u;
    CUDA_CHECK(cudaMemcpy(&rho_fail, impl_->d_rho_fail, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (rho_fail != 0u) {
        fprintf(stderr, "FATAL: Brent-Rho failed %u times on n=%llu!\n",
                rho_fail, (unsigned long long)n);
        exit(1);
    }
    int64_t c_val = 0LL;
    CUDA_CHECK(cudaMemcpy(&c_val, impl_->d_total_c, sizeof(int64_t), cudaMemcpyDeviceToHost));
    return c_val;
}

void TunnellWorkspace::destroy() {
    if (impl_ == nullptr || !impl_->initialized) return;
    if (impl_->d_sieve_p) cudaFree(impl_->d_sieve_p);
    if (impl_->d_active) cudaFree(impl_->d_active);
    if (impl_->d_active_cnt) cudaFree(impl_->d_active_cnt);
    if (impl_->d_semi_q) cudaFree(impl_->d_semi_q);
    if (impl_->d_semi_cnt) cudaFree(impl_->d_semi_cnt);
    if (impl_->d_total_c) cudaFree(impl_->d_total_c);
    if (impl_->d_rho_fail) cudaFree(impl_->d_rho_fail);
    if (impl_->ev0) cudaEventDestroy(impl_->ev0);
    if (impl_->ev1) cudaEventDestroy(impl_->ev1);
    impl_->d_sieve_p = nullptr;
    impl_->d_active = nullptr;
    impl_->d_active_cnt = nullptr;
    impl_->d_semi_q = nullptr;
    impl_->d_semi_cnt = nullptr;
    impl_->d_total_c = nullptr;
    impl_->d_rho_fail = nullptr;
    impl_->ev0 = nullptr;
    impl_->ev1 = nullptr;
    impl_->initialized = false;
}

static std::vector<uint32_t> build_tunnell_sieve_primes(uint32_t psieve) {
    auto sp_all = build_small_primes(psieve);
    std::vector<uint32_t> sp_filt;
    sp_filt.reserve(sp_all.size());
    for (uint32_t p : sp_all) {
        if (p > 53u) sp_filt.push_back(p);
    }
    return sp_filt;
}

TunnellResult run_tunnell_single(uint64_t n, uint32_t n_odd_primes, uint32_t psieve) {
    TunnellWorkspace tw;
    tw.init(build_tunnell_sieve_primes(psieve));

    TunnellResult res;
    res.n = n;
    res.n_primes = n_odd_primes;
    res.c_val = tw.eval(n, res.gpu_ms, res.n_semiprimes);
    compute_bsd_sha(res.c_val, n_odd_primes, res.sqrt_sha, res.sha_bsd);
    tw.destroy();
    return res;
}

TunnellBatchSummary run_tunnell_batch(const std::vector<TunnellTask> &tasks, uint32_t psieve) {
    TunnellBatchSummary summary;
    summary.results.reserve(tasks.size());

    TunnellWorkspace tw;
    tw.init(build_tunnell_sieve_primes(psieve));

    double t0 = wall_sec();
    for (size_t i = 0; i < tasks.size(); ++i) {
        const auto &job = tasks[i];
        double ms = 0.0;
        uint32_t nsemi = 0u;
        int64_t cv = tw.eval(job.n, ms, nsemi);
        summary.total_gpu_ms += ms;

        uint64_t sqrt_sha = 0ULL, sha_bsd = 0ULL;
        if (cv == 0LL) {
            summary.cnt_c0++;
        } else {
            summary.cnt_cnz++;
            compute_bsd_sha(cv, job.n_primes, sqrt_sha, sha_bsd);
            if (sha_bsd > summary.best_sha) {
                summary.best_sha = sha_bsd;
                summary.best_sha_n = job.n;
                printf("  [NEW GIANT SHA RECORD] n=%llu (s=%u, t=%u, mod8=%llu) | c=%lld | |Sha|_BSD=%llu (%llu^2) | %.2f ms\n",
                       (unsigned long long)job.n, job.s_rank, job.n_primes,
                       (unsigned long long)(job.n & 7ULL),
                       (long long)cv, (unsigned long long)sha_bsd,
                       (unsigned long long)sqrt_sha, ms);
                fflush(stdout);
            }
        }
        summary.results.push_back({
            job.n, job.s_rank, job.n_primes, cv, sqrt_sha, sha_bsd, nsemi, ms
        });

        if ((i + 1) % 1000 == 0 || i + 1 == tasks.size()) {
            printf("  Progress: %zu / %zu (%.1f%%) | wall=%.2fs | c=0: %zu, c!=0: %zu | best |Sha|=%llu (n=%llu)\n",
                   i + 1, tasks.size(), 100.0 * (double)(i + 1) / (double)tasks.size(),
                   wall_sec() - t0, summary.cnt_c0, summary.cnt_cnz,
                   (unsigned long long)summary.best_sha,
                   (unsigned long long)summary.best_sha_n);
            fflush(stdout);
        }
    }

    summary.wall_s = wall_sec() - t0;
    printf("Tunnell Batch Done: %zu curves in %.2fs wall (%.2f ms GPU, %.3f ms/curve) | c=0: %zu | c!=0: %zu | MAX |Sha|=%llu\n",
           summary.results.size(), summary.wall_s, summary.total_gpu_ms,
           summary.total_gpu_ms / (double)std::max<size_t>(1, summary.results.size()),
           summary.cnt_c0, summary.cnt_cnz, (unsigned long long)summary.best_sha);
    fflush(stdout);

    tw.destroy();
    return summary;
}

TunnellStage2Summary run_tunnell_stage2(const std::vector<SelmerCand> &cands_s9,
                                        const std::vector<SelmerCand> &cands_s8,
                                        uint32_t max_s8_tunnell,
                                        uint32_t psieve) {
    TunnellStage2Summary out;
    uint32_t n_s8_tun = std::min<uint32_t>((uint32_t)cands_s8.size(), max_s8_tunnell);
    out.s8_checked = n_s8_tun;

    TunnellWorkspace tw;
    if (!cands_s9.empty() || n_s8_tun > 0u) {
        tw.init(build_tunnell_sieve_primes(psieve));
    }

    printf("\n=== STAGE 2: CHAINED 64-BIT GPU TUNNELL COR 16.7 ===\n");
    out.s9_recs.reserve(cands_s9.size());
    for (const auto &c : cands_s9) {
        double ms = 0.0;
        uint32_t nsemi = 0u;
        int64_t cv = tw.eval(c.n, ms, nsemi);
        out.total_gpu_ms += ms;
        uint64_t sqs = 0ULL, sh = 0ULL;
        compute_bsd_sha(cv, c.n_primes, sqs, sh);
        out.s9_recs.push_back({ c.n, c.s_rank, c.n_primes, cv, sqs, sh, nsemi, ms });
    }
    printf("Evaluated ALL %zu records with s(n) >= 9:\n", out.s9_recs.size());
    for (size_t i = 0; i < std::min<size_t>(out.s9_recs.size(), 50u); ++i) {
        const auto &r = out.s9_recs[i];
        auto fs = factor_u64(r.n);
        printf("  [s=%2u #%2zu] n=%12llu (mod8=%llu) = ",
               r.s_rank, i + 1, (unsigned long long)r.n, (unsigned long long)(r.n & 7ULL));
        for (size_t k = 0; k < fs.size(); ++k) {
            printf("%llu%s", (unsigned long long)fs[k], (k + 1 < fs.size()) ? "*" : "");
        }
        printf(" | c(n)=%8lld | Sha_BSD=%llu | %.2f ms\n",
               (long long)r.c_val, (unsigned long long)r.sha_bsd, r.gpu_ms);
    }

    out.s8_recs.reserve(n_s8_tun);
    for (uint32_t i = 0; i < n_s8_tun; ++i) {
        double ms = 0.0;
        uint32_t nsemi = 0u;
        int64_t cv = tw.eval(cands_s8[i].n, ms, nsemi);
        out.total_gpu_ms += ms;
        uint64_t sqs = 0ULL, sh = 0ULL;
        if (cv == 0LL) {
            out.s8_c0++;
        } else {
            out.s8_cnz++;
            compute_bsd_sha(cv, cands_s8[i].n_primes, sqs, sh);
            if (sh > out.max_sha_s8) out.max_sha_s8 = sh;
        }
        out.s8_recs.push_back({ cands_s8[i].n, 8u, cands_s8[i].n_primes, cv, sqs, sh, nsemi, ms });
    }
    printf("Evaluated first %u / %zu records with s(n) == 8: c==0: %d | c!=0: %d | max |Sha|_BSD=%llu | Tunnell GPU=%.2f ms\n",
           n_s8_tun, cands_s8.size(), out.s8_c0, out.s8_cnz,
           (unsigned long long)out.max_sha_s8, out.total_gpu_ms);
    fflush(stdout);

    tw.destroy();
    return out;
}

} // namespace congruent
