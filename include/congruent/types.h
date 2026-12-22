/*
 * SPDX-License-Identifier: LicenseRef-MITNC-1.0
 * Copyright (c) 2026 iowar (https://github.com/iowar/congruent-160b-gpu)
 *
 * types.h — Core data structures, timing utilities, CUDA check guard,
 *           and host CLI/I/O interfaces for congruent-160b-gpu.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t _err = (call);                                                           \
        if (_err != cudaSuccess) {                                                           \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                 \
                    cudaGetErrorString(_err));                                               \
            exit(1);                                                                         \
        }                                                                                    \
    } while (0)
#endif

namespace congruent {

enum class RunMode {
    Help,
    ExhaustiveScan,
    BatchTunnell,
    SingleTunnell,
};

struct SelmerCand {
    uint64_t n;
    uint32_t s_rank;
    uint32_t n_primes;
};

static_assert(sizeof(SelmerCand) == 16, "SelmerCand must remain a compact 16-byte POD struct");

struct GpuDeviceInfo {
    int device_id = 0;
    int major = 0;
    int minor = 0;
    int sm_count = 0;
    std::string name;
};

struct ScanConfig {
    uint64_t N_max = 1000000000ULL;
    uint64_t dump_lo = 0ULL;
    uint64_t dump_hi = 0ULL;
    uint32_t max_cands_s9 = 1048576u;
    uint32_t max_cands_s8 = 2097152u;
    uint32_t max_dump = 65536u;
};

struct ScanResult {
    uint64_t N_max = 0ULL;
    uint64_t sqfree_count = 0ULL;
    std::array<uint64_t, 16> hist{};
    uint32_t total_s9_captured = 0u;
    uint32_t total_s8_captured = 0u;
    double wall_s = 0.0;
    double gpu_ms = 0.0;
    std::vector<SelmerCand> cands_s9;
    std::vector<SelmerCand> cands_s8;
    std::vector<SelmerCand> dumps;
};

struct TunnellTask {
    uint64_t n = 0ULL;
    uint32_t s_rank = 0u;
    uint32_t n_primes = 0u; // omega_odd(n)
};

struct TunnellResult {
    uint64_t n = 0ULL;
    uint32_t s_rank = 0u;
    uint32_t n_primes = 0u; // omega_odd(n)
    int64_t c_val = 0LL;
    uint64_t sqrt_sha = 0ULL;
    uint64_t sha_bsd = 0ULL;
    uint32_t n_semiprimes = 0u;
    double gpu_ms = 0.0;
};

struct TunnellBatchSummary {
    std::vector<TunnellResult> results;
    size_t cnt_c0 = 0;
    size_t cnt_cnz = 0;
    uint64_t best_sha = 0ULL;
    uint64_t best_sha_n = 0ULL;
    double wall_s = 0.0;
    double total_gpu_ms = 0.0;
};

struct TunnellStage2Summary {
    std::vector<TunnellResult> s9_recs;
    std::vector<TunnellResult> s8_recs;
    uint32_t s8_checked = 0u;
    int s8_c0 = 0;
    int s8_cnz = 0;
    uint64_t max_sha_s8 = 0ULL;
    double total_gpu_ms = 0.0;
};

struct CliConfig {
    RunMode mode = RunMode::ExhaustiveScan;
    uint64_t N_max = 1000000000ULL;
    uint64_t dump_lo = 0ULL;
    uint64_t dump_hi = 0ULL;
    uint32_t max_s8_tunnell = 500u;
    std::string json_out = "scan_results.json";
    std::string s8_file_out;
    std::string tunnell_in_file;
    std::string tunnell_json_out = "tunnell_results.json";
    uint32_t tunnell_psieve = 24000u; // 24000^3 = 1.38e13 >> 2e11
    uint64_t tunnell_single_n = 0ULL;
    int device_id = 0;
};

inline double wall_sec() {
    struct timespec ts = {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

// ----------------------------------------------------------------------------
// CLI, Host Math & I/O Helpers (implemented in src/cli_io.cpp)
// ----------------------------------------------------------------------------

void print_usage(const char *prog);
bool parse_cli(int argc, char **argv, CliConfig &cfg);

std::vector<uint64_t> factor_u64(uint64_t n);
bool is_squarefree_u64(uint64_t n, std::vector<uint64_t> &factors_out);
uint32_t odd_prime_count(uint64_t n, const std::vector<uint64_t> &factors);
void compute_bsd_sha(int64_t c_val, uint32_t n_odd_primes,
                     uint64_t &sqrt_sha_out, uint64_t &sha_bsd_out);

bool read_tunnell_file(const std::string &path, std::vector<TunnellTask> &tasks_out);
bool write_s8_file(const std::string &path,
                   const std::vector<SelmerCand> &cands_s9,
                   const std::vector<SelmerCand> &cands_s8);
bool write_tunnell_json(const std::string &path, const TunnellBatchSummary &summary);
bool write_scan_json(const std::string &path,
                     const ScanResult &scan,
                     const TunnellStage2Summary &stage2);

} // namespace congruent
