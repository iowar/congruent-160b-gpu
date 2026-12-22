/*
 * SPDX-License-Identifier: LicenseRef-MITNC-1.0
 * Copyright (c) 2026 iowar (https://github.com/iowar/congruent-160b-gpu)
 *
 * monsky.cuh — Host C++17 API for the 3-Tier Segmented GPU Monsky 2-Selmer
 *              engine (N <= 2e11), CUDA device selection, and host sieve helpers.
 */

#pragma once

#include "congruent/types.h"

#include <cstdint>
#include <vector>

namespace congruent {

// Deterministic 3-tier sieve parameters (valid for all N <= 2e11)
static constexpr int N_T1 = 42;             // odd primes 3..191 (193^5 = 2.677e11 > 2e11)
static constexpr int N_T2 = 725;            // odd primes 193..5849 (5851^3 = 2.003e11 > 2e11)
static constexpr int MAX_T = 11;            // 3*5*...*41 > 4.9e12 >> 2e11
static constexpr uint32_t W_SEG = 1u << 26; // 67,108,864 odd ints = 134.2M ints/seg (256 MB)
static constexpr uint32_t BLK_DIM = 128u;
static constexpr uint32_t TILE_ODD = 1024u; // 8 odd ints/thread, 27.3 KB SMEM -> 3 blocks/SM
static constexpr uint64_t MAX_SCAN_N = 200000000000ULL;

// Host prime sieve & modular arithmetic helpers
std::vector<uint32_t> build_small_primes(uint32_t limit);
uint64_t modinv64(uint64_t p);
uint32_t host_first_odd_hit(uint64_t L_seg, uint32_t p);

// Validates and binds the selected CUDA device, populating info.
bool init_cuda_device(int device_id, GpuDeviceInfo &info);

// Runs the 3-tier segmented GPU Monsky 2-Selmer scan over [1, cfg.N_max].
bool run_monsky_scan(const ScanConfig &cfg, ScanResult &out);

} // namespace congruent
