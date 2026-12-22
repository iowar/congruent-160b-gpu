/*
 * SPDX-License-Identifier: LicenseRef-MITNC-1.0
 * Copyright (c) 2026 iowar (https://github.com/iowar/congruent-160b-gpu)
 *
 * tunnell.cuh — Host C++17 API for the exact 64-bit GPU Tunnell (Cor. 16.7)
 *               evaluator (single, batch, and chained Stage-2 scan modes).
 */

#pragma once

#include "congruent/types.h"

#include <cstdint>
#include <vector>

namespace congruent {

// Reusable GPU workspace for exact 64-bit Tunnell evaluations (PIMPL hides CUDA types).
class TunnellWorkspace {
public:
    TunnellWorkspace();
    ~TunnellWorkspace();

    TunnellWorkspace(const TunnellWorkspace &) = delete;
    TunnellWorkspace &operator=(const TunnellWorkspace &) = delete;
    TunnellWorkspace(TunnellWorkspace &&other) noexcept;
    TunnellWorkspace &operator=(TunnellWorkspace &&other) noexcept;

    void init(const std::vector<uint32_t> &sieve_p);
    int64_t eval(uint64_t n, double &elapsed_ms, uint32_t &out_n_semi);
    void destroy();
    bool is_initialized() const noexcept;

private:
    struct Impl;
    Impl *impl_ = nullptr;
};

// Single-curve exact 64-bit GPU Tunnell evaluation.
TunnellResult run_tunnell_single(uint64_t n, uint32_t n_odd_primes, uint32_t psieve);

// Batch exact 64-bit GPU Tunnell evaluation over a list of tasks.
TunnellBatchSummary run_tunnell_batch(const std::vector<TunnellTask> &tasks, uint32_t psieve);

// Chained Stage-2 GPU Tunnell evaluation on all s >= 9 plus up to max_s8_tunnell of s == 8.
TunnellStage2Summary run_tunnell_stage2(const std::vector<SelmerCand> &cands_s9,
                                        const std::vector<SelmerCand> &cands_s8,
                                        uint32_t max_s8_tunnell,
                                        uint32_t psieve);

} // namespace congruent
