/*
 * SPDX-License-Identifier: LicenseRef-MITNC-1.0
 * Copyright (c) 2026 iowar (https://github.com/iowar/congruent-160b-gpu)
 *
 * main.cpp — Entry point orchestrating CLI dispatch across Single Tunnell,
 *            Batch Tunnell, and Exhaustive Monsky Scan + Stage-2 Tunnell modes.
 */

#include "congruent/monsky.cuh"
#include "congruent/tunnell.cuh"
#include "congruent/types.h"

#include <cstdio>
#include <vector>

namespace {

using namespace congruent;

int run_single_tunnell_mode(const CliConfig &cfg, const GpuDeviceInfo &gpu) {
    std::vector<uint64_t> fs;
    if (!is_squarefree_u64(cfg.tunnell_single_n, fs)) {
        fprintf(stderr,
                "ERROR: n=%llu is not squarefree (Tunnell Cor 16.7 requires squarefree n)\n",
                (unsigned long long)cfg.tunnell_single_n);
        return 1;
    }

    uint32_t t_odd = odd_prime_count(cfg.tunnell_single_n, fs);
    uint64_t M = ((cfg.tunnell_single_n & 1ULL) == 0ULL) ? (cfg.tunnell_single_n >> 1)
                                                         : cfg.tunnell_single_n;
    double p3 = (double)cfg.tunnell_psieve * (double)cfg.tunnell_psieve * (double)cfg.tunnell_psieve;
    if ((double)M >= p3) {
        fprintf(stderr,
                "WARNING: M=%llu >= P_sieve^3 (%.3e); increase --tunnell-psieve for guaranteed <=2 prime cofactors\n",
                (unsigned long long)M, p3);
    }

    printf("congruent_160b_gpu [SINGLE TUNNELL MODE] | GPU %d: %s | n=%llu | P_sieve=%u\n",
           gpu.device_id, gpu.name.c_str(),
           (unsigned long long)cfg.tunnell_single_n, cfg.tunnell_psieve);
    fflush(stdout);

    TunnellResult res = run_tunnell_single(cfg.tunnell_single_n, t_odd, cfg.tunnell_psieve);

    printf("n = %llu (mod 8 = %llu, omega_odd = %u) = ",
           (unsigned long long)cfg.tunnell_single_n,
           (unsigned long long)(cfg.tunnell_single_n & 7ULL), t_odd);
    if (fs.empty()) {
        printf("1");
    } else {
        for (size_t k = 0; k < fs.size(); ++k) {
            printf("%llu%s", (unsigned long long)fs[k], (k + 1 < fs.size()) ? "*" : "");
        }
    }
    printf("\n");

    if (res.c_val == 0LL) {
        printf("c(n) = 0 (BSD congruent candidate: r_an >= 1) | semiprimes = %u | GPU = %.3f ms\n",
               res.n_semiprimes, res.gpu_ms);
    } else {
        printf("c(n) = %lld (UNCONDITIONAL rank = 0) | |Sha|_BSD = %llu (%llu^2) | semiprimes = %u | GPU = %.3f ms\n",
               (long long)res.c_val, (unsigned long long)res.sha_bsd,
               (unsigned long long)res.sqrt_sha, res.n_semiprimes, res.gpu_ms);
    }
    return 0;
}

int run_batch_tunnell_mode(const CliConfig &cfg, const GpuDeviceInfo &gpu) {
    printf("congruent_160b_gpu [TUNNELL MODE] | GPU %d: %s | file=%s | P_sieve=%u\n",
           gpu.device_id, gpu.name.c_str(), cfg.tunnell_in_file.c_str(), cfg.tunnell_psieve);
    fflush(stdout);

    std::vector<TunnellTask> tasks;
    if (!read_tunnell_file(cfg.tunnell_in_file, tasks)) return 1;
    printf("Loaded %zu curves for exact 64-bit GPU Tunnell.\n", tasks.size());
    fflush(stdout);

    TunnellBatchSummary summary = run_tunnell_batch(tasks, cfg.tunnell_psieve);
    if (!cfg.tunnell_json_out.empty()) {
        write_tunnell_json(cfg.tunnell_json_out, summary);
    }
    return 0;
}

int run_exhaustive_scan_mode(const CliConfig &cfg, const GpuDeviceInfo &gpu) {
    printf("congruent_160b_gpu [SCAN MODE] | GPU %d: %s (SM %d.%d, %d SMs) | N_max = %llu\n",
           gpu.device_id, gpu.name.c_str(), gpu.major, gpu.minor, gpu.sm_count,
           (unsigned long long)cfg.N_max);
    fflush(stdout);

    ScanConfig scan_cfg;
    scan_cfg.N_max = cfg.N_max;
    scan_cfg.dump_lo = cfg.dump_lo;
    scan_cfg.dump_hi = cfg.dump_hi;

    ScanResult scan_res;
    if (!run_monsky_scan(scan_cfg, scan_res)) return 1;

    if (cfg.dump_lo > 0ULL && cfg.dump_hi >= cfg.dump_lo) {
        printf("\n=== RANGE DUMP [%llu, %llu]: %zu squarefree curves ===\n",
               (unsigned long long)cfg.dump_lo, (unsigned long long)cfg.dump_hi,
               scan_res.dumps.size());
        for (const auto &d : scan_res.dumps) {
            printf("DUMP %llu %u %u\n", (unsigned long long)d.n, d.s_rank, d.n_primes);
        }
    }

    if (!cfg.s8_file_out.empty()) {
        write_s8_file(cfg.s8_file_out, scan_res.cands_s9, scan_res.cands_s8);
    }

    TunnellStage2Summary stage2 = run_tunnell_stage2(
        scan_res.cands_s9, scan_res.cands_s8, cfg.max_s8_tunnell, cfg.tunnell_psieve
    );

    if (!cfg.json_out.empty()) {
        write_scan_json(cfg.json_out, scan_res, stage2);
    }
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    congruent::CliConfig cfg;
    if (!congruent::parse_cli(argc, argv, cfg)) return 1;
    if (cfg.mode == congruent::RunMode::Help) {
        congruent::print_usage(argv[0]);
        return 0;
    }

    congruent::GpuDeviceInfo gpu;
    if (!congruent::init_cuda_device(cfg.device_id, gpu)) return 1;

    switch (cfg.mode) {
        case congruent::RunMode::SingleTunnell:
            return run_single_tunnell_mode(cfg, gpu);
        case congruent::RunMode::BatchTunnell:
            return run_batch_tunnell_mode(cfg, gpu);
        case congruent::RunMode::ExhaustiveScan:
            return run_exhaustive_scan_mode(cfg, gpu);
        case congruent::RunMode::Help:
            return 0;
    }
    return 0;
}
