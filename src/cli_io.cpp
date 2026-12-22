/*
 * SPDX-License-Identifier: LicenseRef-MITNC-1.0
 * Copyright (c) 2026 iowar (https://github.com/iowar/congruent-160b-gpu)
 *
 * cli_io.cpp — Pure C++17 CLI parser, host factorization/squarefree helpers,
 *              candidate text I/O, and JSON report writers (no CUDA headers).
 */

#include "congruent/types.h"
#include "congruent/monsky.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace congruent {

void print_usage(const char *prog) {
    printf(
        "Usage: %s [OPTIONS]\n"
        "\n"
        "100%%-GPU 3-Tier Segmented 64-bit Monsky 2-Selmer Engine (N <= 2e11)\n"
        "with Chained / Standalone Exact 64-bit GPU Tunnell (Cor 16.7) Evaluator.\n"
        "\n"
        "Modes:\n"
        "  1. Exhaustive Scan Mode (default): Scans all squarefree n in [1, N] on GPU,\n"
        "     builds exact s(n) histogram, captures all s >= 8 curves, and runs chained\n"
        "     GPU Tunnell on all s >= 9 plus up to --max-s8-tunnell curves with s == 8.\n"
        "  2. Batch Tunnell Mode (--tunnell-file PATH): Runs exact 64-bit GPU Tunnell\n"
        "     on a whitespace-separated list of `n [s [t]]` lines.\n"
        "  3. Single Tunnell Mode (--tunnell-n N): Evaluates exact Tunnell c(N) and\n"
        "     BSD |Sha(E_N)| for a single squarefree integer N.\n"
        "\n"
        "Options:\n"
        "  --N <uint64>            Upper scan bound (1 .. 200000000000, default: 1000000000)\n"
        "  --json <path>           Output JSON summary in scan mode (default: scan_results.json; empty disables)\n"
        "  --s8-out <path>         Optional text file to dump all captured s >= 8 candidates\n"
        "  --max-s8-tunnell <u32>  Max s == 8 curves evaluated in Stage 2 Tunnell (default: 500)\n"
        "  --dump-range <lo> <hi>  Dump all squarefree (n, s, t) in [lo, hi] for verification\n"
        "  --tunnell-file <path>   Switch to Batch Tunnell mode reading curves from <path>\n"
        "  --tunnell-json <path>   Output JSON in Batch Tunnell mode (default: tunnell_results.json; empty disables)\n"
        "  --tunnell-n <uint64>    Switch to Single Tunnell mode for one squarefree integer n\n"
        "  --tunnell-psieve <u32>  Prime sieve cutoff for Tunnell Phase 1 (default: 24000; P^3 = 1.38e13)\n"
        "  --device <int>          CUDA device index (default: 0)\n"
        "  -h, --help              Show this help message and exit\n"
        "\n"
        "Examples:\n"
        "  %s --N 1000000000 --json scan_1b.json\n"
        "  %s --N 10000000000 --max-s8-tunnell 0 --json scan_10b.json\n"
        "  %s --N 160000000000 --s8-out s8_160b.txt --json scan_160b.json\n"
        "  %s --tunnell-n 156782916313\n"
        "  %s --tunnell-file s8_160b.txt --tunnell-json tunnell_s8.json\n",
        prog, prog, prog, prog, prog, prog
    );
}

bool parse_cli(int argc, char **argv, CliConfig &cfg) {
    cfg = CliConfig{};
    bool has_tunnell_single = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            cfg.mode = RunMode::Help;
            return true;
        } else if (strcmp(argv[i], "--N") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "ERROR: --N requires an argument\n");
                return false;
            }
            cfg.N_max = strtoull(argv[++i], nullptr, 10);
        } else if (strcmp(argv[i], "--json") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "ERROR: --json requires an argument\n");
                return false;
            }
            cfg.json_out = argv[++i];
        } else if (strcmp(argv[i], "--s8-out") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "ERROR: --s8-out requires an argument\n");
                return false;
            }
            cfg.s8_file_out = argv[++i];
        } else if (strcmp(argv[i], "--max-s8-tunnell") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "ERROR: --max-s8-tunnell requires an argument\n");
                return false;
            }
            cfg.max_s8_tunnell = (uint32_t)strtoul(argv[++i], nullptr, 10);
        } else if (strcmp(argv[i], "--dump-range") == 0) {
            if (i + 2 >= argc) {
                fprintf(stderr, "ERROR: --dump-range requires two arguments <lo> <hi>\n");
                return false;
            }
            cfg.dump_lo = strtoull(argv[++i], nullptr, 10);
            cfg.dump_hi = strtoull(argv[++i], nullptr, 10);
        } else if (strcmp(argv[i], "--tunnell-file") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "ERROR: --tunnell-file requires an argument\n");
                return false;
            }
            cfg.tunnell_in_file = argv[++i];
        } else if (strcmp(argv[i], "--tunnell-json") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "ERROR: --tunnell-json requires an argument\n");
                return false;
            }
            cfg.tunnell_json_out = argv[++i];
        } else if (strcmp(argv[i], "--tunnell-n") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "ERROR: --tunnell-n requires an argument\n");
                return false;
            }
            cfg.tunnell_single_n = strtoull(argv[++i], nullptr, 10);
            has_tunnell_single = true;
        } else if (strcmp(argv[i], "--tunnell-psieve") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "ERROR: --tunnell-psieve requires an argument\n");
                return false;
            }
            cfg.tunnell_psieve = (uint32_t)strtoul(argv[++i], nullptr, 10);
        } else if (strcmp(argv[i], "--device") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "ERROR: --device requires an argument\n");
                return false;
            }
            cfg.device_id = atoi(argv[++i]);
        } else {
            fprintf(stderr, "ERROR: Unknown option '%s'\n\n", argv[i]);
            print_usage(argv[0]);
            return false;
        }
    }

    if (cfg.tunnell_psieve < 100u) {
        fprintf(stderr, "ERROR: --tunnell-psieve (%u) must be >= 100\n", cfg.tunnell_psieve);
        return false;
    }
    if (has_tunnell_single && !cfg.tunnell_in_file.empty()) {
        fprintf(stderr, "ERROR: Specify at most one of --tunnell-n or --tunnell-file\n");
        return false;
    }

    if (has_tunnell_single) {
        cfg.mode = RunMode::SingleTunnell;
        if (cfg.tunnell_single_n == 0ULL) {
            fprintf(stderr, "ERROR: --tunnell-n requires a positive squarefree integer\n");
            return false;
        }
    } else if (!cfg.tunnell_in_file.empty()) {
        cfg.mode = RunMode::BatchTunnell;
    } else {
        cfg.mode = RunMode::ExhaustiveScan;
        if (cfg.N_max == 0ULL || cfg.N_max > MAX_SCAN_N) {
            fprintf(stderr,
                    "ERROR: N_max=%llu must be in [1, %llu] (Tier-2/3 deterministic limit)\n",
                    (unsigned long long)cfg.N_max, (unsigned long long)MAX_SCAN_N);
            return false;
        }
        if (cfg.dump_lo > 0ULL && cfg.dump_hi < cfg.dump_lo) {
            fprintf(stderr, "ERROR: --dump-range requires lo <= hi (got %llu > %llu)\n",
                    (unsigned long long)cfg.dump_lo, (unsigned long long)cfg.dump_hi);
            return false;
        }
    }

    return true;
}

std::vector<uint64_t> factor_u64(uint64_t n) {
    std::vector<uint64_t> fs;
    if ((n & 1ULL) == 0ULL) {
        fs.push_back(2ULL);
        while ((n & 1ULL) == 0ULL) n >>= 1;
    }
    for (uint64_t d = 3ULL; d * d <= n; d += 2ULL) {
        if (n % d == 0ULL) {
            fs.push_back(d);
            while (n % d == 0ULL) n /= d;
        }
    }
    if (n > 1ULL) fs.push_back(n);
    return fs;
}

bool is_squarefree_u64(uint64_t n, std::vector<uint64_t> &factors_out) {
    factors_out.clear();
    if (n == 0ULL) return false;
    factors_out = factor_u64(n);
    uint64_t prod = 1ULL;
    for (uint64_t f : factors_out) prod *= f;
    return prod == n;
}

uint32_t odd_prime_count(uint64_t n, const std::vector<uint64_t> &factors) {
    return (uint32_t)factors.size() - (((n & 1ULL) == 0ULL) ? 1u : 0u);
}

void compute_bsd_sha(int64_t c_val, uint32_t n_odd_primes,
                     uint64_t &sqrt_sha_out, uint64_t &sha_bsd_out) {
    sqrt_sha_out = 0ULL;
    sha_bsd_out = 0ULL;
    if (c_val == 0LL) return;
    uint64_t ac = (c_val < 0LL) ? (0ULL - (uint64_t)c_val) : (uint64_t)c_val;
    uint64_t denom = 1ULL << (n_odd_primes + 1u);
    sqrt_sha_out = ac / denom;
    sha_bsd_out = sqrt_sha_out * sqrt_sha_out;
}

bool read_tunnell_file(const std::string &path, std::vector<TunnellTask> &tasks_out) {
    tasks_out.clear();
    FILE *fp = fopen(path.c_str(), "r");
    if (!fp) {
        fprintf(stderr, "Cannot open %s\n", path.c_str());
        return false;
    }
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        unsigned long long n_raw = 0ULL;
        unsigned int s_raw = 0u, t_raw = 0u;
        int nf = sscanf(line, "%llu %u %u", &n_raw, &s_raw, &t_raw);
        if (nf >= 1) {
            uint64_t n_in = (uint64_t)n_raw;
            uint32_t s_in = (nf >= 2) ? (uint32_t)s_raw : 0u;
            uint32_t t_in = (uint32_t)t_raw;
            if (nf < 3) {
                auto fs = factor_u64(n_in);
                t_in = odd_prime_count(n_in, fs);
            }
            tasks_out.push_back({ n_in, s_in, t_in });
        }
    }
    fclose(fp);
    return true;
}

bool write_s8_file(const std::string &path,
                   const std::vector<SelmerCand> &cands_s9,
                   const std::vector<SelmerCand> &cands_s8) {
    FILE *sf = fopen(path.c_str(), "w");
    if (!sf) {
        fprintf(stderr, "WARNING: Could not open %s for writing\n", path.c_str());
        return false;
    }
    fprintf(sf, "# n s omega_odd\n");
    for (const auto &c : cands_s9) {
        fprintf(sf, "%llu %u %u\n", (unsigned long long)c.n, c.s_rank, c.n_primes);
    }
    for (const auto &c : cands_s8) {
        fprintf(sf, "%llu %u %u\n", (unsigned long long)c.n, c.s_rank, c.n_primes);
    }
    fclose(sf);
    printf("Saved %zu (s>=9) + %zu (s==8) candidates to %s\n",
           cands_s9.size(), cands_s8.size(), path.c_str());
    return true;
}

bool write_tunnell_json(const std::string &path, const TunnellBatchSummary &summary) {
    std::vector<TunnellResult> sha_sorted;
    for (const auto &r : summary.results) {
        if (r.c_val != 0LL) sha_sorted.push_back(r);
    }
    std::sort(sha_sorted.begin(), sha_sorted.end(),
              [](const TunnellResult &a, const TunnellResult &b) {
                  if (a.sha_bsd != b.sha_bsd) return a.sha_bsd > b.sha_bsd;
                  return a.n < b.n;
              });

    FILE *jf = fopen(path.c_str(), "w");
    if (!jf) {
        fprintf(stderr, "WARNING: Could not open %s for writing\n", path.c_str());
        return false;
    }
    fprintf(jf, "{\n");
    fprintf(jf, "  \"total_evaluated\": %zu,\n", summary.results.size());
    fprintf(jf, "  \"c_zero\": %zu,\n", summary.cnt_c0);
    fprintf(jf, "  \"c_nonzero\": %zu,\n", summary.cnt_cnz);
    fprintf(jf, "  \"wall_s\": %.4f,\n", summary.wall_s);
    fprintf(jf, "  \"gpu_ms\": %.3f,\n", summary.total_gpu_ms);
    fprintf(jf, "  \"max_sha_bsd\": %llu,\n", (unsigned long long)summary.best_sha);
    fprintf(jf, "  \"top_sha_records\": [\n");
    size_t topk = std::min<size_t>(sha_sorted.size(), 100u);
    for (size_t i = 0; i < topk; ++i) {
        const auto &r = sha_sorted[i];
        auto fs = factor_u64(r.n);
        fprintf(jf,
                "    {\"n\": %llu, \"mod8\": %llu, \"s\": %u, \"t\": %u, \"c\": %lld, \"sqrt_sha\": %llu, \"sha_bsd\": %llu, \"factors\": [",
                (unsigned long long)r.n, (unsigned long long)(r.n & 7ULL),
                r.s_rank, r.n_primes, (long long)r.c_val,
                (unsigned long long)r.sqrt_sha, (unsigned long long)r.sha_bsd);
        for (size_t k = 0; k < fs.size(); ++k) {
            fprintf(jf, "%llu%s", (unsigned long long)fs[k], (k + 1 < fs.size()) ? "," : "");
        }
        fprintf(jf, "]}%s\n", (i + 1 < topk) ? "," : "");
    }
    fprintf(jf, "  ],\n");
    fprintf(jf, "  \"all_results\": [\n");
    size_t lim = std::min<size_t>(summary.results.size(), 5000u);
    for (size_t i = 0; i < lim; ++i) {
        const auto &r = summary.results[i];
        fprintf(jf,
                "    {\"n\": %llu, \"s\": %u, \"t\": %u, \"c\": %lld, \"sha_bsd\": %llu}%s\n",
                (unsigned long long)r.n, r.s_rank, r.n_primes,
                (long long)r.c_val, (unsigned long long)r.sha_bsd,
                (i + 1 < lim) ? "," : "");
    }
    fprintf(jf, "  ]\n}\n");
    fclose(jf);
    printf("Wrote Tunnell batch JSON to %s\n", path.c_str());
    return true;
}

bool write_scan_json(const std::string &path,
                     const ScanResult &scan,
                     const TunnellStage2Summary &stage2) {
    FILE *jf = fopen(path.c_str(), "w");
    if (!jf) {
        fprintf(stderr, "WARNING: Could not open %s for writing\n", path.c_str());
        return false;
    }

    fprintf(jf, "{\n");
    fprintf(jf, "  \"N_max\": %llu,\n", (unsigned long long)scan.N_max);
    fprintf(jf, "  \"sqfree_count\": %llu,\n", (unsigned long long)scan.sqfree_count);
    fprintf(jf, "  \"scan_wall_s\": %.4f,\n", scan.wall_s);
    fprintf(jf, "  \"scan_gpu_ms\": %.3f,\n", scan.gpu_ms);
    fprintf(jf, "  \"scan_gints_s\": %.4f,\n", (double)scan.N_max / (scan.wall_s * 1e9));
    fprintf(jf, "  \"scan_gsqfree_s\": %.4f,\n", (double)scan.sqfree_count / (scan.wall_s * 1e9));
    fprintf(jf, "  \"tunnell_total_gpu_ms\": %.3f,\n", stage2.total_gpu_ms);
    fprintf(jf, "  \"histogram\": {");
    bool first = true;
    for (int s = 0; s < 16; ++s) {
        if (scan.hist[s] > 0ULL) {
            fprintf(jf, "%s\"%d\": %llu", first ? "" : ", ", s,
                    (unsigned long long)scan.hist[s]);
            first = false;
        }
    }
    fprintf(jf, "},\n");
    fprintf(jf, "  \"s9plus_total\": %u,\n", scan.total_s9_captured);
    fprintf(jf, "  \"s8_total\": %u,\n", scan.total_s8_captured);
    fprintf(jf, "  \"s8_tunnell_checked\": %u,\n", stage2.s8_checked);
    fprintf(jf, "  \"s8_tunnell_c0\": %d,\n", stage2.s8_c0);
    fprintf(jf, "  \"s8_tunnell_cnz\": %d,\n", stage2.s8_cnz);

    auto write_recs = [&](const char *key, const std::vector<TunnellResult> &v) {
        fprintf(jf, "  \"%s\": [\n", key);
        for (size_t i = 0; i < v.size(); ++i) {
            const auto &r = v[i];
            auto fs = factor_u64(r.n);
            fprintf(jf,
                    "    {\"n\": %llu, \"mod8\": %llu, \"s\": %u, \"dim2_Sel2\": %u, \"t\": %u, \"c\": %lld, \"sqrt_sha\": %llu, \"sha_bsd\": %llu, \"gpu_ms\": %.3f, \"factors\": [",
                    (unsigned long long)r.n, (unsigned long long)(r.n & 7ULL),
                    r.s_rank, r.s_rank + 2u, r.n_primes, (long long)r.c_val,
                    (unsigned long long)r.sqrt_sha, (unsigned long long)r.sha_bsd, r.gpu_ms);
            for (size_t k = 0; k < fs.size(); ++k) {
                fprintf(jf, "%llu%s", (unsigned long long)fs[k],
                        (k + 1 < fs.size()) ? "," : "");
            }
            fprintf(jf, "]}%s\n", (i + 1 < v.size()) ? "," : "");
        }
        fprintf(jf, "  ]");
    };

    write_recs("s9plus_records", stage2.s9_recs);
    fprintf(jf, ",\n");
    write_recs("s8_records_checked", stage2.s8_recs);
    fprintf(jf, "\n}\n");
    fclose(jf);
    printf("Wrote JSON summary to %s\n", path.c_str());
    return true;
}

} // namespace congruent
