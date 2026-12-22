# congruent-160b-gpu

**Exhaustive 2-Selmer Distribution, Large 2-Primary Tate–Shafarevich Groups, and High-Rank Congruent Numbers up to $1.6 \times 10^{11}$**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25514004.svg)](https://doi.org/10.5281/zenodo.25514004)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)
[![Verification: 220/220 PARI/GP + Python](https://img.shields.io/badge/Verified-220%2F220%20PARI%2FGP%20%2B%20Python-brightgreen.svg)](verify/verify_all.sh)
[![CUDA: 0 B Spills](https://img.shields.io/badge/CUDA%20sm__86-0%20B%20Spills%20%7C%202.99%20G%20ints%2Fs-76B900.svg)](src/monsky_engine.cu)

---

## Overview

This repository accompanies the manuscript:

> **iowar**, *Exhaustive $2$-Selmer Distribution, Large $2$-Primary Tate–Shafarevich Groups, and High-Rank Congruent Numbers up to $1.6 \times 10^{11}$* (December 2026) — [`paper/congruent_160b.pdf`](paper/congruent_160b.pdf) | [`paper/congruent_160b.tex`](paper/congruent_160b.tex).

Using a **100%-GPU, zero-spill, 3-tier segmented 64-bit CUDA engine** ([`include/congruent/`](include/congruent/), [`src/`](src/)), we exhaustively compute Monsky's $\mathbb{F}_2$ $2$-Selmer rank $s(n) := \dim_{\mathbb{F}_2}\mathrm{Sel}_2(E_n/\mathbb{Q}) - 2$ for **all $97{,}268{,}336{,}220$ squarefree congruent number elliptic curves** (extending prior exhaustive $2$-Selmer censuses at $3 \times 10^6$ by **$53{,}333\times$**)
$$E_n : y^2 = x^3 - n^2 x, \qquad 1 \le n \le 1.6 \times 10^{11},$$
in **`64.013 seconds`** on a single NVIDIA RTX 3090 (`2.50–2.99 billion integers/s`, **`0 bytes` `.local` spills** across all 6 kernels), paired with an exact 64-bit GPU Tunnell evaluator and **100% independent local certification in PARI/GP 2.19.1** (`220 / 220` deterministic checks).

Throughout the manuscript and dataset, **unconditional theorems** (exhaustive $2$-Selmer minima, Coates–Wiles / Gross–Zagier–Kolyvagin rank-$0$ proofs, Cassels–Tate $4$-torsion lower bounds, explicit Mordell–Weil generators & Pythagorean triangles) are strictly separated from **BSD-conditional values** ($|\Sha(E_n)|_{\mathrm{BSD}}$ and unique abelian group structures).

---

## Key Certified Results

### 1. Exhaustive Global $2$-Selmer Minima in $\mathbb{N}$ (Unconditional)

| Record Category | $n$ | Prime Factorization | $s(n)$ ($\dim_2 \mathrm{Sel}_2$) | Exact PARI/GP Certification |
|---|---:|---|---:|---|
| **Globally smallest $s = 10$ in $\mathbb{N}$** *(unique $\le 1.6\times 10^{11}$)* | **`150,887,622,761`** | $41 \cdot 113 \cdot 241 \cdot 337 \cdot 401$ | **10 (12)** | $\mathrm{rank} = 2$, $\mathrm{Reg} = 331.52$, $\Sha[2] \cong (\mathbb{Z}/2)^8$ |
| **Globally smallest $s = 9$ in $\mathbb{N}$** *(0 below $10^{10}$; 91 $\le 10^{11}$; 215 $\le 1.6\cdot 10^{11}$)* | **`25,365,120,342`** | $2 \cdot 3 \cdot 97 \cdot 193 \cdot 241 \cdot 937$ | **9 (11)** | $\mathrm{rank} = 1$, $\mathrm{Reg} = 24.21$, $\Sha[2] \cong (\mathbb{Z}/2)^8$ |
| **Globally smallest odd $s = 9$ in $\mathbb{N}$** | **`26,657,283,199`** | $23 \cdot 41 \cdot 73 \cdot 353 \cdot 1097$ | **9 (11)** | $\mathrm{rank} = 1$, $\mathrm{Reg} = 22.09$, $\Sha[2] \cong (\mathbb{Z}/2)^8$ |
| **Globally smallest $n \equiv 5 \pmod 8$ & rank-$3$ $s = 9$** | **`27,034,633,741`** | $17 \cdot 101 \cdot 137 \cdot 281 \cdot 409$ | **9 (11)** | $\mathrm{rank} = 3$, $\mathrm{Reg} = 2{,}746.35$, $\Sha[2] \cong (\mathbb{Z}/2)^6$ |
| **Globally smallest $n \equiv 3 \pmod 8$ with $s = 8$** | **`6,536,744,923`** | $23 \cdot 41 \cdot 73 \cdot 269 \cdot 353$ | **8 (10)** | $c(n) = +1{,}024$, uncond. $\mathrm{rank} = 0$, $\Sha[2] \cong (\mathbb{Z}/2)^8$ |
| **Globally smallest rank-$4$ $s = 8$ in $\mathbb{N}$** | **`1,374,876,241`** | $17 \cdot 137 \cdot 257 \cdot 2297$ | **8 (10)** | $\mathrm{rank} = 4$, $\mathrm{Reg} = 10{,}833.44$, $\Sha[2] \cong (\mathbb{Z}/2)^4$ |

### 2. Large $2$-Primary Tate–Shafarevich Groups ($s \in \{8, 10\}$) & Unconditional $4$-Torsion

*(Scope note: across general elliptic curves over $\mathbb{Q}$ and low-$t$ congruent twists, larger total $|\Sha|_{\mathrm{BSD}}$ values occur with predominantly odd-prime orders — cf. Dąbrowski–Szymaszkiewicz 2021 and Hart–Tornaría–Watkins 2010. The records below combine large $|\Sha|$ with high $2$-rank $s \in \{8, 10\}$ ($\prod c_p \in \{512, 2048\}$), unconditional $\Sha[4]$ lower bounds, and pure $2$-power $|\Sha[2^\infty]| = 2^{16}$.)*

| Record Category | $n$ | Factors | $s$ | Exact $c(n)$ | Uncond. $\|\Sha\|$ LB | $\|\Sha\|_{\mathrm{BSD}}$ | BSD Group Structure |
|---|---:|---|---:|---:|---:|---:|---|
| **Largest $\|\Sha\|$ in targeted sweep** | **`156,782,916,313`** | $17\cdot 137\cdot 3433\cdot 19609$ | 8 | `+10,240` | $\ge 1{,}024$ | **`102,400` ($320^2$)** | $(\mathbb{Z}/40)^2 \times (\mathbb{Z}/2)^6$ *(unique)* |
| **Pure $2$-power $2^{16}$ (#1)** | **`159,084,204,817`** | $17\cdot 457\cdot 1753\cdot 11681$ | 8 | `-8,192` | $\ge 1{,}024$ | **`65,536` ($256^2$)** | $(\mathbb{Z}/32)^2 \times (\mathbb{Z}/2)^6$ *(unique)* |
| **Pure $2$-power $2^{16}$ (#2)** | **`159,234,609,257`** | $17\cdot 89\cdot 409\cdot 257321$ | 8 | `-8,192` | $\ge 1{,}024$ | **`65,536` ($256^2$)** | $(\mathbb{Z}/32)^2 \times (\mathbb{Z}/2)^6$ *(unique)* |
| **$<10^{11}$ Pure $2^{14}$ + Uncond. $4096$ (#1)** | **`98,020,747,457`** | $17\cdot 89\cdot 2393\cdot 27073$ | 8 | `+4,096` | **$\ge 4{,}096$** | **`16,384` ($128^2$)** | $(\mathbb{Z}/8)^2 \times (\mathbb{Z}/4)^2 \times (\mathbb{Z}/2)^4$ *(unique)* |
| **$<10^{11}$ Pure $2^{14}$ + Uncond. $4096$ (#2)** | **`99,183,206,233`** | $17\cdot 137\cdot 5113\cdot 8329$ | 8 | `+4,096` | **$\ge 4{,}096$** | **`16,384` ($128^2$)** | $(\mathbb{Z}/8)^2 \times (\mathbb{Z}/4)^2 \times (\mathbb{Z}/2)^4$ *(unique)* |
| **Smallest $s=8$ Uncond. $\|\Sha\| \ge 4096$** | **`5,789,404,417`** | $17\cdot 433\cdot 457\cdot 1721$ | 8 | `+2,048` | **$\ge 4{,}096$** | **`4,096` ($64^2$)** | $(\mathbb{Z}/4)^4 \times (\mathbb{Z}/2)^4$ *(uncond.)* |
| **Smallest $s=10$ Uncond. $\Sha[2] \cong (\mathbb{Z}/2)^{10}$** | **`323,707,637,801`** | $17\cdot 137\cdot 257\cdot 433\cdot 1249$ | **10** | `-2,048` | $\ge 1{,}024$ | **`1,024` ($32^2$)** | $(\mathbb{Z}/2)^{10}$ *(uncond.)* |

Plus a complete **71 / 71** classification of all $s = 10$ $5$-cliques below $1.2 \times 10^{12}$ (`37` unconditional rank-$0$, `2` unconditional rank-$4$, `32` rank-$2$).

### 3. Certified High-Rank Curves with Nontrivial $\Sha[2]$

- **Rank $6$ below $10^{11}$** (originally discovered by N. F. Rogers and tabulated in Dujella–Janfada–Salami 2009; independently recovered and certified with $\Sha[2] \cong (\mathbb{Z}/2)^2$, 6 generators, and explicit right triangles in our exhaustive $s = 8$ scan): `n = 94,823,967,361 = 17·73·233·353·929` ($\mathrm{Reg} = 6{,}233{,}794.18$).
- **Three Rank $5$ curves at $s = 9$** ($\Sha[2] \cong (\mathbb{Z}/2)^4$): `n = 30,582,466,982` (stratum minimum for rank $5$ at $s=9$ in $\mathbb{N}$), `39,323,749,366`, and `122,740,562,166`.
- **Two Rank $4$ curves at $s = 10$** ($\Sha[2] \cong (\mathbb{Z}/2)^6$): `n = 1,017,776,151,137` and `1,151,726,182,609`.

### 4. Exact Finite-$t$ Monsky First-Moment & $(\log X)^{-1/4}$ Overshoot Law (Theorem 1.4)

Comparing all $97.27$ billion curves against Heath-Brown's limiting distribution $\lambda_s$ reveals empirical moments strictly exceeding the asymptotic limits ($\mathbb{E}[2^s] = 3.211162 > 3$) and upper-tail overshoots ($261\times$ at $s=8$, $210\times$ at $s=9$, $499\times$ at $s=10$). Theorem 1.4 proves the exact closed-form first moment for random $t$-prime Monsky matrices:

$$\mathbb{E}_t^{\mathrm{odd}}[2^s] = 3 + \frac{15}{2}\!\left(\frac{3}{4}\right)^t - \frac{33}{2}\!\left(\frac{1}{2}\right)^t + \frac{15}{2}\!\left(\frac{1}{4}\right)^t, \qquad \mathbb{E}_t^{\mathrm{even}}[2^s] = 3 + \frac{11}{2}\!\left(\frac{3}{4}\right)^t - 12\!\left(\frac{1}{2}\right)^t + \frac{9}{2}\!\left(\frac{1}{4}\right)^t,$$

which exceed $3$ for all $t \ge 2$, peak at $t = 4$, and decay toward $3$ only at the Selberg–Delange rate $(\log X)^{-1/4}$ (matching Heath-Brown's 1993 $O((\log X)^{-1/4}(\log\log X)^8)$ error exponent while predicting its strictly positive finite-$X$ sign).

---

## Repository Structure

```text
congruent-160b-gpu/
├── LICENSE                         # MIT + NO CLAUDE License (MITNC-1.0)
├── CITATION.cff                    # Machine-readable citation metadata
├── Makefile                        # Zero-spill CUDA build, verification, and paper targets
├── include/
│   └── congruent/
│       ├── types.h                 # Core POD/host structs, CLI/I/O declarations, CUDA_CHECK guard
│       ├── arith_dev.cuh           # Header-only zero-spill CUDA device arithmetic & F_2 rank helpers
│       ├── monsky.cuh              # Host API for the 3-tier segmented GPU Monsky 2-Selmer engine
│       └── tunnell.cuh             # Host API for the exact 64-bit GPU Tunnell (Cor. 16.7) evaluator
├── src/
│   ├── monsky_engine.cu            # Stage-1 3-tier GPU Monsky kernels, constant tables & scan driver
│   ├── tunnell_engine.cu           # Stage-2 64-bit GPU Tunnell kernels, workspace & batch runners
│   ├── cli_io.cpp                  # Pure C++17 CLI parser, host factorization & JSON/text I/O
│   └── main.cpp                    # Clean multi-mode entry point (scan / batch / single Tunnell)
├── paper/
│   ├── congruent_160b.tex          # LaTeX manuscript (amsart)
│   └── congruent_160b.pdf          # Compiled 15-page PDF (0 errors, 0 warnings)
├── verify/
│   ├── verify_all.sh               # One-command 220/220 verification runner
│   ├── verify_records.gp           # 51/51 PARI/GP 2.19.1 exact checks
│   └── verify_heath_brown.py       # 169/169 Heath-Brown / finite-t / Cassels-Tate checks
└── data/
    ├── census_summary.json         # Exact 10^9..1.6e11 histograms + certified record catalog
    ├── s10_cliques_lt_1.2e12.txt   # All 71 s=10 5-cliques < 1.2e12
    ├── tunnell_s10_cliques.json    # Exact GPU Tunnell c(n) for all 71 s=10 cliques
    ├── tunnell_s8_targeted_6234.json # Exact GPU Tunnell c(n) for 6,234 targeted s=8 curves
    └── s8_exhaustive_100b.txt.gz   # All 37,729 squarefree s=8 curves <= 10^11 (gzipped)
```

---

## Quickstart

### 1. Independently Verify All 220 Mathematical Claims (CPU only, ~10–30 s)

Requires only **PARI/GP** ($\ge 2.15$, tested on 2.19.1) and **Python 3** (standard library only):

```bash
./verify/verify_all.sh
# or: make verify
```

### 2. Build & Run the Zero-Spill CUDA Engine (NVIDIA GPU, Compute Capability $\ge 7.5$)

```bash
# Auto-detects GPU SM architecture via nvidia-smi (default fallback: sm_86 for RTX 3090)
make

# Exhaustive 1B scan (~0.33 s on RTX 3090, 2.99 G ints/s):
./congruent_160b_gpu --N 1000000000 --json ""

# Exhaustive 10B scan (~3.55 s on RTX 3090, 2.82 G ints/s):
./congruent_160b_gpu --N 10000000000 --json scan_10b.json

# Full 160B exhaustive scan (~64.0 s on RTX 3090, 97.27B curves):
./congruent_160b_gpu --N 160000000000 --s8-out s8_160b.txt --json scan_160b.json

# Exact 64-bit GPU Tunnell evaluation on a single curve (~8.5 ms):
./congruent_160b_gpu --tunnell-n 156782916313
./congruent_160b_gpu --tunnell-n 159084204817
./congruent_160b_gpu --tunnell-n 150887622761
```

### 3. Live RTX 3090 (`sm_86`) Benchmarks (`0 B` Stack / `0 B` Spill Across All 6 Kernels)

| Cutoff $N$ | Exact Squarefree Curves | Wall Time | Throughput | $s = 8$ | $s = 9$ | $s = 10$ |
|---:|---:|---:|---:|---:|---:|---:|
| $10^9$ | `607,927,124` | `0.334 s` | `2.994 G ints/s` | `40` | `0` | `0` |
| $10^{10}$ | `6,079,270,942` | `3.551 s` | `2.816 G ints/s` | `1,711` | `0` | `0` |
| $10^{11}$ | `60,792,710,280` | `39.326 s` | `2.543 G ints/s` | `37,729` | `91` | `0` |
| $1.6 \times 10^{11}$ | `97,268,336,220` | `64.013 s` | `2.499 G ints/s` | `68,480` | `215` | **`1`** |

---

## Citation

See [`CITATION.cff`](CITATION.cff) or use:

```bibtex
@misc{iowar2026congruent160b,
  author       = {iowar},
  title        = {Exhaustive 2-Selmer Distribution, Large 2-Primary Tate--Shafarevich Groups, and High-Rank Congruent Numbers up to $1.6 \times 10^{11}$},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25514004},
  url          = {https://doi.org/10.5281/zenodo.25514004},
  howpublished = {\url{https://github.com/iowar/congruent-160b-gpu}},
  note         = {Zero-spill CUDA engine, certified dataset, and PARI/GP verification suite}
}
```

---

## License

This repository — including all source code, manuscript files, verification scripts, and datasets — is licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). See [`LICENSE`](LICENSE) for full terms.
