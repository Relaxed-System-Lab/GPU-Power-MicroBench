# H100 PCIe energy benchmark

**All 10 benchmarks finished. All 840 planned trials passed the audit.** Each case ran at 28 clock and power settings in three independently shuffled passes. Every setting has exactly three measurements. No trials were discarded.

[Results and plots](results/report.md) · [Per-case verification](results/audit.json) · [Raw trials](results/measurements.csv) · [Telemetry](results/telemetry.csv)

**Scope.** The completed sweep measures GPU board energy and throughput. The separate Nsight Compute pass was never launched. Streaming bandwidth counts logical bytes read and written by the code. Physical HBM traffic, cache hit rates and bandwidth saturation remain unverified.

## What ran

The run used one NVIDIA H100 PCIe, driver 570.195.03 and CUDA 12.8. It ran on 22 December 2026 from 03:43:33 to 05:23:53 UTC. The controller [exited with code 0](sweep.exit). The [exit snapshot](results/after.json) shows the original 350 W cap and 1,605 MHz clock reading restored, with 0 MiB in use. The pre-run clock request was 1,600 MHz.

A **trial** is one timed window at one setting. A **call** is one matrix product or one full pass over the arrays. Each trial repeats many calls. The last column counts timed calls across all 84 trials for that case.

| Case and plot | Computation | Dimensions or logical traffic per call | Trials | Timed calls |
|---|---|---|---:|---:|
| [G1](results/figures/G1.png) | Single-row projection | 1 × 14,336 × 4,096 | 84/84 | 5,968,120 |
| [G2](results/figures/G2.png) | 32-row projection | 32 × 14,336 × 4,096 | 84/84 | 5,746,954 |
| [G3](results/figures/G3.png) | 256-row projection | 256 × 14,336 × 4,096 | 84/84 | 3,138,928 |
| [G4](results/figures/G4.png) | 2,048-row projection | 2,048 × 14,336 × 4,096 | 84/84 | 487,888 |
| [G5](results/figures/G5.png) | Square GEMM | 4,096 × 4,096 × 4,096 | 84/84 | 819,870 |
| [G6](results/figures/G6.png) | Square GEMM | 8,192 × 8,192 × 8,192 | 84/84 | 108,368 |
| [H1](results/figures/H1.png) | Copy `y = x` | 2 GiB | 84/84 | 353,456 |
| [H2](results/figures/H2.png) | Scale `y = 1.25 × x` | 2 GiB | 84/84 | 353,024 |
| [H3](results/figures/H3.png) | Fused triad `z = x + 1.25 × y` | 3 GiB | 84/84 | 247,536 |
| [H4](results/figures/H4.png) | ReLU `y = max(0, x)` | 2 GiB | 84/84 | 354,848 |

GEMM dimensions are **M × N × K**, where M counts output rows, N counts output columns and K is the reduction dimension. All ten cases passed setup validation. The [validation log](results/validation.log) records kernel parameters, algorithm choices and calls per CUDA Graph.

## Verify the saved run on a CPU

From the project root, run the following command with Python 3.9 or newer. It uses only the standard library and never connects to a GPU. It refreshes [audit.json](results/audit.json) after all checks pass.

```bash
python3 scripts/audit.py results --config configs/sweep.json --log-dir .
```

The [audit script](scripts/audit.py) regenerates the seeded order, checks every trial against the intended grid and [controller log](sweep.log), and matches each trial to its telemetry by `trial` and `attempt`. It verifies complete graph batches, recomputes energy and throughput, checks the enforced limits and thermal flags, and compares the recorded device state before and after the run. A failed check produces a nonzero exit.

| Check | Verified result |
|---|---|
| Coverage | 280 distinct case–setting pairs, each measured three times |
| Work completed | 17,578,992 calls in 840 valid trials, 0 discarded |
| Telemetry | 42,840 samples, 51 per trial, HBM at 1,593 MHz throughout |
| Timing | Shortest warm-up 2.000 s, shortest measurement 5.003 s, maximum CUDA event vs wall-time difference 0.3404% |
| Energy | 1,030,641.329 J (0.2863 kWh) over 70.16 timed minutes |
| Recovery | Original power and clock readings restored, GPU idle at exit |

To regenerate the tables and figures locally, install the [analysis dependencies](requirements.txt) in a Python environment and run the following commands. This overwrites the derived tables, figures and report, leaving the raw measurements intact.

```bash
python3 -m pip install -r requirements.txt
python3 scripts/analyze.py results
```

The [analysis script](scripts/analyze.py) computes [medians and ranges](results/summary.csv), [four choices per case](results/selections.csv) and the [Pareto frontier](results/pareto.csv). It includes the existing run-specific [interpretation](results/findings.md) when present. The included report, three derived CSVs and eleven figures were regenerated in a temporary directory and matched the delivered versions byte for byte.

## How the kernels were implemented and tested

One **CUDA C++17** process owns the GPU buffers, library handles and timing loop. Python 3 schedules trials and changes settings between windows. All setup, CPU reference work and host transfers happen outside the timed windows.

### G1–G6 · Matrix multiplication

[gemm.cu](src/gemm.cu) calls `cublasLtMatmul` once per product to compute `Y[M,N] = X[M,K] × W[N,K]ᵀ`. Inputs and outputs are BF16, with FP32 accumulation, α = 1 and β = 0. The code uses column-major views of row-major buffers and transpose flags `T,N` to write the output directly. G1 uses one row without padding. G1–G4 share a 112 MiB weight matrix and take successive prefixes of the same activation buffer, isolating the effect of reusing weights across rows.

At automatic clocks and 350 W, each shape received eight candidate algorithms with a 32 MiB workspace limit. For each candidate, the CPU regenerated the same BF16 inputs and computed 256 reference dot products in FP64, including boundary and seeded random positions. A result passed if it was finite and its absolute error was at most `0.005 × abs(reference) + 0.002`.

All 48 candidates passed. The worker chose the fastest valid candidate per shape by median CUDA event time over five batches, rechecked the winner and held its configuration fixed throughout the sweep. The selected algorithm ID was 66 for every shape, with different tile and kernel configurations.

### H1–H4 · Streaming and elementwise kernels

[stream.cu](src/stream.cu) uses separate 1 GiB FP32 arrays, each with 268,435,456 elements. Each kernel launches 262,144 blocks of 256 threads. Each thread processes four adjacent values with aligned `float4` loads and stores. The signed inputs are deterministic and each pass writes a separate destination so repeated ReLU calls preserve the original input.

The worker first fills the output with an invalid pattern, runs one kernel, then copies back 4 MiB chunks. It compares **every output element bit for bit** with a CPU reference.

| Kernel | GPU operation | CPU check |
|---|---|---|
| H1 | Load and store on the streaming multiprocessors | Original input bits |
| H2 | FP32 multiplication by 1.25 | FP32 product |
| H3 | One `fmaf` per element using two inputs | `std::fma` on floats |
| H4 | `fmaxf(0.0f, x)` | Keep positive inputs and zero the rest |

Numerical checks ran during setup. The saved data contains the check results and performance measurements. Rechecking numerical outputs would require another GPU run because the output arrays were not retained.

## How power efficiency was measured

[The controller](scripts/sweep.py) reads [sweep.json](configs/sweep.json) and records the [execution order](results/order.csv). The random seed was 20261222. Each pass tested all seven clock policies against all four power limits.

| Parameter | Values |
|---|---|
| Requested core clock | Automatic, 345, 600, 900, 1,200, 1,500 or 1,755 MHz |
| Requested GPU power limit | 200, 250, 310 or 350 W |
| HBM clock | Fixed at 1,593 MHz |
| Reference for each case | Automatic core clocks at 350 W |

1. **Prepare.** [bench.cu](src/bench.cu) captures repeated calls in one CUDA Graph per case. It runs two replays per synchronization on one stream. A separate 12-trial pilot exercised G1 and H4 at both power endpoints. The pilot is excluded from the supplied measurements.
2. **Warm up and time.** After each setting change, the worker warms up for at least two seconds and runs complete batches for at least five seconds. A monotonic CPU clock measures the window. CUDA events provide an independent timing check.
3. **Measure energy.** Read the cumulative NVML GPU energy counter at the two boundaries. The difference in millijoules divided by 1,000 gives board joules. Host energy is excluded and idle board power is included. Average watts equal joules divided by elapsed seconds.
4. **Check conditions.** A separate thread samples clock speeds, temperature, power, utilization and limiting reasons every 100 ms. The controller retries thermal, power-brake, timing or sampling failures and stops on another compute client. Power-limited windows remain part of the experiment.
5. **Compare settings.** Divide energy by completed calls for J/call. Count `2 × M × N × K` FLOPs per GEMM or logical bytes per streaming pass. Divide work by seconds for TFLOP/s or GB/s and by joules for TFLOP/J or GB/J. These units use decimal prefixes.

The main selection minimizes median J/call among settings retaining at least 95% of the case's reference median throughput. Each metric uses the three trials at that setting. The results describe this GPU and workload mix. With three repeats, small differences can reflect variability.

**Interpret requested settings carefully.** A power limit can pull the observed clock below its target. Even though all enforced-limit readbacks matched, 65 of 210 windows with a 200 W request averaged over 205 W. Use `mean_sm_mhz` and `avg_power_w` in the raw table to see achieved values.

## Reproducing the experiment on a GPU

These commands start a new experiment and change device-wide settings. The offline checks above are sufficient to verify the included results.

The tested build used an idle, single H100 PCIe, CUDA 12.8 with cuBLASLt and NVML headers, a C++17 host compiler, GNU Make and Python 3. The controller needs noninteractive sudo for `nvidia-smi`. The timed worker runs as an ordinary user. The [Makefile](Makefile) targets `sm_90` and defaults to `/usr/local/cuda`.

Use a new output directory each time. Set `--restore-clock` to the **known original policy**. The example assumes automatic clocks. For a fixed lock, substitute the original MHz request. A current frequency reading alone cannot identify a prior clock range. The controller supports automatic or single-frequency policies.

```bash
make
python3 scripts/sweep.py --smoke --out pilot-new --restore-clock auto
python3 scripts/sweep.py --out results-new --restore-clock auto
python3 scripts/audit.py results-new --config configs/sweep.json
python3 scripts/analyze.py results-new
```

The optional `--expect-uuid` verifies the target device. The controller restores the previous cap and requested clock policy on exit and handled interruptions. A hard kill or machine failure can bypass cleanup. Check the device state after such an interruption.

The [timed source archive](results/timed-sources.tar.gz) contains the exact source snapshot and build inputs used for the recorded run. [Run metadata](results/meta.json) records the executable SHA-256. The working sources additionally support matching recorded GEMM configurations during optional profiling. That variant compiled, but its profiling path has not been runtime-tested.
