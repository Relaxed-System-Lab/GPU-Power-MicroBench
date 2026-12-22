# H100 PCIe power and performance

Measured 840 valid trials across 10 cases and 280 case–setting pairs. Timed windows totaled 70.2 minutes and 0.2863 kWh of GPU board energy.

Each row reports medians over repeats for one setting. The reference for each case is automatic clocks at 350 W. The selection rule minimizes joules per call while retaining at least 95% of reference throughput. All comparisons use unrounded values.

GEMM throughput is in TFLOP/s and efficiency in TFLOP/J. Streaming throughput is in logical GB/s and efficiency in GB/J, calculated from two GiB per call for copy, scale and ReLU and three GiB for triad. These are algorithmic byte counts. Direct measurements of DRAM traffic require separate profiling.

![Energy savings and throughput](figures/overview.png)

## Which settings are useful?

A single 600 MHz clock target with a 350 W ceiling worked well across all four streaming kernels. They drew 206–215 W and kept 98.8–99.7% of their reference throughput. Energy fell 29.5–30.4% per pass. The device reached 600 MHz on all four workloads. The 350 W ceiling isolated the effect of changing the core clock.

| Workload | Requested setting | Reference throughput | Throughput at setting | Retained | Energy saved per call |
|---|---|---:|---:|---:|---:|
| G1 · One row | 1,200 MHz / 350 W | 1.844 TFLOP/s | 1.784 TFLOP/s | 96.7% | 20.0% |
| G2 · 32 rows | 1,200 MHz / 350 W | 57.17 TFLOP/s | 55.18 TFLOP/s | 96.5% | 21.2% |
| H1 · Copy | 600 MHz / 350 W | 1,852 GB/s | 1,831 GB/s | 98.8% | 29.7% |
| H2 · Scale | 600 MHz / 350 W | 1,851 GB/s | 1,834 GB/s | 99.1% | 29.5% |
| H3 · Triad | 600 MHz / 350 W | 1,898 GB/s | 1,894 GB/s | 99.7% | 30.4% |
| H4 · ReLU | 600 MHz / 350 W | 1,852 GB/s | 1,833 GB/s | 99.0% | 30.1% |

For G3–G6, keep automatic clocks at 350 W unless a repeated workload warrants further tuning. The best tested changes saved just 0.9–2.0%. With automatic clocks and a 250 W ceiling, those products retained only 66.9–68.9% of reference throughput and consumed 3.9–7.7% more energy per product. The longer runtime outweighed the lower power draw.

**Clock targets can be misleading.** The selected ReLU point requested 1,500 MHz at 200 W. The median of the three observed mean clocks was 406 MHz. At least two of the three trials showed the software power-cap flag in every sample. For the large square product G6, 1,755 MHz at 350 W produced an observed 902 MHz. Always read the measured frequency with each target.

**A 200 W request did not guarantee 200 W measured power.** All telemetry samples reported the configured enforced limit. In 65 of 210 windows at 200 W, average board power exceeded 205 W. The largest was 221.7 W on H3, with the core already at 345 MHz. Power figures here come from measured energy and elapsed time.

## Scope and quality checks

The [audit](audit.json) reconciled 42,840 telemetry samples with 840 retained trials and zero discarded trials. The run took 100.3 minutes including warm-up, clock changes and setup. The 0.2863 kWh above covers only the measured windows. The median absolute difference between sampled average watts and the energy-derived estimate was 0.27%. Both readings come from the same board. The original 1,600 MHz target (1,605 MHz observed) and 350 W limit were [restored at exit](after.json).

All six GEMMs passed sampled numerical checks and all four streaming kernels passed full output comparisons. The [validation log](validation.log) records the algorithms and graph sizes. HBM stayed at 1,593 MHz in every sample. The separate Nsight Compute pass was left unrun when the instance was needed elsewhere. The streaming results quantify useful bytes per second. Physical HBM bytes, cache hits and saturation remain unverified. These results apply to this board and these kernels. The choices use the same three repeats used for comparison, so small rankings can change on a new run.

## Lowest energy with at least 95% of reference throughput

| Case | MHz / W requested | SM MHz observed | W | mJ/call | Throughput | Efficiency | Retained | Energy saved |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| G1 | 1755 / 250 | 1,170 | 248.9 | 16.48 | 1.774 | 0.007127 | 96.2% | 22.5% |
| G2 | 1200 / 350 | 1,200 | 261.8 | 17.83 | 55.18 | 0.2108 | 96.5% | 21.2% |
| G3 | 900 / 350 | 781 | 348.8 | 32.3 | 324.9 | 0.9309 | 102.5% | 2.0% |
| G4 | 900 / 350 | 900 | 333.0 | 205.3 | 390.3 | 1.172 | 97.5% | 1.6% |
| G5 | 1755 / 350 | 941 | 348.5 | 123.3 | 388.7 | 1.115 | 102.0% | 1.5% |
| G6 | 1755 / 350 | 902 | 348.3 | 932.4 | 410.5 | 1.179 | 101.4% | 0.9% |
| H1 | 600 / 310 | 600 | 208.8 | 244.9 | 1831 | 8.767 | 98.9% | 29.8% |
| H2 | 600 / 250 | 600 | 211.3 | 247.4 | 1834 | 8.679 | 99.1% | 29.7% |
| H3 | 345 / 350 | 345 | 215.1 | 366 | 1894 | 8.802 | 99.7% | 30.5% |
| H4 | 1500 / 200 | 406 | 199.3 | 237.8 | 1800 | 9.032 | 97.2% | 31.0% |

## Reference settings

| Case | MHz / W requested | SM MHz observed | W | mJ/call | Throughput | Efficiency | Retained | Energy saved |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| G1 | auto / 350 | 1,755 | 334.0 | 21.27 | 1.844 | 0.005522 | 100.0% | 0.0% |
| G2 | auto / 350 | 1,755 | 344.1 | 22.62 | 57.17 | 0.1662 | 100.0% | 0.0% |
| G3 | auto / 350 | 777 | 347.4 | 32.97 | 316.9 | 0.9119 | 100.0% | 0.0% |
| G4 | auto / 350 | 959 | 346.9 | 208.5 | 400.2 | 1.153 | 100.0% | 0.0% |
| G5 | auto / 350 | 903 | 346.9 | 125.1 | 380.9 | 1.098 | 100.0% | 0.0% |
| G6 | auto / 350 | 926 | 346.9 | 941.2 | 405 | 1.168 | 100.0% | 0.0% |
| H1 | auto / 350 | 1,755 | 300.9 | 348.8 | 1852 | 6.157 | 100.0% | 0.0% |
| H2 | auto / 350 | 1,755 | 303.5 | 352 | 1851 | 6.1 | 100.0% | 0.0% |
| H3 | auto / 350 | 1,755 | 310.3 | 526.5 | 1898 | 6.119 | 100.0% | 0.0% |
| H4 | auto / 350 | 1,755 | 297.0 | 344.4 | 1852 | 6.235 | 100.0% | 0.0% |

## Lowest energy without a throughput constraint

| Case | MHz / W requested | SM MHz observed | W | mJ/call | Throughput | Efficiency | Retained | Energy saved |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| G1 | 1755 / 200 | 345 | 205.3 | 15.78 | 1.53 | 0.007442 | 82.9% | 25.8% |
| G2 | 900 / 310 | 900 | 230.2 | 17.01 | 50.92 | 0.221 | 89.1% | 24.8% |
| G3 | 900 / 350 | 781 | 348.8 | 32.3 | 324.9 | 0.9309 | 102.5% | 2.0% |
| G4 | 900 / 350 | 900 | 333.0 | 205.3 | 390.3 | 1.172 | 97.5% | 1.6% |
| G5 | 1755 / 350 | 941 | 348.5 | 123.3 | 388.7 | 1.115 | 102.0% | 1.5% |
| G6 | 1755 / 350 | 902 | 348.3 | 932.4 | 410.5 | 1.179 | 101.4% | 0.9% |
| H1 | 600 / 310 | 600 | 208.8 | 244.9 | 1831 | 8.767 | 98.9% | 29.8% |
| H2 | 600 / 250 | 600 | 211.3 | 247.4 | 1834 | 8.679 | 99.1% | 29.7% |
| H3 | 345 / 350 | 345 | 215.1 | 366 | 1894 | 8.802 | 99.7% | 30.5% |
| H4 | 1500 / 200 | 406 | 199.3 | 237.8 | 1800 | 9.032 | 97.2% | 31.0% |

## Highest throughput

| Case | MHz / W requested | SM MHz observed | W | mJ/call | Throughput | Efficiency | Retained | Energy saved |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| G1 | auto / 350 | 1,755 | 334.0 | 21.27 | 1.844 | 0.005522 | 100.0% | 0.0% |
| G2 | auto / 350 | 1,755 | 344.1 | 22.62 | 57.17 | 0.1662 | 100.0% | 0.0% |
| G3 | 900 / 350 | 781 | 348.8 | 32.3 | 324.9 | 0.9309 | 102.5% | 2.0% |
| G4 | 1500 / 350 | 939 | 348.4 | 205.5 | 407.8 | 1.17 | 101.9% | 1.5% |
| G5 | 1755 / 350 | 941 | 348.5 | 123.3 | 388.7 | 1.115 | 102.0% | 1.5% |
| G6 | 1500 / 350 | 901 | 348.7 | 932.7 | 411 | 1.179 | 101.5% | 0.9% |
| H1 | auto / 350 | 1,755 | 300.9 | 348.8 | 1852 | 6.157 | 100.0% | 0.0% |
| H2 | 1755 / 350 | 1,620 | 307.2 | 356.2 | 1852 | 6.028 | 100.0% | -1.2% |
| H3 | 1755 / 350 | 1,620 | 316.0 | 536.1 | 1899 | 6.009 | 100.0% | -1.8% |
| H4 | auto / 350 | 1,755 | 297.0 | 344.4 | 1852 | 6.235 | 100.0% | 0.0% |

## Repeat variability at the selected settings

Ranges span the measured trials. The 95% rule applies to the median. The last column checks every repeat against the same reference median. Small differences within the observed ranges may reflect measurement variability.

| Case | Trials | mJ/call range | Throughput range | Power cap active | Every trial ≥95% |
|---|---:|---:|---:|---:|---|
| G1 | 3 | 16.47–16.48 | 1.773–1.777 | 100.0% | Yes |
| G2 | 3 | 17.7–18.17 | 55.14–55.2 | 0.0% | Yes |
| G3 | 3 | 32.17–32.75 | 319.8–325.9 | 100.0% | Yes |
| G4 | 3 | 205–206.6 | 390.2–390.4 | 0.0% | Yes |
| G5 | 3 | 122.7–123.6 | 387.7–390.1 | 100.0% | Yes |
| G6 | 3 | 932.2–938.9 | 408.2–410.8 | 100.0% | Yes |
| H1 | 3 | 244.8–246.2 | 1829–1832 | 0.0% | Yes |
| H2 | 3 | 246.5–248.6 | 1834–1834 | 0.0% | Yes |
| H3 | 3 | 359–367.2 | 1892–1894 | 0.0% | Yes |
| H4 | 3 | 237.5–242.8 | 1764–1800 | 100.0% | Yes |

## Clock behavior and data

Across timed windows, mean HBM clocks ranged from 1,593.0 to 1,593.0 MHz. Peak GPU temperature reached 70 °C. In 124 of 240 fixed-clock settings the median observed SM clock differed from the requested clock by more than 15 MHz. The power cap activity column gives the median fraction of telemetry samples with the software power cap active.

The [full table](summary.csv) reports medians and ranges. [Selected settings](selections.csv) includes all four policies. Each entry on the [Pareto frontier](pareto.csv) has no other measured setting for its case with lower or equal energy and higher or equal throughput and a strict gain in at least one of the two. [Raw trials](measurements.csv) are available for reanalysis.

## Cases

GEMM dimensions follow M × N × K. Streaming kernels use 1 GiB per FP32 array.

- [G1 • GEMM   1 × 14,336 × 4,096](figures/G1.png)
- [G2 • GEMM   32 × 14,336 × 4,096](figures/G2.png)
- [G3 • GEMM   256 × 14,336 × 4,096](figures/G3.png)
- [G4 • GEMM   2,048 × 14,336 × 4,096](figures/G4.png)
- [G5 • GEMM   4,096 × 4,096 × 4,096](figures/G5.png)
- [G6 • GEMM   8,192 × 8,192 × 8,192](figures/G6.png)
- [H1 • Copy](figures/H1.png)
- [H2 • Scale](figures/H2.png)
- [H3 • Fused triad](figures/H3.png)
- [H4 • ReLU](figures/H4.png)
